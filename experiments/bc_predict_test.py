# -*- coding: utf-8 -*-
"""可行性检验：只用 D-1 8:30 可得的信息，预测 D 日各时段 (a) 地板价 (b) 高价，以及中间量 head / margin。
可得信息：截至受渡日 D-1 的入札カーブ（D-2 已公表）、D 日与 D-1 日的天气预报（Open-Meteo previous_day1, 加权）、日历。
不使用 D 日实际的太阳能・需求。"""
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
from xpdata import Base, AREAS
pd.set_option("display.width", 200)
F = pd.read_csv("data/jepx_bidcurves_features.csv.gz", parse_dates=["date"])
sp = pd.concat([pd.read_csv(f"data/jepx/spot_summary_{y}.csv") for y in range(2022, 2027)])
sp["date"] = pd.to_datetime(sp.iloc[:, 0]); sp = sp.rename(columns={"時刻コード": "slot", "システムプライス(円/kWh)": "sys"})
m = F.merge(sp[["date", "slot", "sys"]], on=["date", "slot"]).sort_values(["date", "slot"])
m["head"] = m.sell_001 - m.buy_tot; m["margin"] = m.sell_tot - m.q_clear
B = Base(); W = B._weather("fc_day1_weighted"); pos = {d: i for i, d in enumerate(B.dates)}
# 滞后一天（同一时段）的曲线特征：受渡日 D-1 的曲线在 D-2 公表 → D-1 8:30 已知
L = m[["date", "slot", "head", "margin", "sell_001", "buy_tot", "sell_tot", "slope_up", "sys"]].copy(); L["date"] += pd.Timedelta(days=1)
L.columns = ["date", "slot"] + [c + "_l1" for c in L.columns[2:]]
L7 = m[["date", "slot", "sys", "head"]].copy(); L7["date"] += pd.Timedelta(days=7); L7.columns = ["date", "slot", "sys_l7", "head_l7"]
X = m.merge(L, on=["date", "slot"]).merge(L7, on=["date", "slot"], how="left")
ii = X.date.map(pos).values; hh = (X.slot.values - 1) // 2
for a, ar in enumerate(AREAS):
    X[f"G_{ar}"] = W[ii, a, 1, hh]; X[f"dG_{ar}"] = W[ii, a, 1, hh] - W[ii - 1, a, 1, hh]
    X[f"T_{ar}"] = W[ii, a, 0, hh]
X["Gsum"] = X[[f"G_{a}" for a in AREAS]].sum(1); X["dGsum"] = X[[f"dG_{a}" for a in AREAS]].sum(1)
# OCCTO 広域予備率 翌々日断面（D-2 夕方公表 → D-1 朝已知），2025-04 起；之前为 NaN
r = pd.read_csv("data/occto/reserve_margin.csv.gz", usecols=["datetime", "area", "reserve_margin_pct", "vintage", "supply_MW", "demand_forecast_MW"])
r = r[r.vintage.str.startswith("D-2") & (r.area != "Okinawa")]; r["datetime"] = pd.to_datetime(r.datetime)
r["date"] = r.datetime.dt.normalize(); r["slot"] = r.datetime.dt.hour * 2 + r.datetime.dt.minute // 30 + 1
g = r.groupby(["date", "slot"])
R = pd.DataFrame({"rm_min": g.reserve_margin_pct.min(), "rm_mean": g.reserve_margin_pct.mean(),
                  "occ_sup": g.supply_MW.sum(), "occ_dem": g.demand_forecast_MW.sum()}).reset_index()
R["occ_res"] = R.occ_sup - R.occ_dem
X = X.merge(R, on=["date", "slot"], how="left")
# HJKS：D 日已知停机（全国，按燃料）
from xpdata import FUELS
for j, fu in enumerate(FUELS): X[f"hj_{fu}"] = B.HJ_known[ii, :, j].sum(1)
dm = sp.groupby("date")["sys"].mean(); X["ref28"] = X.date.map(dm.shift(1).rolling(28).mean())
X["dow"] = X.date.dt.dayofweek; X["mon"] = X.date.dt.month
X["hol"] = B.CAL[ii][:, :].sum(1) if False else 0
base_feat = [c for c in X.columns if c.endswith(("_l1", "_l7")) or c.startswith(("G_", "dG_", "T_"))] + ["Gsum", "dGsum", "slot", "dow", "mon", "ref28"]
sup_feat = ["rm_min", "rm_mean", "occ_sup", "occ_dem", "occ_res"] + [c for c in X.columns if c.startswith("hj_")]
import sys; feat = base_feat + (sup_feat if "--sup" in sys.argv else [])
TS = "2025-12-06"; tr = X.date < TS; te = (X.date >= TS) & (X.date <= "2026-12-05")
print(f"训练 {X.date[tr].min().date()}~{X.date[tr].max().date()}，测试 {X.date[te].min().date()}~{X.date[te].max().date()}，特征 {len(feat)}")
P = dict(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=8)

def clf(y, name, base):
    c = xgb.XGBClassifier(**P).fit(X.loc[tr, feat], y[tr]); p = c.predict_proba(X.loc[te, feat])[:, 1]; yt = y[te].values
    pr = p >= 0.5; tp = (pr & yt).sum()
    b = base[te].values
    print(f"[{name}] 测试期发生率 {yt.mean():.1%} | AUC {roc_auc_score(yt, p):.3f} | 预测命中率 {tp / max(pr.sum(), 1):.0%} 捕获率 {tp / max(yt.sum(), 1):.0%}"
          f" || 基准“昨天同时段也是”：命中率 {(b & yt).sum() / max(b.sum(), 1):.0%} 捕获率 {(b & yt).sum() / max(yt.sum(), 1):.0%}")
    return c

def reg(col):
    r = xgb.XGBRegressor(**P, objective="reg:absoluteerror").fit(X.loc[tr, feat], X.loc[tr, col]); p = r.predict(X.loc[te, feat]); y = X.loc[te, col].values
    print(f"[{col}] MAE 预测 {np.abs(y - p).mean() / 1000:.2f} GW  vs 用昨天的值 {np.abs(y - X.loc[te, col + '_l1']).mean() / 1000:.2f} GW  (标准差 {y.std() / 1000:.2f} GW)")

clf(X.sys <= 0.011, "地板价 ≤0.01", X.sys_l1 <= 0.011)
clf(X.sys >= 20, "高价 ≥20 円", X.sys_l1 >= 20)
clf(X.sys >= 25, "高价 ≥25 円", X.sys_l1 >= 25)
c = clf(X.sys >= 1.5 * X.ref28, "尖峰 ≥1.5×28日均", X.sys_l1 >= 1.5 * X.ref28)
reg("head"); reg("margin")
imp = pd.Series(c.feature_importances_, feat).sort_values(ascending=False).head(10); print("高价分类 重要特征:", ", ".join(f"{k}({v:.2f})" for k, v in imp.items()))
