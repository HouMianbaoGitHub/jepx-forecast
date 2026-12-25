# -*- coding: utf-8 -*-
"""入札カーブ特徴量の初期分析（system price・TSO 実績と突き合わせ）"""
import numpy as np, pandas as pd
from xpdata import Base, FVARS
pd.set_option("display.width", 220)
F = pd.read_csv("data/jepx_bidcurves_features.csv.gz", parse_dates=["date"])
sp = pd.concat([pd.read_csv(f"data/jepx/spot_summary_{y}.csv") for y in range(2022, 2027)])
sp["date"] = pd.to_datetime(sp.iloc[:, 0]); sp = sp.rename(columns={"時刻コード": "slot", "システムプライス(円/kWh)": "sys", "約定総量(kWh)": "vol",
       "売りブロック約定総量(kWh)": "sblk", "買いブロック約定総量(kWh)": "bblk"})
m = F.merge(sp[["date", "slot", "sys", "vol", "sblk", "bblk"]], on=["date", "slot"])
m["vol"] /= 500; m["sblk"] /= 500; m["bblk"] /= 500            # kWh/30min → MW
B = Base(); pos = {d: i for i, d in enumerate(B.dates)}
nat = np.nansum(B.F, axis=1)                                     # (D, 6, 24) 全国
ii = m.date.map(pos).values; hh = (m.slot.values - 1) // 2
for k in ["demand", "solar_pot", "wind_pot", "nuclear"]: m[k] = nat[ii, FVARS.index(k), hh]
m["yr"] = m.date.dt.to_period("Q").astype(str)

print("== 1. 交点价格 vs 系统价格（按季度）")
m["err"] = (m.p_clear - m.sys).abs()
print(m.groupby("yr").agg(MAE=("err", "mean"), share_gt_0p1=("err", lambda e: (e > 0.1).mean()), blk_share=("sblk", lambda s: 0)).drop(columns="blk_share").round(3).T.to_string())
print("误差与块状约定量的相关:", round(np.corrcoef(m.err, m.sblk + m.bblk)[0, 1], 2))

print("\n== 2. 曲线构成（全期平均, GW）")
c = m[["sell_tot", "sell_001", "buy_tot", "buy_at_50", "q_clear", "vol", "demand"]].mean() / 1000
print(c.round(1).to_string())
print("sell_001 与 buy_at_50 的相关（グロス・ビディング?）:", round(np.corrcoef(m.sell_001, m.buy_at_50)[0, 1], 2))
m["net001"] = m.sell_001 - m.buy_at_50
print("\n日内形状（slot 2/14/26/38，GW）")
cols = ["sell_001", "buy_at_50", "net001", "sell_tot", "buy_tot", "solar_pot", "demand"]
t = m[m.slot.isin([2, 14, 20, 26, 32, 38, 44])].groupby("slot")[cols + ["sys"]].mean(); t[cols] /= 1000
print(t.round(1).to_string())
# 日内变化：去掉日均后，net001 / sell_001 与太阳能的相关
g = m.groupby("date")
for k in ["sell_001", "net001", "sell_tot", "buy_tot", "buy_at_50"]:
    a = m[k] - g[k].transform("mean"); b = m.solar_pot - g.solar_pot.transform("mean")
    print(f"日内偏差 corr({k}, 太阳能) = {np.corrcoef(a, b)[0, 1]:.2f}")

print("\n== 3. 地板价（系统价格 ≤ 0.01）")
fl = m.sys <= 0.011; print("地板价时段数", fl.sum(), f"({100*fl.mean():.1f}%)")
m["head"] = m.sell_001 - m.buy_tot                      # 0.01 円的卖量 − 全部买量 > 0 → 必然地板价
print(m.groupby(fl)[["sell_001", "buy_tot", "buy_at_50", "head", "solar_pot", "q_clear"]].mean().div(1000).round(1).rename(index={True: "地板", False: "其他"}).to_string())
print("head>0 时地板价比例:", round((m.sys[m["head"] >= 0] <= 0.011).mean(), 3), " 地板价中 head>=0 的比例:", round((m["head"][fl] >= 0).mean(), 3))

print("\n== 4. 尖峰（系统价格 ≥ 30 円）与供给曲线余量")
m["margin"] = m.sell_tot - m.q_clear                     # 交点之后还剩多少卖量
m["cls"] = pd.cut(m.sys, [-1, 0.011, 10, 20, 30, 50, 1000], labels=["≤0.01", "0-10", "10-20", "20-30", "30-50", ">50"])
print(m.groupby("cls", observed=True).agg(n=("sys", "size"), margin_GW=("margin", lambda x: x.mean() / 1000), slope_MW_per_yen=("slope_up", "mean"),
      sell_tot=("sell_tot", lambda x: x.mean() / 1000), buy_at_30=("buy_at_30", lambda x: x.mean() / 1000), demand=("demand", lambda x: x.mean() / 1000)).round(2).to_string())
print("\n余量 vs 价格（秩相关）:", round(m[["margin", "sys"]].corr("spearman").iloc[0, 1], 2), " 全国需求 vs 价格:", round(m[["demand", "sys"]].corr("spearman").iloc[0, 1], 2))
