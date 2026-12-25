# -*- coding: utf-8 -*-
"""E49 大型火电计划外停机事件研究（数据部分同 nuc_event_study.py）：现象是否存在、多大、在哪些时段、是否外溢到邻区。
事件：区域核电日均出力（TSO 实绩）的阶跃 Δ = mean(N[t+3..t+7]) − mean(N[t−7..t−3])，|Δ| ≥ 0.5 GW，±10 天内取 |Δ| 最大者（去重）。
  定检停机/重启日程事先排定，与短期价格冲击基本无关 → 近似外生。
结果变量先去掉天气与需求：区域×时段带内 OLS  y ~ 光伏可用 + 风电可用 + 需求 + 月 FE + 星期 FE + 年 FE（不含核电），取残差。
效应 = 残差在 [+3,+7] 与 [−7,−3] 的均值之差 ÷ Δ（每 GW）。安慰剂：同一区域随机日期（非事件 ±15 天外）重复 2000 次。
2021-04〜2026-11。输出到屏幕。"""
import numpy as np, pandas as pd, statsmodels.api as sm, os
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
BANDS = {"白天10-15": range(20, 30), "傍晚17-21": range(34, 42), "夜间0-5": range(0, 10)}
rng = np.random.default_rng(0)
DD = pd.date_range("2021-04-01", "2026-11-30")
NB = [[1], [0, 2], [1, 3], [2, 4, 5], [3, 5], [3, 4, 6, 7], [5, 7, 8], [5, 6], [6]]
# ---------- 每区每日 × 时段带的数据
data = {}
for a, ar in enumerate(AREAS):
    t = pd.read_csv(os.path.join("data", "tso", f"{ar}.csv.gz")); t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
    t = t[(t.datetime >= DD[0]) & (t.datetime < DD[-1] + pd.Timedelta(days=1))].set_index("datetime"); z = lambda c: t[c].fillna(0.0) / 1000
    x = pd.DataFrame({"nuc": z("nuclear"), "pv": z("solar") + z("solar_curtailed"), "wd": z("wind") + z("wind_curtailed"),
                      "dem": z("demand"), "curt": z("solar_curtailed") + z("wind_curtailed"), "th": z("thermal")}).resample("30min").ffill()
    x["d"] = x.index.normalize(); x["s"] = x.index.hour * 2 + x.index.minute // 30; x = x[x.d.isin(pos)]
    x["p"] = B.AP[x.d.map(pos).values, a, x.s.values]
    x["pn"] = B.AP[x.d.map(pos).values, :, x.s.values].mean(1)               # 9 区平均价
    data[ar] = {"N": x.groupby("d").nuc.mean().reindex(DD)}
    for bn, ss in BANDS.items():
        g = x[x.s.isin(ss)].groupby("d").agg(pv=("pv", "mean"), wd=("wd", "mean"), dem=("dem", "mean"), curt=("curt", "mean"), th=("th", "mean"),
                                             p=("p", "mean"), pn=("pn", "mean"), floor=("p", lambda v: (v <= 0.011).mean())).reindex(DD)
        X = pd.concat([g[["pv", "wd", "dem"]], pd.get_dummies(g.index.month, prefix="m", drop_first=True).set_index(g.index),
                       pd.get_dummies(g.index.dayofweek, prefix="w", drop_first=True).set_index(g.index),
                       pd.get_dummies(g.index.year, prefix="y", drop_first=True).set_index(g.index)], axis=1).astype(float)
        X = sm.add_constant(X); ok = X.notna().all(1)
        res = {}
        for y in ("p", "pn", "curt", "floor", "th"):
            m = ok & g[y].notna()
            res[y] = pd.Series(np.nan, index=DD); res[y][m] = g[y][m] - sm.OLS(g[y][m], X[m]).fit().predict(X[m])
        data[ar][bn] = pd.DataFrame(res)
# 邻区价格残差（白天/傍晚/夜间各自）：邻区 p 残差平均
for a, ar in enumerate(AREAS):
    for bn in BANDS:
        data[ar][bn]["pnb"] = pd.concat([data[AREAS[n]][bn]["p"] for n in NB[a]], axis=1).mean(1)
# ---------- 事件：≥600 MW 火力机组计划外停机（减出力 ≥300 MW）
T = pd.read_csv("runs/unit_events_large_thermal.csv", parse_dates=["start_dt", "published_est_jst"])
T["d"] = T.start_dt.dt.normalize(); T = T[(T.d >= DD[10]) & (T.d <= DD[-10])]
T = T.sort_values("reduction_MW", ascending=False).drop_duplicates(["area", "d"])
EV = T.rename(columns={"area": "a"})[["a", "d", "reduction_MW", "fuel"]].copy(); EV["dN"] = -EV.reduction_MW / 1000.0
print(f"事件数 {len(EV)}；按燃料 {EV.fuel.value_counts().to_dict()}；按区域 {EV.a.value_counts().to_dict()}")
def diffser(r):                                                     # 当天及之后 3 天（D..D+3）均值 − 前 5 天（D−5..D−1）均值
    return (r.shift(-3).rolling(4).mean() - r.shift(1).rolling(5).mean()).values
OUT = ["p", "pnb", "pn", "th"]
LAB = {"p": "本区电价", "pnb": "邻区电价", "pn": "9区平均价", "th": "本区火力GW"}
DF = {(ar, bn, y): diffser(data[ar][bn][y]) for ar in EV.a.unique() for bn in BANDS for y in OUT}
ek = np.array([DD.get_loc(d) for d in EV.d]); ea = EV.a.values; dN = EV.dN.values; w = np.abs(dN)
PL = np.zeros((1000, len(EV)), int)
for j, ar in enumerate(ea):
    bad = np.zeros(len(DD), bool)
    for k in ek[ea == ar]: bad[max(0, k - 7):k + 8] = True
    bad[:10] = bad[-10:] = True
    PL[:, j] = rng.choice(np.where(~bad)[0], 1000)
rows = []
for bn in BANDS:
    for y in OUT:
        M = np.stack([DF[(ar, bn, y)] for ar in ea]); v = M[np.arange(len(EV)), ek] / dN
        f = np.isfinite(v); est = np.sum(v[f] * w[f]) / w[f].sum()
        s = M[np.arange(len(EV))[None, :], PL] / dN[None, :]; fs = np.isfinite(s)
        pl = np.where(fs, s * w, 0).sum(1) / (fs * w).sum(1)
        rows.append(dict(时段=bn, 变量=LAB[y], 每GW停机的效应=-est, 安慰剂SD=pl.std(), p=(np.abs(pl) >= abs(est)).mean(),
                         煤=-np.nanmean(v[(EV.fuel == "coal").values]), LNG=-np.nanmean(v[(EV.fuel == "lng").values])))
pd.set_option("display.width", 250)
print("效应 = 停机 1 GW 时的变化（停机当天至 +3 天 vs 前 5 天，去掉光伏/风/需求/季节后）")
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv("runs/thermal_event_effects.csv", index=False, encoding="utf-8-sig")   # 论文图（fig_result3.py）用
