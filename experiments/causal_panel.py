# -*- coding: utf-8 -*-
"""E76 因果 ML：区域 × 日 × 时段带的面板（本机轻量运行）→ runs/causal_panel.csv.gz
处理变量：
  nuc    本区核电可用容量（GW，HJKS 机组级时间线 E48d：state=运行 的 MW 合计）——水平值
  nuc_nb 邻区核电可用容量合计（处理溢出的控制，本身同样外生）
  thu    本区 ≥600 MW 火电计划外停机容量（GW，HJKS 公布时刻 ≤ 开始后 0.5 天视为计划外；停机期间每日计入）
  thp    本区同类计划停机容量（GW，公布提前 > 0.5 天）
结果：本区时段带平均价 p、邻区平均价 pnb、9 区平均价 pn（円/kWh）
控制（全是天气 / 日历 / 燃料，不含受处理影响的变量：不含联络线余量、备用率、火电出力）：
  dem、pv、wd（TSO 实绩，时段带平均 GW），月、星期、年、趋势 t、节假日旗标（xpdata 若有），燃料价（brent、lng_asia、coal，M−1 前值）
异质性维度（预先登记）：rd = dem − pv − wd（残余需求）、pvsh = pv / dem、季节、东/西；探索性：steep（D−1 曲线陡峭度 up1+dn1，时段带平均；可能受处理影响）。
2021-04-01〜2026-11-30。python causal_panel.py"""
import numpy as np, pandas as pd, os
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
DD = pd.date_range("2021-04-01", "2026-11-30")
BANDS = {"day": range(20, 30), "eve": range(34, 42), "night": range(0, 10)}
NB = [[1], [0, 2], [1, 3], [2, 4, 5], [3, 5], [3, 4, 6, 7], [5, 7, 8], [5, 6], [6]]
EAST = {"Hokkaido", "Tohoku", "Tokyo"}
# ---------- 核电可用容量（区域 × 日）
seg = pd.read_csv("runs/unit_segments_nuclear.csv")
NUC = pd.DataFrame(0.0, index=DD, columns=AREAS)
for r in seg[seg.state == "运行"].itertuples():
    NUC.loc[pd.Timestamp(r.start):pd.Timestamp(r.end), r.area] += r.MW / 1000
# ---------- 火电停机（计划外 / 计划）
ev = pd.read_csv("runs/unit_events_large_thermal.csv", parse_dates=["start_dt"])
ev["end"] = pd.to_datetime(ev.effective_end_date); THU = pd.DataFrame(0.0, index=DD, columns=AREAS); THP = THU.copy()
for r in ev.itertuples():
    T = THU if r.lead_days_est <= 0.5 else THP
    T.loc[r.start_dt.normalize():r.end, r.area] += r.reduction_MW / 1000
# ---------- 燃料（M−1：取 30 天前的值）、陡峭度
fz = np.load("data/fuel_feats.npz", allow_pickle=True); FC = list(fz["cols"])
FUEL = pd.DataFrame(fz["F"][:, [FC.index(c) for c in ("brent_jpy", "lng_asia_jpy", "coal_customs")]], index=dates, columns=["brent", "lng", "coal"]).shift(30)
cz = np.load("data/curve_feats_yt1x5.npz", allow_pickle=True); CC = list(cz["cols"]); ST = cz["F"][..., CC.index("up1")] + cz["F"][..., CC.index("dn1")]
rows = []
for a, ar in enumerate(AREAS):
    t = pd.read_csv(os.path.join("data", "tso", f"{ar}.csv.gz")); t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
    t = t[(t.datetime >= DD[0]) & (t.datetime < DD[-1] + pd.Timedelta(days=1))].set_index("datetime"); z = lambda c: t[c].fillna(0.0) / 1000
    x = pd.DataFrame({"pv": z("solar") + z("solar_curtailed"), "wd": z("wind") + z("wind_curtailed"), "dem": z("demand")}).resample("30min").ffill()
    x["d"] = x.index.normalize(); x["s"] = x.index.hour * 2 + x.index.minute // 30; x = x[x.d.isin(pos)]
    for bn, ss in BANDS.items():
        g = x[x.s.isin(ss)].groupby("d")[["pv", "wd", "dem"]].mean().reindex(DD)
        ix = np.array([pos[d] for d in DD]); sl = list(ss)
        g["p"] = B.AP[ix][:, a, sl].mean(1); g["pnb"] = B.AP[ix][:, NB[a]][:, :, sl].mean((1, 2)); g["pn"] = B.AP[ix][:, :, sl].mean((1, 2))
        g["steep"] = np.nanmean(ST[ix][:, a, sl], 1)
        g["nuc"] = NUC[ar].values; g["nuc_nb"] = NUC[[AREAS[n] for n in NB[a]]].sum(1).values; g["nuc_nat"] = NUC.sum(1).values - NUC[ar].values
        g["thu"] = THU[ar].values; g["thp"] = THP[ar].values; g["thu_nb"] = THU[[AREAS[n] for n in NB[a]]].sum(1).values
        g[["brent", "lng", "coal"]] = FUEL.reindex(DD).values
        g["area"] = ar; g["band"] = bn; g["east"] = int(ar in EAST); g["d"] = DD
        rows.append(g.reset_index(drop=True))
P = pd.concat(rows, ignore_index=True)
P["month"] = P.d.dt.month; P["dow"] = P.d.dt.dayofweek; P["year"] = P.d.dt.year; P["t"] = (P.d - DD[0]).dt.days
P["week"] = (P.t // 7).astype(int); P["rd"] = P.dem - P.pv - P.wd; P["pvsh"] = P.pv / P.dem
P["season"] = P.month.map({12: "win", 1: "win", 2: "win", 3: "spr", 4: "spr", 5: "spr", 6: "sum", 7: "sum", 8: "sum", 9: "aut", 10: "aut", 11: "aut"})
P = P.dropna(subset=["p", "dem", "pv", "wd", "brent", "lng", "coal"])
P.to_csv("runs/causal_panel.csv.gz", index=False)
print(P.shape); print(P.groupby("area")[["nuc", "thu", "thp"]].agg(["mean", "std"]).round(2).to_string())
