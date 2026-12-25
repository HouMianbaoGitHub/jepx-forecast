# -*- coding: utf-8 -*-
"""新变量：D−1 当天早上的 TSO 供需实绩（エリア需給実績，当月文件约每 30 分更新）→ 目标日 D 的事前特征。
事前性：D−1 08:30 时 D−1 00:00–06:59 的实绩已公表（留 1.5 h 余量）。注意：历史文件为确定值，实时为速报值 → 回测略乐观。
现有 TF/修正层只用到 D−2 的整日实绩，这里补上"今早偏离昨天多少"的最新情报。
特征 (D,9,k)：m_dem_r  = D−1 0–7 时平均需求 / D−2 同时段 − 1
             m_dem_w  = D−1 0–7 时平均需求 / D−8 同时段 − 1（同星期）
             m_res_d  = 剩余需求（需求−光伏−风−核−水−地热−生物质）D−1 0–7 时 − D−2 同时段（GW）
             m_nuc_d  = 核电 D−1 0–7 时平均 − D−2 全天平均（GW；检测跳闸/起停）
             m_th_d   = 火力 D−1 0–7 时 − D−2 同时段（GW）
             m_pump   = 揚水 D−1 0–7 时平均（GW）
             m_ic_d   = 连系线 D−1 0–7 时 − D−2 同时段（GW）
             m_wind_d = 风电 D−1 0–7 时 − D−2 同时段（GW）
             以及全国合计 m_dem_r_nat、m_nuc_d_nat、m_res_d_nat（每区相同）。输出 data/d1m_feats.npz"""
import numpy as np, pandas as pd, os
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
V = ["demand", "resid", "nuclear", "thermal", "pumped", "interconnector", "wind"]
H = np.full((B.D, 9, len(V), 24), np.nan)
for a, ar in enumerate(AREAS):
    t = pd.read_csv(os.path.join("data", "tso", f"{ar}.csv.gz"))
    t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
    z = lambda c: t[c].fillna(0.0)
    t["resid"] = t["demand"] - z("solar") - z("wind") - z("nuclear") - z("hydro") - z("geothermal") - z("biomass")
    h = t.set_index("datetime")[V].resample("h").mean()
    di = np.array([pos.get(x, -1) for x in h.index.normalize()]); ok = di >= 0
    for k, v in enumerate(V): H[di[ok], a, k, h.index.hour.values[ok]] = h[v].values[ok] / 1000.0   # GW
M = np.nanmean(H[..., 0:7], -1)        # (D,9,V) 0–7 时平均
DAY = np.nanmean(H, -1)
cols = ["m_dem_r", "m_dem_w", "m_res_d", "m_nuc_d", "m_th_d", "m_pump", "m_ic_d", "m_wind_d", "m_dem_r_nat", "m_nuc_d_nat", "m_res_d_nat"]
F = np.full((B.D, 9, len(cols)), np.nan, np.float32)
iv = {v: k for k, v in enumerate(V)}
with np.errstate(all="ignore"):
    for i in range(9, B.D):
        m1, m2, m8 = M[i - 1], M[i - 2], M[i - 8]
        dem_r = m1[:, iv["demand"]] / m2[:, iv["demand"]] - 1
        F[i, :, 0] = dem_r
        F[i, :, 1] = m1[:, iv["demand"]] / m8[:, iv["demand"]] - 1
        F[i, :, 2] = m1[:, iv["resid"]] - m2[:, iv["resid"]]
        F[i, :, 3] = m1[:, iv["nuclear"]] - DAY[i - 2, :, iv["nuclear"]]
        F[i, :, 4] = m1[:, iv["thermal"]] - m2[:, iv["thermal"]]
        F[i, :, 5] = m1[:, iv["pumped"]]
        F[i, :, 6] = m1[:, iv["interconnector"]] - m2[:, iv["interconnector"]]
        F[i, :, 7] = m1[:, iv["wind"]] - m2[:, iv["wind"]]
        F[i, :, 8] = np.nansum(m1[:, iv["demand"]]) / np.nansum(m2[:, iv["demand"]]) - 1
        F[i, :, 9] = np.nansum(F[i, :, 3])
        F[i, :, 10] = np.nansum(F[i, :, 2])
np.savez_compressed("data/d1m_feats.npz", F=F, cols=np.array(cols))
ok = np.isfinite(F[..., 0]).all(1)
print("有效天", int(ok.sum()), "首", dates[np.argmax(ok)].date(), "末", dates[len(ok) - 1 - np.argmax(ok[::-1])].date())
dpm = np.nanmean(B.AP, 2) - np.nanmean(B.AP[np.r_[0, np.arange(B.D - 1)]], 2)  # 区域日均价相对前一日的变化
for k, c in enumerate(cols):
    x = F[..., k].ravel(); y = dpm.ravel(); m = np.isfinite(x) & np.isfinite(y)
    print(f"{c:12s} 均值 {np.nanmean(x):+.3f}  与日均价变化的相关 {np.corrcoef(x[m], y[m])[0, 1]:+.3f}")
