# -*- coding: utf-8 -*-
"""nx_dpg（核电变化按分组曲线重新出清的价格变化）与现主线误差（实际 − 预测）的关系，2023–26。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
z = np.load("data/nuc_feats.npz"); F = z["F"]; C = list(z["cols"])
f = ld_final_from_split("yt1x5_dsensq_wa")
E, G, N = [], [], []
for fe in FOLDS:
    sp = span(fe); E.append(B.AP[sp] - f(fe)); G.append(F[sp, :, :, C.index("nx_dpg")]); N.append(F[sp, :, :, C.index("nx_dhj")])
E, G, N = [np.concatenate(x).ravel() for x in (E, G, N)]
m = np.isfinite(E) & np.isfinite(G)
for lab, sel in [("全部", m), ("|nx_dhj|≥0.3", m & (np.abs(N) >= 0.3)), ("|nx_dpg|≥0.3", m & (np.abs(G) >= 0.3)), ("|nx_dpg|≥1", m & (np.abs(G) >= 1))]:
    b = np.polyfit(G[sel], E[sel], 1)[0]
    print(f"{lab:14s} n={sel.sum():7d}  误差均值 {E[sel].mean():+.3f}  nx_dpg 均值 {G[sel].mean():+.3f}  corr {np.corrcoef(G[sel], E[sel])[0,1]:+.3f}  斜率 {b:+.3f}  "
          f"MAE {np.abs(E[sel]).mean():.3f} → 加 斜率×dpg 后 {np.abs(E[sel] - b * G[sel]).mean():.3f}")
for lab, sel in [("dpg≥+0.3（核电减少→涨）", m & (G >= 0.3)), ("dpg≤−0.3（核电增加→跌）", m & (G <= -0.3))]:
    print(f"{lab}: n={sel.sum()} 误差均值 {E[sel].mean():+.3f}（实际−预测；>0 = 低估）  dpg 均值 {G[sel].mean():+.3f}")
