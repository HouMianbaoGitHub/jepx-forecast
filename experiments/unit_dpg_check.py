# -*- coding: utf-8 -*-
"""重新出清特征（核电 / 火电 / 合计）与现主线误差（实际 − 预测）的关系，2023–26。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
z = np.load("data/unit_feats.npz"); F = z["F"]; C = list(z["cols"])
f = ld_final_from_split("yt1x5_dsensq_wa")
E = np.concatenate([B.AP[span(fe)] - f(fe) for fe in FOLDS]).ravel()
for c in ("nx_dpg", "tx_dpg_nuc_v", "tx_dpg_th", "tx_dpg_all"):
    G = np.concatenate([F[span(fe), :, :, C.index(c)] for fe in FOLDS]).ravel(); G = np.clip(G, -5, 5)
    m = np.isfinite(E) & np.isfinite(G)
    out = [f"{c:13s}"]
    for lab, sel in [("≥+0.3", m & (G >= 0.3)), ("≤−0.3", m & (G <= -0.3)), ("|·|<0.05", m & (np.abs(G) < 0.05))]:
        out.append(f"{lab}: n={sel.sum():6d} 误差均值 {E[sel].mean():+.3f} dpg均值 {G[sel].mean():+.2f}")
    s = m & (np.abs(G) >= 0.05); b = np.polyfit(G[s], E[s], 1)[0]
    out.append(f"| corr {np.corrcoef(G[s], E[s])[0, 1]:+.3f} 斜率 {b:+.3f}")
    print("  ".join(out))
