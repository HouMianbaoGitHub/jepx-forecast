# -*- coding: utf-8 -*-
"""E87 诊断：full（bias+floor 后）按价格档的误差与偏差（2023–26）。分别按实绩分档（事后）和按预测分档（事前），看低价区是否像高价区一样系统性偏差。
档：地板 ≤0.01；(0.01,3]；(3,6]；(6,10]；(10,15]；(15,20]；(20,30]；>30 円；另按"相对当日区域均价"分档。python lowprice_diag.py（bigmem）"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
idx = np.concatenate([span(fe) for fe in FOLDS])
P = np.concatenate([ld_final_from_split("yt1x5_dsensq_wa_p3")(fe) for fe in FOLDS]); Y = B.AP[idx]; E = P - Y
ed = [-1, 0.011, 3, 6, 10, 15, 20, 30, 1e9]; lab = ["地板", "0–3", "3–6", "6–10", "10–15", "15–20", "20–30", ">30"]
tot = np.abs(E).sum()
for nm, X in [("按实绩", Y), ("按预测", P)]:
    g = np.digitize(X, ed[1:-1], right=True); print(f"\n{nm}分档：占比 | MAE | 偏差(预测−实绩) | 误差占比")
    for k, l in enumerate(lab):
        m = g == k
        if m.any(): print(f"  {l:6s} {m.mean():6.3f} | {np.abs(E[m]).mean():6.3f} | {E[m].mean():+7.3f} | {np.abs(E[m]).sum() / tot:6.3f}")
r = Y / Y.mean(2, keepdims=True); g = np.digitize(r, [0.5, 0.8, 1.2, 1.5]); print("\n按实绩/当日区域均价：")
for k, l in enumerate(["<0.5", "0.5–0.8", "0.8–1.2", "1.2–1.5", "≥1.5"]):
    m = g == k; print(f"  {l:8s} {m.mean():6.3f} | {np.abs(E[m]).mean():6.3f} | {E[m].mean():+7.3f} | {np.abs(E[m]).sum() / tot:6.3f}")
