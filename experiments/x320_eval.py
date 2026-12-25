# -*- coding: utf-8 -*-
"""xgboost 版本效应（修正层 full，种子 0）：bigmem 3.2.0（x320_ctl）对 bigmem 3.4.2（yt1x5_dsensq_wa_p3）与 AOBA 3.2.0（Ae84_ctl）。bias+floor 后逐年与合并 MAE，HAC DM。python x320_eval.py"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
T = {"bigmem 3.4.2": "yt1x5_dsensq_wa_p3", "bigmem 3.2.0": "x320_ctl", "AOBA 3.2.0": "Ae84_ctl"}
Y = {fe: B.AP[span(fe)] for fe in FOLDS}
M = {k: {fe: ld_final_from_split(t)(fe) for fe in FOLDS} for k, t in T.items()}
E = {k: {fe: np.abs(M[k][fe] - Y[fe]) for fe in FOLDS} for k in T}
cat = lambda D: np.concatenate([D[fe] for fe in FOLDS])
print("MAE        " + "  ".join(f"{fe[:4]:>7s}" for fe in FOLDS) + "     合并")
for k in T: print(f"{k:13s}" + "  ".join(f"{E[k][fe].mean():7.4f}" for fe in FOLDS) + f"  {cat(E[k]).mean():7.4f}")
def cmp(a, b):
    out = []
    for fe in FOLDS + ["all"]:
        A, Bb = (cat(E[a]), cat(E[b])) if fe == "all" else (E[a][fe], E[b][fe])
        d = (A - Bb).reshape(len(A), -1).mean(1); out.append(f"{(A.mean()/Bb.mean()-1)*100:+.2f}% (p={dm_from_diff(d, 7)[1]:.2g})")
    print(f"{a} vs {b}: " + " | ".join(out))
cmp("bigmem 3.2.0", "bigmem 3.4.2"); cmp("bigmem 3.2.0", "AOBA 3.2.0"); cmp("AOBA 3.2.0", "bigmem 3.4.2")
P = cat(M["bigmem 3.2.0"]); Q = cat(M["AOBA 3.2.0"]); print(f"同版本跨机器：点预测平均绝对差 {np.abs(P-Q).mean():.4f}，最大 {np.abs(P-Q).max():.2f}")
