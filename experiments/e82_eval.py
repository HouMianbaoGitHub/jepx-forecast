# -*- coding: utf-8 -*-
"""E82：宽版锚定陡峭度（yt1x5w，21 列）对 p3nsd（8 列）。bias + floor 后，2023–26 合并 HAC DM。python e82_eval.py"""
import sys, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}; cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y)
M = {t: {fe: ld_final_from_split(t)(fe) for fe in FOLDS} for t in ("p3nsd", "p3nswd")}
for t, P in M.items(): print(t, " ".join(f"{np.abs(P[fe] - Y[fe]).mean():.4f}" for fe in FOLDS), f"| {np.abs(cat(P) - Yt).mean():.4f}")
for a, b in [("p3nswd", "p3nsd")]:
    d = (np.abs(cat(M[a]) - Yt) - np.abs(cat(M[b]) - Yt)).reshape(len(Yt), -1).mean(1); z, p = dm_from_diff(d, 7)[:2]
    print(f"{a} 对 {b}: {(np.abs(cat(M[a]) - Yt).mean() / np.abs(cat(M[b]) - Yt).mean() - 1) * 100:+.2f}% z={z:.2f} p={p:.3g}")
