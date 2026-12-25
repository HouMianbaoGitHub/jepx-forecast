# -*- coding: utf-8 -*-
"""E75c：TF（P3）基础上，不用曲线状态时，以预测价为锚的陡峭度（sens）的增益。p3nd = 无曲线 + 供给 + delta；p3nsd = p3nd + sens。
对照 p3litecsd（曲线 + 供给 + delta + sens）。bias + floor 后，2023–26 合并 HAC DM。python p3sens_eval.py"""
import sys, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}; cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y)
M = {t: {fe: ld_final_from_split(t)(fe) for fe in FOLDS} for t in ("p3nd", "p3nsd", "p3litecsd_q_wa")}
for t, P in M.items(): print(t, " ".join(f"{np.abs(P[fe] - Y[fe]).mean():.4f}" for fe in FOLDS), f"| {np.abs(cat(P) - Yt).mean():.4f}")
for a, b in [("p3nsd", "p3nd"), ("p3litecsd_q_wa", "p3nsd")]:
    d = (np.abs(cat(M[a]) - Yt) - np.abs(cat(M[b]) - Yt)).reshape(len(Yt), -1).mean(1); z, p = dm_from_diff(d, 7)[:2]
    print(f"{a} 对 {b}: {(np.abs(cat(M[a]) - Yt).mean() / np.abs(cat(M[b]) - Yt).mean() - 1) * 100:+.2f}% z={z:.2f} p={p:.3g}")
