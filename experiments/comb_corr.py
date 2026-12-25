# -*- coding: utf-8 -*-
"""E81：修正后预测的组合（各基础模型 + 修正层，bias + floor 后）。等权平均，不估权重。2023–26 HAC DM。python comb_corr.py"""
import sys, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}; cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y)
T = {"full": "yt1x5_dsensq_wa_p3", "tf_nsd": "p3nsd", "lear_cstf": "e75L_cstf", "dnn_cstf": "e75D_cstf", "lear_cs": "e75L_cs", "dnn_cs": "e75D_cs"}
M = {k: {fe: ld_final_from_split(t)(fe) for fe in FOLDS} for k, t in T.items()}
av = lambda ks: {fe: np.mean([M[k][fe] for k in ks], 0) for fe in FOLDS}
C = {**M, "full+lear+dnn(cstf)": av(["full", "lear_cstf", "dnn_cstf"]), "full+lear_cstf": av(["full", "lear_cstf"]), "full+dnn_cstf": av(["full", "dnn_cstf"]),
     "tf_nsd+lear+dnn(cstf)": av(["tf_nsd", "lear_cstf", "dnn_cstf"]), "full+lear+dnn(cs)": av(["full", "lear_cs", "dnn_cs"])}
R = cat(M["full"])
for k, P in C.items():
    A = cat(P); d = (np.abs(A - Yt) - np.abs(R - Yt)).reshape(len(Yt), -1).mean(1)
    s = "" if k == "full" else f" 对 full {(np.abs(A - Yt).mean() / np.abs(R - Yt).mean() - 1) * 100:+.2f}% p={dm_from_diff(d, 7)[1]:.3g}"
    print(f"{k:24s}", " ".join(f"{np.abs(P[fe] - Y[fe]).mean():.4f}" for fe in FOLDS), f"| {np.abs(A - Yt).mean():.4f}{s}")
