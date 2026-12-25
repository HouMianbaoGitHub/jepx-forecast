# -*- coding: utf-8 -*-
"""E75 评价：修正层换基础模型（LEAR、DNN）时曲线特征是否仍有效。bias + floor（mk_final 同一函数）后的 MAE，2023–26 合并 HAC DM（滞后 7）。
主判断：c 对 nc；另报 cs 对 nc、各修正层对基础模型（只 bias + floor）。python e75_eval.py → runs/e75_eval.md"""
import sys, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
exec(open("h1_bias_vs_xgb.py", encoding="utf-8").read().split("tf = lambda")[0].split("from dm_hac import dm_from_diff")[1])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}
BASE = {"L": lambda fe: np.stack([np.load(f"out_lear_fc/{fe}_base_a{a}.npy") for a in range(9)], 1),
        "D": lambda fe: np.mean([np.stack([np.load(f"out_dnn/{fe}_m{m}_a{a}.npy") for a in range(9)], 1) for m in range(4)], 0)}
L = ["# E75 修正层换基础模型（e75_eval.py 生成）", "", "| 基础 | 版本 | 2023 | 2024 | 2025 | 2026 | 2023–26 | 对 nc | 对基础 |", "|---|---|---|---|---|---|---|---|---|"]
cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y)
def dm(A, R):
    d = (np.abs(A - Yt) - np.abs(R - Yt)).reshape(len(Yt), -1).mean(1); z, p = dm_from_diff(d, 7)[:2]
    return f"{(np.abs(A - Yt).mean() / np.abs(R - Yt).mean() - 1) * 100:+.2f}% (p={p:.3g})"
for b, nm in [("L", "LEAR"), ("D", "DNN")]:
    M = {"基础 + bias + floor": {fe: floor(bias(BASE[b](fe), Y[fe]), fe) for fe in FOLDS}}
    for v in ("nc", "c", "cs", "nctf", "cstf"):
        f = ld_final_from_split(f"e75{b}_{v}"); M[v] = {fe: f(fe) for fe in FOLDS}
    for k, P in M.items():
        L.append(f"| {nm} | {k} | " + " | ".join(f"{np.abs(P[fe] - Y[fe]).mean():.4f}" for fe in FOLDS) + f" | {np.abs(cat(P) - Yt).mean():.4f} | "
                 + ("—" if k in ("nc", "基础 + bias + floor") else dm(cat(P), cat(M["nc"]))) + " | " + ("—" if k.startswith("基础") else dm(cat(P), cat(M["基础 + bias + floor"]))) + " |")
    L.append(f"| {nm} | cstf 对 nctf | | | | | | {dm(cat(M['cstf']), cat(M['nctf']))} | |")
    L.append(f"| {nm} | nctf 对 cs | | | | | | {dm(cat(M['nctf']), cat(M['cs']))} | |")
open("runs/e75_eval.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
