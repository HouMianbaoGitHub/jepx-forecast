# -*- coding: utf-8 -*-
"""E84b（全部在 AOBA 同一环境，对照 = e84_ctl）：高价权重（hiw）× 锚定陡峭度，full 设定（AOBA）。bias+floor 后 2023–26 合并 MAE 与高价时段（实绩 ≥ 1.5×当日区域均价）MAE，HAC DM 对现行 full。
另：ctl（AOBA 重跑 full 2023）与 bigmem 原结果的差（环境一致性）。python e84b_eval.py"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}; cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y)
HI = Yt >= 1.5 * Yt.mean(2, keepdims=True)


T = {"full": "e84_ctl", "hiw0.5": "e84_hiw05", "hiw1": "e84_hiw1", "hiw2": "e84_hiw2", "宽": "e84_w", "宽+hiw0.5": "e84_whiw05"}
M = {k: cat({fe: ld_final_from_split(t)(fe) for fe in FOLDS}) for k, t in T.items()}
R = np.abs(M["full"] - Yt); print(f"高价时段占比 {HI.mean():.3f}")
for k, P in M.items():
    E = np.abs(P - Yt); s = f"{k:10s} 全体 {E.mean():.4f}  高价 {E[HI].mean():.3f}  其他 {E[~HI].mean():.4f}"
    if k != "full":
        d = (E - R).reshape(len(Yt), -1).mean(1); dh = np.where(HI, E - R, 0).reshape(len(Yt), -1).sum(1) / np.maximum(HI.reshape(len(Yt), -1).sum(1), 1)
        s += f" | 全体 {(E.mean() / R.mean() - 1) * 100:+.2f}% p={dm_from_diff(d, 7)[1]:.3g}  高价 {(E[HI].mean() / R[HI].mean() - 1) * 100:+.2f}% p={dm_from_diff(dh, 7)[1]:.3g}"
    print(s)
