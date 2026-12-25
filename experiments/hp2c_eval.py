# -*- coding: utf-8 -*-
"""E71 确认：调参后前 3 组（out_hp2c, hp2rK）与默认结构 base（out_vst yt1，种子 0–2）比较，原始输出（无 bias/floor），3 种子平均。
python hp2c_eval.py"""
import glob, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}
def load(pat):
    out = {}
    for fe in FOLDS:
        fs = sorted(glob.glob(pat.format(fe=fe)))
        if len(fs) < 3: return None
        out[fe] = np.mean([np.load(f).reshape(Y[fe].shape) for f in fs[:3]], 0)
    return out
M = {"默认结构 base": load("out_vst/{fe}_base_yt1_r30_s[0-2].npy")}
M["默认结构 加权天气（E71b）"] = load("out_e71b/{fe}_base_yt1_dflt_r30_s[0-2].npy")
for k in range(3):
    r = load(f"out_hp2c/{{fe}}_base_yt1_hp2r{k}_r30_s[0-9].npy")
    if r: M[f"调参 #{k + 1}"] = r
Yt = np.concatenate([Y[fe] for fe in FOLDS]); R = np.concatenate([M["默认结构 base"][fe] for fe in FOLDS])
for nm, P in M.items():
    A = np.concatenate([P[fe] for fe in FOLDS]); d = (np.abs(A - Yt) - np.abs(R - Yt)).reshape(len(Yt), -1).mean(1)
    print(nm, " ".join(f"{np.abs(P[fe] - Y[fe]).mean():.4f}" for fe in FOLDS), f"| 2023–26 {np.abs(A - Yt).mean():.4f}", "" if nm.startswith("P3") else f"DM z={dm_from_diff(d, 7)[0]:.2f} p={dm_from_diff(d, 7)[1]:.3g}")
