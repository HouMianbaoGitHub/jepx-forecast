# -*- coding: utf-8 -*-
"""E45 G5：TF 输入加相邻区域平均价格/天气（cfg base_nb, asinh r30）与 yt1x5 对比（TF 层，5 年）。
python nb_eval.py [--mk]  --mk：写出 out_vst/{fe}_base_{nbx5,mix10}_r30_s{0,1,2}.npy 供修正层使用"""
import sys, numpy as np, pandas as pd
from xpdata import Base
from dm_hac import dm
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
rel = lambda X: X - X.mean(1, keepdims=True)
for fe in ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]:
    i1 = pos[pd.Timestamp(fe)]; Y = B.AP[i1 - 364:i1 + 1]
    yt = np.mean([np.load(f"out_vst/{fe}_base_yt1_r30_s{s}.npy") for s in range(5)], 0)
    nb = np.mean([np.load(f"out_nb/{fe}_base_nb_yt1_r30_s{s}.npy") for s in range(5)], 0); mx = (yt + nb) / 2
    z, p, _ = dm(yt, nb, Y); z2, p2, _ = dm(yt, mx, Y)
    print(f"{fe[:4]} yt1x5 {np.abs(yt-Y).mean():.4f} | nbx5 {np.abs(nb-Y).mean():.4f} (z={z:.2f} p={p:.3f}) | mix10 {np.abs(mx-Y).mean():.4f} (z={z2:.2f} p={p2:.3f}) | 形状 {np.abs(rel(yt)-rel(Y)).mean():.3f}/{np.abs(rel(nb)-rel(Y)).mean():.3f}")
    if "--mk" in sys.argv:
        for s in range(3):
            np.save(f"out_vst/{fe}_base_nbx5_r30_s{s}.npy", nb.astype(np.float32)); np.save(f"out_vst/{fe}_base_mix10_r30_s{s}.npy", mx.astype(np.float32))
