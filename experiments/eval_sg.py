# -*- coding: utf-8 -*-
"""分时段 Transformer（--sg）与联合模型的对比。读取 out_sg/{fold}_base_sg{K}_g{j}_s{s}.npy，拼成 365×9×48。"""
import numpy as np, sys
from scipy import stats
from xpdata import Base, Fold, S
B = Base()
def dm(e1, e2):
    d = e1.reshape(len(e1), -1).mean(1) - e2.reshape(len(e2), -1).mean(1); T = len(d); lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
    u = d - d.mean(); g = [u @ u / T] + [u[k:] @ u[:-k] / T for k in range(1, lag + 1)]
    var = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1)); st = d.mean() / np.sqrt(var / T)
    return st, 2 * (1 - stats.norm.cdf(abs(st)))
for fe in ["2025-12-05", "2026-12-05"]:
    Fd = Fold(B, fe); Y = B.AP[Fd.test]; hi = Y >= 1.5 * Y.mean(2, keepdims=True); lo = Y <= 0.01
    M = {"联合（不重训）": np.mean([np.load(f"out_fc/{fe}_base_s{s}.npy") for s in range(3)], 0),
         "联合（每月重训）": np.mean([np.load(f"out_fc/{fe}_base_r30_s{s}.npy") for s in range(3)], 0)}
    for K in (1, 8):
        P = np.zeros((3,) + Y.shape)
        for s in range(3):
            for j in range(S // K):
                P[s, :, :, j * K:(j + 1) * K] = np.load(f"out_sg/{fe}_base_sg{K}_g{j}_s{s}.npy")
        M[f"分时段 {S // K} 个模型（不重训）"] = P.mean(0)
    ref = np.abs(Y - M["联合（不重训）"])
    print(f"\n== 测试年 {fe}")
    for n, P in M.items():
        e = np.abs(Y - P); st, p = dm(e, ref) if n != "联合（不重训）" else (np.nan, np.nan)
        print(f"{n:22s} MAE {e.mean():.3f}  高价 {e[hi].mean():.2f}  地板 {e[lo].mean():.2f}  DM {st:6.2f} p={p:.3f}")
    # 分时段：按时段看哪种好
    e1 = np.abs(Y - M["联合（不重训）"]).mean((0, 1)); e48 = np.abs(Y - M["分时段 48 个模型（不重训）"]).mean((0, 1))
    print("48 模型更好的时段数：", int((e48 < e1).sum()), "/ 48；按 3 小时块的 MAE 差（48 模型 − 联合）：", np.round((e48 - e1).reshape(8, 6).mean(1), 3))

print("\n== 高价加权（hp_search 同一脚本、不重训，3 种子平均）")
for fe in ["2025-12-05", "2026-12-05"]:
    Fd = Fold(B, fe); Y = B.AP[Fd.test]; hi = Y >= 1.5 * Y.mean(2, keepdims=True); lo = Y <= 0.01
    R = {w: np.mean([np.load(f"out_hp/{fe}_{t}_s{s}.npy") for s in range(3)], 0) for w, t in [("0", "hp_121149"), ("0.5", "hp_245573"), ("1.0", "hp_851682")]}
    ref = np.abs(Y - R["0"]); big = Y >= 20
    for w, P in R.items():
        e = np.abs(Y - P); st, p = dm(e, ref) if w != "0" else (np.nan, np.nan)
        print(f"{fe} 加权 {w:3s} MAE {e.mean():.3f}  高价 {e[hi].mean():.2f}  ≥20円 {e[big].mean():.2f}  地板 {e[lo].mean():.2f}  ≥20円偏差 {(P - Y)[big].mean():+.2f}  DM {st:6.2f} p={p:.3f}")
