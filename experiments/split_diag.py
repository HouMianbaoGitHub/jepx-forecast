# -*- coding: utf-8 -*-
"""E42 诊断：区域分裂的上限分析（主线 final = yt1x5_dsensq + bias + floor）。
1) 每条联络线（相邻两区）的状态：0 = 同价（未阻塞），+1 = a 价 > b 价，−1 = a 价 < b 价；占比、D−1/D−7 持续性
2) 误差分解：区域误差 = 水平误差（9 区平均）+ 相对误差（区域 − 9 区平均）
3) 预言机（oracle）上限：
   a. 已知真实分组（哪些区同价）→ 把主线预测在组内取平均（不改水平）
   b. 已知真实 9 区平均水平 → 只保留主线的相对形状
   c. 已知真实相对形状（区域 − 平均）→ 只保留主线水平
   d. 持续性分组（D−1 同时段分组）→ 组内平均（可实际使用，非 oracle）"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS
from dm_hac import dm
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6), (5, 7), (6, 7), (6, 8)]
EN = [f"{AREAS[a][:3]}-{AREAS[b][:3]}" for a, b in EDGES]
TOL = 0.005

def groups(Y):   # (n,9,48) → 组标签 (n,9,48)：相邻同价即连通
    n = len(Y); lab = np.tile(np.arange(9)[None, :, None], (n, 1, 48))
    for _ in range(9):
        for a, b in EDGES:
            eq = np.abs(Y[:, a] - Y[:, b]) < TOL; m = np.minimum(lab[:, a], lab[:, b])
            lab[:, a] = np.where(eq, m, lab[:, a]); lab[:, b] = np.where(eq, m, lab[:, b])
    return lab

def proj(P, lab):  # 组内平均
    Q = np.empty_like(P)
    for g in range(9):
        m = lab == g; cnt = m.sum(1, keepdims=True); s = np.where(m, P, 0).sum(1, keepdims=True)
        Q = np.where(m, s / np.maximum(cnt, 1), Q)
    return Q

for lab_, fes in [("2025–26", ["2025-12-05", "2026-12-05"]), ("2023–26", ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"])]:
    T = np.concatenate([np.arange(pos[pd.Timestamp(fe)] - 364, pos[pd.Timestamp(fe)] + 1) for fe in fes])
    Y = B.AP[T]; P = np.concatenate([np.load(f"out_final/{fe}_yt1x5_dsensq_bias_floor.npy") for fe in fes])
    print(f"\n===== {lab_}（{len(T)} 天）主线 MAE {np.abs(P - Y).mean():.4f}")
    st = lambda X: np.stack([np.where(np.abs(X[:, a] - X[:, b]) < TOL, 0, np.sign(X[:, a] - X[:, b])) for a, b in EDGES], 1)
    S, S1, S7 = st(Y), st(B.AP[T - 1]), st(B.AP[T - 7])
    print("线路       阻塞率  a>b    a<b   D-1持续 D-7持续")
    for k, nm in enumerate(EN):
        print(f"{nm:10s} {np.mean(S[:, k] != 0):.3f}  {np.mean(S[:, k] > 0):.3f}  {np.mean(S[:, k] < 0):.3f}  {np.mean(S[:, k] == S1[:, k]):.3f}   {np.mean(S[:, k] == S7[:, k]):.3f}")
    L = groups(Y); ng = np.array([len(np.unique(L[i, :, s])) for i in range(len(L)) for s in range(48)])
    print("组数分布（1..6+）:", [f"{k}:{np.mean(ng == k):.3f}" for k in range(1, 6)], f"6+:{np.mean(ng >= 6):.3f}")
    lvP, lvY = P.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    cases = {"a 已知真实分组 → 组内平均": proj(P, L),
             "b 已知真实水平（9 区平均）": P - lvP + lvY,
             "c 已知真实相对形状": lvP + (Y - lvY),
             "d D−1 分组 → 组内平均（可用）": proj(P, groups(B.AP[T - 1]))}
    print(f"水平误差 |mean(P)−mean(Y)| = {np.abs(lvP - lvY).mean():.4f}；相对误差 |(P−mean P)−(Y−mean Y)| = {np.abs((P - lvP) - (Y - lvY)).mean():.4f}")
    for nm, Q in cases.items():
        z, p, mu = dm(P, Q, Y); print(f"  {nm:28s} MAE {np.abs(Q - Y).mean():.4f}  (DM z={z:.2f}, p={p:.3f})")
    # 按区域：主线 vs 已知水平
    print("  区域 MAE（主线 / 已知水平 / 已知形状）:", " ".join(f"{AREAS[a][:3]} {np.abs(P - Y)[:, a].mean():.2f}/{np.abs(cases['b 已知真实水平（9 区平均）'] - Y)[:, a].mean():.2f}/{np.abs(cases['c 已知真实相对形状'] - Y)[:, a].mean():.2f}" for a in range(9)))
