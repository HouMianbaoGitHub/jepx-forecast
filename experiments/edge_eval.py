# -*- coding: utf-8 -*-
"""E42 评价：联络线价差模型（edge_fc.py）→ 与主线调和 → 9 区价格。
1) 价差层：每条线 Δ 的 MAE（主线 Δ̂ vs L1 vs hurdle 中位数 vs hurdle 期望）、状态准确率
2) 调和：x = argmin Σ_k (x_a − x_b − Δ̂_k)² + λ Σ_a (x_a − P̂_a)²
   λ 不偷看：每个测试年用前一年 fold 上 MAE 最小的 λ（2023 用 2022 fold 选）；同时列出固定 λ 的结果供参考
3) 同价约束：hurdle P(同价) ≥ τ 的线视为相连 → 连通组内取平均（τ 同样用前一年选）
python edge_eval.py [out_edge/edge_v1.npz]"""
import sys, numpy as np, pandas as pd
from xpdata import Base, AREAS
from dm_hac import dm
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6), (5, 7), (6, 7), (6, 8)]
AB = ["Hkd", "Thk", "Tky", "Chb", "Hkr", "Kns", "Chg", "Skk", "Kys"]; EN = [f"{AB[a]}-{AB[b]}" for a, b in EDGES]
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
Z = np.load(sys.argv[1] if len(sys.argv) > 1 else "out_edge/edge_v1.npz"); PM = Z["PM"]
L = np.zeros((10, 9))
for k, (a, b) in enumerate(EDGES): L[k, a], L[k, b] = 1, -1
LAMS = [0.03, 0.1, 0.3, 1, 3, 10, 1e9]
def recon(P, D, lam):   # P (n,9,48), D (n,10,48)
    M = np.linalg.inv(L.T @ L + lam * np.eye(9))
    return np.einsum("ij,njs->nis", M, np.einsum("ki,nks->nis", L, D) + lam * P)
def project(P, conn):   # conn (n,10,48) bool → 连通组内平均
    n = len(P); lab = np.tile(np.arange(9)[None, :, None], (n, 1, 48))
    for _ in range(9):
        for k, (a, b) in enumerate(EDGES):
            m = np.minimum(lab[:, a], lab[:, b]); lab[:, a] = np.where(conn[:, k], m, lab[:, a]); lab[:, b] = np.where(conn[:, k], m, lab[:, b])
    Q = np.empty_like(P)
    for g in range(9):
        w = lab == g; Q = np.where(w, np.where(w, P, 0).sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1), Q)
    return Q
T = {fe: np.arange(pos[pd.Timestamp(fe)] - 364, pos[pd.Timestamp(fe)] + 1) for fe in FOLDS}
Y = B.AP; DL = np.stack([Y[:, a] - Y[:, b] for a, b in EDGES], 1)

print("== 价差层 MAE（各线，2025–26）：主线 / L1 / HU中位 / HU期望；状态准确率 主线(|Δ̂|<0.05) / HU")
t = np.concatenate([T[f] for f in FOLDS[3:]])
DM_ = np.stack([PM[:, a] - PM[:, b] for a, b in EDGES], 1)
for k, nm in enumerate(EN):
    tr = DL[t, k]; s = np.where(np.abs(tr) < 0.005, 1, np.where(tr > 0, 2, 0))
    sm = np.where(np.abs(DM_[t, k]) < 0.05, 1, np.where(DM_[t, k] > 0, 2, 0)); sh = Z["PR"][t, k].argmax(-1)
    print(f"{nm}: {np.abs(DM_[t, k] - tr).mean():.3f} / {np.abs(Z['L1'][t, k] - tr).mean():.3f} / {np.abs(Z['HU'][t, k] - tr).mean():.3f} / "
          f"{np.abs(Z['HUmean'][t, k] - tr).mean():.3f}   acc {np.mean(sm == s):.3f} / {np.mean(sh == s):.3f}")

def score(fe, src, lam):  return np.abs(recon(PM[T[fe]], Z[src][T[fe]], lam) - Y[T[fe]]).mean()
for src in ["L1", "HU", "HUmean"]:
    print(f"\n== 调和 {src}：各年 MAE（主线 → 固定 λ 若干 / 前一年选 λ）")
    tab = {fe: {lam: score(fe, src, lam) for lam in LAMS} for fe in FOLDS}
    for fe in FOLDS[1:]:
        prev = FOLDS[FOLDS.index(fe) - 1]; lam_s = min(LAMS, key=lambda l: tab[prev][l]); base = np.abs(PM[T[fe]] - Y[T[fe]]).mean()
        Q = recon(PM[T[fe]], Z[src][T[fe]], lam_s); z, p, _ = dm(PM[T[fe]], Q, Y[T[fe]])
        print(f"{fe[:4]} 主线 {base:.4f} | " + " ".join(f"λ={l:g}:{tab[fe][l]:.4f}" for l in LAMS[:-1]) +
              f" | 选 λ={lam_s:g} → {tab[fe][lam_s]:.4f} (DM z={z:.2f} p={p:.3f})")
    for lab_, fes in [("2025–26", FOLDS[3:]), ("2023–26", FOLDS[1:])]:
        Ps, Qs, Ys = [], [], []
        for fe in fes:
            prev = FOLDS[FOLDS.index(fe) - 1]; lam_s = min(LAMS, key=lambda l: tab[prev][l])
            Ps.append(PM[T[fe]]); Qs.append(recon(PM[T[fe]], Z[src][T[fe]], lam_s)); Ys.append(Y[T[fe]])
        P_, Q_, Y_ = map(np.concatenate, (Ps, Qs, Ys)); z, p, _ = dm(P_, Q_, Y_)
        print(f"  合并 {lab_}: 主线 {np.abs(P_ - Y_).mean():.4f} → {np.abs(Q_ - Y_).mean():.4f} (DM z={z:.2f} p={p:.3f}); "
              f"≥30円 {np.abs(P_ - Y_)[Y_ >= 30].mean():.2f} → {np.abs(Q_ - Y_)[Y_ >= 30].mean():.2f}")

print("\n== 同价投影（HU P(同价) ≥ τ → 组内平均）")
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9]
tab = {fe: {tau: np.abs(project(PM[T[fe]], Z["PR"][T[fe], :, :, 1] >= tau) - Y[T[fe]]).mean() for tau in TAUS} for fe in FOLDS}
for fe in FOLDS[1:]:
    prev = FOLDS[FOLDS.index(fe) - 1]; ts = min(TAUS, key=lambda x: tab[prev][x])
    print(f"{fe[:4]} 主线 {np.abs(PM[T[fe]] - Y[T[fe]]).mean():.4f} | " + " ".join(f"τ={x}:{tab[fe][x]:.4f}" for x in TAUS) + f" | 选 τ={ts}")
