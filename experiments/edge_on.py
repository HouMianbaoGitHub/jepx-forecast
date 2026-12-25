# -*- coding: utf-8 -*-
"""把 E42 联络线调和（HUmean, λ=3, τ=0.95，2023–24 选定）叠加到任意修正层 tag 的终值上。python edge_on.py TAG [edge_npz]"""
import sys, os; sys.path.insert(0, os.getcwd())
TAG = sys.argv[1]; EF = sys.argv[2] if len(sys.argv) > 2 else "out_edge/edge_v1.npz"
sys.argv = ["x", EF]; exec(open("edge_eval.py", encoding="utf-8").read().split('print("== 价差层')[0])
src = open("master_table.py", encoding="utf-8").read(); exec(src[src.index("def span"):src.index("ROWS = [")].split("def ld_split")[0])
exec("def ld_final_from_split" + src.split("def ld_final_from_split")[1].split("ROWS = [")[0])
f = ld_final_from_split(TAG); base = ld_final_from_split("yt1x5_dsensq")
rel = lambda X: X - X.mean(1, keepdims=True)
R = {}
for fe in FOLDS[1:]:
    P = f(fe); Q = project(recon(P, Z["HUmean"][T[fe]], 3), Z["PR"][T[fe]][..., 1] >= 0.95); R[fe] = (base(fe), P, Q, Y[T[fe]])
for lab, fes in [(fe[:4], [fe]) for fe in FOLDS[1:]] + [("2025–26", FOLDS[3:]), ("2023–26", FOLDS[1:])]:
    A, P, Q, Yt = [np.concatenate([R[fe][k] for fe in fes]) for k in range(4)]
    z, p, _ = dm(A, Q, Yt); z2, p2, _ = dm(P, Q, Yt)
    print(f"{lab}: 主线 {np.abs(A-Yt).mean():.4f} → {TAG} {np.abs(P-Yt).mean():.4f} → +调和 {np.abs(Q-Yt).mean():.4f}（对主线 z={z:.2f} p={p:.3f}；调和增量 z={z2:.2f} p={p2:.3f}）")
