# -*- coding: utf-8 -*-
"""E44 评价：G1 误差滞后特征（el）、G3 窗口平均（wa）、两者（elwa）对主线 yt1x5_dsensq；各自重算 bias + floor，HAC DM（滞后 7）。
python g13_eval.py [tag ...]"""
import sys, numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
TAGS = sys.argv[1:] or ["yt1x5_dsensq_el", "yt1x5_dsensq_wa", "yt1x5_dsensq_elwa"]
base = ld_final_from_split("yt1x5_dsensq"); ref = {fe: base(fe) for fe in FOLDS}; Y = {fe: B.AP[span(fe)] for fe in FOLDS}
rel = lambda X: X - X.mean(1, keepdims=True)
for tg in TAGS:
    f = ld_final_from_split(tg); out = []
    try: P = {fe: f(fe) for fe in FOLDS}
    except FileNotFoundError as e: print(tg, "缺文件", e); continue
    for lab, fes in [(fe[:4], [fe]) for fe in FOLDS] + [("2025–26", FOLDS[2:]), ("2023–26", FOLDS)]:
        A = np.concatenate([ref[fe] for fe in fes]); Q = np.concatenate([P[fe] for fe in fes]); Yt = np.concatenate([Y[fe] for fe in fes])
        z, p, _ = dm(A, Q, Yt)
        out.append(f"{lab}: {np.abs(A-Yt).mean():.4f}→{np.abs(Q-Yt).mean():.4f} (z={z:.2f}, p={p:.3f}; 水平 {np.abs(A.mean(1)-Yt.mean(1)).mean():.3f}→{np.abs(Q.mean(1)-Yt.mean(1)).mean():.3f}, 形状 {np.abs(rel(A)-rel(Yt)).mean():.3f}→{np.abs(rel(Q)-rel(Yt)).mean():.3f})")
    print(f"== {tg}"); [print("  " + o) for o in out]
