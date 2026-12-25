# -*- coding: utf-8 -*-
"""JEPX rMAE，用 Lago et al. (2021) 的朴素预测定义：周一、周六、周日用 d−7，其他日子用 d−1。
同时给出 master_table 用的“上周同日 naive”（d−7）口径。9 区域 × 48 时段，2023–26 年 4 个测试年。
python rmae_lago.py → runs/rmae_lago.md"""
import sys, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
exec(open("h1_bias_vs_xgb.py", encoding="utf-8").read().split("tf = lambda")[0].split("from dm_hac import dm_from_diff")[1])
D = pd.DatetimeIndex(B.dates)
def naive_lago(fe):
    ix = span(fe); lag = np.where(np.isin(D[ix].dayofweek, [0, 5, 6]), 7, 1); return B.AP[ix - lag]
Y = {fe: B.AP[span(fe)] for fe in FOLDS}
tf = lambda fe: np.load(f"out_p3/{fe}_base_yt1x5_r30_s0.npy")
M = {"P3 TF + bias + floor": {fe: floor(bias(tf(fe), Y[fe]), fe) for fe in FOLDS}}
for tg, nm in [("p3litecsd_q_wa", "lite（曲线+供给+delta+陡峭度）"), ("yt1x5_dsensq_wa_p3", "full 完整修正层")]:
    f = ld_final_from_split(tg); M[nm] = {fe: f(fe) for fe in FOLDS}
NL = {fe: naive_lago(fe) for fe in FOLDS}; N7 = {fe: B.AP[span(fe) - 7] for fe in FOLDS}
L = ["# JEPX rMAE（rmae_lago.py 生成）", "", "| 方法 | 年 | MAE | rMAE（Lago：一/六/日 d−7，其余 d−1） | rMAE（d−7） |", "|---|---|---|---|---|"]
mae = lambda P, fes: np.mean(np.abs(np.concatenate([P[fe] for fe in fes]) - np.concatenate([Y[fe] for fe in fes])))
for lab, fes in [(fe[:4], [fe]) for fe in FOLDS] + [("2023–26", FOLDS)]:
    L.append(f"| naive Lago | {lab} | {mae(NL, fes):.4f} | 1 | |")
    for nm, P in M.items():
        L.append(f"| {nm} | {lab} | {mae(P, fes):.4f} | {mae(P, fes) / mae(NL, fes):.3f} | {mae(P, fes) / mae(N7, fes):.3f} |")
open("runs/rmae_lago.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
