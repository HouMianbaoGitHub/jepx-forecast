# -*- coding: utf-8 -*-
"""E69 / H1：XGB 修正层是否优于"TF + 简单后处理"（组合之谜，Claeskens et al. 2016）。只读。
TF = E60 P3（out_p3，TF 族 6 变体等权）。后处理与 mk_final 完全相同：滚动偏差修正（n 天、区域 × 3 h 块中位数 × λ）+ 地板分类（P_floor ≥ 0.5 → 0.01）。
  a TF                     b TF + 偏差修正（λ 0.5, n 7）       c TF + 偏差修正 + 地板
  c* 同 c，但 (λ, n) 在测试年上挑对 c 最有利的一组（偏向对照，结论因此保守）
  d TF + XGB 修正层（未后处理）   e 最终流程 = TF + XGB + 偏差修正 + 地板（TAG）
HAC DM（日损失差，Newey–West 滞后 7）：e 对 c、e 对 c*、e 对 a。
python h1_bias_vs_xgb.py [TAG] → runs/h1_bias_vs_xgb.md"""
import sys, os, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
TAG = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq_wa_p3"

def bias(P, Y, lam=0.5, n=7):                                   # = mk_final.bias
    Q = P.copy(); E = (Y - P).reshape(len(P), 9, 8, 6)
    for k in range(n, len(P)): Q[k] += lam * np.repeat(np.median(E[k - n:k], axis=(0, 3)), 6, -1)
    return Q
def floor(Q, fe):                                                # = mk_final 的地板分类
    t = span(fe); PF = np.zeros_like(Q); R = pd.read_csv(f"out_fc/capfloor_floor_{fe}.csv.gz"); k = R.i.map({d: j for j, d in enumerate(t)})
    m = k.notna(); PF[k[m].astype(int).values, R.a[m].values, R.slot[m].values] = R.Pf[m].values
    return np.where(PF >= 0.5, 0.01, Q)

tf = lambda fe: np.load(f"out_p3/{fe}_base_yt1x5_r30_s0.npy")
xg = lambda fe: np.load(f"out_split/stack_{fe}_{TAG}.npy").reshape(-1, 9, 48)
Y = {fe: B.AP[span(fe)] for fe in FOLDS}
V = {"a TF": {fe: tf(fe) for fe in FOLDS}}
V["b TF + 偏差修正"] = {fe: bias(tf(fe), Y[fe]) for fe in FOLDS}
V["c TF + 偏差修正 + 地板"] = {fe: floor(bias(tf(fe), Y[fe]), fe) for fe in FOLDS}
grid = [(l, n) for l in (0.25, 0.5, 0.75, 1.0) for n in (3, 7, 14, 28)]
gm = {g: np.mean([np.abs(floor(bias(tf(fe), Y[fe], *g), fe) - Y[fe]).mean() for fe in FOLDS]) for g in grid}
gbest = min(gm, key=gm.get)
V[f"c* 同 c，最有利 (λ={gbest[0]}, n={gbest[1]})"] = {fe: floor(bias(tf(fe), Y[fe], *gbest), fe) for fe in FOLDS}
V["d TF + XGB 修正层"] = {fe: xg(fe) for fe in FOLDS}
V["e 最终流程（XGB + 偏差修正 + 地板）"] = {fe: floor(bias(xg(fe), Y[fe]), fe) for fe in FOLDS}

L = [f"# E69 / H1：XGB 修正层 vs TF + 简单后处理（h1_bias_vs_xgb.py 生成，勿手改；TAG {TAG}）", "",
     "## MAE（円/kWh）", "", "| 流程 | " + " | ".join(f[:4] for f in FOLDS) + " | 四年 |", "|---|" + "---:|" * (len(FOLDS) + 1)]
for k, v in V.items():
    L.append(f"| {k} | " + " | ".join(f"{np.abs(v[fe] - Y[fe]).mean():.4f}" for fe in FOLDS) +
             f" | {np.mean(np.concatenate([np.abs(v[fe] - Y[fe]).ravel() for fe in FOLDS])):.4f} |")
L += ["", f"偏差修正网格（λ × n，对 c 的四年 MAE）：最好 {gbest} = {gm[gbest]:.4f}；默认 (0.5, 7) = {gm[(0.5, 7)]:.4f}。", ""]

def cmp(a, b):
    out = []
    for fe in FOLDS + ["四年"]:
        fs = FOLDS if fe == "四年" else [fe]
        d = np.concatenate([(np.abs(V[b][f] - Y[f]) - np.abs(V[a][f] - Y[f])).reshape(len(Y[f]), -1).mean(1) for f in fs])
        base = np.mean(np.concatenate([np.abs(V[a][f] - Y[f]).ravel() for f in fs]))
        z, p, _ = dm_from_diff(d); out.append(f"{100 * d.mean() / base:+.2f}%（z={z:.2f}，p={p:.3g}）")
    return out
L += ["## e 对各对照（Δ = (e − 对照) / 对照；负 = e 更好；HAC DM 滞后 7）", "", "| 对照 | " + " | ".join(f[:4] for f in FOLDS) + " | 四年 |", "|---|" + "---|" * (len(FOLDS) + 1)]
E = "e 最终流程（XGB + 偏差修正 + 地板）"
for k in ["c TF + 偏差修正 + 地板", [k for k in V if k.startswith("c*")][0], "a TF"]:
    L.append(f"| {k} | " + " | ".join(cmp(k, E)) + " |")
open("runs/h1_bias_vs_xgb.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("saved runs/h1_bias_vs_xgb.md")
