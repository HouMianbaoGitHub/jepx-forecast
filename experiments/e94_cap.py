# -*- coding: utf-8 -*-
"""E94：高价"地板"想法的检验（用户提议：仿照 0.01 地板，给高价设 50）。只做评估，不训练。
对象：现行修正层 bias+floor 后点预测（yt1x5_dsensq_wa_p3），2023–26 各 365 天 × 9 区 × 48 时段。
A 上限截断：pred = min(pred, c)
B 向上贴：pred ≥ t 时设为 50（"高价就报 50"）
C 实绩分布：≥30 / ≥50 的比例、预测 ≥c 时实绩的中位数
DM：dm_hac.dm_from_diff（按日损失差，lag 7）。python e94_cap.py"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
TAG = "yt1x5_dsensq_wa_p3"; FES = ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
Ys, Ps = [], []
for fe in FES:
    t = span(fe); Ys.append(B.AP[t]); Ps.append(ld_final_from_split(TAG)(fe))
Y = np.concatenate(Ys); P = np.concatenate(Ps); yr = np.concatenate([np.full(len(a), i) for i, a in enumerate(Ys)])
base = np.abs(P - Y)
def rep(name, Q):
    e = np.abs(Q - Y); d = (e - base).mean((1, 2)); z, p, _ = dm_from_diff(d, 7); s = f"z={z:+.2f} p={p:.3g}"
    per = " / ".join(f"{e[yr == i].mean():.4f}" for i in range(4))
    ch = (Q != P).sum()
    print(f"{name:22s} 四年 {e.mean():.4f}（{(e.mean() / base.mean() - 1) * 100:+.2f}%，DM {s}）  年别 {per}  改动时段 {ch}")
print(f"实绩 ≥30 {np.mean(Y >= 30):.2%}  ≥50 {np.mean(Y >= 50):.3%}  最大 {Y.max():.1f}；预测 ≥30 {np.mean(P >= 30):.2%}  ≥50 {np.mean(P >= 50):.3%}  最大 {P.max():.1f}")
rep("基线", P)
for c in (30, 35, 40, 45, 50, 60, 80):
    rep(f"A 上限 {c}", np.minimum(P, c))
for t in (30, 40, 45):
    Q = P.copy(); Q[P >= t] = 50; rep(f"B 预测≥{t} 设为 50", Q)
print("预测分档 → 实绩中位数 / 平均 / 预测平均（偏差）")
for lo, hi in ((30, 40), (40, 50), (50, 60), (60, 80), (80, 999)):
    m = (P >= lo) & (P < hi)
    if m.sum(): print(f"  [{lo},{hi}) n={m.sum():5d}  实绩中位 {np.median(Y[m]):6.2f}  实绩均 {Y[m].mean():6.2f}  预测均 {P[m].mean():6.2f}  偏差 {(P[m] - Y[m]).mean():+.2f}")
