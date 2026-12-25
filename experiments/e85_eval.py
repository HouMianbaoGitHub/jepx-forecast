# -*- coding: utf-8 -*-
"""E85：修正层 XGB 随机种子噪声（结果均来自 AOBA 同一环境，在 bigmem 上以 A 前缀 tag 评估）。
ctl / 宽(w) × 种子 0（=E84b 的 e84_ctl / e84_w）、1、2；bias+floor 后 2023–26 合并 MAE。
报告：每种子 MAE、种子间标准差（相对 %）、各种子 w−ctl 差与 DM p、3 种子平均预测的 w−ctl。python e85_eval.py"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}; cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y)
T = {(v, s): (f"Ae84_{v}" if s == 0 else f"Ae85_{v}_x{s}") for v in ("ctl", "w") for s in (0, 1, 2)}
M = {k: cat({fe: ld_final_from_split(t)(fe) for fe in FOLDS}) for k, t in T.items()}
E = {k: np.abs(P - Yt) for k, P in M.items()}
mae = {k: e.mean() for k, e in E.items()}
for v in ("ctl", "w"):
    m = np.array([mae[(v, s)] for s in (0, 1, 2)])
    print(f"{v:4s} MAE 种子0/1/2 = " + " / ".join(f"{x:.4f}" for x in m) + f"  均值 {m.mean():.4f}  SD {m.std(ddof=1):.4f}（{m.std(ddof=1) / m.mean() * 100:.2f}%）  极差 {(m.max() / m.min() - 1) * 100:.2f}%")
for s in (0, 1, 2):
    d = (E[("w", s)] - E[("ctl", s)]).reshape(len(Yt), -1).mean(1)
    print(f"种子{s}: w vs ctl {(mae[('w', s)] / mae[('ctl', s)] - 1) * 100:+.2f}%  p={dm_from_diff(d, 7)[1]:.3g}")
for a, b in ((("ctl", 0), ("ctl", 1)), (("ctl", 0), ("ctl", 2)), (("ctl", 1), ("ctl", 2))):
    d = (E[b] - E[a]).reshape(len(Yt), -1).mean(1)
    print(f"同设定不同种子 {a}->{b}: {(mae[b] / mae[a] - 1) * 100:+.2f}%  p={dm_from_diff(d, 7)[1]:.3g}")
A = {v: np.mean([M[(v, s)] for s in (0, 1, 2)], 0) for v in ("ctl", "w")}
Ea = {v: np.abs(A[v] - Yt) for v in A}
d = (Ea["w"] - Ea["ctl"]).reshape(len(Yt), -1).mean(1)
print(f"3 种子平均：ctl {Ea['ctl'].mean():.4f}  w {Ea['w'].mean():.4f}  w vs ctl {(Ea['w'].mean() / Ea['ctl'].mean() - 1) * 100:+.2f}%  p={dm_from_diff(d, 7)[1]:.3g}")
print(f"3 种子平均 vs 单种子0：ctl {(Ea['ctl'].mean() / mae[('ctl', 0)] - 1) * 100:+.2f}%  w {(Ea['w'].mean() / mae[('w', 0)] - 1) * 100:+.2f}%")
for fe in FOLDS:
    sl = slice(sum(len(Y[f]) for f in FOLDS[:FOLDS.index(fe)]), sum(len(Y[f]) for f in FOLDS[:FOLDS.index(fe) + 1]))
    print(fe, " ".join(f"{v}{s}={E[(v, s)][sl].mean():.4f}" for v in ("ctl", "w") for s in (0, 1, 2)))
