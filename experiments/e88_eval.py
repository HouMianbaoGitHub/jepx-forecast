# -*- coding: utf-8 -*-
"""E88：修正层种子平均（bagging）。AOBA 同一环境 5 个种子（0=Ae84_*，1–2=Ae85_*，3–4=Ae88_*），ctl 与宽版 w。bias+floor 后 2023–26。
比较：单种子（5 个的平均水平与范围）、3 种子平均、5 种子平均。采用标准（预登记）：5 种子平均相对单种子平均水平改善 ≥0.1% 且 DM p<0.05。"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
Y = {fe: B.AP[span(fe)] for fe in FOLDS}; cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y); n = len(Yt)
tag = lambda v, s: f"Ae84_{v}" if s == 0 else (f"Ae85_{v}_x{s}" if s <= 2 else f"Ae88_{v}_x{s}")
for v in ("ctl", "w"):
    P = [cat({fe: ld_final_from_split(tag(v, s))(fe) for fe in FOLDS}) for s in range(5)]
    E = [np.abs(p - Yt) for p in P]; m = np.array([e.mean() for e in E])
    print(f"== {v}：单种子 MAE " + " / ".join(f"{x:.4f}" for x in m) + f"  平均 {m.mean():.4f}  SD {m.std(ddof=1) / m.mean() * 100:.2f}%")
    for k in (3, 5):
        Ek = np.abs(np.mean(P[:k], 0) - Yt)
        # 对"单种子平均水平"的 DM：用各单种子误差的平均作为基准
        d = (Ek - np.mean(E, 0)).reshape(n, -1).mean(1); d0 = (Ek - E[0]).reshape(n, -1).mean(1)
        print(f"   {k} 种子平均 MAE {Ek.mean():.4f}：相对单种子平均 {(Ek.mean() / m.mean() - 1) * 100:+.2f}% p={dm_from_diff(d, 7)[1]:.3g}；相对种子0 {(Ek.mean() / m[0] - 1) * 100:+.2f}% p={dm_from_diff(d0, 7)[1]:.3g}")
