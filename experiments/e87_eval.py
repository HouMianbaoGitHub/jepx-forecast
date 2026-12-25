# -*- coding: utf-8 -*-
"""E87：低价加权（--low）与高价加权（hiw）对现行修正层（bigmem，xgboost 3.4.2，种子 0）的比较。bias+floor 后。
低价时段 = 实绩 < 0.5×当日区域均价；高价时段 = 实绩 ≥ 1.5×当日区域均价。HAC DM（按日）。
python e87_eval.py [年份逗号分隔，默认全部 4 年]"""
import sys, numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
FS = sys.argv[1].split(",") if len(sys.argv) > 1 else FOLDS
Y = {fe: B.AP[span(fe)] for fe in FS}; cat = lambda M: np.concatenate([M[fe] for fe in FS]); Yt = cat(Y)
mu = Yt.mean(2, keepdims=True); LO = Yt < 0.5 * mu; HI = Yt >= 1.5 * mu; FL = Yt <= 0.011
T = {"full": "yt1x5_dsensq_wa_p3", "low0.5": "e87_lw05", "low1": "e87_lw1", "hiw0.5+low0.5": "e87_hl05"}
M = {k: cat({fe: ld_final_from_split(t)(fe) for fe in FS}) for k, t in T.items()}
R = np.abs(M["full"] - Yt); n = len(Yt)
print(f"年份 {FS}；低价时段 {LO.mean():.3f}，高价时段 {HI.mean():.3f}，地板 {FL.mean():.3f}")
def seg(E, m): return (np.where(m, E, 0).reshape(n, -1).sum(1) / np.maximum(m.reshape(n, -1).sum(1), 1))
for k, P in M.items():
    E = np.abs(P - Yt); s = f"{k:14s} 全体 {E.mean():.4f}  低价 {E[LO].mean():.3f}（偏差 {(P - Yt)[LO].mean():+.2f}）  高价 {E[HI].mean():.3f}（偏差 {(P - Yt)[HI].mean():+.2f}）  地板 {E[FL].mean():.3f}"
    if k != "full":
        d = (E - R).reshape(n, -1).mean(1); has = LO.reshape(n, -1).any(1); hh = HI.reshape(n, -1).any(1)
        s += (f"\n{'':14s} Δ全体 {(E.mean() / R.mean() - 1) * 100:+.2f}% p={dm_from_diff(d, 7)[1]:.3g}"
              f"  Δ低价 {(E[LO].mean() / R[LO].mean() - 1) * 100:+.2f}% p={dm_from_diff((seg(E, LO) - seg(R, LO))[has], 7)[1]:.3g}"
              f"  Δ高价 {(E[HI].mean() / R[HI].mean() - 1) * 100:+.2f}% p={dm_from_diff((seg(E, HI) - seg(R, HI))[hh], 7)[1]:.3g}")
    print(s)
