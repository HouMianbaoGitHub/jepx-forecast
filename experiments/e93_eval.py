# -*- coding: utf-8 -*-
"""E92/E93：low0.5 对 ctl 的多种子复核（bias+floor 后）。
A) 种子平均：各种子最终预测取平均后比较；B) 逐种子配对（同种子 low0.5 − ctl）的 Δ 分布。
低价时段 = 成交价 < 0.5×当日区域均价；高价 ≥ 1.5×；地板 ≤ 0.011。HAC DM（按日）。
python e93_eval.py aoba|bigmem"""
import sys, numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
ENV = sys.argv[1] if len(sys.argv) > 1 else "aoba"
if ENV == "aoba":   # E93：AOBA xgboost 3.2.0，5 种子
    CTL = ["Ae84_ctl", "Ae85_ctl_x1", "Ae85_ctl_x2", "Ae88_ctl_x3", "Ae88_ctl_x4"]; LW = [f"Ae93_lw05_x{s}" for s in range(5)]
else:               # E92：bigmem xgboost 3.4.2，3 种子
    CTL = ["yt1x5_dsensq_wa_p3", "e92_ctl_x1", "e92_ctl_x2"]; LW = ["e87_lw05", "e92_lw05_x1", "e92_lw05_x2"]
Y = {fe: B.AP[span(fe)] for fe in FOLDS}; cat = lambda M: np.concatenate([M[fe] for fe in FOLDS]); Yt = cat(Y); n = len(Yt)
mu = Yt.mean(2, keepdims=True); LO = Yt < 0.5 * mu; HI = Yt >= 1.5 * mu; FL = Yt <= 0.011
yr = np.concatenate([np.full(len(Y[fe]), i) for i, fe in enumerate(FOLDS)])
F = {t: cat({fe: ld_final_from_split(t)(fe) for fe in FOLDS}) for t in CTL + LW}
def seg(E, m): return np.where(m, E, 0).reshape(n, -1).sum(1) / np.maximum(m.reshape(n, -1).sum(1), 1)
def comp(P, Q, lab):
    E, R = np.abs(P - Yt), np.abs(Q - Yt); d = (E - R).reshape(n, -1).mean(1); has = LO.reshape(n, -1).any(1)
    print(f"{lab}: 全体 {R.mean():.4f}→{E.mean():.4f} Δ{(E.mean()/R.mean()-1)*100:+.2f}% p={dm_from_diff(d,7)[1]:.3g} | "
          f"低价 {R[LO].mean():.3f}→{E[LO].mean():.3f} Δ{(E[LO].mean()/R[LO].mean()-1)*100:+.2f}% p={dm_from_diff((seg(E,LO)-seg(R,LO))[has],7)[1]:.3g} | "
          f"高价 Δ{(E[HI].mean()/R[HI].mean()-1)*100:+.2f}% | 地板 {R[FL].mean():.3f}→{E[FL].mean():.3f}")
    print("   逐年全体 Δ: " + "  ".join(f"{fe[:4]} {(np.abs(P-Yt)[yr==i].mean()/np.abs(Q-Yt)[yr==i].mean()-1)*100:+.2f}% (p={dm_from_diff(d[yr==i],7)[1]:.2g})" for i, fe in enumerate(FOLDS)))
print(f"[{ENV}] 种子数 {len(CTL)}；低价时段 {LO.mean():.3f}，高价 {HI.mean():.3f}，地板 {FL.mean():.3f}")
comp(np.mean([F[t] for t in LW], 0), np.mean([F[t] for t in CTL], 0), "A 种子平均预测")
print("B 逐种子配对：")
for c, l in zip(CTL, LW): comp(F[l], F[c], f"  {l} vs {c}")
