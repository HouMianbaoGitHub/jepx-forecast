# -*- coding: utf-8 -*-
"""E98：低价加权（lw3）/ 状态混合头（rg）vs 对照 base（out_vst 同种子 0–2 平均），TF 层，折 2025、2026。"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
FE = ["2025-12-05", "2026-12-05"]
ld = lambda pat: {f: np.mean([np.load(pat.format(f=f, s=s)) for s in range(3)], 0) for f in FE}
M = {"ctl": ld("out_vst/{f}_base_yt1_r30_s{s}.npy"), "lw3": ld("out_e98/{f}_base_lw3_yt1_r30_s{s}.npy"), "rg": ld("out_e98/{f}_base_rg_yt1_r30_s{s}.npy")}
PR = {f: np.mean([np.load(f"out_e98/{f}_base_rg_yt1_r30_s{s}_P.npy") for s in range(3)], 0) for f in FE}
Y = {f: B.AP[span(f)] for f in FE}
cat = lambda d: np.concatenate([d[f] for f in FE]); Yt = cat(Y)
LO, HI = Yt <= 1, Yt >= 30
print(f"≤1 占比 {LO.mean():.3f}  ≥30 占比 {HI.mean():.4f}")
def dm(E, R, mask=None):
    D = (E - R) if mask is None else np.where(mask, E - R, 0)
    n = len(Yt); d = D.reshape(n, -1).sum(1) / (np.full(n, D[0].size) if mask is None else np.maximum(mask.reshape(n, -1).sum(1), 1))
    return dm_from_diff(d, 7)[1]
R = np.abs(cat(M["ctl"]) - Yt)
for k, P in M.items():
    P = cat(P); E = np.abs(P - Yt)
    s = f"{k:4s} 全体 {E.mean():.4f} [{' '.join(f'{f[:4]}:{np.abs(M[k][f]-Y[f]).mean():.4f}' for f in FE)}]  ≤1 MAE {E[LO].mean():.3f} 偏差 {(P-Yt)[LO].mean():+.3f}  ≥30 MAE {E[HI].mean():.3f} 偏差 {(P-Yt)[HI].mean():+.3f}"
    pl = P <= 1; s += f"  预测≤1 命中 {(LO & pl).sum()/max(pl.sum(),1):.3f} 捕捉 {(LO & pl).sum()/LO.sum():.3f}"
    if k != "ctl":
        s += f"\n     Δ全体 {(E.mean()/R.mean()-1)*100:+.2f}% p={dm(E,R):.3g}  Δ≤1 {(E[LO].mean()/R[LO].mean()-1)*100:+.2f}% p={dm(E,R,LO):.3g}  Δ≥30 {(E[HI].mean()/R[HI].mean()-1)*100:+.2f}% p={dm(E,R,HI):.3g}"
        for f in FE:
            e, r = np.abs(M[k][f]-Y[f]), np.abs(M["ctl"][f]-Y[f]); s += f"\n     {f[:4]} Δ {(e.mean()/r.mean()-1)*100:+.2f}% p={dm_from_diff((e-r).reshape(len(e),-1).mean(1),7)[1]:.3g}"
    print(s)
p30 = cat(PR)[..., 2].ravel(); y30 = HI.ravel().astype(float)
bs = np.mean((p30 - y30) ** 2); bs0 = np.mean((y30.mean() - y30) ** 2)
from sklearn.metrics import roc_auc_score
print(f"rg P(≥30)：BSS {1-bs/bs0:.3f}  AUC {roc_auc_score(y30, p30):.3f}  平均概率 {p30.mean():.4f}")
