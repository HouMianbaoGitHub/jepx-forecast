# -*- coding: utf-8 -*-
"""E95：动态上限（用户提议：预测封顶到前几天的高值）。只做评估，不训练。
目标日 D 的上限 = m × max(实绩, 区域 r, 日 D−k … D−1)（D−1 实绩在 D−1 早上已公布，可用）。
模式 all = 同区域全天 48 时段的最高；slot = 同区域同时段（±1 时段）的最高。
pred' = min(pred, cap)。对象：修正层 bias+floor 点预测（yt1x5_dsensq_wa_p3），2023–26。python e95_dyncap.py"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
TAG = "yt1x5_dsensq_wa_p3"; FES = ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
AP = B.AP
Ys, Ps, Is = [], [], []
for fe in FES:
    t = span(fe); idx = np.arange(AP.shape[0])[t]
    Ys.append(AP[t]); Ps.append(ld_final_from_split(TAG)(fe)); Is.append(idx)
Y = np.concatenate(Ys); P = np.concatenate(Ps); I = np.concatenate(Is); yr = np.concatenate([np.full(len(a), i) for i, a in enumerate(Ys)])
base = np.abs(P - Y)
# 同时段 ±1 的最大（沿时段轴）
APs = AP.copy(); APs[:, :, 1:] = np.maximum(APs[:, :, 1:], AP[:, :, :-1]); APs[:, :, :-1] = np.maximum(APs[:, :, :-1], AP[:, :, 1:])
res = []
for k in (1, 3, 7, 14, 30):
    for mode in ("all", "slot"):
        if mode == "all":
            dm = AP.max(2)  # 日×区
            cap0 = np.stack([dm[i - k:i].max(0) for i in I])[:, :, None]
        else:
            cap0 = np.stack([APs[i - k:i].max(0) for i in I])
        for m in (1.0, 1.1, 1.2, 1.5):
            Q = np.minimum(P, m * cap0); e = np.abs(Q - Y); d = (e - base).mean((1, 2))
            z, p, _ = dm_from_diff(d, 7) if np.any(d) else (0, 1, 0)
            res.append((e.mean(), k, mode, m, z, p, (Q < P).mean(), [e[yr == j].mean() for j in range(4)]))
            print(f"k={k:2d} {mode:4s} ×{m:.1f}  四年 {e.mean():.4f}（{(e.mean() / base.mean() - 1) * 100:+.2f}%，z={z:+.2f} p={p:.3g}）  被压时段 {(Q < P).mean():.2%}  年别 " + " / ".join(f"{v:.4f}" for v in res[-1][7]), flush=True)
print(f"\n基线 {base.mean():.4f}  年别 " + " / ".join(f"{base[yr == j].mean():.4f}" for j in range(4)))
b = min(res); print(f"最好：k={b[1]} {b[2]} ×{b[3]}  {b[0]:.4f}（{(b[0] / base.mean() - 1) * 100:+.2f}%）")
