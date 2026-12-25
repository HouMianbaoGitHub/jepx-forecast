# -*- coding: utf-8 -*-
"""分位数的滚动保形校准（conformal quantile recalibration）。
对每个分位数水平 τ：修正量 δ = 最近 N 天 (y − q_τ) 的 τ 分位数（按分组计算），q'_τ = q_τ + δ。
D 日的预测在 D−1 08:30 做出，此时 D−1 及以前的价格都已确定，因此回看窗口 = [D−N, D−1]。
修正后排序（避免分位数交叉），再限制在 [0.01, 200]。评价：5 个测试年。"""
import numpy as np, pandas as pd
from xpdata import Base, Fold
QS = np.array([0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98]); CAP = 200.0
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
import os; QT = os.environ.get("QTAG", "base_q"); B = Base()

def pinball(y, Q):
    e = y[..., None] - Q; return np.maximum(QS * e, (QS - 1) * e).mean(-1) * 2   # ×2：中位数时 = MAE

def calibrate(Y, Q, N, group):
    """Y: (T,9,48) 测试期实际；Q: (T,9,48,9)；用测试期之前的预测也行，但这里只有测试期 → 前 N 天内用已有部分（冷启动时用可得的天数，至少 14 天）。"""
    T = len(Y); R = Y[..., None] - Q; out = Q.copy()
    blk = np.arange(48) // 6
    for t in range(T):
        lo = max(0, t - N)
        if t - lo < 14: continue                              # 冷启动：不足 14 天不修正
        r = R[lo:t]                                           # 只用 t 之前（≤ D−1）的残差
        for k, q in enumerate(QS):
            if group == "all":
                out[t, :, :, k] += np.quantile(r[..., k], q)
            elif group == "area":
                out[t, :, :, k] += np.quantile(r[..., k].transpose(1, 0, 2).reshape(9, -1), q, axis=1)[:, None]
            elif group == "area_blk":
                for b in range(8):
                    d = np.quantile(r[:, :, blk == b, k].transpose(1, 0, 2).reshape(9, -1), q, axis=1)
                    out[t][:, blk == b, k] += d[:, None]
    return np.clip(np.sort(out, -1), 0.01, CAP)

rows = []
for fe in FOLDS:
    Fd = Fold(B, fe); Y = B.AP[Fd.test]
    Q = np.clip(np.sort(np.mean([np.load(f"out_fc/{fe}_{QT}_s{s}_Q.npy") for s in range(3)], 0), -1), 0.01, CAP)
    V = {"原始": Q}
    for N in (60, 120, 365):
        for g in ("all", "area", "area_blk"):
            V[f"N={N} {g}"] = calibrate(Y, Q, N, g)
    hi = Y >= 30
    for n, Qv in V.items():
        cov = (Y[..., None] <= Qv).mean((0, 1, 2))
        rows.append(dict(fold=fe, 方法=n, pinball=pinball(Y, Qv).mean(), 宽90=(Qv[..., 7] - Qv[..., 1]).mean(),
                         cov90=((Y >= Qv[..., 1]) & (Y <= Qv[..., 7])).mean(), cov98=((Y >= Qv[..., 0]) & (Y <= Qv[..., 8])).mean(),
                         偏差=np.abs(cov - QS).mean(), q95=cov[7], q98=cov[8], q05=cov[1],
                         hi_q95=(Y[hi] <= Qv[..., 7][hi]).mean() if hi.any() else np.nan))
D = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(D.round(3).to_string())
print("\n== 5 年平均")
print(D.groupby("方法", sort=False)[["pinball", "宽90", "cov90", "cov98", "偏差", "q05", "q95", "q98", "hi_q95"]].mean().round(3).to_string())
D.to_csv(f"out_fc/conformal_summary_{QT}.csv", index=False)
