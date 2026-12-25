# -*- coding: utf-8 -*-
"""统一口径对比（2023–26，7 个分位 0.05…0.95）：
A = TF 分位数头（out_fc/{fe}_base_q_r30_s*_Q.npy，3 种子平均，取共同的 7 个分位）
B = XGBoost 分位数修正层（out_split/stack_{fe}_yt1x5_dsensq_Q.npy）
各自“原始”与“滚动保形校准（N=60，区域×3 小时块，与 E08 最优设置相同）”。
指标：pinball×2（中位数时 = MAE）、90%/80% 覆盖、90% 区间宽、最陡五分位的 90% 覆盖。"""
import numpy as np, pandas as pd
from xpdata import Base
QS7 = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]); idx9 = [1, 2, 3, 4, 5, 6, 7]
def calibrate(Y, Q, N, group):
    """Y: (T,9,48) 测试期实际；Q: (T,9,48,9)；用测试期之前的预测也行，但这里只有测试期 → 前 N 天内用已有部分（冷启动时用可得的天数，至少 14 天）。"""
    T = len(Y); R = Y[..., None] - Q; out = Q.copy()
    blk = np.arange(48) // 6
    for t in range(T):
        lo = max(0, t - N)
        if t - lo < 14: continue                              # 冷启动：不足 14 天不修正
        r = R[lo:t]                                           # 只用 t 之前（≤ D−1）的残差
        for k, q in enumerate(QS7):
            if group == "all":
                out[t, :, :, k] += np.quantile(r[..., k], q)
            elif group == "area":
                out[t, :, :, k] += np.quantile(r[..., k].transpose(1, 0, 2).reshape(9, -1), q, axis=1)[:, None]
            elif group == "area_blk":
                for b in range(8):
                    d = np.quantile(r[:, :, blk == b, k].transpose(1, 0, 2).reshape(9, -1), q, axis=1)
                    out[t][:, blk == b, k] += d[:, None]
    return np.clip(np.sort(out, -1), 0.01, CAP)


CAP = 200.0
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
cf = np.load("data/curve_feats_yt1x5.npz"); cols = list(cf["cols"])
def metr(Y, Q, tw):
    e = Y[..., None] - Q; pin = (np.maximum(QS7 * e, (QS7 - 1) * e).mean(-1) * 2)
    c90 = (Y >= Q[..., 0]) & (Y <= Q[..., 6]); c80 = (Y >= Q[..., 1]) & (Y <= Q[..., 5])
    st = tw >= np.nanquantile(tw, 0.8)
    return dict(pinball=np.nanmean(pin), cov90=c90.mean(), cov80=c80.mean(), 宽90=(Q[..., 6] - Q[..., 0]).mean(), 最陡cov90=c90[st].mean(), 最陡宽90=(Q[..., 6] - Q[..., 0])[st].mean())
rows = []
for y in range(2023, 2027):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]
    QB = np.load(f"out_split/stack_{fe}_yt1x5_dsensq_Q.npy"); nd = len(QB) // 432; t = np.arange(i1 - nd + 1, i1 + 1)
    QB = np.clip(QB.reshape(nd, 9, 48, 7), 0.01, 200); Y = B.AP[t]
    QA = np.clip(np.sort(np.mean([np.load(f"out_fc/{fe}_base_q_r30_s{s}_Q.npy") for s in range(3)], 0), -1), 0.01, 200)[..., idx9]
    QA = QA[-nd:]                                           # 对齐到同一段测试期
    tw = cf["F"][t][..., cols.index("tup2")] + cf["F"][t][..., cols.index("tdn2")]
    for name, Q in (("A TF分位数", QA), ("B XGB分位数层", QB)):
        rows.append(dict(年=y, 方法=name, 校准="原始", **metr(Y, Q, tw)))
        rows.append(dict(年=y, 方法=name, 校准="保形 N60 区域×块", **metr(Y, calibrate(Y, Q, 60, "area_blk"), tw)))
d = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
print("\n2023–26 平均"); print(d.groupby(["方法", "校准"]).mean(numeric_only=True).drop(columns="年").round(3).to_string())
