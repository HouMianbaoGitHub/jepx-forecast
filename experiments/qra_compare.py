# -*- coding: utf-8 -*-
"""E61 对比：QRA（out_qra）vs XGB 分位数修正层（out_split/stack_{fe}_yt1x5_dsensq_wa_Q.npy）vs P3 点预测。
指标：pinball×2（7 分位平均；中位数时 = MAE）、中位数 MAE、90%/80% 覆盖、90% 区间宽。"""
import os, sys
os.environ.setdefault("XP_WHIST", "era5_weighted"); os.environ.setdefault("XP_WTGT", "fc_day1_weighted")
import numpy as np, pandas as pd
from xpdata import Base
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
cands = sys.argv[1:] or ["qra_t_w365", "qra_tl_w365", "qra_tln_w365", "qra_tl_w182"]


def metr(Y, Q):
    e = Y[..., None] - Q
    return dict(pinball=2 * np.mean(np.maximum(QS * e, (QS - 1) * e)), mae_med=np.abs(e[..., 3]).mean(),
                cov90=((Y >= Q[..., 0]) & (Y <= Q[..., 6])).mean(), cov80=((Y >= Q[..., 1]) & (Y <= Q[..., 5])).mean(),
                w90=(Q[..., 6] - Q[..., 0]).mean())


rows = []
for y in range(2023, 2027):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]; t = np.arange(i1 - 364, i1 + 1); Y = B.AP[t]
    p3 = np.load(f"out_p3/{fe}_base_yt1x5_r30_s0.npy")
    rows.append(dict(年=y, 方法="P3 点预测", mae_med=np.abs(p3 - Y).mean()))
    fn = f"out_split/stack_{fe}_yt1x5_dsensq_wa_Q.npy"
    if os.path.exists(fn):
        QB = np.load(fn); nd = len(QB) // 432; QB = np.sort(QB.reshape(nd, 9, 48, 7), -1)
        rows.append(dict(年=y, 方法="XGB 分位数修正层", **metr(B.AP[i1 - nd + 1:i1 + 1], QB)))
    for c in cands:
        fn = f"out_qra/{fe}_{c}_Q.npy"
        if os.path.exists(fn): rows.append(dict(年=y, 方法=c, **metr(Y, np.load(fn))))
d = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(d.round(4).to_string(index=False))
print("\n2023–26 平均"); print(d.groupby("方法").mean(numeric_only=True).drop(columns="年").round(4).to_string())
