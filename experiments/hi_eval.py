# -*- coding: utf-8 -*-
"""高价时段的分项评价（E23）：比较修正层不同版本（+ 滚动偏差修正）在 ≥30円、分断、北海道、突然高价时段的 MAE。
python hi_eval.py fundsplit_bf fs_spread [fs_delta ...]"""
import sys, numpy as np, pandas as pd
from xpdata import Base
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
def bias(P, Y, lam=0.5, n=7):
    Q = P.copy(); E = (Y - P).reshape(len(P), 9, 8, 6)
    for k in range(n, len(P)): Q[k] += lam * np.repeat(np.median(E[k - n:k], axis=(0, 3)), 6, -1)
    return Q
rows = []
for y in range(2022, 2027):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]
    for tag in sys.argv[1:]:
        try: P = np.load(f"out_split/stack_{fe}_{tag}.npy")
        except FileNotFoundError: continue
        nd = len(P) // 432; t = np.arange(i1 - nd + 1, i1 + 1); Y = B.AP[t]; P = bias(P.reshape(nd, 9, 48), Y)
        A = np.abs(P - Y); hi = Y >= 30; spl = np.abs(Y - B.SP[t][:, None, :]) > 0.01; sud = hi & (B.AP[t - 1] < 30)
        rows.append(dict(year=y, tag=tag, MAE=A.mean(), hi30=A[hi].mean(), hi_bias=(P - Y)[hi].mean(), split=A[spl].mean(),
                         split_hi=A[spl & hi].mean(), sudden=A[sud].mean(), Hokkaido=A[:, 0].mean(), Hok_hi=A[:, 0][hi[:, 0]].mean()))
D = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(D.round(3).to_string(index=False))
print("\n平均（2023–2026）"); print(D[D.year >= 2023].groupby("tag").mean(numeric_only=True).drop(columns="year").round(3).to_string())
