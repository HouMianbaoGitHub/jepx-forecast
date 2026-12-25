# -*- coding: utf-8 -*-
"""修正层输出 → 最终流程：滚动偏差修正（7 天、区域 × 3 小时块中位数 × 0.5）+ 地板分类（capfloor --eval 的 P_floor ≥ 0.5 → 0.01）。
python mk_final.py yt1_dsens [...]  → out_final/{fe}_{tag}_bias_floor.npy；并与 yt1_delta 比较"""
import sys, os, numpy as np, pandas as pd
from xpdata import Base
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
def bias(P, Y, lam=0.5, n=7):
    Q = P.copy(); E = (Y - P).reshape(len(P), 9, 8, 6)
    for k in range(n, len(P)): Q[k] += lam * np.repeat(np.median(E[k - n:k], axis=(0, 3)), 6, -1)
    return Q
for tag in sys.argv[1:]:
    for y in range(2022, 2027):
        fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]; P = np.load(f"out_split/stack_{fe}_{tag}.npy"); nd = len(P) // 432
        t = np.arange(i1 - nd + 1, i1 + 1); Y = B.AP[t]; Q = bias(P.reshape(nd, 9, 48), Y)
        PF = np.zeros_like(Q); ff = f"out_fc/capfloor_floor_{fe}.csv.gz"        # 2022 没有地板分类器（训练样本不足）→ 只做偏差修正
        if os.path.exists(ff):
            R = pd.read_csv(ff); k = R.i.map({d: j for j, d in enumerate(t)})
            m = k.notna(); PF[k[m].astype(int).values, R.a[m].values, R.slot[m].values] = R.Pf[m].values
        OUT = np.where(PF >= 0.5, 0.01, Q).astype(np.float32)
        if os.environ.get("NOSAVE") != "1": np.save(f"out_final/{fe}_{tag}_bias_floor.npy", OUT)
        ref = f"out_final/{fe}_yt1_delta_bias_floor.npy"
        r = np.abs(np.load(ref) - Y).mean() if os.path.exists(ref) and len(np.load(ref)) == nd else np.nan
        print(tag, fe, "nd", nd, "MAE %.4f" % np.abs(OUT - Y).mean(), "| yt1_delta %.4f" % r)
