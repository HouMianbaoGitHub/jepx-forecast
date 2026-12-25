# -*- coding: utf-8 -*-
"""价格敏感度（阶梯曲线上的有限差分）：用 JEPX 公布的全国入札カーブ（原始阶梯，不插值），
把买入曲线整体平移 ±δ MW 后重新求交点价格：P(δ) = min{p : 卖(p) − 买(p) ≥ δ}。
up(δ) = P(+δ) − P(0)，down(δ) = P(0) − P(−δ)。输出 data/curve_sens.npz：dates, deltas, P0, Pd[天, 48, δ]（δ 含负值）。
python curve_sens.py"""
import glob, os, numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEL = np.array([-3000, -2000, -1000, -500, 0, 500, 1000, 2000, 3000], float)
files = sorted(glob.glob(os.path.join(D, "jepx_bidcurves", "*.csv.gz")))
dates, PD = [], np.full((len(files), 48, len(DEL)), np.nan)
for k, fn in enumerate(files):
    x = pd.read_csv(fn, encoding="utf-8", header=0, names=["d", "s", "p", "sell", "buy", "g"])
    x = x[x.g.isna()]
    for s, g in x.groupby("s"):
        if not 1 <= s <= 48: continue
        p = g.p.values; E = g.sell.values - g.buy.values
        o = np.argsort(p, kind="stable"); p, E = p[o], np.maximum.accumulate(E[o])
        j = np.searchsorted(E, DEL, side="left")                 # 第一个 E ≥ δ 的价格
        PD[k, s - 1] = np.where(j < len(p), p[np.minimum(j, len(p) - 1)], np.nan)
    dates.append(int(os.path.basename(fn)[:8]))
np.savez_compressed(os.path.join(D, "curve_sens.npz"), dates=np.array(dates), deltas=DEL, Pd=PD)
print(len(dates), "days; NaN share", np.isnan(PD).mean().round(4))
