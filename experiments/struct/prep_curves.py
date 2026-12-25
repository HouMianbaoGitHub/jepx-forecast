# -*- coding: utf-8 -*-
"""Grid the JEPX national bid curves (rows with empty split id) onto a fixed price grid.
Output data/jepx_bidcurves_grid.npz: dates (YYYYMMDD int), grid (K,), sell (N,48,K) MW cumulative offered at <= p,
buy (N,48,K) MW cumulative bid at >= p.   python struct/prep_curves.py"""
import glob, os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(HERE, "data", "jepx_bidcurves")
GRID = np.array([0.01, 0.5, 1, 1.5] + list(np.arange(2, 20.25, 0.5)) + [21, 22, 23, 24, 25, 26, 28, 30, 33, 36, 40, 45, 50, 60, 70, 80, 100, 130, 200], float)


def one(fn):
    x = pd.read_csv(fn, encoding="utf-8", header=0, names=["date", "slot", "price", "sell", "buy", "split"])
    x = x[x.split.isna()]
    S = np.full((48, len(GRID)), np.nan); Bv = np.full((48, len(GRID)), np.nan)
    for s, g in x.groupby("slot"):
        o = np.argsort(g.price.values, kind="stable"); p = g.price.values[o]
        se = np.maximum.accumulate(g.sell.values[o]); bu = np.maximum.accumulate(g.buy.values[o][::-1])[::-1]
        i = np.searchsorted(p, GRID + 1e-9, side="right") - 1          # last row with price <= grid
        S[s - 1] = np.where(i >= 0, se[np.clip(i, 0, None)], 0.0)
        j = np.searchsorted(p, GRID - 1e-9, side="left")               # first row with price >= grid
        Bv[s - 1] = np.where(j < len(p), bu[np.clip(j, None, len(p) - 1)], 0.0)
    return int(os.path.basename(fn)[:8]), S, Bv


if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(D, "*.csv.gz")))
    with Pool(12) as pool: res = pool.map(one, fs, chunksize=8)
    dates = np.array([r[0] for r in res]); S = np.stack([r[1] for r in res]).astype(np.float32); Bv = np.stack([r[2] for r in res]).astype(np.float32)
    np.savez_compressed(os.path.join(HERE, "data", "jepx_bidcurves_grid.npz"), dates=dates, grid=GRID, sell=S, buy=Bv)
    print(S.shape, np.isnan(S).sum(), dates[0], dates[-1])
