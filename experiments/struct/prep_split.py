# -*- coding: utf-8 -*-
"""Grid the JEPX market-splitting group bid curves (rows with split id 0,1,2,...) on the same 60-node price grid as
prep_curves.py and map them to the 9 areas.
Inputs: data/jepx_bidcurves/YYYYMMDD.csv.gz (national + group curves), data/jepx_splitting/YYYYMMDD.csv.gz (slot, group name, split id).
Output data/jepx_splitcurves_grid.npz:
  dates (N,), grid (K,)
  gid   (N,48,9) int8   split-group id of each area (-1 = slot not split; areas absent from the splitting file are
                        singleton groups and get id 100+area)
  nsplit(N,48)   int8   number of groups in the slot (1 = no split)
  gsell, gbuy (N,48,9,K) float32  cumulative curve of the area's group (NaN if no split or the group has no published curve)
python struct/prep_split.py"""
import glob, os
import numpy as np, pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DC = os.path.join(HERE, "data", "jepx_bidcurves")
DS = os.path.join(HERE, "data", "jepx_splitting")
GRID = np.array([0.01, 0.5, 1, 1.5] + list(np.arange(2, 20.25, 0.5)) + [21, 22, 23, 24, 25, 26, 28, 30, 33, 36, 40, 45, 50, 60, 70, 80, 100, 130, 200], float)
JA = ["北海道", "東北", "東京", "中部", "北陸", "関西", "中国", "四国", "九州"]
K = len(GRID)


def grid_curve(g):
    o = np.argsort(g.price.values, kind="stable"); p = g.price.values[o]
    se = np.maximum.accumulate(g.sell.values[o]); bu = np.maximum.accumulate(g.buy.values[o][::-1])[::-1]
    i = np.searchsorted(p, GRID + 1e-9, side="right") - 1
    S = np.where(i >= 0, se[np.clip(i, 0, None)], 0.0)
    j = np.searchsorted(p, GRID - 1e-9, side="left")
    Bv = np.where(j < len(p), bu[np.clip(j, None, len(p) - 1)], 0.0)
    return S, Bv


def one(fn):
    day = os.path.basename(fn)[:8]
    gid = np.full((48, 9), -1, np.int8); ns = np.ones(48, np.int8)
    GS = np.full((48, 9, K), np.nan, np.float32); GB = np.full((48, 9, K), np.nan, np.float32)
    fs = os.path.join(DS, f"{day}.csv.gz")
    if not os.path.exists(fs): return int(day), gid, ns, GS, GB, False
    sp = pd.read_csv(fs, encoding="utf-8", header=0, names=["date", "slot", "group", "split"])
    sp = sp[sp.split.notna()]
    x = pd.read_csv(fn, encoding="utf-8", header=0, names=["date", "slot", "price", "sell", "buy", "split"])
    x = x[x.split.notna()]
    curves = {(int(s), int(k)): grid_curve(g) for (s, k), g in x.groupby(["slot", "split"])}
    for s, g in sp.groupby("slot"):
        r = int(s) - 1; seen = np.zeros(9, bool)
        for name, k in zip(g.group, g.split):
            k = int(k)
            for a, ja in enumerate(JA):
                if ja in str(name).split("・"):
                    gid[r, a] = k; seen[a] = True
                    if (int(s), k) in curves: GS[r, a], GB[r, a] = curves[(int(s), k)]
        gid[r, ~seen] = 100 + np.where(~seen)[0]
        ns[r] = len(np.unique(gid[r]))
    return int(day), gid, ns, GS, GB, True


if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(DC, "*.csv.gz")))
    with Pool(14) as pool: res = pool.map(one, fs, chunksize=8)
    dates = np.array([r[0] for r in res])
    print("days", len(res), "missing splitting files", sum(not r[5] for r in res))
    np.savez_compressed(os.path.join(HERE, "data", "jepx_splitcurves_grid.npz"), dates=dates, grid=GRID,
                        gid=np.stack([r[1] for r in res]), nsplit=np.stack([r[2] for r in res]),
                        gsell=np.stack([r[3] for r in res]), gbuy=np.stack([r[4] for r in res]))
    ns = np.stack([r[2] for r in res]); print("share of split slots", (ns > 1).mean(), dates[0], dates[-1])
