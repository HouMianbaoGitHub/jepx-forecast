# -*- coding: utf-8 -*-
"""Evaluate structural models vs Transformer baselines. Seed-averaged predictions.
python struct/eval_struct.py   (reads out_struct/*.npy and out_struct/tf/*.npy)"""
import glob, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
XP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, XP)
from xpdata import Base, Fold

B = Base(); OS = os.path.join(XP, "out_struct")
z = np.load(os.path.join(XP, "data", "jepx_bidcurves_grid.npz")); GRID = z["grid"]
pos = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(B.dates)}
CS = np.full((B.D, 48, len(GRID)), np.nan); CB = CS.copy()
zS, zB = z["sell"], z["buy"]
for j, d in enumerate(z["dates"]):
    if int(d) in pos: CS[pos[int(d)]] = zS[j] / 1e4; CB[pos[int(d)]] = zB[j] / 1e4


def clear(S, D):
    f = S - D; k = np.argmax(f >= 0, -1); anyc = (f >= 0).any(-1); k1 = np.clip(k, 1, None)
    t = lambda a, i: np.take_along_axis(a, i[..., None], -1)[..., 0]
    f0, f1 = t(f, k1 - 1), t(f, k1)
    p = GRID[k1 - 1] + (GRID[k1] - GRID[k1 - 1]) * (-f0) / (f1 - f0 + 1e-9)
    return np.where(anyc & (k == 0), GRID[0], np.where(anyc, p, GRID[-1]))


def dm(e1, e2, lag=7):
    """Diebold-Mariano on daily mean absolute errors (e1 - e2 < 0 => model 1 better), Newey-West variance."""
    d = e1 - e2; n = len(d); dc = d - d.mean()
    v = dc @ dc / n + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n for k in range(1, lag + 1))
    st = d.mean() / np.sqrt(v / n); return st, 2 * (1 - stats.norm.cdf(abs(st)))


def load(fe, tag):
    fs = sorted(glob.glob(os.path.join(OS, f"{fe}_{tag}_s[0-9].npy"))) or sorted(glob.glob(os.path.join(OS, "tf", f"{fe}_{tag}_s[0-9].npy")))
    if not fs: return None, None, 0
    p = np.mean([np.load(f) for f in fs], 0)
    cf = [f.replace(".npy", "_curve.npz") for f in fs if os.path.exists(f.replace(".npy", "_curve.npz"))]
    sysp = np.mean([np.load(f)["sys"] for f in cf], 0) if cf else None
    return p, sysp, len(fs)


REF = os.environ.get("REF", "TF_lag_hjks_fuel")
rows, mon_rows, curve_rows = [], [], []
for fe in ["2025-12-05", "2026-12-05"]:
    Fd = Fold(B, fe); T = Fd.test; y = B.AP[T]; ys = B.SP[T]; pers = B.AP[T - 1]
    mae_p = np.abs(y - pers).mean()
    fl = y <= 0.011; hi = y >= 1.5 * y.mean(2, keepdims=True)
    months = pd.DatetimeIndex(B.dates[T]).to_period("M")
    tags = {f"TF_{t}": t for t in ["base", "base_r30", "base_fuel", "lag_hjks_fuel", "lag_hjks_fuel_r30"]}
    tags.update({m: m for m in sorted({re.sub(r"_s\d$", "", os.path.basename(f)[11:-4]) for f in glob.glob(os.path.join(OS, f"{fe}_*_s[0-9].npy"))})})
    preds = {}
    for name, tag in tags.items():
        p, sysp, n = load(fe, tag)
        if p is not None: preds[name] = (p, sysp, n)
    ref = preds.get(REF)
    for name, (p, sysp, n) in preds.items():
        e = np.abs(y - p); ed = e.mean((1, 2))
        sp_proxy = np.median(p, 1)
        r = dict(fold=fe, model=name, seeds=n, MAE=e.mean(), rMAE=e.mean() / mae_p, floor=e[fl].mean(), high=e[hi].mean(),
                 sysMAE=np.abs(ys - sysp).mean() if sysp is not None else np.nan, sysMAE_mean9=np.abs(ys - p.mean(1)).mean(), bias=(p - y).mean())
        if ref is not None and name != REF:
            st, pv = dm(ed, np.abs(y - ref[0]).mean((1, 2))); r.update(DM=st, DM_p=pv)
        rows.append(r)
        mm = pd.Series(ed).groupby(months).mean(); mon_rows.append(dict(fold=fe, model=name, **{str(k): v for k, v in mm.items()}))
    # curve diagnostics
    for f in sorted(glob.glob(os.path.join(OS, f"{fe}_*_s0_curve.npz"))):
        name = os.path.basename(f)[11:-13]; zc = np.load(f); Sp, Dp = zc["S"].astype(float), zc["D"].astype(float)
        if len(Sp) != len(T): continue
        r = dict(fold=fe, model=name)
        for lbl, (Pa, Pd) in {"model": (Sp, Dp), "persist_d-1": (CS[T - 1], CB[T - 1]), "persist_d-7": (CS[T - 7], CB[T - 7])}.items():
            for p in [0.01, 5, 10, 15, 20, 30]:
                k = int(np.argmin(np.abs(GRID - p))); r[f"{lbl}_sell@{p}"] = np.abs(Pa[..., k] - CS[T][..., k]).mean() * 10
            for p in [0.01, 20, 30]:
                k = int(np.argmin(np.abs(GRID - p))); r[f"{lbl}_buy@{p}"] = np.abs(Pd[..., k] - CB[T][..., k]).mean() * 10
            r[f"{lbl}_clearMAE"] = np.abs(clear(Pa, Pd) - ys).mean()
        curve_rows.append(r)
    # reference: clearing of the actual (gridded) curve vs system price
    print(fe, "persistence MAE", round(mae_p, 3), "| actual-curve grid clearing vs SP MAE", round(np.abs(clear(CS[T], CB[T]) - ys).mean(), 3))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(os.path.join(OS, "summary.csv"), index=False)
M = pd.DataFrame(mon_rows); print(M.round(2).to_string(index=False)); M.to_csv(os.path.join(OS, "monthly.csv"), index=False)
if curve_rows:
    C = pd.DataFrame(curve_rows).set_index(["fold", "model"]).T; print("curve diagnostics (GW abs err; clearMAE yen)"); print(C.round(2).to_string())
    C.to_csv(os.path.join(OS, "curve_diag.csv"))
