# -*- coding: utf-8 -*-
"""Shared helpers for the EPF benchmark suite.
Information set for delivery day d (issued 08:30 on d-1): prices up to d-1, history weather B.W[:d],
target-day weather forecast B.WT[d], calendar B.CAL[d]. Never B.W[d].
Outputs: out_bench/{fold}_{method}.npy (365,9,48) test preds, out_bench/{fold}_{method}_val.npy (120,9,48)
validation preds from the model trained on Fd.tr (used to pick the combination)."""
import os, sys, json, time
os.environ["XP_WHIST"] = "era5_weighted"; os.environ["XP_WTGT"] = "fc_day1_weighted"
HERE = os.path.dirname(os.path.abspath(__file__)); XP = os.path.dirname(HERE)
sys.path.insert(0, XP)
import numpy as np
from xpdata import Base, Fold, NA, S, LOOK, N_TEST, N_VAL, AREAS  # noqa

FOLDS = ["2025-12-05", "2026-12-05"]
OUT = os.path.join(XP, os.environ.get("XP_BENCHOUT", "out_bench")); os.makedirs(OUT, exist_ok=True)


def save(fold, method, test, val=None, info=None):
    np.save(os.path.join(OUT, f"{fold}_{method}.npy"), np.asarray(test, np.float32))
    if val is not None: np.save(os.path.join(OUT, f"{fold}_{method}_val.npy"), np.asarray(val, np.float32))
    rec = dict(fold=fold, method=method, time=time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {}))
    with open(os.path.join(OUT, "log_bench.jsonl"), "a") as f: f.write(json.dumps(rec, default=str) + "\n")
    print("SAVED", rec, flush=True)


def exists(fold, method):
    return os.path.exists(os.path.join(OUT, f"{fold}_{method}.npy"))


def fill_weather(B):
    """B.W has a few NaN (ERA5 gaps, last days): fill history weather from the day-before forecast, then ffill by day."""
    W = np.where(np.isnan(B.W), B.WT, B.W)
    for d in range(1, len(W)):
        m = np.isnan(W[d]); W[d][m] = W[d - 1][m]
    WT = B.WT.copy()
    for d in range(1, len(WT)):
        m = np.isnan(WT[d]); WT[d][m] = WT[d - 1][m]
    return W, WT


def lear_X(B):
    """run_xp_lear.py base x(d) for every (day, area): (D, 9, 396).
    [AP d-1, d-2, d-3, d-7 (area, 4x48), SP d-1 (48), V d-1 (48), CAL d (12), WT d area (72), WT d national irradiance (24)]"""
    D = B.D; _, WT = fill_weather(B)
    X = np.zeros((D, NA, 4 * S + 2 * S + 12 + 72 + 24))
    for d in range(9, D):
        for a in range(NA):
            X[d, a] = np.concatenate([B.AP[d - 1, a], B.AP[d - 2, a], B.AP[d - 3, a], B.AP[d - 7, a], B.SP[d - 1], B.V[d - 1],
                                      B.CAL[d], WT[d, a].ravel(), WT[d, :, 1].mean(0)])
    return np.nan_to_num(X)


def naive_preds(B, days):
    d1 = B.AP[days - 1]; d7 = B.AP[days - 7]
    site = np.where(np.isin(B.dow[days], [0, 5, 6])[:, None, None], d7, d1)
    return {"naive_d1": d1, "naive_d7": d7, "naive_site": site}


def refit_chunks(refit):
    return [(0, N_TEST)] if not refit else [(i, min(i + refit, N_TEST)) for i in range(0, N_TEST, refit)]
