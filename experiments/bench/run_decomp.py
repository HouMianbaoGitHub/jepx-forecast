# -*- coding: utf-8 -*-
"""Causal signal decomposition for the VMD-LSTM / CEEMDAN-LSTM hybrids.
For every forecast origin d (day index) and area a, ONLY the history window AP[d-7 .. d-1, a] (336 half-hours,
all known at issue time) is decomposed; nothing after d-1 enters (avoids the full-series decomposition leakage of
many published hybrids). The same per-origin decomposition is used for training, validation and test samples.
  vmd     : vmdpy VMD, K=6 modes, alpha=2000, tau=0, DC=0, init=1, tol=1e-7  -> 6 channels
  ceemdan : PyEMD CEEMDAN(trials=50, epsilon=0.005, seed 0), max_imf=6; IMFs + residue padded/truncated to 7 channels
Output: out_bench/decomp_{method}.npy float32 (D, 9, C, 336); rows d < 28 or d > last are zeros.
python run_decomp.py --method vmd --last 2026-12-05 [--jobs 60]"""
import argparse, time
import pandas as pd
from joblib import Parallel, delayed
from bench_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--method", required=True); ap.add_argument("--last", default="2026-12-05")
ap.add_argument("--jobs", type=int, default=60); args = ap.parse_args()
t0 = time.time(); B = Base(); last = int(np.where(B.dates == pd.Timestamp(args.last))[0][0])
L, C = 7 * S, (6 if args.method == "vmd" else 7)


def dec(d):
    out = np.zeros((NA, C, L), np.float32)
    for a in range(NA):
        x = B.AP[d - 7:d, a].ravel()
        if args.method == "vmd":
            from vmdpy import VMD
            u, _, _ = VMD(x, 2000, 0.0, C, 0, 1, 1e-7); out[a, :, :u.shape[1]] = u
        else:
            from PyEMD import CEEMDAN
            ce = CEEMDAN(trials=50, epsilon=0.005, parallel=False); ce.noise_seed(0)
            imfs = ce.ceemdan(x, max_imf=C - 1); res = x - imfs.sum(0)
            comp = np.vstack([imfs[:C - 1], res[None]]) if len(imfs) >= C - 1 else np.vstack([imfs, np.zeros((C - 1 - len(imfs), L)), res[None]])
            out[a] = comp
    return out


days = np.arange(LOOK, last + 1)
t1 = time.time(); dec(days[-1]); print("one origin (9 areas)", round(time.time() - t1, 2), "s;", len(days), "origins", flush=True)
res = Parallel(n_jobs=args.jobs, batch_size=8)(delayed(dec)(d) for d in days)
A = np.zeros((B.D, NA, C, L), np.float32); A[days] = np.array(res)
x = B.AP[days[-1] - 7:days[-1], 0].ravel()
print("reconstruction error (last origin, area 0):", float(np.abs(A[days[-1], 0].sum(0) - x).mean()), flush=True)
np.save(os.path.join(OUT, f"decomp_{args.method}.npy"), A)
print(f"DONE {args.method} {time.time()-t0:.0f}s", flush=True)
