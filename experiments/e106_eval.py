# -*- coding: utf-8 -*-
"""E106 / E107 评价（预登记见 journal）：3 个 XGB 种子平均后 + bias + floor（out_fcsite），2026 折为主。python e106_eval.py"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
FE = ["2026-12-05", "2025-12-05"]; Y = {f: B.AP[span(f)] for f in FE}
def fin(n, f): return np.mean([ld_final_from_split(f"e106_{n}_x{s}", "out_fcsite")(f) for s in range(3)], 0)
ARMS = ["b0", "v27", "b1", "b2", "b3"] + ["or_" + t for t in ("allpost", "load", "fixed", "mc", "icfl", "avail")] + [k + g for k in ("on_", "no_") for g in ("price", "bal", "trade", "tail")]
P = {(n, f): fin(n, f) for n in ARMS for f in FE}
chk = np.abs(np.load("out_split/stack_2026-12-05_e106_v27_x0.npy") - np.load("out_split/stack_2026-12-05_p3nsdf_site.npy")); print("种子 0 与原 p3nsdf_site 最大差", np.nanmax(chk))
import pandas as pd
fa = pd.read_csv("../fund/out/fund_prices_x_allpost.csv.gz", usecols=["date"], parse_dates=["date"]).date.unique()
def cmp(a, b, f, keep=None):
    ea, eb = np.abs(P[a, f] - Y[f]), np.abs(P[b, f] - Y[f])
    if keep is not None: ea, eb = ea[keep], eb[keep]
    d = (ea - eb).reshape(len(ea), -1).mean(1); z, p = dm_from_diff(d, 7)[:2]
    return 100 * (ea.mean() / eb.mean() - 1), p
for f in FE:
    print("\n==", f[:4]); 
    for n in ARMS: print(f"{n:11s} {np.abs(P[n, f] - Y[f]).mean():.4f}  对 b0 {cmp(n, 'b0', f)[0]:+.2f}% p={cmp(n, 'b0', f)[1]:.3g}  对 v27 {cmp(n, 'v27', f)[0]:+.2f}% p={cmp(n, 'v27', f)[1]:.3g}")
    T = [("b1", "b0"), ("b2", "b1"), ("b3", "b2")]; ps = [cmp(a, b, f)[1] for a, b in T]; o = np.argsort(ps); h = np.empty(3); m = 0
    for r, i in enumerate(o): m = max(m, min(1, ps[i] * (3 - r))); h[i] = m
    for (a, b), p, q in zip(T, ps, h): print(f"主要 {a} 对 {b}: {cmp(a, b, f)[0]:+.2f}%  p={p:.3g}  Holm={q:.3g}")
    days = pd.DatetimeIndex(B.dates)[span(f)]; k = days.isin(fa); print(f"E107 上限（共同 {k.sum()} 天）or_allpost 对 v27: {cmp('or_allpost', 'v27', f, k)[0]:+.2f}% p={cmp('or_allpost', 'v27', f, k)[1]:.3g}")
    y = Y[f]; sl = np.broadcast_to(np.arange(48), y.shape)
    for nm, v in {">=30": y >= 30, "<=1": y <= 1, "16-21h": (sl >= 32) & (sl < 42)}.items():
        print(f"{nm:7s}", " ".join(f"{n}={np.abs(P[n, f] - y)[v].mean():.3f}" for n in ("b0", "b1", "b2", "b3", "v27", "or_allpost")))
