# -*- coding: utf-8 -*-
"""Evaluate fundamental / hybrid / Transformer forecasts on the fold 2026-12-05 test year (2025-12-06..2026-12-05).
python eval_hybrid.py --fund exante --expost final_full [--extra name1,name2]
Metrics: MAE, rMAE vs d-1 persistence, floor-slot MAE (actual <= 0.01), high-slot MAE (actual >= 1.5 x daily area mean),
monthly MAE, Diebold-Mariano test vs the Transformer (daily mean absolute-error differential, HLN-corrected, two-sided).
"""
import argparse, glob, os
import numpy as np, pandas as pd
from scipy import stats
from xpdata import Base, AREAS

ap = argparse.ArgumentParser(); ap.add_argument("--fund", default="exante"); ap.add_argument("--expost", default="final_full")
ap.add_argument("--extra_fund", default="", help="more fundamental tags to show raw (comma)")
ap.add_argument("--out", default="")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "out_hybrid"); FUNDD = os.path.join(HERE, "..", "fund", "out")
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
TS, TE = pd.Timestamp("2025-12-06"), pd.Timestamp("2026-12-05")
ti = np.arange(pos[TS], pos[TE] + 1); Y = B.AP[ti]; days = dates[ti]


def fund_arr(tag):
    f = pd.read_csv(os.path.join(FUNDD, f"fund_prices_{tag}.csv.gz"), usecols=["date", "slot", "area", "price_fund"], parse_dates=["date"])
    f = f[(f.date >= TS) & (f.date <= TE)]
    x = np.full((365, 9, 48), np.nan)
    x[(f.date - TS).dt.days.values, f.area.map({a: i for i, a in enumerate(AREAS)}).values, f.slot.values - 1] = f.price_fund.values
    return x


M = {}
M["Persistence d-1"] = B.AP[ti - 1]
M["TF (out_fc base, fc weather)"] = np.mean([np.load(f) for f in sorted(glob.glob(os.path.join(HERE, "out_fc", "2026-12-05_base_s*.npy")))], 0)
for cfg, lab in [("base_r30", "TF r30 (out_fc, fc weather)"), ("base_q", "TF q-median (out_fc, fc weather)"),
                 ("base_fuel", "TF base_fuel (out_fc, fc weather)"), ("lag_hjks_fuel", "TF lag_hjks_fuel (out_fc, fc weather)")]:
    fs = sorted(glob.glob(os.path.join(HERE, "out_fc", f"2026-12-05_{cfg}_s?.npy")))
    if fs: M[lab] = np.mean([np.load(f) for f in fs], 0)
for cfg, lab in [("base_r30", "TF base_r30 [ERA5 tgt weather]"), ("base_fuel", "TF base_fuel [ERA5 tgt weather]"),
                 ("lag_hjks_fuel", "TF lag_hjks_fuel [ERA5 tgt weather]")]:
    fs = sorted(glob.glob(os.path.join(HERE, "out", f"2026-12-05_{cfg}_s*.npy")))
    if fs: M[lab] = np.mean([np.load(f) for f in fs], 0)
if args.expost: M[f"Fund ex-post ({args.expost})"] = fund_arr(args.expost)
M[f"Fund ex-ante ({args.fund})"] = fund_arr(args.fund)
for t in [x for x in args.extra_fund.split(",") if x]:
    M[f"Fund {t}"] = fund_arr(t)
for nm in ["LGBM", "LGBM+F", "M2_noF", "M2", "M2_expost", "TF+stack", "TF+stack+F", "TF+stack+F_expost"]:
    f = os.path.join(OUTD, f"{nm}_{args.fund}.npy")
    if os.path.exists(f): M[nm] = np.load(f)
f = os.path.join(OUTD, f"TF+fund_{args.fund}.npy")
if os.path.exists(f): M["TF+fund inputs (M1b)"] = np.load(f)
f = os.path.join(OUTD, f"TF+fund_r30_{args.fund}.npy")
if os.path.exists(f): M["TF r30 + fund inputs (M1b)"] = np.load(f)
if "M2" in M:
    M["avg(TF, M2)"] = 0.5 * (M["TF (out_fc base, fc weather)"] + M["M2"])
if "TF+stack" in M and "M2" in M:
    M["avg(TF+stack, M2)"] = 0.5 * (M["TF+stack"] + M["M2"])
if "TF+stack+F" in M and "M2" in M:
    M["avg(TF+stack+F, M2)"] = 0.5 * (M["TF+stack+F"] + M["M2"])
ref = M["TF (out_fc base, fc weather)"]
pers = np.abs(Y - M["Persistence d-1"])
dm_ = Y.mean(2, keepdims=True)
FL = Y <= 0.011; HI = Y >= 1.5 * dm_
mo = days.to_period("M")


def dm(e1, e2):
    d = np.nanmean(e1, (1, 2)) - np.nanmean(e2, (1, 2)); d = d[~np.isnan(d)]; T = len(d)
    s = d.mean() / np.sqrt(d.var(ddof=1) / T) * np.sqrt((T - 1) / T)   # HLN, h = 1
    return 2 * (1 - stats.t.cdf(abs(s), T - 1)), s


common = np.all([~np.isnan(P).any((1, 2)) for nm, P in M.items()], 0)      # days where every model has a forecast
print("common days:", int(common.sum()), "missing:", [str(d.date()) for d in days[~common]])
rows, mrows = [], {}
eref = np.abs(Y - ref)
eref2 = np.abs(Y - M["TF r30 (out_fc, fc weather)"]) if "TF r30 (out_fc, fc weather)" in M else None
for nm, P in M.items():
    e = np.abs(Y - P); ok = ~np.isnan(e)
    p, s = dm(e, eref) if nm != "TF (out_fc base, fc weather)" else (np.nan, np.nan)
    p2, s2 = dm(e, eref2) if eref2 is not None and nm != "TF r30 (out_fc, fc weather)" else (np.nan, np.nan)
    rows.append({"model": nm, "n_missing": int((~ok).sum()), "MAE": np.nanmean(e), "rMAE": np.nanmean(e) / pers[ok].mean(),
                 "MAE_common": np.nanmean(e[common]), "floor_MAE": np.nanmean(e[FL]), "high_MAE": np.nanmean(e[HI]), "bias": np.nanmean(P - Y),
                 "DM_stat_vs_TF": s, "DM_p_vs_TF": p, "DM_stat_vs_TFr30": s2, "DM_p_vs_TFr30": p2})
    mrows[nm] = pd.Series([np.nanmean(e[mo == m]) for m in mo.unique()], index=[str(m) for m in mo.unique()])
R = pd.DataFrame(rows).set_index("model"); MM = pd.DataFrame(mrows).T
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"test {TS.date()}..{TE.date()}  floor slots {FL.mean():.3%}  high slots {HI.mean():.3%}")
print(R.round(3).to_string())
print("\nmonthly MAE"); print(MM.round(2).to_string())
tag = args.out or args.fund
R.to_csv(os.path.join(OUTD, f"metrics_{tag}.csv")); MM.to_csv(os.path.join(OUTD, f"monthly_{tag}.csv"))
# pairwise DM among the key models
key = [k for k in ["TF+stack", "TF+stack+F", "M2", "LGBM", "LGBM+F", "avg(TF, M2)", "avg(TF+stack, M2)", "avg(TF+stack+F, M2)"] if k in M]
print("\nDM p (row better/worse than column; stat<0 = row better)")
tab = pd.DataFrame(index=key, columns=key, dtype=object)
for a in key:
    for b in key:
        if a != b:
            p, s = dm(np.abs(Y - M[a]), np.abs(Y - M[b])); tab.loc[a, b] = f"{s:+.2f} ({p:.3f})"
print(tab.to_string())
