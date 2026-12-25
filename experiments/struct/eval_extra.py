# post-hoc: monthly system-price MAE, hybrids (structural system price + black-box area spreads), ensembles
import glob, os, sys
import numpy as np, pandas as pd
XP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, XP)
from xpdata import Base, Fold
from eval_struct_dm import dm
B = Base(); OS = os.path.join(XP, "out_struct")
def ld(fe, tag):
    fs = sorted(glob.glob(f"{OS}/{fe}_{tag}_s[0-9].npy")) or sorted(glob.glob(f"{OS}/tf/{fe}_{tag}_s[0-9].npy"))
    p = np.mean([np.load(f) for f in fs], 0)
    cf = [f.replace(".npy", "_curve.npz") for f in fs if os.path.exists(f.replace(".npy", "_curve.npz"))]
    return p, (np.mean([np.load(f)["sys"] for f in cf], 0) if cf else p.mean(1))
REFS = os.environ.get("REFS", "bb").split(",")
for fe in ["2025-12-05", "2026-12-05"]:
    Fd = Fold(B, fe); T = Fd.test; y = B.AP[T]; ys = B.SP[T]; mon = pd.DatetimeIndex(B.dates[T]).to_period("M")
    rows = {}; ms = {}
    P = {t: ld(fe, t) for t in ["base", "bb", "bbL", "m4", "m3c", "m3L", "m3nw"] + [r for r in ["lag_hjks_fuel", "base_fuel", "m4_r30", "bbc_r30", "m3cs_r30", "base_r30"] if glob.glob(f"{OS}/{fe}_{r}_s0.npy") or glob.glob(f"{OS}/tf/{fe}_{r}_s0.npy")]}
    for k, (p, sp) in P.items(): ms[f"sys_{k}"] = np.abs(sp - ys).mean(1); ms[f"biasSys_{k}"] = (sp - ys).mean(1)
    pb, sb = P["bb"]
    for k in ["m4", "m3c", "m3L"]:
        p, sp = P[k]
        P[f"hyb_{k}"] = (sp[:, None] + (pb - pb.mean(1, keepdims=True)), sp)          # structural system price + bb area spreads
        P[f"ens_{k}"] = (0.5 * (p + pb), 0.5 * (sp + sb))
    for k, (p, sp) in P.items():
        e = np.abs(p - y); r = dict(MAE=e.mean(), sysMAE=np.abs(sp - ys).mean(), floor=e[y <= 0.011].mean(), high=e[y >= 1.5 * y.mean(2, keepdims=True)].mean())
        for R in REFS:
            if R in P and R != k: r[f"DM_vs_{R}"], r[f"p_vs_{R}"] = dm(e.mean((1, 2)), np.abs(P[R][0] - y).mean((1, 2)))
        rows[k] = r; ms[f"MAE_{k}"] = e.mean((1, 2))
    print("=====", fe); print(pd.DataFrame(rows).T.round(3).to_string())
    M = pd.DataFrame(ms).groupby(mon).mean()
    print(M[[c for c in M if c.startswith("sys_") or c.startswith("biasSys_")]].round(2).to_string())
    print(M[[c for c in M if c.startswith("MAE_hyb") or c.startswith("MAE_ens") or c in ("MAE_bb", "MAE_base")]].round(2).to_string())
