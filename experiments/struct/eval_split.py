# -*- coding: utf-8 -*-
"""Evaluate split-curve models (out_split/) vs Transformer baselines and m4 (out_struct/). Seed-averaged predictions.
Area price of the seed-average = mean of seed area prices; split prob = mean of seed probs.
python struct/eval_split.py   -> out_split/summary.csv, monthly.csv, per_area.csv, split_detect.csv"""
import glob, os, re, sys
import numpy as np, pandas as pd
XP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, XP); sys.path.insert(0, os.path.join(XP, "struct"))
from xpdata import Base, Fold, AREAS
from eval_struct_dm import dm

B = Base(); OSP = os.path.join(XP, "out_split"); OS = os.path.join(XP, "out_struct")
zs = np.load(os.path.join(XP, "data", "jepx_splitcurves_grid.npz"))
pos = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(B.dates)}
NS = np.zeros((B.D, 48), int)
for j, d in enumerate(zs["dates"]):
    if int(d) in pos: NS[pos[int(d)]] = zs["nsplit"][j]


def load(fe, tag):
    for dd in (OSP, OS, os.path.join(OS, "tf")):
        fs = sorted(glob.glob(os.path.join(dd, f"{fe}_{tag}_s[0-9].npy")))
        if fs: break
    if not fs: return None
    p = np.mean([np.load(f) for f in fs], 0); r = dict(p=p, n=len(fs))
    sf = [f.replace(".npy", "_split.npz") for f in fs if os.path.exists(f.replace(".npy", "_split.npz"))]
    cf = [f.replace(".npy", "_curve.npz") for f in fs if os.path.exists(f.replace(".npy", "_curve.npz"))]
    if sf:
        z = [np.load(f) for f in sf]
        r.update(sys=np.mean([x["sys"] for x in z], 0), gp=np.mean([x["gp"] for x in z], 0), prob=np.mean([x["prob"].astype(float) for x in z], 0),
                 cd=np.sum([x["cdiag"] for x in z], 0))
    elif cf: r["sys"] = np.mean([np.load(f)["sys"] for f in cf], 0)
    return r


REF = "TF_lag_hjks_fuel"
rows, mon, per, det = [], [], [], []
for fe in ["2025-12-05", "2026-12-05"]:
    Fd = Fold(B, fe); T = Fd.test; y = B.AP[T]; ys = B.SP[T]; mae_p = np.abs(y - B.AP[T - 1]).mean()
    fl = y <= 0.011; hi = y >= 1.5 * y.mean(2, keepdims=True); months = pd.DatetimeIndex(B.dates[T]).to_period("M")
    split_true = NS[T] > 1; area_true = np.abs(y - ys[:, None]) >= 0.01
    tags = {f"TF_{t}": t for t in ["base", "base_r30", "lag_hjks_fuel"]}
    tags.update({m: m for m in ["m4", "m4_r30"]})
    tags.update({m: m for m in sorted({re.sub(r"_s\d$", "", os.path.basename(f)[11:-4]) for f in glob.glob(os.path.join(OSP, f"{fe}_*_s[0-9].npy"))})})
    P = {k: load(fe, t) for k, t in tags.items()}; P = {k: v for k, v in P.items() if v is not None}
    # derived: group clearing always (no classifier) for split models
    for k in [k for k in P if "gp" in P[k]]:
        P[f"{k}|gp_only"] = dict(p=P[k]["gp"], n=P[k]["n"], sys=P[k]["sys"])
    ref = P.get(REF)
    for k, r in P.items():
        p = r["p"]; e = np.abs(y - p); ed = e.mean((1, 2))
        o = dict(fold=fe, model=k, seeds=r["n"], MAE=e.mean(), rMAE=e.mean() / mae_p, floor=e[fl].mean(), high=e[hi].mean(),
                 sysMAE=np.abs(ys - r["sys"]).mean() if "sys" in r else np.nan, sysMAE_mean9=np.abs(ys - p.mean(1)).mean(), bias=(p - y).mean())
        if ref is not None and k != REF: o["DM"], o["DM_p"] = dm(ed, np.abs(y - ref["p"]).mean((1, 2)))
        if "base_r30" in tags and k != "TF_base_r30" and "TF_base_r30" in P: o["DM_vs_base_r30"], o["p_vs_base_r30"] = dm(ed, np.abs(y - P["TF_base_r30"]["p"]).mean((1, 2)))
        if "prob" in r:
            pr = r["prob"]; pa = pr > 0.5; ps_ = pa.any(1)                       # (n,9,48) -> slot split = any area
            tp = (ps_ & split_true).sum(); o.update(slot_prec=tp / max(ps_.sum(), 1), slot_rec=tp / max(split_true.sum(), 1), slot_acc=(ps_ == split_true).mean(),
                                                    area_prec=(pa & area_true).sum() / max(pa.sum(), 1), area_rec=(pa & area_true).sum() / max(area_true.sum(), 1),
                                                    area_acc=(pa == area_true).mean())
            if "cd" in r: o.update(grp_curve_err_GW=r["cd"][0] / r["cd"][2] * 10, grp_curve_err_dm1_GW=r["cd"][1] / r["cd"][2] * 10)
        rows.append(o)
        mon.append(dict(fold=fe, model=k, **{str(m): v for m, v in pd.Series(ed).groupby(months).mean().items()}))
        per.append(dict(fold=fe, model=k, **dict(zip(AREAS, e.mean((0, 2))))))
    # naive split detectors
    pers = NS[T - 1] > 1
    det.append(dict(fold=fe, detector="persistence d-1", prec=(pers & split_true).sum() / pers.sum(), rec=(pers & split_true).sum() / split_true.sum(), acc=(pers == split_true).mean()))
    det.append(dict(fold=fe, detector="always split", prec=split_true.mean(), rec=1.0, acc=split_true.mean()))
    print(fe, "persistence MAE", round(mae_p, 3), "split share", round(split_true.mean(), 3), "area!=sys share", round(area_true.mean(), 3))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(os.path.join(OSP, "summary.csv"), index=False)
M = pd.DataFrame(mon); print(M[M.fold == "2026-12-05"].dropna(axis=1, how="all").round(2).to_string(index=False)); M.to_csv(os.path.join(OSP, "monthly.csv"), index=False)
A = pd.DataFrame(per); print(A.round(2).to_string(index=False)); A.to_csv(os.path.join(OSP, "per_area.csv"), index=False)
Dt = pd.DataFrame(det); print(Dt.round(3).to_string(index=False)); Dt.to_csv(os.path.join(OSP, "split_detect.csv"), index=False)
