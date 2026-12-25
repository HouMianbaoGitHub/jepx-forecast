# -*- coding: utf-8 -*-
"""Hybrids of the 9-zone merit-order (fundamental) model with ML, fold 2026-12-05 (test 2025-12-06..2026-12-05).

Fundamental outputs (research/fund/out/fund_prices_{tag}.csv.gz, 04x_model_exante.py) per day x area x slot:
  price_fund, margin (local reserve margin), marg_fuel (price-setting fuel), scarcity/sink MW, VRE curtailment,
  net import, thermal headroom, net load, binding interconnectors (count, and lines touching the area).
Models (all predictions for day d use information available at d-1 08:30; refit every --refit days, expanding window):
  LGBM          LightGBM on a LEAR-like feature set (price lags, weather forecast, calendar, fuel, HJKS known)
  LGBM+F        Method 1 for a stand-alone learner: LGBM + fundamental outputs as features
  M2            Method 2: price_fund + LightGBM(y - price_fund | LGBM features + fundamental outputs)
  TF+stack      corrected Transformer: TF (out_fc base, forecast weather, 3 seeds) + XGBoost residual layer with
                stack_curve.py features (bid curves d-1, OCCTO D-2 reserve margin, HJKS known, weather fc, calendar)
  TF+stack+F    Method 1(a): the same layer + fundamental outputs
Training window starts 2024-04-01 (first day of the fundamental panel) for every learned model.
python hybrid_fund.py --fund exante [--fund_expost final_full] [--refit 30]
Outputs: out_hybrid/{name}.npy (365, 9, 48) float32, out_hybrid/metrics_{fund}.csv, monthly, DM p-values.
"""
import argparse, os, time
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from xpdata import Base, AREAS, FUELS

ap = argparse.ArgumentParser()
ap.add_argument("--fund", default="exante"); ap.add_argument("--fund_expost", default="")
ap.add_argument("--refit", type=int, default=30); ap.add_argument("--jobs", type=int, default=12)
ap.add_argument("--models", default="LGBM,LGBM+F,M2,TF+stack,TF+stack+F")
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.join(HERE, "out_hybrid"); os.makedirs(OUTD, exist_ok=True)
FUNDD = os.path.join(HERE, "..", "fund", "out")
t00 = time.time()
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}; D = B.D
TS, TE = pd.Timestamp("2025-12-06"), pd.Timestamp("2026-12-05"); T0 = pd.Timestamp("2024-04-01")
test_i = np.arange(pos[TS], pos[TE] + 1); assert len(test_i) == 365
OFF = ((B.CAL[:, 5] + B.CAL[:, 6] + B.CAL[:, 7] + B.CAL[:, 8] + B.CAL[:, 9]) > 0).astype(float)
OFF_P = np.r_[0, OFF[:-1]]; OFF_N = np.r_[OFF[1:], 0]

# ------------------------------------------------------------------ fundamental outputs -> arrays (D, 9, 48)
LINES = ["hokkaido_honshu", "tohoku_tokyo", "tokyo_chubu", "chubu_hokuriku", "chubu_kansai", "hokuriku_kansai",
         "kansai_chugoku", "kansai_shikoku", "chugoku_shikoku", "chugoku_kyushu"]
LBUS = {"hokkaido_honshu": ("Hokkaido", "Tohoku"), "tohoku_tokyo": ("Tohoku", "Tokyo"), "tokyo_chubu": ("Tokyo", "Chubu"),
        "chubu_hokuriku": ("Chubu", "Hokuriku"), "chubu_kansai": ("Chubu", "Kansai"), "hokuriku_kansai": ("Hokuriku", "Kansai"),
        "kansai_chugoku": ("Kansai", "Chugoku"), "kansai_shikoku": ("Kansai", "Shikoku"), "chugoku_shikoku": ("Chugoku", "Shikoku"),
        "chugoku_kyushu": ("Chugoku", "Kyushu")}
FCOLS = ["price_fund", "margin", "scarcity_MW", "sink_MW", "vre_curt_MW", "marg_fuel", "net_import_MW", "headroom_MW", "netload_MW"]


def load_fund(tag):
    f = pd.read_csv(os.path.join(FUNDD, f"fund_prices_{tag}.csv.gz"), parse_dates=["date"])
    f = f[f.date.isin(pos)]
    di = f.date.map(pos).values; ai = f.area.map({a: i for i, a in enumerate(AREAS)}).values; si = f.slot.values - 1
    out = {}
    for c in FCOLS:
        if c in f:
            x = np.full((D, 9, 48), np.nan); x[di, ai, si] = f[c].values; out[c] = x
    nb = np.full((D, 9, 48), np.nan); nb[di, ai, si] = sum((f[f"bind_{l}"] != 0).astype(float) for l in LINES).values
    out["n_bind"] = nb
    adj = np.zeros(len(f))
    for l in LINES:
        b0, b1 = LBUS[l]; touch = (f.area == b0) | (f.area == b1)
        # +1: area is on the importing side of a congested line (price can separate upward), -1: exporting side
        sgn = np.where(f.area == b1, 1, -1) * f[f"bind_{l}"].values
        adj += np.where(touch, sgn, 0)
    x = np.full((D, 9, 48), np.nan); x[di, ai, si] = adj; out["bind_adj"] = x
    return out


FU = load_fund(args.fund)
FX = load_fund(args.fund_expost) if args.fund_expost else None
print(f"fund {args.fund}: days with data", int((~np.isnan(FU['price_fund']).all((1, 2))).sum()), f"{time.time()-t00:.0f}s", flush=True)

# ------------------------------------------------------------------ Transformer (forecast weather), other inputs
TF = np.full(B.AP.shape, np.nan)
for fe in ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]:
    p = np.mean([np.load(os.path.join(HERE, "out_fc", f"{fe}_base_s{s}.npy")) for s in range(3)], 0)
    i1 = pos[pd.Timestamp(fe)]; TF[i1 - p.shape[0] + 1:i1 + 1] = p
W = B._weather("fc_day1_weighted"); WE = B._weather("era5_weighted")
W = np.where(np.isnan(W), WE, W)          # training period: ERA5 where no archived forecast (before 2025-11)
C = pd.read_csv(os.path.join(HERE, "data", "jepx_bidcurves_features.csv.gz"), parse_dates=["date"])
C["head"] = C.sell_001 - C.buy_tot; C["margin"] = C.sell_tot - C.q_clear
CV = ["p_clear", "head", "margin", "slope_up", "sell_001", "buy_tot", "sell_tot", "sell_at_10", "sell_at_20", "buy_at_30"]
CUR = np.full((D, 48, len(CV)), np.nan)
Ci = C[C.date.isin(pos)]
CUR[Ci.date.map(pos).values, Ci.slot.values - 1] = Ci[CV].values
r = pd.read_csv(os.path.join(HERE, "data", "occto", "reserve_margin.csv.gz"), usecols=["datetime", "area", "reserve_margin_pct", "vintage", "supply_MW", "demand_forecast_MW"])
r = r[r.vintage.str.startswith("D-2") & r.area.isin(AREAS)]; r["datetime"] = pd.to_datetime(r.datetime)
r = r[r.datetime.dt.normalize().isin(pos)]
RM = np.full((D, 9, 48, 3), np.nan)
RM[r.datetime.dt.normalize().map(pos).values, r.area.map({a: i for i, a in enumerate(AREAS)}).values,
   (r.datetime.dt.hour * 2 + r.datetime.dt.minute // 30).values] = r[["reserve_margin_pct", "supply_MW", "demand_forecast_MW"]].values
print(f"inputs loaded {time.time()-t00:.0f}s", flush=True)

# ------------------------------------------------------------------ feature table
idx = [i for i in range(D) if T0 <= dates[i] <= TE]
h = np.arange(48) // 2
rows = []
for i in idx:
    for a in range(9):
        f = {"i": np.full(48, i), "a": np.full(48, a), "slot": np.arange(48), "y": B.AP[i, a], "tf": TF[i, a],
             "ap_l1": B.AP[i - 1, a], "ap_l2": B.AP[i - 2, a], "ap_l7": B.AP[i - 7, a], "sys_l1": B.SP[i - 1],
             "ap_l1_mean": np.full(48, B.AP[i - 1, a].mean()), "ap_l1_min": np.full(48, B.AP[i - 1, a].min()),
             "ap_l1_max": np.full(48, B.AP[i - 1, a].max()), "ap28": np.full(48, np.nanmean(B.AP[i - 28:i, a])),
             "vol_l1": B.V[i - 1], "dow": np.full(48, dates[i].dayofweek), "doy_s": np.full(48, B.CAL[i, 10]), "doy_c": np.full(48, B.CAL[i, 11]),
             "hol": np.full(48, B.CAL[i, 7]), "obon": np.full(48, B.CAL[i, 8]), "nye": np.full(48, B.CAL[i, 9]),
             "off": np.full(48, OFF[i]), "off_prev": np.full(48, OFF_P[i]), "off_next": np.full(48, OFF_N[i]),
             "T": W[i, a, 0, h], "G": W[i, a, 1, h], "V": W[i, a, 2, h], "Tmean": np.full(48, np.nanmean(W[i, a, 0])),
             "Gsum": np.nansum(W[i, :, 1, h], 1), "dGsum": np.nansum(W[i, :, 1, h] - WE[i - 1, :, 1, h], 1),
             **{f"fuel{k}": np.full(48, B.FUEL[i, k]) for k in range(B.FUEL.shape[1])},
             **{f"hj_{fu}": np.full(48, B.HJ_known[i, :, j].sum()) for j, fu in enumerate(FUELS)},
             **{f"hja_{fu}": np.full(48, B.HJ_known[i, a, j]) for j, fu in enumerate(FUELS)},
             **{f"c_{c}": CUR[i - 1, :, k] for k, c in enumerate(CV)},
             "rm": RM[i, a, :, 0], "rm_min": np.nanmin(RM[i, :, :, 0], 0) if not np.isnan(RM[i, :, :, 0]).all() else np.full(48, np.nan),
             "occ_res": np.nansum(RM[i, :, :, 1] - RM[i, :, :, 2], 0) if not np.isnan(RM[i, :, :, 1]).all() else np.full(48, np.nan)}
        for k, v in FU.items():
            f[f"F_{k}"] = v[i, a]
        f["F_dmean"] = np.full(48, np.nanmean(FU["price_fund"][i, a])); f["F_sysmean"] = np.nanmean(FU["price_fund"][i], 0)
        f["F_minmargin"] = np.nanmin(FU["margin"][i], 0)
        if FX is not None:
            for k, v in FX.items():
                f[f"X_{k}"] = v[i, a]
            f["X_dmean"] = np.full(48, np.nanmean(FX["price_fund"][i, a])); f["X_sysmean"] = np.nanmean(FX["price_fund"][i], 0)
            f["X_minmargin"] = np.nanmin(FX["margin"][i], 0)
        rows.append(pd.DataFrame(f))
X = pd.concat(rows, ignore_index=True); X["d"] = dates[X.i.values]
print(f"feature table {X.shape} {time.time()-t00:.0f}s", flush=True)
FF = [c for c in X.columns if c.startswith("F_")]; FXC = [c for c in X.columns if c.startswith("X_")]
STACK_EXTRA = [c for c in X.columns if c.startswith("c_")] + ["rm", "rm_min", "occ_res"]
BASEF = [c for c in X.columns if c not in ("i", "y", "d", "tf") and not c.startswith(("F_", "X_", "c_")) and c not in ("rm", "rm_min", "occ_res")]
SPEC = {   # name: (features, target kind, offset column)
    "LGBM": (BASEF + STACK_EXTRA, "lgb", None),
    "LGBM+F": (BASEF + STACK_EXTRA + FF, "lgb", None),
    "M2": (BASEF + STACK_EXTRA + FF, "lgb", "F_price_fund"),
    "M2_noF": (BASEF + STACK_EXTRA + ["F_price_fund"], "lgb", "F_price_fund"),
    "TF+stack": (BASEF + STACK_EXTRA + ["tf"], "xgb", "tf"),
    "TF+stack+F": (BASEF + STACK_EXTRA + ["tf"] + FF, "xgb", "tf"),
    "M2_expost": (BASEF + STACK_EXTRA + FXC, "lgb", "X_price_fund"),
    "TF+stack+F_expost": (BASEF + STACK_EXTRA + ["tf"] + FXC, "xgb", "tf"),
}
LP = dict(objective="l1", n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8,
          subsample_freq=1, colsample_bytree=0.8, n_jobs=args.jobs, verbose=-1)
XP = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
          tree_method="hist", n_jobs=args.jobs, objective="reg:absoluteerror")
te_all = (X.d >= TS) & (X.d <= TE)
PRED = {}
for name in args.models.split(","):
    feats, kind, off = SPEC[name]
    pred = pd.Series(np.nan, index=X.index); t1 = time.time()
    for t0 in pd.date_range(TS, TE, freq=f"{args.refit}D"):
        tr = (X.d < t0) & X.y.notna() & (X[off].notna() if off else True)
        te = (X.d >= t0) & (X.d < t0 + pd.Timedelta(days=args.refit)) & (X.d <= TE)
        yt = X.loc[tr, "y"] - (X.loc[tr, off] if off else 0)
        if kind == "lgb":
            m = lgb.LGBMRegressor(**LP).fit(X.loc[tr, feats], yt)
        else:
            m = xgb.XGBRegressor(**XP).fit(X.loc[tr, feats], yt)
        pred[te] = m.predict(X.loc[te, feats]) + (X.loc[te, off].values if off else 0)
    P = pred[te_all].values.reshape(365, 9, 48).astype(np.float32)
    np.save(os.path.join(OUTD, f"{name}{'' if name.endswith('expost') else ''}_{args.fund}.npy"), P); PRED[name] = P
    print(f"{name}: MAE {np.nanmean(np.abs(P - B.AP[test_i])):.3f}  ({time.time()-t1:.0f}s)", flush=True)
    if name == "LGBM+F":
        imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
        print("  top importances:", imp.head(15).round(0).to_dict())
print(f"done {time.time()-t00:.0f}s")
