# -*- coding: utf-8 -*-
"""Statistical / econometric benchmarks, one process per (model, fold, area). Writes parts/{fold}_{model}_a{a}[_val].npy
  arimax_slot : daily-per-slot formulation (48 daily series per area). statsforecast AutoARIMA(season_length=7) with
                exogenous regressors for the target day (day-before forecast temperature / irradiance / wind at the
                slot's hour, national irradiance, holiday flag). Fitted once on the last 3 years before the validation
                window, then applied forward (refit=False) to every validation and test day with h=1 (uses actual
                prices up to d-1).
  ets_slot    : same formulation, AutoETS(season_length=7), no exog.
  mstl        : half-hourly series, MSTL(seasons 48 and 336) + AutoETS trend/remainder, refit at every origin on the
                last 8 weeks (2688 obs), h=48. Price only (blog-style).
  tbats       : AutoTBATS(seasons 48, 336) at every origin on the last 4 weeks, h=48 (only if fast enough).
  prophet     : Prophet on the half-hourly series with regressors (temperature/irradiance/wind of the area, national
                irradiance = B.WT, holiday), daily+weekly+yearly seasonality, fitted on the 2 years before each
                30-day chunk (refit every 30 days); validation predictions from a fit ending before Fd.va.
python run_stat.py --model arimax_slot --fold 2025-12-05 --area 0 [--jobs 4]"""
import argparse, os, time, json, logging
import pandas as pd
from bench_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--fold", required=True); ap.add_argument("--area", type=int, required=True)
ap.add_argument("--jobs", type=int, default=4)
args = ap.parse_args(); MDL, a, fe = args.model, args.area, args.fold
PARTS = os.path.join(OUT, "parts"); os.makedirs(PARTS, exist_ok=True)
t0 = time.time(); B = Base(); Fd = Fold(B, fe); _, WT = fill_weather(B)
days = np.concatenate([Fd.va, Fd.test]); nv = len(Fd.va)


def finish(P_all):
    np.save(os.path.join(PARTS, f"{fe}_{MDL}_a{a}_val.npy"), P_all[:nv].astype(np.float32))
    np.save(os.path.join(PARTS, f"{fe}_{MDL}_a{a}.npy"), P_all[nv:].astype(np.float32))
    print(f"DONE {MDL} {fe} a{a} val {np.abs(P_all[:nv] - B.AP[Fd.va, a]).mean():.3f} test {np.abs(P_all[nv:] - B.AP[Fd.test, a]).mean():.3f} "
          f"{time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(PARTS, "stat_time.jsonl"), "a") as f: f.write(json.dumps(dict(fold=fe, model=MDL, area=a, sec=time.time() - t0)) + "\n")


if MDL in ("arimax_slot", "ets_slot"):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, AutoETS
    lo = Fd.va[0] - 3 * 365; hi_ = Fd.test[-1] + 1; dd = np.arange(lo, hi_)
    rows = []
    for s in range(S):
        h = s // 2
        f = pd.DataFrame({"unique_id": f"s{s:02d}", "ds": B.dates[dd], "y": B.AP[dd, a, s]})
        if MDL == "arimax_slot":
            f["temp"], f["irr"], f["wind"] = WT[dd, a, 0, h], WT[dd, a, 1, h], WT[dd, a, 2, h]
            f["nat_irr"] = WT[dd, :, 1, h].mean(1); f["hol"] = B.CAL[dd, 7]
        rows.append(f)
    df = pd.concat(rows, ignore_index=True)
    m = AutoARIMA(season_length=7) if MDL == "arimax_slot" else AutoETS(season_length=7)
    sf = StatsForecast(models=[m], freq="D", n_jobs=1)      # n_jobs>1 needs a __main__ guard on Windows; parallelism is across processes
    cv = sf.cross_validation(df=df, h=1, n_windows=len(days), step_size=1, refit=False)
    col = [c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
    P = np.zeros((len(days), S))
    for s in range(S):
        c = cv[cv.unique_id == f"s{s:02d}"].sort_values("ds"); assert len(c) == len(days)
        P[:, s] = c[col].values
    finish(P)

elif MDL in ("mstl", "tbats"):
    from statsforecast.models import MSTL, AutoETS, AutoTBATS
    y = B.AP[:, a].ravel(); ctx = (56 if MDL == "mstl" else 28) * S

    def one(d):
        hist = y[(d * S) - ctx: d * S]
        m = (MSTL(season_length=[48, 336], trend_forecaster=AutoETS(model="ZZN")) if MDL == "mstl"
             else AutoTBATS(season_length=[48, 336]))
        return m.forecast(y=hist, h=S)["mean"]

    t1 = time.time(); one(days[0]); print("one fit", round(time.time() - t1, 2), "s", flush=True)
    P = np.array([one(d) for d in days])
    finish(P)

elif MDL == "prophet":
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING); logging.getLogger("prophet").setLevel(logging.WARNING)
    hol = B.CAL[:, 7]
    def frame(dd):
        ts = B.dates[dd].repeat(S) + pd.to_timedelta(np.tile(np.arange(S) * 30, len(dd)), unit="min")
        rep = lambda x: np.repeat(x, 2, -1).ravel()
        return pd.DataFrame({"ds": ts, "y": B.AP[dd, a].ravel(), "temp": rep(WT[dd, a, 0]), "irr": rep(WT[dd, a, 1]),
                             "wind": rep(WT[dd, a, 2]), "nat_irr": rep(WT[dd, :, 1].mean(1)), "hol": np.repeat(hol[dd], S)})
    def fitpred(start, pred_days):
        m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        for r in ["temp", "irr", "wind", "nat_irr", "hol"]: m.add_regressor(r)
        m.fit(frame(np.arange(start - 730, start)))
        return m.predict(frame(pred_days).drop(columns="y"))["yhat"].values.reshape(len(pred_days), S)
    parts = [fitpred(Fd.va[0], Fd.va)]
    for i0, i1 in refit_chunks(30):
        parts.append(fitpred(Fd.test[i0], Fd.test[i0:i1]))
        print("prophet chunk", i0, f"{time.time()-t0:.0f}s", flush=True)
    finish(np.concatenate(parts))
