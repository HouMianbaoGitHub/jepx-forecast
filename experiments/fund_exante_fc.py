# -*- coding: utf-8 -*-
"""Day-ahead load / solar / wind panel for the ex-ante fundamental model (research/fund/scripts/04x_model_exante.py).

Stage-1 out-of-sample forecasts (stage1.py, one XGBoost per fold, trained only on data before the fold's test year):
  fold 2024-12-05, 2025-12-05: tag weighted_era5 (target-day weather = ERA5 reanalysis: no forecast archive before 2025-11
                               -> these training-period forecasts are better than a real day-ahead forecast; flagged)
  fold 2026-12-05:             tag weighted_fc   (target-day weather = previous-day weather forecast; truly ex ante)
Demand = mean(stage-1, OCCTO 翌々日 (D-2) area demand forecast) where the OCCTO forecast exists (2025-04-01 on), else stage-1.
Hourly stage-1 values are repeated on both half-hour slots.
Output: research/fund/out/exante_fc.parquet  (date, slot 1..48, area, demand, solar_av, wind_av, demand_s1, demand_occto)
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
SRC = [("2024-12-05", "weighted_era5"), ("2025-12-05", "weighted_era5"), ("2026-12-05", "weighted_fc")]
fr = []
for fold, tag in SRC:
    z = np.load(os.path.join(HERE, "out_stage1", f"{fold}_{tag}.npz"))
    p = z["pred"]                                            # (365, 9, 3, 24)
    days = pd.date_range(end=fold, periods=p.shape[0])
    p48 = np.repeat(p, 2, axis=-1)                           # (365, 9, 3, 48)
    D, A, K, S = p48.shape
    ii, aa, ss = np.meshgrid(np.arange(D), np.arange(A), np.arange(S), indexing="ij")
    fr.append(pd.DataFrame({"date": days[ii.ravel()], "area": np.array(AREAS)[aa.ravel()], "slot": ss.ravel() + 1,
                            "demand_s1": p48[:, :, 0].ravel(), "solar_av": p48[:, :, 1].ravel(),
                            "wind_av": p48[:, :, 2].ravel(), "src": tag}))
F = pd.concat(fr, ignore_index=True)
r = pd.read_csv(os.path.join(HERE, "data", "occto", "reserve_margin.csv.gz"), usecols=["datetime", "area", "vintage", "demand_forecast_MW"])
r = r[r.vintage.str.startswith("D-2") & r.area.isin(AREAS)]
r["datetime"] = pd.to_datetime(r.datetime)
r["date"] = r.datetime.dt.normalize(); r["slot"] = r.datetime.dt.hour * 2 + r.datetime.dt.minute // 30 + 1
O = r.groupby(["date", "slot", "area"]).demand_forecast_MW.mean().rename("demand_occto").reset_index()
F = F.merge(O, on=["date", "slot", "area"], how="left")
F["demand"] = np.where(F.demand_occto.notna(), 0.5 * (F.demand_s1 + F.demand_occto), F.demand_s1)
F["slot"] = F.slot.astype("int64"); F["date"] = pd.to_datetime(F.date).astype("datetime64[ns]")
out = os.path.join(HERE, "..", "fund", "out", "exante_fc.parquet")
F.to_parquet(out)
print(F.groupby("src").date.agg(["min", "max", "count"]), "\nOCCTO coverage", F.demand_occto.notna().mean().round(3))
