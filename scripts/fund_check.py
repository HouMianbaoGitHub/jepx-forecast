"""網站版の基本面モデル（jepxfc/fund.py + stage1.py + tso.py）で研究期間の末尾を再計算し，研究の出力と比べる（開発用）。
python scripts/fund_check.py --start 2026-11-25 --end 2026-12-05 --ref-fc exante_fc.parquet --ref fund_prices_exante.csv.gz
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepxfc import corr as cr, data as dt, fund as fu, stage1 as s1, tso as ts, wweather as ww  # noqa: E402
from jepxfc import models as md  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2026-11-25")
ap.add_argument("--end", default="2026-12-05")
ap.add_argument("--models", default="models/fund")
ap.add_argument("--ref-fc", default="")
ap.add_argument("--ref", default="")
ap.add_argument("--out", default="fund_check_out.csv.gz")
ap.add_argument("--use-ref-fc", action="store_true", help="LP に研究の exante_fc を入れる（第一段階以外の差を見る）")
a = ap.parse_args()
t0 = time.time()
days = pd.date_range(a.start, a.end)
dx = pd.date_range(days[0] - pd.Timedelta(days=40), days[-1])
ST = fu.load_static(os.path.join(a.models, "static.pkl"))
M, meta = s1.load(a.models)
print("stage1 models", len(M), meta["last_train"], flush=True)


def to_arr(df):
    return dt.to_daily(df, dx)


Wh = to_arr(ww.history("era5", update=False))
Wt = to_arr(ww.history("fc_day1", update=False))
CAL = md.calendar(dx, dt.load_holidays())
tso, info = ts.fetch_all(dx[0], dx[-1])
print("TSO", info, f"{time.time() - t0:.0f}s", flush=True)
Y = s1.tso_hourly(tso, dx)
ev = fu.hjks_event_table(cr.hjks_events())
fuel = fu.fuel_monthly("cache/fund", tries=1)
mc = fu.marginal_cost(ST, fuel, days)
print("inputs ready", f"{time.time() - t0:.0f}s", flush=True)
FC, OUT = [], []
for day in days:
    d = dx.get_loc(day)
    pred = s1.predict(M, Wh, Wt, Y, CAL, d, meta)
    try:
        occ = cr.occto_d2(day)[:, :, 2]
    except Exception as e:  # noqa: BLE001
        print("occto", day.date(), e)
        occ = None
    fc = s1.exante_fc(pred, day, occ)
    FC.append(fc)
    if a.use_ref_fc:
        rf_ = pd.read_parquet(a.ref_fc)
        fc = rf_[rf_.date == day][["date", "slot", "area", "demand", "solar_av", "wind_av"]]
    I = fu.build_day(ST, day, fc, tso, ev, mc)
    r = fu.solve_day(ST, day, I)
    OUT.append(r)
    print(day.date(), "solved" if r is not None else "FAILED", f"{time.time() - t0:.0f}s", flush=True)
FC = pd.concat(FC)
R = pd.concat([r for r in OUT if r is not None])
R.to_csv(a.out, index=False, float_format="%.4f")
k = ["date", "slot", "area"]
if a.ref_fc:
    rf = pd.read_parquet(a.ref_fc)
    m = FC.merge(rf, on=k, suffixes=("", "_r"))
    print("\n== stage-1 / exante_fc vs research (MAE MW, mean research)")
    for c in ["demand_s1", "demand_occto", "demand", "solar_av", "wind_av"]:
        print(f"  {c:13s} MAE {np.nanmean(np.abs(m[c] - m[c + '_r'])):8.1f}  mean {np.nanmean(m[c + '_r']):8.1f}")
if a.ref:
    rr = pd.read_csv(a.ref, parse_dates=["date"])
    m = R.merge(rr, on=k, suffixes=("", "_r"))
    print(f"\n== fundamental features vs research ({len(m)} rows)")
    for c in fu.FUV:
        x, y = m[c], m[c + "_r"]
        print(f"  {c:13s} MAE {np.nanmean(np.abs(x - y)):9.3f}  mean_r {np.nanmean(y):9.3f}  corr {np.corrcoef(x, y)[0, 1]:.4f}")
    print(m.groupby("area").apply(lambda g: np.mean(np.abs(g.price_fund - g.price_fund_r))).round(3).to_dict())
print(f"total {time.time() - t0:.0f}s")
