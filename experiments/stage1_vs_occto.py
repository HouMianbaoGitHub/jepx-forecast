# -*- coding: utf-8 -*-
"""第一阶段需要预测 vs OCCTO 広域予備率「翌々日」断面のエリア需要（D-2 夕方公表 → 事前に利用可能）。
同じ日・同じ時間（毎時平均）で TSO 需要実績と比較。
python stage1_vs_occto.py --fold 2026-12-05 --tags single_fc [weighted_fc]"""
import argparse, os
import numpy as np, pandas as pd
from xpdata import Base, Fold, AREAS

ap = argparse.ArgumentParser(); ap.add_argument("--fold", default="2026-12-05"); ap.add_argument("--tags", nargs="+", default=["single_fc"])
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
B = Base(); Fd = Fold(B, args.fold); days = B.dates[Fd.test]
r = pd.read_csv(os.path.join(HERE, "data", "occto", "reserve_margin.csv.gz"), usecols=["datetime", "area", "vintage", "demand_forecast_MW"])
r = r[r.vintage.str.startswith("D-2")]
r["datetime"] = pd.to_datetime(r["datetime"]); r["date"] = r.datetime.dt.normalize(); r["h"] = r.datetime.dt.hour
O = r.groupby(["date", "area", "h"]).demand_forecast_MW.mean()
occ = np.full((len(days), len(AREAS), 24), np.nan)
for i, d in enumerate(days):
    for a, ar in enumerate(AREAS):
        try: occ[i, a] = O.loc[(d, ar)].reindex(range(24)).values
        except KeyError: pass
res = {}
for tag in args.tags:
    z = np.load(os.path.join(HERE, "out_stage1", f"{args.fold}_{tag}.npz")); res[tag] = z["pred"][:, :, 0]; act = z["actual"][:, :, 0]
ok = ~np.isnan(occ).any((1, 2)) & ~np.isnan(act).any((1, 2))
print(f"比较日数 {ok.sum()}（{days[ok][0].date()} ~ {days[ok][-1].date()}），需要 nMAE%（毎時）")
rows = []
for a, ar in enumerate(AREAS):
    y = act[ok, a]; row = {"area": ar, "OCCTO_D-2": 100 * np.abs(y - occ[ok, a]).mean() / y.mean()}
    for tag, p in res.items(): row[tag] = 100 * np.abs(y - p[ok, a]).mean() / y.mean()
    rows.append(row)
R = pd.DataFrame(rows).set_index("area"); R.loc["平均"] = R.mean()
print(R.round(2).to_string())
# 两者平均
for tag, p in res.items():
    m = (p + occ) / 2; print(f"平均(OCCTO, {tag}) nMAE% = {np.mean([100*np.abs(act[ok,a]-m[ok,a]).mean()/act[ok,a].mean() for a in range(len(AREAS))]):.2f}")
