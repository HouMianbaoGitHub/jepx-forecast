# -*- coding: utf-8 -*-
"""逐时段需求预测的近似（2024-03 起）：OCCTO 翌々日 9 区合计的日峰值 / 日最低需求预测 × 上周同日实际需求曲线（TSO，已知）的归一化形状。
proxy_s = min_fc + (peak_fc − min_fc) × (act_{D−7,s} − min_{D−7}) / (max_{D−7} − min_{D−7})
在 2025-04 起与真实逐时段预测比较（水平与日变化 Δ 的 R²）。输出 data/occto_slot_fc.csv.gz：真实逐时段优先，缺失处用近似。
python occto_proxy.py"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
pk = pd.read_csv("data/occto/area_peak_forecast_D-2.csv.gz"); pk = pk[pk.area == "9-area total"].copy(); pk["date"] = pd.to_datetime(pk.date)
pk = pk.drop_duplicates("date", keep="last").set_index("date")
oc = pd.read_csv("data/occto/reserve_margin.csv.gz", usecols=["datetime", "area", "vintage", "demand_forecast_MW"])
oc = oc[oc.vintage.str.startswith("D-2") & oc.area.isin(AREAS)]; oc["datetime"] = pd.to_datetime(oc.datetime)
fc = oc.groupby("datetime").demand_forecast_MW.sum()
rows = []
for d in pk.index:
    if d not in pos: continue
    i = pos[d]; a7 = np.repeat(np.nansum(B.F[i - 7, :, 0, :], 0), 2)
    if np.isnan(a7).any() or a7.max() == a7.min(): continue
    sh = (a7 - a7.min()) / (a7.max() - a7.min()); mn, mx = pk.loc[d, "min_demand_forecast_MW"], pk.loc[d, "peak_demand_forecast_MW"]
    if np.isnan(mn) or np.isnan(mx): continue
    pr = mn + (mx - mn) * sh
    real = fc.reindex(pd.date_range(d, periods=48, freq="30min")).values
    for s in range(48): rows.append((pd.Timestamp(d) + pd.Timedelta(minutes=30 * s), pr[s], real[s]))
x = pd.DataFrame(rows, columns=["datetime", "proxy", "real"]).set_index("datetime")
ok = x.real.notna()
print(f"近似样本 {len(x)}，与真实逐时段重叠 {ok.sum()}")
r = x[ok]; print(f"水平：MAPE {100*np.mean(np.abs(r.proxy-r.real)/r.real):.2f}%  R² {1-np.var(r.proxy-r.real)/np.var(r.real):.3f}")
dx = x.proxy - x.proxy.shift(48); dr = x.real - x.real.shift(48); m = dr.notna() & dx.notna()
print(f"日变化 Δ（同时段）：相关 {np.corrcoef(dx[m], dr[m])[0,1]:.3f}  R² {1-np.var(dx[m]-dr[m])/np.var(dr[m]):.3f}")
out = x.real.where(x.real.notna(), x.proxy).rename("demand_fc_MW"); out.to_csv("data/occto_slot_fc.csv.gz")
print("输出", out.index.min(), "〜", out.index.max(), "真实占比 %.2f" % x.real.notna().mean())
