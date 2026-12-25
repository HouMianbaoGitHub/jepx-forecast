# -*- coding: utf-8 -*-
"""买方报价量的日间变化能否由事前信息解释（2025-04 起）。
ΔB_ref = 买曲线在参考价位（8/12/20 円）处的累计量（D 交割）− 同一时段（D−1 交割），MW。
解释变量：ΔOCCTO = OCCTO 翌々日需求预测（9 区，D）− 同一 vintage 的（D−1）；同时段。
另：买曲线在“昨日出清价”处的量 vs 今日出清量（衡量曲线是平移还是变形）。
python buy_shift_test.py"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
oc = pd.read_csv("data/occto/reserve_margin.csv.gz", usecols=["datetime", "area", "vintage", "demand_forecast_MW"])
oc = oc[oc.vintage.str.startswith("D-2") & oc.area.isin(AREAS)]; oc["datetime"] = pd.to_datetime(oc.datetime)
fc = oc.groupby("datetime").demand_forecast_MW.sum()
z = np.load("data/jepx_bidcurves_grid.npz"); g = z["grid"]; zd = pd.to_datetime(z["dates"].astype(str)); zi = {d: k for k, d in enumerate(zd)}
buy = z["buy"]; sell = z["sell"]
rows = []
for d in zd:
    if d < pd.Timestamp("2025-04-03") or d - pd.Timedelta(days=1) not in zi: continue
    a, b = zi[d], zi[d - pd.Timedelta(days=1)]
    f1 = fc.reindex(pd.date_range(d, periods=48, freq="30min")).values; f0 = fc.reindex(pd.date_range(d - pd.Timedelta(days=1), periods=48, freq="30min")).values
    if np.isnan(f1).any() or np.isnan(f0).any(): continue
    i = pos[d]
    for s in range(48):
        r = dict(date=d, slot=s, dow=d.dayofweek, dOC=f1[s] - f0[s], OC=f1[s], sp=B.SP[i, s], sp0=B.SP[i - 1, s])
        for p in (8, 12, 20):
            r[f"dB{p}"] = np.interp(p, g, buy[a, s]) - np.interp(p, g, buy[b, s]); r[f"dS{p}"] = np.interp(p, g, sell[a, s]) - np.interp(p, g, sell[b, s])
        rows.append(r)
d = pd.DataFrame(rows); print("样本", len(d), d.date.min().date(), "〜", d.date.max().date())
for p in (8, 12, 20):
    c = np.corrcoef(d.dOC, d[f"dB{p}"])[0, 1]; k = np.polyfit(d.dOC, d[f"dB{p}"], 1)
    print(f"{p:>2} 円：ΔB 标准差 {d[f'dB{p}'].std():6.0f} MW；与 ΔOCCTO 相关 {c:.3f}（R² {c*c:.3f}），斜率 {k[0]:.2f}；ΔS 标准差 {d[f'dS{p}'].std():6.0f}，与 ΔOCCTO 相关 {np.corrcoef(d.dOC, d[f'dS{p}'])[0,1]:.3f}")
# 加入星期效应（周一、周六、周日的跳变）
import numpy.linalg as L
X = np.column_stack([d.dOC, pd.get_dummies(d.dow).values.astype(float), pd.get_dummies(d.dow.shift(0).astype(str) + "_" + (d.slot // 6).astype(str)).values.astype(float)])
for p in (8, 12, 20):
    y = d[f"dB{p}"].values; beta, *_ = L.lstsq(X, y, rcond=None); r2 = 1 - np.var(y - X @ beta) / np.var(y)
    print(f"{p:>2} 円：ΔOCCTO + 星期×时段块 的 R² {r2:.3f}（样本内）")
d.to_parquet("out_final/buy_shift.parquet")
