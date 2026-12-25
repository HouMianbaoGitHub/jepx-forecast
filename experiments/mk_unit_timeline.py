# -*- coding: utf-8 -*-
"""大型机组启停数据库（E48d）：由 HJKS 停机事件（outage_events.csv.gz，事后全量）构建 2021-01〜2026-12 的机组 × 日 可用容量。
核电：全部机组；火力：装机 ≥ 600 MW 的燃煤 / LNG / 石油机组。
可用 = 装机 − 当日覆盖的停机量（同一机组取最大值，封顶装机）。核电按区域合计与 TSO 核电实绩对比做一致性校验。
输出 runs/unit_timeline_nuclear.csv（机组 × 日，长表；派生数据，不含原始记录）、runs/unit_events_large.csv（大型机组的启停区间汇总）。"""
import numpy as np, pandas as pd, os
from xpdata import Base, AREAS, FVARS
e = pd.read_csv("data/hjks_units/outage_events.csv.gz", parse_dates=["start_dt", "published_est_jst"])
e = e[~e.flag_bad_start.astype(bool) & e.start_dt.notna()].copy()                # 缺开始时刻的记录（多为未定日程的出力低下）丢弃
e["s"] = e.start_dt.dt.normalize(); e["end"] = pd.to_datetime(e.effective_end_date)
DD = pd.date_range("2021-01-01", "2026-12-07")
def timeline(sub):
    out = {}
    for uk, g in sub.groupby("unit_key"):
        cap = g.installed_kW.max() / 1000.0; red = np.zeros(len(DD))
        for r in g.itertuples():
            k0 = DD.searchsorted(r.s); k1 = DD.searchsorted(r.end, side="right")
            if k1 > 0 and k0 < len(DD): red[k0:k1] = np.maximum(red[k0:k1], min(r.reduction_MW, cap))
        out[uk] = (cap, cap - red)
    return out
nuc = e[e.fuel == "nuclear"]
info = nuc.groupby("unit_key").agg(area=("area", "first"), plant=("plant_name", "first"), unit=("unit_name", "first"), MW=("installed_kW", lambda x: x.max() / 1000)).reset_index()
TL = timeline(nuc)
A = pd.DataFrame({uk: v for uk, (c, v) in TL.items()}, index=DD)
# 一致性：区域合计可用 vs TSO 核电实绩（日均）
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
NUC = np.nanmean(B.F[:, :, FVARS.index("nuclear")], -1) / 1000.0
rows = []
for ar in info.area.unique():
    a = AREAS.index(ar); keys = info.unit_key[info.area == ar]
    av = A[keys].sum(1) / 1000.0; ac = pd.Series([NUC[pos[d], a] if d in pos else np.nan for d in DD], index=DD)
    m = ac.notna()
    rows.append(dict(区域=ar, 机组数=len(keys), 装机GW=info.MW[info.area == ar].sum() / 1000, HJKS可用均值GW=av[m].mean(), TSO实绩均值GW=ac[m].mean(),
                     日相关=np.corrcoef(av[m], ac[m])[0, 1] if av[m].std() > 0 else np.nan, 平均绝对差GW=np.abs(av[m] - ac[m]).mean()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
# 运行中的机组（期间内曾可用 ≥ 一半装机的天数 > 0）
on = (A.values >= 0.5 * info.set_index("unit_key").MW.reindex(A.columns).values[None, :])
info["运行天数"] = info.unit_key.map(dict(zip(A.columns, on.sum(0))))
run = info[info.运行天数 > 0].sort_values(["area", "plant", "unit"])
print("\n期间内运行过的核电机组：", len(run), "台，合计", round(run.MW.sum() / 1000, 2), "GW")
print(run.to_string(index=False))
# 启停区间：连续运行 / 停止段
seg = []
for uk in run.unit_key:
    o = on[:, list(A.columns).index(uk)].astype(int); ch = np.flatnonzero(np.diff(o)) + 1
    st = np.r_[0, ch]; en = np.r_[ch, len(o)]
    for s0, e0 in zip(st, en):
        seg.append(dict(unit_key=uk, state="运行" if o[s0] else "停止", start=DD[s0].date(), end=(DD[e0 - 1]).date(), days=e0 - s0))
S = pd.DataFrame(seg).merge(info[["unit_key", "area", "plant", "unit", "MW"]], on="unit_key")
S.to_csv("runs/unit_segments_nuclear.csv", index=False)
W = A[run.unit_key].resample("W").mean().round(0); W.to_csv("runs/unit_timeline_nuclear_weekly.csv")
# 大型火力机组（≥600 MW）计划外停机事件 2021–2026
th = e[e.fuel.isin(["coal", "lng", "oil"]) & (e.installed_kW >= 600000) & (e.s >= "2021-01-01") & (e.category == "unplanned") & (e.reduction_MW >= 300)]
print("\n≥600MW 火力机组计划外停机（减出力 ≥300MW）事件数", len(th), "；按燃料", th.fuel.value_counts().to_dict())
th[["area", "plant_name", "unit_name", "fuel", "installed_kW", "reduction_MW", "start_dt", "effective_end_date", "published_est_jst", "lead_days_est"]].to_csv("runs/unit_events_large_thermal.csv", index=False)
