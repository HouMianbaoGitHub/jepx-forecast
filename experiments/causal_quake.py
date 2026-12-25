# -*- coding: utf-8 -*-
"""E79 2022-03-16 福岛县冲地震（M7.4）：火电供给冲击的自然实验（东北、东京约 6.4 GW，部分机组停到 5–11 月）。
地震对需求、电网也有直接影响（不满足工具变量的排他性），因此按“供给冲击案例”处理：
  结果 = 东侧（东京、东北平均）− 西侧（中部、北陆、关西平均）的时段带价差（剔除全国共同冲击：2022 年燃料价格暴涨），
  再对 东西差的 需求 / 光伏 / 风 + 月 + 星期 做 OLS（只用事件窗口以外的数据估计）取残差。
剂量：地震导致的东侧离线容量 off(t)（HJKS，原因含“地震”，2022-03-16 起，按每台机组的恢复日）。
估计（预先登记）：
  (a) 事件时间：残差价差按周平均，−4〜+30 周；
  (b) 剂量反应：2022-03-17〜2022-12-31 内 残差 ~ off(t)（GW），HAC（滞后 7）；
  (c) 安慰剂：把同一 off(t) 路径放到其他年份的同一日历日（2021、2023、2024、2025 的 3-17 起）重做 (b)，得到 4 个安慰剂系数；
      以及同年随机起点（2019-01〜2026-06，排除 2022-01〜2023-01）的 500 次置换分布 → 双侧 p。
  另：2024-01-01 能登半岛地震（北陆约 1.2 GW）：结果 = 北陆 − （中部、关西）价差，同样的 (b)(c)。
判断：(b) 系数 > 0 且置换 p < 0.05 → 支持“供给减少使本区相对价格上升”。单一事件，只作案例证据。
python causal_quake.py"""
import numpy as np, pandas as pd, statsmodels.api as sm
from xpdata import Base, AREAS
import os
rng = np.random.default_rng(0)
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
BANDS = {"day": range(20, 30), "eve": range(34, 42), "night": range(0, 10)}
DD = pd.date_range("2019-01-01", "2026-11-30")
def area_df(ar):
    t = pd.read_csv(os.path.join("data", "tso", f"{ar}.csv.gz")); t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
    t = t[(t.datetime >= DD[0]) & (t.datetime < DD[-1] + pd.Timedelta(days=1))].set_index("datetime"); z = lambda c: t[c].fillna(0.0) / 1000
    x = pd.DataFrame({"pv": z("solar") + z("solar_curtailed"), "wd": z("wind") + z("wind_curtailed"), "dem": z("demand")}).resample("30min").ffill()
    x["d"] = x.index.normalize(); x["s"] = x.index.hour * 2 + x.index.minute // 30; return x[x.d.isin(pos)]
TS = {ar: area_df(ar) for ar in AREAS}
def band_frame(group, bn):
    ss = list(BANDS[bn]); out = []
    for ar in group:
        x = TS[ar]; g = x[x.s.isin(ss)].groupby("d")[["pv", "wd", "dem"]].mean().reindex(DD)
        ix = [pos.get(d) for d in DD]; ok = np.array([i is not None for i in ix])
        p = np.full(len(DD), np.nan); p[ok] = B.AP[np.array([i for i in ix if i is not None])][:, AREAS.index(ar), ss].mean(1); g["p"] = p; out.append(g)
    return sum(out) / len(out)
e = pd.read_csv("data/hjks_units/outage_events.csv.gz", parse_dates=["start_dt"]); e["end"] = pd.to_datetime(e.effective_end_date)
q = e[e.cause_jp.fillna("").str.contains("地震|津波")]
def off_path(day, areas):
    k = q[(q.start_dt.dt.normalize() == pd.Timestamp(day)) & q.area.isin(areas)]; o = pd.Series(0.0, index=DD)
    for r in k.itertuples(): o[r.start_dt.normalize(): r.end] += r.reduction_MW / 1000
    return o
def run(name, day, east, west, win_end):
    off = off_path(day, east); d0 = pd.Timestamp(day); print(f"\n=== {name}：离线峰值 {off.max():.2f} GW；{(off > 0).sum()} 天有离线")
    rows = []
    for bn in BANDS:
        E, W_ = band_frame(east, bn), band_frame(west, bn); S = pd.DataFrame({"y": E.p - W_.p, "dd": E.dem - W_.dem, "dp": E.pv - W_.pv, "dw": E.wd - W_.wd}, index=DD).dropna()
        X = pd.concat([S[["dd", "dp", "dw"]], pd.get_dummies(S.index.month, prefix="m", drop_first=True).set_index(S.index),
                       pd.get_dummies(S.index.dayofweek, prefix="w", drop_first=True).set_index(S.index)], axis=1).astype(float); X = sm.add_constant(X)
        excl = (S.index >= d0 - pd.Timedelta(days=60)) & (S.index <= pd.Timestamp(win_end) + pd.Timedelta(days=60))
        r = S.y - sm.OLS(S.y[~excl], X[~excl]).fit().predict(X)
        def dose(path, start, end):
            m = (r.index >= start) & (r.index <= end); yy = r[m]; xx = path.reindex(yy.index).fillna(0)
            if xx.std() == 0: return np.nan
            return sm.OLS(yy, sm.add_constant(xx)).fit(cov_type="HAC", cov_kwds={"maxlags": 7}).params.iloc[1]
        win = (d0 + pd.Timedelta(days=1), pd.Timestamp(win_end))
        b = dose(off, *win); m = (r.index >= win[0]) & (r.index <= win[1])
        fit = sm.OLS(r[m], sm.add_constant(off.reindex(r[m].index))).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
        L = (win[1] - win[0]).days; path = off[win[0]:win[1]].values
        def shifted(start):
            pth = pd.Series(path, index=pd.date_range(start, periods=len(path))); return dose(pth, start, start + pd.Timedelta(days=L))
        same_cal = [shifted(win[0].replace(year=y)) for y in (2021, 2023, 2024, 2025) if y != d0.year]
        cand = [d for d in pd.date_range("2019-03-01", "2026-06-01") if abs((d - d0).days) > 365]
        perm = np.array([shifted(cand[i]) for i in rng.integers(len(cand), size=500)]); perm = perm[np.isfinite(perm)]
        p_perm = np.mean(np.abs(perm) >= abs(b))
        wk = r[(r.index >= d0 - pd.Timedelta(weeks=4)) & (r.index < d0 + pd.Timedelta(weeks=30))]
        wkm = wk.groupby((wk.index - d0).days // 7).mean()
        rows.append(dict(event=name, band=bn, dose_coef=round(b, 3), hac_se=round(fit.bse.iloc[1], 3), perm_p=round(p_perm, 3), perm_sd=round(perm.std(), 3),
                         same_calendar=" ".join(f"{v:+.2f}" for v in same_cal),
                         pre4w=round(wk[wk.index < d0].mean(), 2), wk0_2=round(wkm.loc[0:2].mean(), 2), wk3_8=round(wkm.loc[3:8].mean(), 2), wk9_30=round(wkm.loc[9:29].mean(), 2)))
    out = pd.DataFrame(rows); print(out.to_string(index=False)); return out
A = run("2022-03-16 福岛县冲", "2022-03-16", ["Tokyo", "Tohoku"], ["Chubu", "Hokuriku", "Kansai"], "2022-12-31")
Bq = run("2024-01-01 能登", "2024-01-01", ["Hokuriku"], ["Chubu", "Kansai"], "2024-07-31")
pd.concat([A, Bq]).to_csv("runs/causal_quake.csv", index=False)
