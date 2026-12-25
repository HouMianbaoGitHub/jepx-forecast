# -*- coding: utf-8 -*-
"""E78 突发核电停机（设备故障）的事件研究，利用日前市场报价截止时刻（D−1 10:00）。
事件（规则，预先登记）：HJKS 核电停止记录，2021-04〜2026-11，停止类型为“设備故障”或原因含 故障 / 不具合 / トリップ，
  且停机前一日该机组在运行（E48d 时间线可用 ≥ 一半装机）。
识别：停机发生在电价出清之后的那些交割日，价格已经确定，不可能受影响（“已出清日”）；
  第一个受影响的交割日 D1 = 公布时刻 τ 之后第一次报价截止对应的交割日（τ 在 10:00 前 → τ 当日 + 1，否则 + 2）。
  反向因果（低价 → 停机）在这里基本不成立：设备故障不是运营商选择的时点。
结果：区域时段带价格残差（对 需求 / 光伏 / 风 / 月 / 星期 / 年 的 OLS 残差，同 E48b），本区与邻区。
效应：post = [D1, D1+6]（与停机期取交集）的残差均值 − pre = [D0−7, D0−1] 的均值，除以停机容量（GW）。
  另报 “已出清日” [D0, D1−1] 的同样差值（应约为 0）。
推断：同区随机日期安慰剂（排除任何核电停机前后 ±15 天，2000 次），对“事件按容量加权平均”的效应算双侧 p。
判断：night 或 day 的本区效应 p < 0.05 且符号为正（停机 → 涨价）→ 支持因果效应；样本很小，只作案例证据。
python causal_trip.py"""
import numpy as np, pandas as pd, statsmodels.api as sm
rng = np.random.default_rng(0)
P = pd.read_csv("runs/causal_panel.csv.gz", parse_dates=["d"])
NB = {"Hokkaido": ["Tohoku"], "Tohoku": ["Hokkaido", "Tokyo"], "Tokyo": ["Tohoku", "Chubu"], "Chubu": ["Tokyo", "Hokuriku", "Kansai"], "Hokuriku": ["Chubu", "Kansai"],
      "Kansai": ["Chubu", "Hokuriku", "Chugoku", "Shikoku"], "Chugoku": ["Kansai", "Shikoku", "Kyushu"], "Shikoku": ["Kansai", "Chugoku"], "Kyushu": ["Chugoku"]}
R = {}
for (ar, bn), g in P.groupby(["area", "band"]):
    g = g.sort_values("d").set_index("d")
    X = pd.concat([g[["dem", "pv", "wd"]], pd.get_dummies(g.month, prefix="m", drop_first=True), pd.get_dummies(g.dow, prefix="w", drop_first=True),
                   pd.get_dummies(g.year, prefix="y", drop_first=True)], axis=1).astype(float)
    R[(ar, bn)] = g.p - sm.OLS(g.p, sm.add_constant(X)).fit().predict(sm.add_constant(X))
e = pd.read_csv("data/hjks_units/outage_events.csv.gz", parse_dates=["start_dt", "published_est_jst"])
seg = pd.read_csv("runs/unit_segments_nuclear.csv", parse_dates=["start", "end"])
n = e[(e.fuel == "nuclear") & (e.is_derate == False) & (e.start_dt >= "2021-04-01") & (e.start_dt < "2026-12-01")]
ev = n[(n.outage_type_jp == "停止・設備故障") | n.cause_jp.fillna("").str.contains("故障|不具合|トリップ")].copy()
def running_before(r):
    s = seg[(seg.unit_key == r.unit_key) & (seg.state == "运行")]; d = r.start_dt.normalize() - pd.Timedelta(days=1)
    return ((s.start <= d) & (s.end >= d)).any()
ev = ev[ev.apply(running_before, axis=1)].drop_duplicates(["unit_key", "start_date"]).sort_values("start_dt")
ev["tau"] = ev[["start_dt", "published_est_jst"]].max(axis=1)          # 市场知道的时刻：公布（早于开始时取开始）
ev["D0"] = ev.start_dt.dt.normalize(); ev["D1"] = ev.tau.dt.normalize() + pd.to_timedelta(np.where(ev.tau.dt.hour < 10, 1, 2), "D")
ev["end"] = pd.to_datetime(ev.effective_end_date); ev["GW"] = ev.reduction_MW / 1000
print(ev[["area", "plant_name", "unit_name", "GW", "start_dt", "tau", "D1", "end", "cause_jp"]].to_string())
stops = pd.to_datetime(n.start_dt.dt.normalize().unique())
def eff(r, ar, D0, D1, end):
    post = r[D1: min(D1 + pd.Timedelta(days=6), end)]; pre = r[D0 - pd.Timedelta(days=7): D0 - pd.Timedelta(days=1)]; clr = r[D0: D1 - pd.Timedelta(days=1)]
    return post.mean() - pre.mean(), (clr.mean() - pre.mean()) if len(clr) else np.nan
rows = []
for bn in ("night", "day", "eve"):
    for who in ("own", "nb"):
        get = (lambda ar: R[(ar, bn)]) if who == "own" else (lambda ar: pd.concat([R[(x, bn)] for x in NB[ar]], axis=1).mean(1))
        obs, clr = [], []
        for x in ev.itertuples():
            a, c = eff(get(x.area), x.area, x.D0, x.D1, x.end); obs.append(a / x.GW); clr.append(c / x.GW)
        w = ev.GW.values; m_obs = np.average(obs, weights=w); m_clr = np.nanmean(clr)
        pl = []
        for _ in range(2000):
            v = []
            for x in ev.itertuples():
                rr = get(x.area); cand = rr.index[(rr.index > rr.index[0] + pd.Timedelta(days=10)) & (rr.index < rr.index[-1] - pd.Timedelta(days=10))]
                while True:
                    d = cand[rng.integers(len(cand))]
                    if np.min(np.abs((stops - d).days)) > 15: break
                lag = (x.D1 - x.D0).days; a, _ = eff(rr, x.area, d, d + pd.Timedelta(days=lag), d + (x.end - x.D0)); v.append(a / x.GW)
            pl.append(np.average(v, weights=w))
        pl = np.array(pl); p = np.mean(np.abs(pl) >= abs(m_obs))
        rows.append(dict(band=bn, who=who, effect_per_GW=round(m_obs, 3), placebo_sd=round(pl.std(), 3), p=round(p, 4), cleared_days=round(m_clr, 3),
                         per_event=" ".join(f"{v:+.2f}" for v in obs)))
out = pd.DataFrame(rows); print(out.to_string(index=False)); out.to_csv("runs/causal_trip.csv", index=False)
