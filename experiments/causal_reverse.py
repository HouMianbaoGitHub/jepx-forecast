# -*- coding: utf-8 -*-
"""E76c 反向因果检验：过去的价格能否预测停机开始？
停机开始事件：核电 = 机组段 运行→停止 的开始日；火电 = unit_events_large_thermal 的 start_dt（按公布提前分计划外 ≤0.5 天 / 计划 >0.5 天）。
线性概率模型（区域 × 日，所有区域，2021-04〜2026-11）：onset_t ~ 过去价格残差（t−7..t−1 均值、t−28..t−8 均值）+ 区域 FE + 月 FE + 年 FE + 星期 FE，按周聚类。
价格残差 = 日均价对 需求/光伏/风/月/星期/年 回归的残差（同 E48b）。系数显著为负 → 低价之后更容易停机（反向因果 / 经济性停机）。
python causal_reverse.py"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
P = pd.read_csv("runs/causal_panel.csv.gz", parse_dates=["d"])
D = P.groupby(["area", "d"]).agg(p=("p", "mean"), dem=("dem", "mean"), pv=("pv", "mean"), wd=("wd", "mean")).reset_index()
D["month"] = D.d.dt.month; D["dow"] = D.d.dt.dayofweek; D["year"] = D.d.dt.year; D["week"] = (D.d - D.d.min()).dt.days // 7
D["pr"] = smf.ols("p ~ dem + pv + wd + C(month) + C(dow) + C(year) + C(area)", D).fit().resid
D = D.sort_values(["area", "d"]); g = D.groupby("area").pr
D["pr_1_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean()); D["pr_8_28"] = g.transform(lambda s: s.shift(8).rolling(21).mean())
seg = pd.read_csv("runs/unit_segments_nuclear.csv"); st = seg[(seg.state == "停止") & (seg.start > "2021-01-01")]
ev = pd.read_csv("runs/unit_events_large_thermal.csv", parse_dates=["start_dt"]); ev["d"] = ev.start_dt.dt.normalize()
on = {"nuc_stop": st.assign(d=pd.to_datetime(st.start))[["area", "d"]],
      "th_unpl": ev[ev.lead_days_est <= 0.5][["area", "d"]], "th_plan": ev[ev.lead_days_est > 0.5][["area", "d"]]}
for k, e in on.items():
    D[k] = D.set_index(["area", "d"]).index.isin(pd.MultiIndex.from_frame(e.drop_duplicates())).astype(float)
for k in on:
    sub = D.dropna(subset=["pr_1_7", "pr_8_28"])
    if k == "nuc_stop": sub = sub[sub.area.isin(["Kansai", "Kyushu", "Shikoku", "Chugoku", "Tohoku", "Tokyo"])]
    m = smf.ols(f"{k} ~ pr_1_7 + pr_8_28 + C(area) + C(month) + C(year) + C(dow)", sub).fit(cov_type="cluster", cov_kwds={"groups": sub.week})
    base = sub[k].mean()
    print(f"{k:9s} 事件 {int(sub[k].sum()):4d}  基准概率 {base:.4f} | 每 +1 円 过去 1–7 天价格残差: {m.params['pr_1_7']:+.5f} (p={m.pvalues['pr_1_7']:.3f}, 相对 {m.params['pr_1_7'] / base * 100:+.1f}%)"
          f" | 8–28 天: {m.params['pr_8_28']:+.5f} (p={m.pvalues['pr_8_28']:.3f})")
