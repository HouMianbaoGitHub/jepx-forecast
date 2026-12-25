# -*- coding: utf-8 -*-
"""E77 核电工具变量（预先登记，见 journal E77）：法定定检周期推算的停机容量。
定期事业者检查的间隔受法规限制（13 个月以内），所以每次重启（并网）r_k 一旦发生，下一次定检的开始时点大体就决定了：
  预测定检窗口 = [r_k + L_u, r_k + L_u + D)，L_u = 该机组周期起点到下一次 ≥40 天停机开始的天数中位数（无则 415）；周期起点 = 首次运行或 ≥40 天停机后的重启，D = 85 天（定检停机的全体中位数）。
  Z = Σ_机组 MW × 1[t 落在预测窗口内]（GW，区域 × 日）——“按周期应当在检的容量”，只依赖上一次重启日期，不依赖当期价格。
控制长期状态：cap_ins = Σ_机组 MW × 1[t ≥ 期间内首次运行日]（已重新投运的容量）。这样 Z 只利用定检周期内的时点变化，
  不利用重启进程（与燃料价格时期混在一起的长期趋势，E76b 安慰剂失败的来源）。
另存安慰剂工具：Z 平移 ±182 天（半个周期）。
输出：runs/causal_panel_iv.csv.gz（= causal_panel + z、z_p182、z_m182、cap_ins）。python causal_iv_prep.py"""
import numpy as np, pandas as pd
s = pd.read_csv("runs/unit_segments_nuclear.csv", parse_dates=["start", "end"])
P = pd.read_csv("runs/causal_panel.csv.gz", parse_dates=["d"])
DD = pd.date_range("2020-06-01", "2027-06-30")
D_INS = 85
Z = {}; CAP = {}; info = []
for uk, g in s.groupby("unit_key"):
    g = g.sort_values("start"); ar = g.area.iloc[0]; mw = g.MW.iloc[0] / 1000
    run = g[g.state == "运行"]; stp = g[g.state == "停止"]
    # 周期起点 = 期间内首次运行，或 ≥40 天停机（定检、特重等）之后的重启；短暂停机后的重启不重置周期
    cyc = [r for r in run.start if r == run.start.min() or ((stp.end + pd.Timedelta(days=1) == r) & (stp.days >= 40)).any()]
    big = stp[stp.days >= 40].start.sort_values()
    gaps = [(big[big > r].min() - r).days for r in cyc if (big > r).any()]
    L = int(np.median(gaps)) if gaps else 415
    z = pd.Series(0.0, index=DD)
    for r in cyc:
        if r <= pd.Timestamp("2021-01-01"): continue                     # 样本开头已在运行：上一次重启日期未知，不推算
        z[r + pd.Timedelta(days=L): r + pd.Timedelta(days=L + D_INS - 1)] = mw
    c = pd.Series(0.0, index=DD); c[run.start.min():] = mw
    Z[ar] = Z.get(ar, 0) + z; CAP[ar] = CAP.get(ar, 0) + c
    info.append((g.plant.iloc[0][:6], g.unit.iloc[0][:6], ar, L, len(cyc), gaps))
print(pd.DataFrame(info, columns=["plant", "unit", "area", "L_days", "n_cyc", "gaps"]).to_string(index=False))
rows = []
for ar in P.area.unique():
    z = Z.get(ar, pd.Series(0.0, index=DD)); c = CAP.get(ar, pd.Series(0.0, index=DD))
    rows.append(pd.DataFrame({"area": ar, "d": DD, "z": z.values, "z_p182": z.shift(182).values, "z_m182": z.shift(-182).values, "cap_ins": c.values}))
P = P.merge(pd.concat(rows), on=["area", "d"], how="left")
P.to_csv("runs/causal_panel_iv.csv.gz", index=False)
k = P.area.isin(["Kansai", "Kyushu", "Shikoku", "Chugoku", "Tohoku", "Tokyo"]) & (P.band == "night")
import statsmodels.formula.api as smf
q = P[k].dropna(subset=["z"]); m = smf.ols("nuc ~ z + cap_ins + C(area) + C(month) + C(year)", q).fit(cov_type="cluster", cov_kwds={"groups": q.week})
print("first stage (OLS, FE): z coef", round(m.params["z"], 3), "t", round(m.tvalues["z"], 2), "| corr by area:", {a: round(np.corrcoef(x.z, x.nuc)[0, 1], 3) for a, x in q.groupby("area") if x.z.std() > 0})
