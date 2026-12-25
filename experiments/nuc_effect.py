# -*- coding: utf-8 -*-
"""核电出力对弃光弃风、地板价频率、区域电价的影响（事后描述性回归，2023-04〜2026-11，TSO 实绩 + JEPX 区域价）。
日 × 区域 × 时段带（白天 10–15 时 / 傍晚 17–21 时 / 夜间 0–5 时）：
  y ~ 核电(GW) + 光伏可用(GW) + 风电可用(GW) + 需求(GW) + 连系线(GW) + 月 FE + 星期 FE + 年 FE（区域内）
y：抑制量（光伏+风电，GW）、地板价（≤0.01円）比例、区域价均值。系数 = 核电多 1 GW 时 y 的变化。HAC(7) 标准误。"""
import numpy as np, pandas as pd, statsmodels.api as sm, os
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
BANDS = {"白天10-15": range(20, 30), "傍晚17-21": range(34, 42), "夜间0-5": range(0, 10)}
rows = []
for a, ar in enumerate(AREAS):
    t = pd.read_csv(os.path.join("data", "tso", f"{ar}.csv.gz")); t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
    t = t[t.datetime >= "2023-04-01"].set_index("datetime"); z = lambda c: t[c].fillna(0.0) / 1000
    x = pd.DataFrame({"nuc": z("nuclear"), "pv": z("solar") + z("solar_curtailed"), "wd": z("wind") + z("wind_curtailed"),
                      "dem": z("demand"), "ic": z("interconnector"), "curt": z("solar_curtailed") + z("wind_curtailed")})
    x = x.resample("30min").ffill()                                          # 旧文件为每小时 → 展开到时段
    x["d"] = x.index.normalize(); x["s"] = x.index.hour * 2 + x.index.minute // 30
    x = x[x.d.isin(pos)]
    x["p"] = B.AP[x.d.map(pos).values, a, x.s.values]
    for bn, ss in BANDS.items():
        g = x[x.s.isin(ss)].groupby("d").agg(nuc=("nuc", "mean"), pv=("pv", "mean"), wd=("wd", "mean"), dem=("dem", "mean"), ic=("ic", "mean"),
                                             curt=("curt", "mean"), p=("p", "mean"), floor=("p", lambda v: (v <= 0.011).mean()))
        g["a"] = ar; g["band"] = bn; rows.append(g.reset_index())
R = pd.concat(rows); R = R[R.d < "2026-12-01"]
out = []
for ar in AREAS:
    for bn in BANDS:
        r = R[(R.a == ar) & (R.band == bn)].dropna()
        if r.nuc.std() < 0.05:                                              # 没有核电或几乎不变
            continue
        X = pd.concat([r[["nuc", "pv", "wd", "dem", "ic"]], pd.get_dummies(r.d.dt.month, prefix="m", drop_first=True),
                       pd.get_dummies(r.d.dt.dayofweek, prefix="w", drop_first=True), pd.get_dummies(r.d.dt.year, prefix="y", drop_first=True)], axis=1).astype(float)
        X = sm.add_constant(X)
        res = {}
        for y in ("curt", "floor", "p"):
            m = sm.OLS(r[y].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
            res[y] = (m.params["nuc"], m.pvalues["nuc"])
        out.append(dict(区域=ar, 时段=bn, 核电均值GW=r.nuc.mean(), 核电范围GW=f"{r.nuc.quantile(.05):.1f}–{r.nuc.quantile(.95):.1f}",
                        抑制_每GW=res["curt"][0], p抑制=res["curt"][1], 地板比例_每GW=res["floor"][0], p地板=res["floor"][1],
                        电价_每GW=res["p"][0], p电价=res["p"][1], 平均电价=r.p.mean(), n=len(r)))
O = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(O.round(3).to_string(index=False))
