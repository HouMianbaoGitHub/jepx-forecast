# -*- coding: utf-8 -*-
"""目标日天气改用気象庁 MSM（Open-Meteo previous_day1，models=jma_msm）。
MSM 只有 10 m 风，且与 best_match 的尺度不同 → 每列（变量|区域）用 2022-12-05 以前的重叠期做线性校正到 best_match 尺度
（只用测试期之前的数据，ex-ante；best_match 早期缺少部分列时用 ERA5 补）。MSM 缺失的时段退回 best_match。输出 data/weather/fc_msmh_weighted.csv。"""
import os, numpy as np, pandas as pd
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "weather")
bm = pd.read_csv(os.path.join(W, "fc_day1_weighted.csv"), index_col=0, parse_dates=True)
e5 = pd.read_csv(os.path.join(W, "era5_weighted.csv"), index_col=0, parse_dates=True).reindex(bm.index)
tgt = bm.fillna(e5)                                   # 校正目标 = 实际使用的序列（best_match 预报，缺失处为 ERA5，与 xpdata 的回退一致）
ms = pd.read_csv(os.path.join(W, "fc_msm_weighted.csv"), index_col=0, parse_dates=True).reindex(bm.index)
CAL_END = pd.Timestamp("2022-12-05 23:00")
out = bm.copy(); rep = []
for c in bm.columns:
    x, y = ms[c], tgt[c]; ok = x.notna() & y.notna() & (x.index <= CAL_END)
    b, a = np.polyfit(x[ok], y[ok], 1); xc = a + b * x
    if c.startswith("shortwave"): xc = xc.clip(lower=0)
    if c.startswith("wind"): xc = xc.clip(lower=0)
    out[c] = xc.where(x.notna(), bm[c])
    after = x.notna() & y.notna() & (x.index > CAL_END)
    rep.append(dict(col=c, n_cal=int(ok.sum()), a=round(a, 3), b=round(b, 3), corr_after=round(np.corrcoef(xc[after], y[after])[0, 1], 3)))
out.round(2).to_csv(os.path.join(W, "fc_msmh_weighted.csv"))
R = pd.DataFrame(rep); print(R.to_string(index=False)); print("MSM 覆盖起点", ms.dropna(how="all").index.min())
