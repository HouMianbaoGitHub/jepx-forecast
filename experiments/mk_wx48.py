# -*- coding: utf-8 -*-
"""天气小时值 → 30 分时段（48）：按 Open-Meteo 变量定义对齐后线性插值到时段中心（s×30 分 + 15 分）。
  瞬时值（temperature_2m、wind_speed_100m，及额外的湿度/体感温度/云量）：标签 h = h:00 时刻；
  前一小时平均（shortwave_radiation、precipitation）：标签 h 代表 (h−1, h] → 中心 h−0.5。
验证（九州、东京 2024-04〜2026-10，TSO 30 分太阳能出力 vs 日照）：相关 0.855/0.868（现行：时段 s 用第 s//2 小时）→ 0.922/0.943。
输出 data/wx48.npz：W48 (D,9,3,48) = fc_day1 [气温, 日照, 风速]；X48 (D,9,4,48) = 额外变量 [湿度, 体感, 降水, 云量]（若有）"""
import os, numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates)
tc = np.arange(48) * 0.5 + 0.25                                          # 时段中心（小时）
def to48(df, var, off):
    out = np.full((B.D, 9, 48), np.nan)
    for k, a in enumerate(AREAS):
        s = df[f"{var}|{a}"]; s = s[~s.index.duplicated()]
        hrs = (s.index - dates[0]).total_seconds().values / 3600 + off     # 连续小时轴（相对第一天 0 时）
        ok = np.isfinite(s.values); tq = (np.arange(B.D)[:, None] * 24 + tc[None]).ravel()
        v = np.interp(tq, hrs[ok], s.values[ok], left=np.nan, right=np.nan).reshape(B.D, 48)
        # 远离观测点（缺测 >1.5 小时）的插值作废
        near = np.interp(tq, hrs, np.isfinite(s.values).astype(float), left=0, right=0).reshape(B.D, 48)
        out[:, k] = np.where(near > 0.99, v, np.nan)
    return out
fc = pd.read_csv("data/weather/fc_day1_weighted.csv", index_col=0, parse_dates=True)
W48 = np.stack([to48(fc, "temperature_2m", 0), to48(fc, "shortwave_radiation", -0.5), to48(fc, "wind_speed_100m", 0)], 2)
res = dict(W48=W48.astype(np.float32))
fx = "data/weather/fc_day1_extra_weighted.csv"
if os.path.exists(fx):
    ex = pd.read_csv(fx, index_col=0, parse_dates=True)
    res["X48"] = np.stack([to48(ex, "relative_humidity_2m", 0), to48(ex, "apparent_temperature", 0), to48(ex, "precipitation", -0.5),
                           to48(ex, "cloud_cover", 0)], 2).astype(np.float32)
np.savez_compressed("data/wx48.npz", **res)
print({k: (v.shape, float(np.isfinite(v).mean().round(3))) for k, v in res.items()})
