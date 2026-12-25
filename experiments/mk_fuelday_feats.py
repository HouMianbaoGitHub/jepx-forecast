# -*- coding: utf-8 -*-
"""E104：日度燃料价格短期变化特征（JKM、TTF 期货前月收盘，Yahoo Finance 下载的 CME 数据，仅研究用）。
预测在 D−1 06:00 JST 左右发出 → 交付日 D 只用纽约日期 ≤ D−2 的收盘价。
特征（全国，(D,k)）：log 变化 7 天、14 天：JKM_7, JKM_14, TTF_7, TTF_14。
输入：data/fuel_yahoo/{JKM=F,TTF=F}.json（v8 chart API 原样）。输出：data/fuelday_feats.npz"""
import json, numpy as np, pandas as pd
from xpdata import Base
B = Base(); dates = pd.DatetimeIndex(B.dates)
def load(s):
    d = json.load(open(f"data/fuel_yahoo/{s}.json"))["chart"]["result"][0]
    t = pd.to_datetime(d["timestamp"], unit="s").tz_localize("UTC").tz_convert("America/New_York").date
    return pd.Series(d["indicators"]["quote"][0]["close"], index=pd.to_datetime(t)).dropna().groupby(level=0).last()
def asof(s, ix): return s.reindex(s.index.union(ix)).ffill().reindex(ix).values
cols, F = [], []
for k, s in [("JKM", "JKM=F"), ("TTF", "TTF=F")]:
    x = np.log(load(s)); info = dates - pd.Timedelta(days=2)
    for lag in (7, 14):
        F.append(asof(x, info) - asof(x, info - pd.Timedelta(days=lag))); cols.append(f"{k}_{lag}")
F = np.stack(F, 1).astype("float32")
np.savez_compressed("data/fuelday_feats.npz", F=F, cols=np.array(cols))
print(F.shape, "非缺失起点", dates[np.isfinite(F).all(1)][0].date(), np.nanstd(F, 0).round(3))
