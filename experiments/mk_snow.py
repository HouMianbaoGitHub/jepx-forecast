# -*- coding: utf-8 -*-
"""降雪预报特征：Open-Meteo Previous Runs（models=jma_msm，2022-07 起；best_match 在北海道到 2024 年前没有降雪，其余区域与 MSM 相同；snowfall_previous_day1，cm/h），全部天气点 → 按太阳能装机加权到 9 区域。
目标日 D 的值 = D−1 发布的预报（D−1 08:30 可得）。输出 data/weather/snow_fc_weighted.csv（列 snowfall|区域，JST 每小时）。
python mk_snow.py"""
import os, json, glob, urllib.parse, numpy as np, pandas as pd
import build_weighted_weather as bw
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"; VAR = "snowfall_previous_day1"
ids = list(bw.POINTS); os.makedirs(bw.RAW, exist_ok=True)
last = pd.Timestamp.now(tz="Asia/Tokyo").normalize().tz_localize(None)
for y in range(2022, last.year + 1):
    s, e = max(pd.Timestamp(f"{y}-01-01"), pd.Timestamp("2022-07-01")), min(pd.Timestamp(f"{y}-12-31"), last)
    for b in range(0, len(ids), bw.BATCH):
        chunk = ids[b:b + bw.BATCH]; fn = os.path.join(bw.RAW, f"snow_{y}_b{b // bw.BATCH}_{e.date()}.json")
        if os.path.exists(fn): continue
        for old in glob.glob(os.path.join(bw.RAW, f"snow_{y}_b{b // bw.BATCH}_*.json")): os.remove(old)
        q = dict(latitude=",".join(str(bw.POINTS[i][0]) for i in chunk), longitude=",".join(str(bw.POINTS[i][1]) for i in chunk),
                 start_date=str(s.date()), end_date=str(e.date()), timezone="Asia/Tokyo", hourly=VAR, models="jma_msm")
        res = json.loads(bw._get(URL + "?" + urllib.parse.urlencode(q))); res = res if isinstance(res, list) else [res]
        json.dump({"ids": chunk, "res": res}, open(fn, "w")); print("snow", y, b // bw.BATCH, "ok", flush=True)
parts = {}
for fn in sorted(glob.glob(os.path.join(bw.RAW, "snow_*.json"))):
    d = json.load(open(fn))
    for i, r in zip(d["ids"], d["res"]):
        parts.setdefault(i, []).append(pd.Series(r["hourly"][VAR], index=pd.to_datetime(r["hourly"]["time"]), dtype=float))
P = pd.DataFrame({k: pd.concat(v).sort_index() for k, v in parts.items()})[ids]
w = pd.read_csv(os.path.join(bw.WDIR, "weights.csv"), dtype={"snapshot": str}); cols = {}
for a in bw.AREAS:
    X = P.values; W = bw.weight_matrix(w, "pv", a, P.index); W = np.where(np.isnan(X), 0.0, W); den = W.sum(1)
    cols[f"snowfall|{a}"] = np.round(np.where(den > 0.5, np.nansum(np.nan_to_num(X) * W, 1) / np.where(den > 0, den, 1), np.nan), 3)
df = pd.DataFrame(cols, index=P.index); df.to_csv(os.path.join(bw.WDIR, "snow_fc_weighted.csv"))
print(df.shape, df.index.min(), df.index.max()); print(df.resample("YE").sum().round(0).to_string())
