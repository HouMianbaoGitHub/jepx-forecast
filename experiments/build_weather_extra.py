# -*- coding: utf-8 -*-
"""额外天气变量（Open-Meteo previous-runs API，*_previous_day1 = 前一日发布的预报；CC BY 4.0，出典 Open-Meteo）。
与 build_weighted_weather.py 同一组 58 个点与权重：湿度、体感温度、降水按人口加权；云量按太阳能装机加权。
输出 data/weather/fc_day1_extra_weighted.csv（列 var|Area，JST 每小时，2021 起）。python build_weather_extra.py"""
import os, json, glob, urllib.parse
import numpy as np, pandas as pd
import build_weighted_weather as bw
XV = [("relative_humidity_2m", "pop"), ("apparent_temperature", "pop"), ("precipitation", "pop"), ("cloud_cover", "pv")]
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"; SUF = "_previous_day1"; KIND = "xfc_day1"
today = pd.Timestamp.now(tz="Asia/Tokyo").normalize().tz_localize(None); last = today + pd.Timedelta(days=1)
ids = list(bw.POINTS)
for y in range(2021, last.year + 1):
    s, e = pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y}-12-31"), last)
    for b in range(0, len(ids), bw.BATCH):
        chunk = ids[b:b + bw.BATCH]; fn = os.path.join(bw.RAW, f"{KIND}_{y}_b{b // bw.BATCH}_{e.date()}.json")
        if os.path.exists(fn): continue
        for old in glob.glob(os.path.join(bw.RAW, f"{KIND}_{y}_b{b // bw.BATCH}_*.json")): os.remove(old)
        q = dict(latitude=",".join(str(bw.POINTS[i][0]) for i in chunk), longitude=",".join(str(bw.POINTS[i][1]) for i in chunk),
                 start_date=str(s.date()), end_date=str(e.date()), timezone="Asia/Tokyo", hourly=",".join(v + SUF for v, _ in XV))
        res = json.loads(bw._get(URL + "?" + urllib.parse.urlencode(q))); res = res if isinstance(res, list) else [res]
        json.dump({"ids": chunk, "res": res}, open(fn, "w")); print(KIND, y, "batch", b // bw.BATCH, "ok", flush=True)
parts = {v: {} for v, _ in XV}
for fn in sorted(glob.glob(os.path.join(bw.RAW, f"{KIND}_*.json"))):
    d = json.load(open(fn))
    for i, r in zip(d["ids"], d["res"]):
        idx = pd.to_datetime(r["hourly"]["time"])
        for v, _ in XV: parts[v].setdefault(i, []).append(pd.Series(r["hourly"][v + SUF], index=idx, dtype=float))
P = {v: pd.DataFrame({k: pd.concat(x).sort_index() for k, x in parts[v].items()})[ids] for v, _ in XV}
w = pd.read_csv(os.path.join(bw.WDIR, "weights.csv")); idx = P[XV[0][0]].index; cols = {}
for a in bw.AREAS:
    for v, wv in XV:
        X = P[v].values; W = bw.weight_matrix(w, wv, a, idx); W = np.where(np.isnan(X), 0.0, W); den = W.sum(1)
        cols[f"{v}|{a}"] = np.round(np.where(den > 0.5, np.nansum(np.nan_to_num(X) * W, 1) / np.where(den > 0, den, 1), np.nan), 2)
df = pd.DataFrame(cols, index=idx); df.to_csv(os.path.join(bw.WDIR, "fc_day1_extra_weighted.csv"))
print(df.shape, df.index.min(), df.index.max(), "NaN 比例", round(float(df.isna().mean().mean()), 4))
