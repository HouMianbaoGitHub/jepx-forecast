"""下载 9 区域代表城市的天气：ERA5 实况（archive）与提前 1 天的预报（previous runs）。
输出 weather/era5.parquet 与 weather/fc_day1.parquet：index=JST 小时，列=(变量, 区域)"""
import os, sys, json, time, urllib.request, urllib.parse
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "weather"); os.makedirs(OUT, exist_ok=True)
CITIES = {"Hokkaido": (43.06, 141.35), "Tohoku": (38.27, 140.87), "Tokyo": (35.68, 139.69),
          "Chubu": (35.18, 136.91), "Hokuriku": (36.70, 137.21), "Kansai": (34.69, 135.50),
          "Chugoku": (34.39, 132.46), "Shikoku": (34.34, 134.05), "Kyushu": (33.59, 130.40)}
VARS = ["temperature_2m", "shortwave_radiation", "wind_speed_100m"]

def get(url, params):
    q = url + "?" + urllib.parse.urlencode(params)
    for k in range(5):
        try:
            with urllib.request.urlopen(q, timeout=120) as r: return json.load(r)
        except Exception as e:
            print("  retry", k, e, flush=True); time.sleep(10 * (k + 1))
    raise RuntimeError(q)

def fetch(kind, start, end):
    url, suffix = {"era5": ("https://archive-api.open-meteo.com/v1/archive", ""),
                   "fc_day1": ("https://previous-runs-api.open-meteo.com/v1/forecast", "_previous_day1")}[kind]
    cols = {}
    for area, (lat, lon) in CITIES.items():
        d = get(url, dict(latitude=lat, longitude=lon, start_date=start, end_date=end, timezone="Asia/Tokyo",
                          hourly=",".join(v + suffix for v in VARS)))["hourly"]
        idx = pd.to_datetime(d["time"])
        for v in VARS: cols[(v, area)] = pd.Series(d[v + suffix], index=idx, dtype=float)
        print(f"  {kind} {area} {len(idx)} h", flush=True); time.sleep(1)
    df = pd.DataFrame(cols); df.columns = pd.MultiIndex.from_tuples(df.columns)
    df.columns = [f"{v}|{a}" for v, a in df.columns]; df.to_csv(os.path.join(OUT, f"{kind}.csv"))
    print(kind, df.shape, "NaN 比例:", round(df.isna().mean().mean(), 4), "最后非空:", df.dropna().index.max(), flush=True)

if __name__ == "__main__":
    today = pd.Timestamp.now(tz="Asia/Tokyo").normalize().tz_localize(None)
    fetch("era5", "2016-03-01", str((today - pd.Timedelta(days=1)).date()))
    fetch("fc_day1", "2025-11-01", str((today + pd.Timedelta(days=1)).date()))
