# -*- coding: utf-8 -*-
"""数据获取：JEPX スポット価格、内閣府の祝日表、Open-Meteo 気象データ。"""
import io, json, os, time, urllib.parse, urllib.request
import numpy as np, pandas as pd
from . import om

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
NA, S = 9, 48
CITIES = {"Hokkaido": (43.06, 141.35), "Tohoku": (38.27, 140.87), "Tokyo": (35.68, 139.69),
          "Chubu": (35.18, 136.91), "Hokuriku": (36.70, 137.21), "Kansai": (34.69, 135.50),
          "Chugoku": (34.39, 132.46), "Shikoku": (34.34, 134.05), "Kyushu": (33.59, 130.40)}
WVARS = ["temperature_2m", "shortwave_radiation", "wind_speed_100m"]
FIRST_FY = 2016
UA = {"User-Agent": "Mozilla/5.0 (research price-forecast bot)"}


def now_jst():
    return pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)


def _get(url, headers=None, tries=6, timeout=180, wait=10):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}: {e}", flush=True)
            time.sleep(wait * (k + 1))


# ---------------------------------------------------------------- JEPX
def download_jepx(refresh_recent=True):
    """年度ごとの spot_summary_YYYY.csv を cache/jepx/ に保存。直近 2 年度は毎回更新。"""
    d = os.path.join(CACHE, "jepx"); os.makedirs(d, exist_ok=True)
    t = now_jst(); cur_fy = t.year if t.month >= 4 else t.year - 1
    for fy in range(FIRST_FY, cur_fy + 1):
        path = os.path.join(d, f"spot_summary_{fy}.csv")
        if os.path.exists(path) and not (refresh_recent and fy >= cur_fy - 1):
            continue
        raw = _get(f"https://www.jepx.jp/js/csv_read.php?dir=spot_summary&file=spot_summary_{fy}.csv",
                   {"Referer": "https://www.jepx.jp/electricpower/market-data/spot/"})
        if not raw.lstrip().startswith(b"\xe5\x8f\x97") and b"," not in raw[:200]:
            raise RuntimeError(f"JEPX FY{fy}: unexpected response")
        with open(path, "wb") as f:
            f.write(raw)


def load_prices():
    """返回 dates, AP(天,区域,48), SP(天,48), V(天,48; GWh/30min)。只保留 48 时段齐全的日子。"""
    d = os.path.join(CACHE, "jepx")
    files = sorted(f for f in os.listdir(d) if f.startswith("spot_summary_"))
    raw = pd.concat([pd.read_csv(os.path.join(d, f), encoding="utf-8") for f in files])
    raw = raw.iloc[:, :15]
    raw.columns = ["date", "slot", "sell_bid", "buy_bid", "volume", "sys"] + AREAS
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values(["date", "slot"]).drop_duplicates(["date", "slot"])
    raw["Hokkaido"] = raw["Hokkaido"].fillna(raw["Tohoku"])        # 2018-09 北海道ブラックアウト期間
    n = raw.groupby("date")["slot"].count()
    raw = raw[raw["date"].isin(n[n == S].index)]
    raw = raw.dropna(subset=["sys"] + AREAS)
    dates = pd.DatetimeIndex(raw["date"].unique())
    gaps = np.diff(dates.values).astype("timedelta64[D]").astype(int)
    assert (gaps == 1).all(), f"JEPX の日付が連続していません: {dates[1:][gaps != 1]}"
    D = len(dates)
    AP = raw[AREAS].values.reshape(D, S, NA).transpose(0, 2, 1).astype(np.float64)
    SP = raw["sys"].values.reshape(D, S).astype(np.float64)
    V = raw["volume"].values.reshape(D, S).astype(np.float64) / 1e6
    return dates, AP, SP, V


# ---------------------------------------------------------------- 祝日
def load_holidays():
    path = os.path.join(CACHE, "holidays.csv")
    if not os.path.exists(path) or time.time() - os.path.getmtime(path) > 30 * 86400:
        raw = _get("https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv")
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(raw.decode("cp932"))
    return set(pd.to_datetime(pd.read_csv(path, encoding="utf-8").iloc[:, 0], format="%Y/%m/%d"))


# ---------------------------------------------------------------- 気象
def _om(hosts, params):
    """9 都市を 1 リクエストでまとめて取得（Open-Meteo の複数地点指定）。"""
    q = dict(latitude=",".join(str(c[0]) for c in CITIES.values()),
             longitude=",".join(str(c[1]) for c in CITIES.values()),
             timezone="Asia/Tokyo", hourly=",".join(WVARS), **params)
    long = "start_date" in params and pd.Timestamp(params["end_date"]) - pd.Timestamp(params["start_date"]) > pd.Timedelta(days=366)
    res = om.get_json(hosts, q, timeout=300 if long else 60, full=hosts is om.FC_HOSTS)
    out = {}
    for area, r in zip(CITIES, res):
        h = r["hourly"]; idx = pd.to_datetime(h["time"])
        for v in WVARS:
            out[(v, area)] = pd.Series(h[v], index=idx, dtype=float)
    df = pd.DataFrame(out); df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def weather_archive(start, end):
    """ERA5 再解析（実況）。直近数日は未公開で NaN。
    archive API の end_date の上限は「現在の UTC 日付」。JST 0〜9 時に JST の今日を指定すると 400 になるため，UTC の今日で打ち切る
    （打ち切った日は返り値に含まれず，呼び出し側で NaN → 予報 API の解析値で補完される）。"""
    end = min(pd.Timestamp(end).normalize(), pd.Timestamp.now(tz="UTC").tz_localize(None).normalize())
    return _om(om.ERA5_HOSTS,
               dict(start_date=str(pd.Timestamp(start).date()), end_date=str(end.date())))


def weather_forecast(past_days=40, forecast_days=3):
    """最新の予報（過去 past_days 日分は解析値）。"""
    return _om(om.FC_HOSTS, dict(past_days=past_days, forecast_days=forecast_days))


def weather_history_cached(update=True):
    """学習用：2016-03 以降の ERA5 を cache/weather_era5.csv に増分保存して返す。"""
    path = os.path.join(CACHE, "weather_era5.csv")
    end = now_jst().normalize() - pd.Timedelta(days=1)
    if os.path.exists(path):
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        old.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in old.columns])
        old = old.dropna()
        if not update:
            return old
        start = old.index.max().normalize() - pd.Timedelta(days=7)
        new = weather_archive(start, end)
        df = pd.concat([old[old.index < start], new])
    else:
        df = weather_archive("2016-03-01", end)
    out = df.copy(); out.columns = [f"{v}|{a}" for v, a in out.columns]
    os.makedirs(CACHE, exist_ok=True); out.to_csv(path)
    return df


def to_daily(df, dates):
    """hourly DataFrame → (len(dates), NA, 3, 24)。欠損は NaN。"""
    out = np.full((len(dates), NA, 3, 24), np.nan)
    pos = {d: i for i, d in enumerate(pd.DatetimeIndex(dates))}
    di = np.array([pos.get(t, -1) for t in df.index.normalize()]); ok = di >= 0
    hi = df.index.hour.values
    for k, v in enumerate(WVARS):
        for a, ar in enumerate(AREAS):
            out[di[ok], a, k, hi[ok]] = df[(v, ar)].values[ok]
    return out
