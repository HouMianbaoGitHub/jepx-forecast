# -*- coding: utf-8 -*-
"""エリア加重気象（研究用 research/xp/build_weighted_weather.py と同じ定義）。

58 地点（46 県庁所在地 + 分割 2 + 風力 10）の Open-Meteo 値を、気温は人口、日射は太陽光設備容量、
風速は風力設備容量で加重平均してエリア値にする。重みは data/weather/weights.csv（FIT/FIP 公表値から作成、
スナップショット間は日ごとに線形補間）。

  era5    : 過去の実況（ERA5、archive API）。学習の履歴トークン用。
  fc_day1 : 有効時刻の 24 時間前に発表された予報（previous-runs API）。学習時の予測対象日の気象。
  forecast: 最新予報（forecast API）。予測当日の対象日気象と、ERA5 未公開の直近日。
過去分は data/weather/w_*_base.csv.gz（研究と同一データ）、それ以降は cache/ に増分取得する。"""
import json, os, time, urllib.parse, urllib.request
import numpy as np, pandas as pd
from .data import AREAS, CACHE, NA, ROOT, UA, WVARS, now_jst

WDIR = os.path.join(ROOT, "data", "weather")
CAPITALS = {
    "Hokkaido": (43.064, 141.347), "Aomori": (40.824, 140.740), "Iwate": (39.704, 141.153), "Miyagi": (38.269, 140.872),
    "Akita": (39.719, 140.102), "Yamagata": (38.240, 140.364), "Fukushima": (37.750, 140.468), "Ibaraki": (36.342, 140.447),
    "Tochigi": (36.566, 139.884), "Gunma": (36.391, 139.061), "Saitama": (35.857, 139.649), "Chiba": (35.605, 140.123),
    "Tokyo": (35.690, 139.692), "Kanagawa": (35.448, 139.642), "Niigata": (37.902, 139.023), "Toyama": (36.695, 137.211),
    "Ishikawa": (36.594, 136.626), "Fukui": (36.065, 136.222), "Yamanashi": (35.664, 138.568), "Nagano": (36.651, 138.181),
    "Gifu": (35.391, 136.722), "Shizuoka": (34.977, 138.383), "Aichi": (35.180, 136.907), "Mie": (34.730, 136.509),
    "Shiga": (35.004, 135.868), "Kyoto": (35.021, 135.756), "Osaka": (34.686, 135.520), "Hyogo": (34.691, 135.183),
    "Nara": (34.685, 135.833), "Wakayama": (34.226, 135.168), "Tottori": (35.504, 134.238), "Shimane": (35.472, 133.051),
    "Okayama": (34.662, 133.935), "Hiroshima": (34.397, 132.460), "Yamaguchi": (34.186, 131.471), "Tokushima": (34.066, 134.559),
    "Kagawa": (34.340, 134.043), "Ehime": (33.842, 132.766), "Kochi": (33.560, 133.531), "Fukuoka": (33.607, 130.418),
    "Saga": (33.249, 130.299), "Nagasaki": (32.745, 129.874), "Kumamoto": (32.790, 130.742), "Oita": (33.238, 131.613),
    "Miyazaki": (31.911, 131.424), "Kagoshima": (31.560, 130.558),
}
POINTS = {f"cap_{p}": ll for p, ll in CAPITALS.items()}
POINTS.update({"split_ShizuokaEast": (35.096, 138.864), "split_FukuiReinan": (35.495, 135.746),
               "wind_Soya": (45.30, 141.80), "wind_Tomamae": (44.30, 141.66), "wind_Rokkasho": (40.98, 141.37),
               "wind_Tsugaru": (40.95, 140.32), "wind_Noshiro": (40.20, 140.02), "wind_Kuzumaki": (40.04, 141.45),
               "wind_Abukuma": (37.40, 140.70), "wind_Aoyama": (34.70, 136.25), "wind_Enshu": (34.66, 137.85),
               "wind_Nagashima": (32.18, 130.17)})
BATCH = 20
SPEC = [("temperature_2m", "pop"), ("shortwave_radiation", "pv"), ("wind_speed_100m", "wind")]
URLS = {"era5": ("https://archive-api.open-meteo.com/v1/archive", ""),
        "fc_day1": ("https://previous-runs-api.open-meteo.com/v1/forecast", "_previous_day1"),
        "forecast": ("https://api.open-meteo.com/v1/forecast", "")}


def _get(url, tries=8):
    req = urllib.request.Request(url, headers=UA)
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1 or "HTTP Error 400" in str(e):   # 400 はリクエストの誤り：再試行しても直らない
                raise
            wait = 65 if "429" in str(e) else 15 * (k + 1)
            print(f"  気象 retry {k + 1}: {e} -> {wait}s", flush=True); time.sleep(wait)


def fetch_points(kind, start=None, end=None, past_days=None, forecast_days=None):
    """-> {var: DataFrame(index = JST 時刻, columns = 地点)}"""
    url, suf = URLS[kind]; ids = list(POINTS); parts = {v: [] for v, _ in SPEC}
    for b in range(0, len(ids), BATCH):
        chunk = ids[b:b + BATCH]
        q = dict(latitude=",".join(str(POINTS[i][0]) for i in chunk), longitude=",".join(str(POINTS[i][1]) for i in chunk),
                 timezone="Asia/Tokyo", hourly=",".join(v + suf for v, _ in SPEC))
        if start is not None:
            e = pd.Timestamp(end).normalize()
            if kind == "era5":   # archive API の end_date 上限は UTC の今日（JST 0〜9 時に JST の今日を指定すると 400）。data.weather_archive と同じ処理
                e = min(e, pd.Timestamp.now(tz="UTC").tz_localize(None).normalize())
            q.update(start_date=str(pd.Timestamp(start).date()), end_date=str(e.date()))
        if past_days is not None: q.update(past_days=past_days, forecast_days=forecast_days)
        res = json.loads(_get(url + "?" + urllib.parse.urlencode(q)))
        res = res if isinstance(res, list) else [res]
        for i, r in zip(chunk, res):
            idx = pd.to_datetime(r["hourly"]["time"])
            for v, _ in SPEC:
                parts[v].append(pd.Series(r["hourly"][v + suf], index=idx, dtype=float, name=i))
    return {v: pd.concat(p, axis=1)[ids] for v, p in parts.items()}


_W = None
def _weights():
    global _W
    if _W is None: _W = pd.read_csv(os.path.join(WDIR, "weights.csv"))
    return _W


def _weight_matrix(var, area, index):
    """日ごとに補間した重み（行 = index、列 = POINTS）。research の weight_matrix と同じ。"""
    w = _weights(); sub = w[(w["var"] == var) & (w["area"] == area)]
    piv = sub.pivot_table(index="snapshot", columns="point", values="weight", aggfunc="sum").fillna(0.0)
    piv.index = pd.to_datetime(piv.index); piv = piv.reindex(columns=list(POINTS), fill_value=0.0)
    if len(piv) == 1:
        return np.repeat(piv.values, len(index), axis=0)
    days = index.normalize().unique()
    full = piv.reindex(piv.index.union(days)).interpolate(method="time").ffill().bfill().reindex(days)
    return full.reindex(index.normalize()).values


def aggregate(P):
    """地点値 → エリア加重値 DataFrame（列 MultiIndex (var, area)、研究と同じく 2 桁に丸め）。"""
    idx = P[SPEC[0][0]].index; cols = {}
    for v, wv in SPEC:
        X = P[v].values
        for a in AREAS:
            W = np.where(np.isnan(X), 0.0, _weight_matrix(wv, a, idx)); den = W.sum(1)
            val = np.where(den > 0.5, np.nansum(np.nan_to_num(X) * W, 1) / np.where(den > 0, den, 1), np.nan)
            cols[(v, a)] = np.round(val, 2)
    df = pd.DataFrame(cols, index=idx); df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def _read(path):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = pd.MultiIndex.from_tuples([tuple(c.split("|")) for c in df.columns])
    return df


def history(kind, update=True):
    """kind = era5 / fc_day1。base（研究と同一）+ cache の増分。era5 は昨日まで、fc_day1 は明後日まで。"""
    base = _read(os.path.join(WDIR, f"w_{kind}_base.csv.gz"))
    path = os.path.join(CACHE, f"w_{kind}_inc.csv")
    inc = _read(path) if os.path.exists(path) else None
    if update:
        today = now_jst().normalize()
        end = today - pd.Timedelta(days=1) if kind == "era5" else today + pd.Timedelta(days=1)
        have = inc.dropna().index.max() if inc is not None and len(inc.dropna()) else base.dropna().index.max()
        start = min(have.normalize() - pd.Timedelta(days=7), end)      # 直近 7 日は暫定値なので取り直す
        new = aggregate(fetch_points(kind, start, end))
        old = inc[inc.index < start] if inc is not None else None
        inc = new if old is None else pd.concat([old, new])
        os.makedirs(CACHE, exist_ok=True)
        out = inc.copy(); out.columns = [f"{v}|{a}" for v, a in out.columns]; out.to_csv(path)
    if inc is None:
        return base
    return pd.concat([base[base.index < inc.index.min()], inc])


def latest_forecast(past_days=40, forecast_days=3):
    return aggregate(fetch_points("forecast", past_days=past_days, forecast_days=forecast_days))
