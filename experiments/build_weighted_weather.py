# -*- coding: utf-8 -*-
"""Capacity/population-weighted area weather for the 9 JEPX areas.

  python build_weighted_weather.py fetch [era5|fc_day1]  # Open-Meteo point downloads, cached in data/weather/raw_points/
  python build_weighted_weather.py weights               # data/weather/weights.csv (sources in data/weather/sources/)
  python build_weighted_weather.py aggregate             # era5_weighted.csv, fc_day1_weighted.csv (same layout as era5.csv)
  python build_weighted_weather.py validate              # R2 single-city vs weighted (validation_*.csv)
  python build_weighted_weather.py all                   # weights + aggregate + validate

Points: 46 prefectural capitals (Okinawa excluded), 2 split points (east Shizuoka, Fukui Reinan), 10 wind-farm points.
Each entry: id -> (lat, lon, prefecture, kind).  See data/weather/NOTES.md."""
CAPITALS = {  # prefecture -> (city, lat, lon)
    "Hokkaido": ("Sapporo", 43.064, 141.347), "Aomori": ("Aomori", 40.824, 140.740),
    "Iwate": ("Morioka", 39.704, 141.153), "Miyagi": ("Sendai", 38.269, 140.872),
    "Akita": ("Akita", 39.719, 140.102), "Yamagata": ("Yamagata", 38.240, 140.364),
    "Fukushima": ("Fukushima", 37.750, 140.468), "Ibaraki": ("Mito", 36.342, 140.447),
    "Tochigi": ("Utsunomiya", 36.566, 139.884), "Gunma": ("Maebashi", 36.391, 139.061),
    "Saitama": ("Saitama", 35.857, 139.649), "Chiba": ("Chiba", 35.605, 140.123),
    "Tokyo": ("Tokyo", 35.690, 139.692), "Kanagawa": ("Yokohama", 35.448, 139.642),
    "Niigata": ("Niigata", 37.902, 139.023), "Toyama": ("Toyama", 36.695, 137.211),
    "Ishikawa": ("Kanazawa", 36.594, 136.626), "Fukui": ("Fukui", 36.065, 136.222),
    "Yamanashi": ("Kofu", 35.664, 138.568), "Nagano": ("Nagano", 36.651, 138.181),
    "Gifu": ("Gifu", 35.391, 136.722), "Shizuoka": ("Shizuoka", 34.977, 138.383),
    "Aichi": ("Nagoya", 35.180, 136.907), "Mie": ("Tsu", 34.730, 136.509),
    "Shiga": ("Otsu", 35.004, 135.868), "Kyoto": ("Kyoto", 35.021, 135.756),
    "Osaka": ("Osaka", 34.686, 135.520), "Hyogo": ("Kobe", 34.691, 135.183),
    "Nara": ("Nara", 34.685, 135.833), "Wakayama": ("Wakayama", 34.226, 135.168),
    "Tottori": ("Tottori", 35.504, 134.238), "Shimane": ("Matsue", 35.472, 133.051),
    "Okayama": ("Okayama", 34.662, 133.935), "Hiroshima": ("Hiroshima", 34.397, 132.460),
    "Yamaguchi": ("Yamaguchi", 34.186, 131.471), "Tokushima": ("Tokushima", 34.066, 134.559),
    "Kagawa": ("Takamatsu", 34.340, 134.043), "Ehime": ("Matsuyama", 33.842, 132.766),
    "Kochi": ("Kochi", 33.560, 133.531), "Fukuoka": ("Fukuoka", 33.607, 130.418),
    "Saga": ("Saga", 33.249, 130.299), "Nagasaki": ("Nagasaki", 32.745, 129.874),
    "Kumamoto": ("Kumamoto", 32.790, 130.742), "Oita": ("Oita", 33.238, 131.613),
    "Miyazaki": ("Miyazaki", 31.911, 131.424), "Kagoshima": ("Kagoshima", 31.560, 130.558),
}
POINTS = {f"cap_{p}": (la, lo, p, "capital") for p, (c, la, lo) in CAPITALS.items()}
POINTS.update({
    # split points (represent the part of a prefecture served by another TSO)
    "split_ShizuokaEast": (35.096, 138.864, "Shizuoka", "split"),   # Numazu (east of Fuji river -> Tokyo)
    "split_FukuiReinan": (35.495, 135.746, "Fukui", "split"),       # Obama (Reinan -> Kansai)
    # wind-farm points (coastal / upland clusters)
    "wind_Soya": (45.30, 141.80, "Hokkaido", "wind"),         # Wakkanai / Soya coast
    "wind_Tomamae": (44.30, 141.66, "Hokkaido", "wind"),      # Tomamae / Haboro coast
    "wind_Rokkasho": (40.98, 141.37, "Aomori", "wind"),       # Rokkasho / Higashidori
    "wind_Tsugaru": (40.95, 140.32, "Aomori", "wind"),        # Tsugaru west coast
    "wind_Noshiro": (40.20, 140.02, "Akita", "wind"),         # Noshiro / Mitane coast (+ offshore)
    "wind_Kuzumaki": (40.04, 141.45, "Iwate", "wind"),        # Kuzumaki / Kitakami upland
    "wind_Abukuma": (37.40, 140.70, "Fukushima", "wind"),     # Abukuma highlands
    "wind_Aoyama": (34.70, 136.25, "Mie", "wind"),            # Aoyama / Nunobiki highlands
    "wind_Enshu": (34.66, 137.85, "Shizuoka", "wind"),        # Enshu-nada coast (Hamamatsu-Omaezaki)
    "wind_Nagashima": (32.18, 130.17, "Kagoshima", "wind"),   # Nagashima / Akune coast
})
# For wind weights: prefecture capacity -> points (fractions). Others: capital only.
WIND_POINTS = {
    "Hokkaido": {"wind_Soya": 1 / 3, "wind_Tomamae": 1 / 3, "cap_Hokkaido": 1 / 3},  # Ishikari ~ Sapporo cell
    "Aomori": {"wind_Rokkasho": 0.5, "wind_Tsugaru": 0.5},
    "Akita": {"wind_Noshiro": 0.5, "cap_Akita": 0.5},   # Akita city itself is coastal (Akita port offshore)
    "Iwate": {"wind_Kuzumaki": 1.0}, "Fukushima": {"wind_Abukuma": 1.0},
    "Mie": {"wind_Aoyama": 1.0}, "Shizuoka": {"wind_Enshu": 1.0}, "Kagoshima": {"wind_Nagashima": 1.0},
}

# ============================================================== imports / paths
import os, sys, json, time, glob, urllib.request, urllib.parse, urllib.error
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.join(HERE, "data", "weather"); RAW = os.path.join(WDIR, "raw_points")
AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
WVARS = ["temperature_2m", "shortwave_radiation", "wind_speed_100m"]
UA = {"User-Agent": "Mozilla/5.0 (research price-forecast bot)"}
KINDS = {"era5": ("https://archive-api.open-meteo.com/v1/archive", "", 2016),
         "fc_day1": ("https://previous-runs-api.open-meteo.com/v1/forecast", "_previous_day1", 2021),
         # 注意：previous_dayN = 有效时刻前 N×24 h 发布的预报（固定提前量）。day1 对目标日 ~04 时以后的时段晚于 D−1 08:30，
         # 回测略有"看到未来"；day2（提前 48 h）在 D−1 08:30 一定可得。
         "fc_day2": ("https://previous-runs-api.open-meteo.com/v1/forecast", "_previous_day2", 2021),
         "fc_msm": ("https://previous-runs-api.open-meteo.com/v1/forecast", "_previous_day1", 2022)}   # 気象庁 MSM（Open-Meteo 経由，2022-08 頃から）
MODELS = {"fc_msm": "jma_msm"}                                   # kind -> Open-Meteo models=（無指定 = best_match）
VMAP = {"fc_msm": {"wind_speed_100m": "wind_speed_10m"}}          # MSM は地上 10 m 風のみ → 後で best_match の 100 m 風に線形校正
BATCH = 20


# ============================================================== 1. fetch (cached raw JSON per kind/year/batch)
def _get(url, tries=12):
    """GET with retry; on HTTP 429 back off (minute limit -> 65 s, hourly/daily -> 10-30 min)."""
    req = urllib.request.Request(url, headers=UA)
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                rem = float(r.headers.get("X-RateLimit-Remaining", 1e9))
                body = r.read()
            if rem < 250:
                time.sleep(65)
            return body
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode("utf-8", "replace")
            wait = 65 if e.code == 429 and "inute" in msg else (900 if e.code == 429 else 20 * (k + 1))
            print(f"  HTTP {e.code} {msg} -> sleep {wait}s", flush=True); time.sleep(wait)
        except Exception as e:
            print(f"  retry {k + 1}: {e}", flush=True); time.sleep(20 * (k + 1))
    raise RuntimeError(url[:200])


def fetch(kind):
    url, suf, y0 = KINDS[kind]
    today = pd.Timestamp.now(tz="Asia/Tokyo").normalize().tz_localize(None)
    last = today - pd.Timedelta(days=1) if kind == "era5" else today + pd.Timedelta(days=1)
    ids = list(POINTS); os.makedirs(RAW, exist_ok=True)
    for y in range(y0, last.year + 1):
        s, e = pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y}-12-31"), last)
        for b in range(0, len(ids), BATCH):
            chunk = ids[b:b + BATCH]
            fn = os.path.join(RAW, f"{kind}_{y}_b{b // BATCH}_{e.date()}.json")
            if os.path.exists(fn):
                continue
            for old in glob.glob(os.path.join(RAW, f"{kind}_{y}_b{b // BATCH}_*.json")):
                os.remove(old)     # partial current-year file superseded
            q = dict(latitude=",".join(str(POINTS[i][0]) for i in chunk),
                     longitude=",".join(str(POINTS[i][1]) for i in chunk),
                     start_date=str(s.date()), end_date=str(e.date()), timezone="Asia/Tokyo",
                     hourly=",".join(VMAP.get(kind, {}).get(v, v) + suf for v in WVARS))
            if kind in MODELS: q["models"] = MODELS[kind]
            res = json.loads(_get(url + "?" + urllib.parse.urlencode(q)))
            res = res if isinstance(res, list) else [res]
            with open(fn, "w") as f:
                json.dump({"ids": chunk, "res": res}, f)
            print(f"{kind} {y} batch {b // BATCH} ok", flush=True)


def load_points(kind):
    """-> dict var -> DataFrame(index JST hour, columns point id)."""
    suf = KINDS[kind][1]; parts = {v: [] for v in WVARS}
    for fn in sorted(glob.glob(os.path.join(RAW, f"{kind}_*.json"))):
        d = json.load(open(fn))
        for i, r in zip(d["ids"], d["res"]):
            idx = pd.to_datetime(r["hourly"]["time"])
            for v in WVARS:
                parts[v].append(pd.Series(r["hourly"][VMAP.get(kind, {}).get(v, v) + suf], index=idx, dtype=float, name=i))
    out = {}
    for v in WVARS:
        g = {}
        for ser in parts[v]:
            g.setdefault(ser.name, []).append(ser)
        out[v] = pd.DataFrame({k: pd.concat(x).sort_index() for k, x in g.items()})[list(POINTS)]
    return out



# ============================================================== 2. weights
PREFS = ["Hokkaido", "Aomori", "Iwate", "Miyagi", "Akita", "Yamagata", "Fukushima", "Ibaraki", "Tochigi", "Gunma",
         "Saitama", "Chiba", "Tokyo", "Kanagawa", "Niigata", "Toyama", "Ishikawa", "Fukui", "Yamanashi", "Nagano",
         "Gifu", "Shizuoka", "Aichi", "Mie", "Shiga", "Kyoto", "Osaka", "Hyogo", "Nara", "Wakayama", "Tottori",
         "Shimane", "Okayama", "Hiroshima", "Yamaguchi", "Tokushima", "Kagawa", "Ehime", "Kochi", "Fukuoka", "Saga",
         "Nagasaki", "Kumamoto", "Oita", "Miyazaki", "Kagoshima", "Okinawa"]
PREF_JA = ["北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県", "茨城県", "栃木県", "群馬県", "埼玉県", "千葉県",
           "東京都", "神奈川県", "新潟県", "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県", "静岡県", "愛知県", "三重県",
           "滋賀県", "京都府", "大阪府", "兵庫県", "奈良県", "和歌山県", "鳥取県", "島根県", "岡山県", "広島県", "山口県", "徳島県",
           "香川県", "愛媛県", "高知県", "福岡県", "佐賀県", "長崎県", "熊本県", "大分県", "宮崎県", "鹿児島県", "沖縄県"]
JA2EN = dict(zip(PREF_JA, PREFS))
HOME = {**{p: "Hokkaido" for p in ["Hokkaido"]},
        **{p: "Tohoku" for p in ["Aomori", "Iwate", "Miyagi", "Akita", "Yamagata", "Fukushima", "Niigata"]},
        **{p: "Tokyo" for p in ["Ibaraki", "Tochigi", "Gunma", "Saitama", "Chiba", "Tokyo", "Kanagawa", "Yamanashi"]},
        **{p: "Chubu" for p in ["Nagano", "Gifu", "Shizuoka", "Aichi", "Mie"]},
        **{p: "Hokuriku" for p in ["Toyama", "Ishikawa", "Fukui"]},
        **{p: "Kansai" for p in ["Shiga", "Kyoto", "Osaka", "Hyogo", "Nara", "Wakayama"]},
        **{p: "Chugoku" for p in ["Tottori", "Shimane", "Okayama", "Hiroshima", "Yamaguchi"]},
        **{p: "Shikoku" for p in ["Tokushima", "Kagawa", "Ehime", "Kochi"]},
        **{p: "Kyushu" for p in ["Fukuoka", "Saga", "Nagasaki", "Kumamoto", "Oita", "Miyazaki", "Kagoshima"]}}
# Split prefectures: (other area, point representing that part, municipalities served by the other TSO,
#                     population share of that part [approx., 2020 census municipal populations])
SPLITS = {
    "Shizuoka": ("Tokyo", "split_ShizuokaEast",
                 ["沼津市", "熱海市", "三島市", "富士宮市", "伊東市", "富士市", "御殿場市", "下田市", "裾野市", "伊豆市", "伊豆の国市",
                  "東伊豆町", "河津町", "南伊豆町", "松崎町", "西伊豆町", "函南町", "清水町", "長泉町", "小山町"], 0.32),
    "Fukui": ("Kansai", "split_FukuiReinan", ["小浜市", "美浜町", "高浜町", "おおい町", "若狭町"], 0.09),
    "Mie": ("Kansai", "cap_Mie", ["熊野市", "御浜町", "紀宝町"], 0.02),
    "Gifu": ("Hokuriku", "cap_Gifu", ["飛騨市", "白川村"], 0.012),
}
FIT_A = {  # snapshot -> fit-portal file id (表A 都道府県別認定・導入量)
    "2017-06-30": "015IT00000AyrbM", "2018-03-31": "0150K000006oQgJ", "2019-03-31": "0150K000009UdGM",
    "2020-03-31": "0150K000009m8LH", "2021-03-31": "0150K00000Ansox", "2022-03-31": "0150K00000AylFx",
    "2023-03-31": "0150K00000AypMO", "2024-03-31": "015IT00000BFSCJ", "2025-03-31": "015IT00000AoJlP",
    "2026-03-31": "015hA000000lPEH", "2026-06-30": "015hA000001K8FN"}
FIT_B = ("2026-06-30", "015hA000001K8Ib")  # 表B 市町村別 (used only for intra-prefecture split shares)
POP_URL = "https://www.stat.go.jp/data/jinsui/2024np/zuhyou/05k2024-2.xlsx"
SRC = os.path.join(WDIR, "sources")


def _dl(url, fn):
    if not os.path.exists(fn):
        os.makedirs(SRC, exist_ok=True)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r, open(fn, "wb") as f:
            f.write(r.read())
        time.sleep(2)
    return fn


def _fit_table(fn, level):
    """Installed capacity (導入容量, kW) = 新規認定分 (②-1) + 移行認定分 (②-2); PV = <10kW + >=10kW, wind = <20kW + >=20kW."""
    import re
    out = {}
    for sh in [f"表{level}②－１", f"表{level}②－２"]:
        x = pd.read_excel(fn, sheet_name=sh, header=None)
        r0 = [i for i in range(10) if x.iloc[i].astype(str).str.contains("太陽光").any()][0]
        g = x.iloc[r0].ffill(); l3 = x.iloc[r0 + 1].astype(str).str.replace(r"\s", "", regex=True); l4 = x.iloc[r0 + 2]
        pv = [c for c in x.columns if "太陽光" in str(g[c]) and re.search(r"10kW(未満|以上)$", l3[c]) and pd.isna(l4[c])]
        wd = [c for c in x.columns if "風力" in str(g[c]) and re.search(r"20kW(未満|以上)$", l3[c]) and pd.isna(l4[c])]
        assert len(pv) == 2 and len(wd) == 2, (fn, sh)
        body = x.iloc[r0 + 3:]; body = body[body[0].notna()]
        for _, r in body.iterrows():
            o = out.setdefault(str(r[0]).strip(), [0.0, 0.0])
            o[0] += pd.to_numeric(r[pv], errors="coerce").fillna(0).sum()
            o[1] += pd.to_numeric(r[wd], errors="coerce").fillna(0).sum()
    return pd.DataFrame(out, index=["pv", "wind"]).T


def build_weights():
    # population (thousand persons, 2024-10-01 estimate)
    x = pd.read_excel(_dl(POP_URL, os.path.join(SRC, "pop_2024.xlsx")), header=None)
    pop = {}
    for _, r in x.iterrows():
        k = str(r[2]).strip()
        if k in JA2EN:
            pop[JA2EN[k]] = float(r[4])
    assert len(pop) == 47
    # municipal split shares (PV / wind) from 表B
    B = _fit_table(_dl(f"https://www.fit-portal.go.jp/servlet/servlet.FileDownload?file={FIT_B[1]}",
                       os.path.join(SRC, f"B_{FIT_B[0][:7]}.xlsx")), "B")
    share = {}
    for p, (oa, pt, munis, pshare) in SPLITS.items():
        ja = PREF_JA[PREFS.index(p)]
        sub = B[B.index.str.startswith(ja)]
        part = sub[[any(i == ja + m or (i.startswith(ja) and i.endswith("郡" + m)) for m in munis) for i in sub.index]]
        assert len(part) == len(munis), (p, list(part.index))
        share[p] = {"pop": pshare, "pv": part["pv"].sum() / sub["pv"].sum(), "wind": part["wind"].sum() / max(sub["wind"].sum(), 1)}
    rows = []
    def add(snap, var, pref, val):
        """Distribute a prefecture value to (area, point) rows."""
        if pref == "Okinawa":
            return
        pts = WIND_POINTS.get(pref, {f"cap_{pref}": 1.0}) if var == "wind" else {f"cap_{pref}": 1.0}
        s = share[pref][var] if pref in SPLITS else 0.0
        for pt, f in pts.items():
            rows.append((snap, var, HOME[pref], pref, pt, val * (1 - s) * f))
        if s > 0:
            oa, spt = SPLITS[pref][0], SPLITS[pref][1]
            rows.append((snap, var, oa, pref, spt, val * s))
    for p in PREFS:
        add("2024-10-01", "pop", p, pop[p])
    for snap, fid in FIT_A.items():
        ext = ".xls" if snap.startswith("2018") else ".xlsx"
        A = _fit_table(_dl(f"https://www.fit-portal.go.jp/servlet/servlet.FileDownload?file={fid}",
                           os.path.join(SRC, f"A_{snap[:7]}{ext}")), "A")
        A = A[A.index.isin(PREF_JA)]; assert len(A) == 47, snap
        for ja, r in A.iterrows():
            add(snap, "pv", JA2EN[ja], r["pv"]); add(snap, "wind", JA2EN[ja], r["wind"])
    w = pd.DataFrame(rows, columns=["snapshot", "var", "area", "prefecture", "point", "value"])
    w = w.groupby(["snapshot", "var", "area", "prefecture", "point"], as_index=False)["value"].sum()
    w["weight"] = w["value"] / w.groupby(["snapshot", "var", "area"])["value"].transform("sum")
    w["unit"] = w["var"].map({"pop": "thousand persons", "pv": "kW", "wind": "kW"})
    w.to_csv(os.path.join(WDIR, "weights.csv"), index=False)
    print("split shares (part served by other TSO):", {p: {k: round(v, 3) for k, v in d.items()} for p, d in share.items()})
    return w


def weight_matrix(w, var, area, index):
    """Daily-interpolated weights (rows = index dates, cols = POINTS) for one variable and area."""
    sub = w[(w["var"] == var) & (w["area"] == area)]
    piv = sub.pivot_table(index="snapshot", columns="point", values="weight", aggfunc="sum").fillna(0.0)
    piv.index = pd.to_datetime(piv.index); piv = piv.reindex(columns=list(POINTS), fill_value=0.0)
    if len(piv) == 1:
        return np.repeat(piv.values, len(index), axis=0)
    days = index.normalize().unique()
    full = piv.reindex(piv.index.union(days)).interpolate(method="time").ffill().bfill().reindex(days)
    return full.reindex(index.normalize()).values


# ============================================================== 3. aggregate
def aggregate(kind, w):
    P = load_points(kind)
    idx = P["temperature_2m"].index
    cols = {}
    spec = [("temperature_2m", "temperature_2m", "pop", 1), ("shortwave_radiation", "shortwave_radiation", "pv", 1),
            ("wind_speed_100m", "wind_speed_100m", "wind", 1), ("wind_cubed_100m", "wind_speed_100m", "wind", 3)]
    for a in AREAS:
        for name, src, var, pw in spec:
            X = P[src].values ** pw; W = weight_matrix(w, var, a, idx)
            W = np.where(np.isnan(X), 0.0, W); den = W.sum(1)
            val = np.where(den > 0.5, np.nansum(np.nan_to_num(X) * W, 1) / np.where(den > 0, den, 1), np.nan)
            cols[f"{name}|{a}"] = np.round(val, 2 if pw == 1 else 0)
    df = pd.DataFrame(cols, index=idx); df.index.name = None
    df = df.loc[df.notna().any(axis=1).idxmax():] if df.notna().any().any() else df
    df.to_csv(os.path.join(WDIR, f"{kind}_weighted.csv"))
    print(kind, df.shape, df.index.min(), df.index.max())
    return df


# ============================================================== 4. validation
def _tso_daily(a):
    t = pd.read_csv(os.path.join(HERE, "data", "tso", f"{a}.csv.gz"))
    t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19))
    z = lambda c: t[c].fillna(0.0)
    t["solar_pot"] = z("solar") + z("solar_curtailed"); t["wind_pot"] = z("wind") + z("wind_curtailed")
    h = t.set_index("datetime")[["demand", "solar_pot", "wind_pot"]].resample("h").mean()
    return h


def _r2(y, X):
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], np.column_stack([np.ones(ok.sum()), X[ok]])
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    return 1 - e.var() / y.var(), int(ok.sum())


def _load_w(fn):
    df = pd.read_csv(os.path.join(WDIR, fn), index_col=0, parse_dates=True)
    return df


def validate(start="2025-01-01", end="2026-11-30", fc=False):
    tag = "fc_day1" if fc else "era5"
    W1 = _load_w(f"{tag}.csv"); W2 = _load_w(f"{tag}_weighted.csv")
    if fc:
        start = max(pd.Timestamp(start), W1.dropna().index.min().normalize(), W2.dropna().index.min().normalize())
    rows = []
    for a in AREAS:
        h = _tso_daily(a); h = h[(h.index >= start) & (h.index < pd.Timestamp(end) + pd.Timedelta(days=1))]
        d = h.resample("D").mean()
        mnorm = lambda s: s / s.groupby(s.index.month).transform("mean")
        r = {"area": a}
        for lab, W in [("single", W1), ("weighted", W2)]:
            Wd = W.reindex(h.index)
            rad = Wd[f"shortwave_radiation|{a}"].resample("D").mean().reindex(d.index)
            ws = Wd[f"wind_speed_100m|{a}"]
            cube = (ws ** 3).resample("D").sum().reindex(d.index)
            tmp = Wd[f"temperature_2m|{a}"].resample("D").mean().reindex(d.index)
            r[f"solar_{lab}"] = _r2(mnorm(d["solar_pot"]).values, mnorm(rad).values[:, None])[0]
            r[f"wind_{lab}"] = _r2(d["wind_pot"].values, cube.values[:, None])[0]
            if lab == "weighted" and f"wind_cubed_100m|{a}" in Wd:
                cw = Wd[f"wind_cubed_100m|{a}"].resample("D").sum().reindex(d.index)
                r["wind_weighted_cubed"] = _r2(d["wind_pot"].values, cw.values[:, None])[0]
            dow = np.eye(7)[d.index.dayofweek][:, 1:]
            r[f"demand_{lab}"] = _r2(d["demand"].values, np.column_stack([tmp.values, tmp.values ** 2, dow]))[0]
            # hourly solar, daytime hours (radiation > 0 in either source): solar_pot vs radiation
            hr = Wd[f"shortwave_radiation|{a}"].reindex(h.index)
            day = (W1[f"shortwave_radiation|{a}"].reindex(h.index) > 0) | (W2[f"shortwave_radiation|{a}"].reindex(h.index) > 0)
            r[f"solar_hourly_{lab}"] = _r2(h["solar_pot"][day].values, hr[day].values[:, None])[0]
        rows.append(r)
    R = pd.DataFrame(rows).set_index("area").round(3)
    R.attrs["period"] = f"{pd.Timestamp(start).date()}..{end}"
    return R


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "fetch":
        for k in sys.argv[2:] or ["era5", "fc_day1"]:
            fetch(k)
    if cmd in ("weights", "all"):
        build_weights()
    if cmd in ("aggregate", "all"):
        w = pd.read_csv(os.path.join(WDIR, "weights.csv"), dtype={"snapshot": str})
        for k in sys.argv[2:] if cmd == "aggregate" and len(sys.argv) > 2 else ["era5", "fc_day1"]:
            aggregate(k, w)
    if cmd in ("validate", "all"):
        pd.set_option("display.width", 250)
        for fc in (False, True):
            R = validate(fc=fc)
            print(("fc_day1" if fc else "era5"), R.attrs["period"]); print(R.to_string())
            R.to_csv(os.path.join(WDIR, f"validation_{'fc_day1' if fc else 'era5'}.csv"))
