"""一般送配電事業者 9 社のエリア需給実績（30 分、MW 平均）を取得して標準列に揃える。

研究側 cache/fundamentals/collector_scripts/{build_tso_east3,csk_build_tso}.py と同じ列名・時刻規約（datetime = コマの開始）。
2024 年以降の共通様式 eria_jukyu_{YYYYMM}_{NN}.csv を当月・前月分だけ取得する（予測に要るのは d-40..d-2）。
北海道は月次ファイルの更新が週 1 回なので、でんき予報の日次ファイル（当日・前日分のみ公開）を cache/tso/ に貯める。
東北は月次ファイルが 1〜2 か月遅れるので、当月・前月の速報 zip（日次 CSV の束）を使う。
生データはコミットしない（cache/ は .gitignore、Actions ではキャッシュに保存）。
"""
import io
import os
import re
import time
import unicodedata
import urllib.request
import zipfile

import numpy as np
import pandas as pd

AREAS = ["Hokkaido", "Tohoku", "Tokyo", "Chubu", "Hokuriku", "Kansai", "Chugoku", "Shikoku", "Kyushu"]
COLS = ["demand", "nuclear", "thermal", "thermal_lng", "thermal_coal", "thermal_oil", "thermal_other", "hydro",
        "geothermal", "biomass", "solar", "solar_curtailed", "wind", "wind_curtailed", "pumped", "battery",
        "interconnector", "other", "total"]
MAP = {"エリア需要": "demand", "東京エリア需要": "demand", "原子力": "nuclear", "火力": "thermal",
       "火力(LNG)": "thermal_lng", "火力(石炭)": "thermal_coal", "火力(石油)": "thermal_oil", "火力(その他)": "thermal_other",
       "水力": "hydro", "地熱": "geothermal", "バイオマス": "biomass", "太陽光実績": "solar", "太陽光発電実績": "solar",
       "太陽光抑制量": "solar_curtailed", "太陽光出力制御量": "solar_curtailed", "風力実績": "wind", "風力発電実績": "wind",
       "風力抑制量": "wind_curtailed", "風力出力制御量": "wind_curtailed", "揚水": "pumped", "蓄電池": "battery",
       "連系線": "interconnector", "その他": "other", "合計": "total", "供給力合計": "total"}
DROPPED = {"火力出力制御量", "バイオマス出力制御量"}
MONTHLY = {
    "Hokkaido": "https://www.hepco.co.jp/network/con_service/public_document/supply_demand_results/csv/eria_jukyu_{ym}_01.csv",
    "Tohoku": "https://setsuden.nw.tohoku-epco.co.jp/common/demand/eria_jukyu_{ym}_02.csv",
    "Tokyo": "https://www.tepco.co.jp/forecast/html/images/eria_jukyu_{ym}_03.csv",
    "Chubu": "https://powergrid.chuden.co.jp/denki_yoho_content_data/eria_jukyu_{ym}_04.csv",
    "Hokuriku": "https://www.rikuden.co.jp/nw/denki-yoho/csv/eria_jukyu_{ym}_05.csv",
    "Kansai": "https://www.kansai-td.co.jp/interchange/denkiyoho/area-performance/eria_jukyu_{ym}_06.csv",
    "Chugoku": "https://www.energia.co.jp/nw/jukyuu/sys/eria_jukyu_{ym}_07.csv",
    "Shikoku": "https://www.yonden.co.jp/nw/supply_demand/csv/eria_jukyu_{ym}_08.csv",
    "Kyushu": "https://www.kyuden.co.jp/td_area_jukyu/csv/eria_jukyu_{ym}_09.csv",
}
HKD_DAILY = "https://denkiyoho.hepco.co.jp/area/data/{ymd}_hokkaido_jukyu.csv"
THK_ZIP = "https://setsuden.nw.tohoku-epco.co.jp/get_realtime_jukyu.php?year={y}&month={m}"
UA = "Mozilla/5.0 (jepx-forecast research client)"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "tso")


def _get(url, tries=3):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last = e
        except Exception as e:      # noqa: BLE001  一時的な通信エラーは再試行
            last = e
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"{url}: {last}")


def _text(b):
    for enc in ("utf-8-sig", "cp932"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    return b.decode("cp932", errors="replace")


def _label(s):
    s = unicodedata.normalize("NFKC", str(s)).strip()
    return re.sub(r"[〔\[].*?[〕\]]", "", s).strip()


def _std(df, dt):
    out = pd.DataFrame({"datetime": dt})
    vals = {}
    for c in df.columns:
        if c in DROPPED:
            continue
        if c not in MAP:
            raise KeyError(f"unknown TSO column {c!r}")
        vals[MAP[c]] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(), errors="coerce").values
    for c in COLS:
        out[c] = vals.get(c, np.nan)
    if out["thermal"].isna().all():
        out["thermal"] = out[["thermal_lng", "thermal_coal", "thermal_oil", "thermal_other"]].sum(axis=1, min_count=1)
    return out[out[[c for c in COLS if c != "thermal"]].notna().any(axis=1)]


def parse_std(b):
    """共通様式（1 行目 単位[MW平均]、DATE,TIME 見出し）。TIME が終了時刻表記（0:30..24:00）でも開始時刻に直す。"""
    lines = _text(b).splitlines()
    hi = next(i for i, l in enumerate(lines) if unicodedata.normalize("NFKC", l).replace('"', "").startswith("DATE,TIME"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hi:])), dtype=str, keep_default_na=False)
    df.columns = [_label(c) for c in df.columns]
    df = df[df["DATE"].str.strip() != ""]
    d = df["DATE"].str.strip()
    d = pd.to_datetime(d, format="%Y%m%d") if d.str.match(r"^\d{8}$").all() else pd.to_datetime(d, format="%Y/%m/%d")
    t = df["TIME"].str.strip().str.extract(r"^(\d{1,2}):(\d{2})").astype(int)
    mins = t[0] * 60 + t[1]
    end_lab = mins.max() == 1440 or (mins.min() == 30 and not (mins == 0).any())
    dt = d + pd.to_timedelta(mins - (30 if end_lab else 0), unit="min")
    return _std(df.drop(columns=["DATE", "TIME"]), dt.values)


def parse_hokkaido_daily(b):
    lines = _text(b).splitlines()
    hi = next(i for i, l in enumerate(lines) if l.startswith("年月日,"))
    body = [lines[hi]] + [l for l in lines[hi + 1:] if re.match(r"\d{4}/", l)]
    df = pd.read_csv(io.StringIO("\n".join(body)), dtype=str, keep_default_na=False)
    df.columns = [_label(c) for c in df.columns]
    start = df["時刻"].str.split("[〜～~]", regex=True).str[0].str.strip()
    dt = pd.to_datetime(df["年月日"].str.strip() + " " + start, format="%Y/%m/%d %H:%M")
    return _std(df.drop(columns=["年月日", "時刻"]), dt.values)


def _months(start, end):
    return [p.strftime("%Y%m") for p in pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")]


def _hokkaido_daily(start, end):
    """日次ファイルを cache/tso/hokkaido/ に保存（公開は当日・前日だけ）。保存済みの日も読む。"""
    d = os.path.join(CACHE, "hokkaido")
    os.makedirs(d, exist_ok=True)
    today = pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None).normalize()
    for day in (today - pd.Timedelta(days=1), today):
        fn = os.path.join(d, f"{day:%Y%m%d}.csv")
        b = _get(HKD_DAILY.format(ymd=f"{day:%Y%m%d}"))
        if b:
            with open(fn, "wb") as f:
                f.write(b)
    fr = []
    for day in pd.date_range(start, end):
        fn = os.path.join(d, f"{day:%Y%m%d}.csv")
        if os.path.exists(fn):
            try:
                fr.append(parse_hokkaido_daily(open(fn, "rb").read()))
            except Exception as e:  # noqa: BLE001
                print(f"  TSO Hokkaido daily {day:%Y-%m-%d}: {e}")
    return fr


def _tohoku_zip(ym):
    """速報 zip は当月・前月しかない（それ以外はリダイレクトの無限ループになる）→ 失敗したら月次ファイルだけ使う。"""
    try:
        b = _get(THK_ZIP.format(y=int(ym[:4]), m=int(ym[4:])), tries=1)
    except Exception:  # noqa: BLE001
        return []
    if not b or b[:2] != b"PK":
        return []
    z = zipfile.ZipFile(io.BytesIO(b))
    return [parse_std(z.read(n)) for n in sorted(z.namelist()) if n.lower().endswith(".csv")]


def fetch_area(area, start, end):
    """area の [start, end] の 30 分データ（datetime + COLS）。後から読んだ版（速報 → 月次）を優先。"""
    fr = []
    for ym in _months(start, end):
        if area == "Tohoku":
            fr += _tohoku_zip(ym)
        b = _get(MONTHLY[area].format(ym=ym))
        if b:
            fr.append(parse_std(b))
    if area == "Hokkaido":
        fr += _hokkaido_daily(start, end)
    if not fr:
        return pd.DataFrame(columns=["datetime"] + COLS)
    df = pd.concat(fr, ignore_index=True)
    df["n"] = df[COLS].notna().sum(axis=1)
    # 同じコマが複数ファイルにある場合は、値の多い行、同数なら後に読んだ行（月次 > 速報）
    df = df.reset_index().sort_values(["datetime", "n", "index"]).drop_duplicates("datetime", keep="last")
    df = df[(df.datetime >= pd.Timestamp(start)) & (df.datetime < pd.Timestamp(end) + pd.Timedelta(days=1))]
    return df[["datetime"] + COLS].reset_index(drop=True)


def fetch_all(start, end, areas=AREAS):
    out, info = {}, {}
    for a in areas:
        try:
            out[a] = fetch_area(a, start, end)
            info[a] = str(out[a].datetime.max()) if len(out[a]) else "none"
        except Exception as e:  # noqa: BLE001  1 社の失敗で全体を止めない（呼び出し側で 7 日まで前方補完）
            out[a] = pd.DataFrame(columns=["datetime"] + COLS)
            info[a] = f"error: {e}"
    return out, info
