"""Standardise エリア需給実績 for Hokkaido, Tohoku, Tokyo into tso/<Area>.csv.gz.
python build_tso_east3.py [Hokkaido Tohoku Tokyo]   (TSO_DIR = folder holding raw/<Area>/; default ../data/tso)
"""
import glob, io, os, re, sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = os.environ.get("TSO_DIR") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "tso"))
RAW = os.path.join(BASE, "raw")

COLS = ["demand", "nuclear", "thermal", "thermal_lng", "thermal_coal", "thermal_oil",
        "thermal_other", "hydro", "geothermal", "biomass", "solar", "solar_curtailed", "wind",
        "wind_curtailed", "pumped", "battery", "interconnector", "other", "total"]

# header label (units stripped) -> standard column
MAP = {
    "エリア需要": "demand", "東京エリア需要": "demand",
    "原子力": "nuclear", "火力": "thermal",
    "火力(LNG)": "thermal_lng", "火力(石炭)": "thermal_coal", "火力(石油)": "thermal_oil",
    "火力(その他)": "thermal_other", "水力": "hydro", "地熱": "geothermal", "バイオマス": "biomass",
    "太陽光実績": "solar", "太陽光発電実績": "solar",
    "太陽光抑制量": "solar_curtailed", "太陽光出力制御量": "solar_curtailed",
    "風力実績": "wind", "風力発電実績": "wind",
    "風力抑制量": "wind_curtailed", "風力出力制御量": "wind_curtailed",
    "揚水": "pumped", "蓄電池": "battery", "連系線": "interconnector", "その他": "other",
    "合計": "total", "供給力合計": "total",
}
DROPPED = {"火力出力制御量", "バイオマス出力制御量"}  # present from FY2025/2026, not in target schema
dropped_stats = {}


def read_text(path):
    b = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return b.decode(enc), enc
        except UnicodeDecodeError:
            pass
    raise ValueError(path)


def clean_label(s):
    s = str(s).strip()
    s = re.sub(r"〔.*?〕", "", s)
    return s


def to_num(df):
    for c in df.columns:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip()
                              .replace({"": np.nan, "nan": np.nan, "None": np.nan}), errors="coerce")
    return df


def standardise(df, factor, src):
    """df: columns = Japanese labels (cleaned) + 'datetime'."""
    out = pd.DataFrame({"datetime": df["datetime"]})
    vals = {}
    for c in df.columns:
        if c == "datetime":
            continue
        if c in DROPPED:
            s = pd.to_numeric(df[c], errors="coerce")
            d = dropped_stats.setdefault(c, [0, 0, 0.0])
            d[0] += s.notna().sum(); d[1] += (s.fillna(0) != 0).sum(); d[2] = max(d[2], s.abs().max() * factor if s.notna().any() else 0)
            continue
        if c not in MAP:
            raise KeyError(f"unknown column {c!r} in {src}")
        vals[MAP[c]] = df[c] * factor
    for c in COLS:
        out[c] = vals.get(c, np.nan)
    out["source_file"] = os.path.basename(src)
    return out


def drop_empty(out):
    return out[out[COLS].notna().any(axis=1)]


# ---------------- format readers ----------------
def read_new_format(path):
    """'単位[MW平均]' monthly / realtime files: DATE,TIME,... (30-min, MW average)."""
    t, enc = read_text(path)
    lines = t.splitlines()
    assert "MW平均" in lines[0], path
    hdr_i = next(i for i, l in enumerate(lines) if l.startswith("DATE,TIME"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr_i:])), dtype=str)
    df.columns = [clean_label(c) for c in df.columns]
    df = df[df["DATE"].notna() & (df["DATE"].str.strip() != "")]
    dt = pd.to_datetime(df["DATE"].str.strip() + " " + df["TIME"].str.strip(), format="%Y/%m/%d %H:%M")
    df = to_num(df.drop(columns=["DATE", "TIME"]))
    df.insert(0, "datetime", dt.values)
    return drop_empty(standardise(df, 1.0, path)), enc


def read_hokkaido_daily(path):
    """denkiyoho daily file YYYYMMDD_hokkaido_jukyu.csv: 1st line 'UPDATE' stamp, header '年月日,時刻',
    units row '−,−,MW...', TIME like '0:00〜0:30' (start taken), values MW (30-min average)."""
    t, enc = read_text(path)
    lines = t.splitlines()
    hdr_i = next(i for i, l in enumerate(lines) if l.startswith("年月日,"))
    assert ",MW," in lines[hdr_i + 1], path
    body = [lines[hdr_i]] + [l for l in lines[hdr_i + 2:] if re.match(r"\d{4}/", l)]
    df = pd.read_csv(io.StringIO("\n".join(body)), dtype=str)
    df.columns = [clean_label(c).replace("（", "(").replace("）", ")") for c in df.columns]
    start = df["時刻"].str.split("[〜～~]", regex=True).str[0].str.strip()
    dt = pd.to_datetime(df["年月日"].str.strip() + " " + start, format="%Y/%m/%d %H:%M")
    df = to_num(df.drop(columns=["年月日", "時刻"]))
    df.insert(0, "datetime", dt.values)
    return drop_empty(standardise(df, 1.0, path)), enc


def read_hokkaido_old(path):
    """sup_dem_results_YYYY_Nq.csv/.xls: 単位[MWh], hourly, 月日 only on first row of day, 時刻 '0時'."""
    if path.endswith(".xls"):
        raw = pd.read_excel(path, header=None, dtype=object)
        enc = "xls"
        assert "MWh" in str(raw.iloc[0, 0])
        hdr = [clean_label(x) for x in raw.iloc[2]]
        df = raw.iloc[3:].copy(); df.columns = hdr
        d = df["月日"].apply(lambda x: pd.Timestamp(x).strftime("%Y/%m/%d") if pd.notna(x) else np.nan)
    else:
        t, enc = read_text(path)
        lines = t.splitlines()
        assert "MWh" in lines[0], path
        hdr_i = next(i for i, l in enumerate(lines) if l.startswith("月日,"))
        df = pd.read_csv(io.StringIO("\n".join(lines[hdr_i:])), dtype=str)
        df.columns = [clean_label(c) for c in df.columns]
        d = df["月日"].where(df["月日"].notna() & (df["月日"].astype(str).str.strip() != ""))
    df = df.assign(月日=d)
    df = df[df["時刻"].notna() & df["時刻"].astype(str).str.contains("時")].copy()
    df["月日"] = df["月日"].ffill()
    hour = df["時刻"].astype(str).str.replace("時", "").astype(int)
    dt = pd.to_datetime(df["月日"], format="%Y/%m/%d") + pd.to_timedelta(hour, unit="h")
    df = to_num(df.drop(columns=["月日", "時刻"]))
    df.insert(0, "datetime", dt.values)
    return drop_empty(standardise(df, 1.0, path)), enc  # MWh per hour == MW average


def read_tohoku_old(path):
    """juyo_YYYY_tohoku_NQ.csv: DATE_TIME + '〔MWh〕' columns, hourly, no total."""
    t, enc = read_text(path)
    df = pd.read_csv(io.StringIO(t), dtype=str)
    assert all("MWh" in c for c in df.columns[1:]), path
    df.columns = [clean_label(c) for c in df.columns]
    dt = pd.to_datetime(df["DATE_TIME"].str.strip(), format="%Y/%m/%d %H:%M")
    df = to_num(df.drop(columns=["DATE_TIME"]))
    df.insert(0, "datetime", dt.values)
    return drop_empty(standardise(df, 1.0, path)), enc


def read_tokyo_old(path):
    """area-YYYY.csv: 単位[万kWh], hourly, 3 header rows -> x10 to MW."""
    t, enc = read_text(path)
    lines = t.splitlines()
    assert "万kWh" in lines[0], path
    sub = [l for l in lines if l.startswith(",,,原子力")][0]
    names = ["DATE", "TIME", "東京エリア需要"] + [clean_label(x) for x in sub.split(",")[3:]]
    body = [l for l in lines if re.match(r"\d{4}/", l)]
    df = pd.read_csv(io.StringIO("\n".join(body)), header=None, names=names, dtype=str)
    dt = pd.to_datetime(df["DATE"].str.strip() + " " + df["TIME"].str.strip(), format="%Y/%m/%d %H:%M")
    df = to_num(df.drop(columns=["DATE", "TIME"]))
    df.insert(0, "datetime", dt.values)
    return drop_empty(standardise(df, 10.0, path)), enc


# ---------------- per-area assembly ----------------
def combine(parts, area):
    """parts: list of (priority, frame); lower priority number wins on duplicate timestamps."""
    frames = []
    for prio, f in parts:
        f = f.copy(); f["_prio"] = prio; frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["datetime", "_prio"]).drop_duplicates("datetime", keep="first")
    df = df.drop(columns="_prio").reset_index(drop=True)
    return df


def build(area):
    d = os.path.join(RAW, area)
    parts, encs = [], {}
    if area == "Hokkaido":
        for f in sorted(glob.glob(d + "/sup_dem_results_*.csv") + glob.glob(d + "/sup_dem_results_*.xls")):
            x, e = read_hokkaido_old(f); parts.append((1, x)); encs[os.path.basename(f)] = e
        for f in sorted(glob.glob(d + "/eria_jukyu_*_01.csv")):
            x, e = read_new_format(f); parts.append((1, x)); encs[os.path.basename(f)] = e
        # provisional daily file from denkiyoho (only today & yesterday are online)
        for f in sorted(glob.glob(d + "/denkiyoho/*_hokkaido_jukyu.csv")):
            x, e = read_hokkaido_daily(f); parts.append((2, x)); encs[os.path.basename(f)] = e
    elif area == "Tohoku":
        for f in sorted(glob.glob(d + "/juyo_*_tohoku_*Q.csv")):
            x, e = read_tohoku_old(f); parts.append((1, x)); encs[os.path.basename(f)] = e
        for f in sorted(glob.glob(d + "/eria_jukyu_*_02.csv")):
            x, e = read_new_format(f); parts.append((1, x)); encs[os.path.basename(f)] = e
        # provisional daily realtime files (current & previous month, not yet in monthly CSV)
        for f in sorted(glob.glob(d + "/rt_*/realtime_jukyu_*_02.csv")):
            x, e = read_new_format(f); parts.append((2, x)); encs[os.path.basename(f)] = e
    elif area == "Tokyo":
        for f in sorted(glob.glob(d + "/area-*.csv")):
            x, e = read_tokyo_old(f); parts.append((1, x)); encs[os.path.basename(f)] = e
        for f in sorted(glob.glob(d + "/eria_jukyu_*_03.csv")):
            x, e = read_new_format(f); parts.append((1, x)); encs[os.path.basename(f)] = e
    df = combine(parts, area)
    # thermal total for split-fuel files = sum of the four fuel columns (source gives no single total)
    split = df[["thermal_lng", "thermal_coal", "thermal_oil", "thermal_other"]]
    has_split = split.notna().any(axis=1) & df["thermal"].isna()
    df.loc[has_split, "thermal"] = split[has_split].sum(axis=1, min_count=1)
    df["provisional_realtime"] = df["source_file"].str.contains("realtime_jukyu|_hokkaido_jukyu")
    return df, encs


def report(area, df):
    print(f"\n########## {area}")
    print("rows", len(df), "range", df.datetime.min(), "->", df.datetime.max())
    step = df.datetime.diff().dt.total_seconds().div(60)
    print("step minutes counts:", step.value_counts().head(5).to_dict())
    # gaps: hourly before switch, 30-min after
    big = df[step > 60]
    print("gaps > 60 min:", len(big))
    print("duplicated datetimes:", int(df.datetime.duplicated().sum()))
    for i in big.index[:10]:
        print("   gap", df.datetime[i - 1], "->", df.datetime[i])
    first30 = df.datetime[step == 30].min()
    print("first 30-min step at", first30)
    print("populated columns:", [c for c in COLS if df[c].notna().any()])
    print("non-null share:", {c: round(df[c].notna().mean(), 3) for c in COLS if df[c].notna().any()})
    print("means:", {c: round(df[c].mean(), 1) for c in ["demand", "solar", "total"]})
    comp = [c for c in COLS if c not in ("demand", "total", "thermal_lng", "thermal_coal", "thermal_oil",
                                         "thermal_other", "solar_curtailed", "wind_curtailed")]
    s = df[comp].sum(axis=1, min_count=1)
    df_ = df.assign(sum_components=s, d_minus_total=df.demand - df.total, d_minus_sum=df.demand - s)
    print("demand-total abs: mean %.2f max %.1f ; demand-sum(components) abs: mean %.2f p99 %.1f max %.1f" % (
        df_.d_minus_total.abs().mean(), df_.d_minus_total.abs().max(),
        df_.d_minus_sum.abs().mean(), df_.d_minus_sum.abs().quantile(.99), df_.d_minus_sum.abs().max()))
    for day in ["2016-08-01", "2019-01-15", "2023-05-03", "2024-08-01", "2026-10-15"]:
        x = df_[df_.datetime.dt.strftime("%Y-%m-%d") == day]
        if len(x):
            print(f"  {day}: n={len(x)} demand={x.demand.mean():.0f} total={x.total.mean():.0f} "
                  f"sum_comp={x.sum_components.mean():.0f} solar={x.solar.mean():.0f}")
    bad = df_[df_.d_minus_sum.abs() > 50]
    print("rows |demand-sum|>50:", len(bad), "by year", bad.groupby(bad.datetime.dt.year).size().to_dict())
    if len(bad): print(bad[["datetime", "demand", "total", "sum_components", "source_file"]].head(5).to_string())
    print("per year rows:", df.groupby(df.datetime.dt.year).size().to_dict())


if __name__ == "__main__":
    for area in sys.argv[1:] or ["Hokkaido", "Tohoku", "Tokyo"]:
        dropped_stats.clear()
        df, encs = build(area)
        report(area, df)
        print("encodings:", pd.Series(encs).value_counts().to_dict())
        print("dropped extra columns (n, nonzero, max abs MW):", dropped_stats)
        print("provisional rows:", int(df.provisional_realtime.sum()))
        out = df[["datetime"] + COLS].copy()
        out["datetime"] = out["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S")
        out.to_csv(os.path.join(BASE, f"{area}.csv.gz"), index=False, compression="gzip")
