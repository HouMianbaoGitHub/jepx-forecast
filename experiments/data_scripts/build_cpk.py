"""Standardise area supply-demand actuals (エリア需給実績) for Chubu, Hokuriku, Kansai.
Usage: python -I build_cpk.py <tso_dir>
"""
import sys, io, re, glob, os
import pandas as pd
import numpy as np

TSO = sys.argv[1]
RAW = os.path.join(TSO, "raw")
OUTCOLS = ["demand", "nuclear", "thermal", "thermal_lng", "thermal_coal", "thermal_oil",
           "thermal_other", "hydro", "geothermal", "biomass", "solar", "solar_curtailed",
           "wind", "wind_curtailed", "pumped", "battery", "interconnector", "other", "total"]


def norm(s):
    s = str(s)
    s = s.replace("（", "(").replace("）", ")").replace("〔", "[").replace("〕", "]")
    s = re.sub(r"\[.*?\]", "", s)
    return s.strip()


def map_col(name):
    n = norm(name)
    if n == "" or n.startswith("Unnamed"):
        return None
    table = {
        "エリア需要": "demand", "原子力": "nuclear", "火力": "thermal",
        "火力(LNG)": "thermal_lng", "火力(石炭)": "thermal_coal", "火力(石油)": "thermal_oil",
        "火力(その他)": "thermal_other", "水力": "hydro", "地熱": "geothermal", "バイオマス": "biomass",
        "太陽光発電実績": "solar", "太陽光実績": "solar", "太陽光(実績)": "solar",
        "太陽光出力制御量": "solar_curtailed", "太陽光抑制量": "solar_curtailed", "太陽光(出力制御量)": "solar_curtailed",
        "風力発電実績": "wind", "風力実績": "wind", "風力(実績)": "wind",
        "風力出力制御量": "wind_curtailed", "風力抑制量": "wind_curtailed", "風力(出力制御量)": "wind_curtailed",
        "揚水": "pumped", "蓄電池": "battery", "連系線": "interconnector", "その他": "other", "合計": "total",
        # Kansai old: combined two-row header
        "太陽光実績": "solar", "太陽光抑制量": "solar_curtailed",
    }
    if n in table:
        return table[n]
    if n in ("火力出力制御量", "バイオマス出力制御量"):
        return None  # not in the requested schema (new columns from FY2026)
    raise ValueError(f"unmapped column {name!r}")


def read_text(path):
    with open(path, "rb") as f:
        b = f.read()
    for enc in ("cp932", "utf-8-sig"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    raise


def parse(path, factor):
    """Return DataFrame indexed by datetime with OUTCOLS (units -> MW avg)."""
    txt = read_text(path)
    lines = txt.splitlines()
    # header line = first line containing エリア需要 and a DATE column, or the names line
    hi = next(i for i, l in enumerate(lines) if "エリア需要" in l and "原子力" in l)
    hdr = lines[hi].split(",")
    data_start = hi + 1
    if hdr[0] == "" and lines[hi + 1].startswith("DATE"):  # Hokuriku old: names row then DATE,TIME,MWh row
        names = hdr
        data_start = hi + 2
        hdr = ["DATE", "TIME"] + names[2:]
    elif hdr[0] == "DATE_TIME":  # Kansai old: previous row holds 太陽光/風力 group labels
        top = lines[hi - 1].split(",")
        hdr = [(t + norm(h)) if t else h for t, h in zip(top + [""] * len(hdr), hdr)]
    df = pd.read_csv(io.StringIO("\n".join(lines[data_start:])), header=None, dtype=str)
    df = df.iloc[:, :len(hdr)]
    df.columns = hdr[:df.shape[1]]
    if "DATE_TIME" in df.columns:
        dt = pd.to_datetime(df["DATE_TIME"].str.strip(), format="%Y/%m/%d %H:%M")
        vals = df.drop(columns=["DATE_TIME"])
    else:
        d = df["DATE"].str.strip(); t = df["TIME"].str.strip()
        dt = pd.to_datetime(d + " " + t, format="%Y/%m/%d %H:%M")
        vals = df.drop(columns=["DATE", "TIME"])
    out = pd.DataFrame(index=pd.DatetimeIndex(dt, name="datetime"), columns=OUTCOLS, dtype=float)
    for c in vals.columns:
        m = map_col(c)
        if m is None:
            continue
        v = pd.to_numeric(vals[c].str.replace(",", "").str.strip().replace("", np.nan), errors="coerce").values
        out[m] = v * factor
    out = out[out.notna().any(axis=1)]  # drop placeholder rows for future periods
    return out


def combine(parts):
    """parts: list of DataFrames in priority order (later overrides earlier on identical timestamps)."""
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def write(area, df):
    df = df.reset_index()
    df["datetime"] = df["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S+09:00")
    p = os.path.join(TSO, f"{area}.csv.gz")
    df[["datetime"] + OUTCOLS].to_csv(p, index=False, compression="gzip", float_format="%.6g")
    print("wrote", p)


def build_chubu():
    r = os.path.join(RAW, "Chubu")
    hourly = [parse(f, 1.0) for f in sorted(glob.glob(os.path.join(r, "20??_areabalance_current_term.csv")))]
    h = pd.concat(hourly)
    h = h[h.index < "2024-03-01"]  # March 2024 is also available at 30-min; keep the 30-min version
    zips = sorted(glob.glob(os.path.join(r, "unz_eria_jukyu_20??", "eria_jukyu_*_04.csv")))
    halfs = {os.path.basename(f): f for f in zips}
    # loose current-month files only for months not in the (revised) annual zip
    for f in sorted(glob.glob(os.path.join(r, "eria_jukyu_*_04.csv"))):
        halfs.setdefault(os.path.basename(f), f)
    print("Chubu 30-min files:", sorted(halfs))
    hh = pd.concat([parse(f, 1.0) for f in sorted(halfs.values())])
    return combine([h, hh])


def build_hokuriku():
    r = os.path.join(RAW, "Hokuriku")
    h = pd.concat([parse(f, 1.0) for f in sorted(glob.glob(os.path.join(r, "area_jisseki_rikuden*.csv")))])
    hh = pd.concat([parse(f, 1.0) for f in sorted(glob.glob(os.path.join(r, "eria_jukyu_*_05.csv")))])
    return combine([h, hh])


def build_kansai():
    r = os.path.join(RAW, "Kansai")
    h = pd.concat([parse(f, 1.0) for f in sorted(glob.glob(os.path.join(r, "area_jyukyu_jisseki_20??.csv")))])
    h = h[h.index < "2024-03-01"]
    hh = pd.concat([parse(f, 1.0) for f in sorted(glob.glob(os.path.join(r, "eria_jukyu_*_06.csv")))])
    return combine([h, hh])


def check(area, df, cut="2024-03-01"):
    print(f"\n===== {area}")
    print("rows", len(df), "range", df.index.min(), "->", df.index.max())
    print("dup index:", df.index.duplicated().sum())
    step = df.index.to_series().diff().value_counts().head(5)
    print("step counts:\n", step.to_string())
    print("populated cols:", [c for c in OUTCOLS if df[c].notna().any()])
    print("non-null frac:\n", df.notna().mean().round(3).to_string())
    print("means: demand %.0f solar %.0f total %.0f" % (df.demand.mean(), df.solar.mean(), df.total.mean()))
    # balance check: sum of supply components vs demand
    supply = ["nuclear", "thermal", "thermal_lng", "thermal_coal", "thermal_oil", "thermal_other", "hydro",
              "geothermal", "biomass", "solar", "wind", "pumped", "battery", "interconnector", "other"]
    s = df[supply].sum(axis=1, min_count=1)
    resid = (s - df.demand)
    for per, sub in [("<cut", resid[resid.index < cut]), (">=cut", resid[resid.index >= cut])]:
        if len(sub):
            print(f"sum(components)-demand {per}: mean {sub.mean():.1f} p1 {sub.quantile(.01):.0f} p99 {sub.quantile(.99):.0f}")
    t = df.total.dropna()
    if len(t):
        print("total-demand: mean %.2f max|.| %.0f" % ((t - df.demand[t.index]).mean(), (t - df.demand[t.index]).abs().max()))
    for day in ["2016-08-01", "2020-05-03", "2024-08-01", "2026-11-15"]:
        d = df.loc[day:day + " 23:59"]
        if len(d):
            print(day, "n=%d demand mean %.0f, sumcomp mean %.0f, total mean %s, solar max %.0f" % (
                len(d), d.demand.mean(), s.loc[d.index].mean(), "%.0f" % d.total.mean() if d.total.notna().any() else "NaN", d.solar.max()))
    # gaps
    for res, sub in [("1h", df[df.index < cut]), ("30min", df[df.index >= cut])]:
        if len(sub):
            full = pd.date_range(sub.index.min(), sub.index.max(), freq=res)
            miss = full.difference(sub.index)
            print(f"missing {res} stamps in its era: {len(miss)}", list(miss[:5]))


if __name__ == "__main__":
    for area, fn in [("Chubu", build_chubu), ("Hokuriku", build_hokuriku), ("Kansai", build_kansai)]:
        df = fn()
        check(area, df, "2024-04-01" if area == "Hokuriku" else "2024-03-01")
        write(area, df)
