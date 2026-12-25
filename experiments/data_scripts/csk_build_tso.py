"""Standardise Chugoku / Shikoku / Kyushu area supply-demand actuals (エリア需給実績).
Writes tso/<Area>.csv.gz for Chugoku, Shikoku, Kyushu only."""
import glob, io, os, sys, unicodedata, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
BASE = os.environ.get("TSO_DIR") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "tso"))   # raw files are expected in {BASE}/raw/<Area>/
RAW = f"{BASE}/raw"
COLS = ["demand", "nuclear", "thermal", "thermal_lng", "thermal_coal", "thermal_oil", "thermal_other",
        "hydro", "geothermal", "biomass", "solar", "solar_curtailed", "wind", "wind_curtailed",
        "pumped", "battery", "interconnector", "other", "total"]
CUTOVER = pd.Timestamp("2024-03-01")  # 30-min eria_jukyu files used from here on (all three areas)

NEW_MAP = {"エリア需要": "demand", "原子力": "nuclear", "火力(LNG)": "thermal_lng", "火力(石炭)": "thermal_coal",
           "火力(石油)": "thermal_oil", "火力(その他)": "thermal_other", "水力": "hydro", "地熱": "geothermal",
           "バイオマス": "biomass", "太陽光発電実績": "solar", "太陽光出力制御量": "solar_curtailed",
           "風力発電実績": "wind", "風力出力制御量": "wind_curtailed", "揚水": "pumped", "蓄電池": "battery",
           "連系線": "interconnector", "その他": "other", "合計": "total"}
DROPPED = {"火力出力制御量", "バイオマス出力制御量"}
BAD = []
DROPSTAT = {}
IC_CHECK = []


def num(s):
    s = s.astype(str).str.strip().str.replace(",", "", regex=False).str.replace('"', "", regex=False)
    s = s.str.replace("\u2212", "-", regex=False)
    out = pd.to_numeric(s, errors="coerce")
    bad = s[out.isna() & ~s.isin(["", "nan", "None", "-", "－", "−", "―", "‐", "ー"])]
    if len(bad):
        BAD.append(bad.unique()[:5].tolist())
    return out


def nk(x):
    return unicodedata.normalize("NFKC", str(x)).strip()


def read_text(path):
    b = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return b.decode(enc), enc
        except UnicodeDecodeError:
            pass
    raise ValueError(path)


def parse_new(path, area, flip_ic=False):
    """OCCTO-format eria_jukyu_YYYYMM_NN.csv, MW average per 30 min."""
    txt, enc = read_text(path)
    df = pd.read_csv(io.StringIO(txt), skiprows=1, header=0, dtype=str, keep_default_na=False)
    df.columns = [nk(c) for c in df.columns]
    unknown = set(df.columns) - set(NEW_MAP) - DROPPED - {"DATE", "TIME"}
    assert not unknown, (path, unknown)
    df = df[df["DATE"].str.strip() != ""]
    d = df["DATE"].str.strip()
    d = pd.to_datetime(d, format="%Y%m%d") if d.str.match(r"^\d{8}$").all() else pd.to_datetime(d, format="%Y/%m/%d")
    t = df["TIME"].str.strip().str.extract(r"^(\d{1,2}):(\d{2})").astype(int)
    mins = t[0] * 60 + t[1]
    end_lab = (mins.min() == 30) and (mins.max() == 1440)
    start_lab = (mins.min() == 0) and (mins.max() == 1410)
    assert end_lab or start_lab, (path, mins.min(), mins.max())
    dt = d + pd.to_timedelta(mins - (30 if end_lab else 0), unit="min")
    out = pd.DataFrame({"datetime": dt.values})
    for k, v in NEW_MAP.items():
        out[v] = num(df[k]).values if k in df.columns else np.nan
    for k in DROPPED & set(df.columns):
        v = num(df[k])
        st = DROPSTAT.setdefault((area, k), [0, 0, 0.0])
        st[0] += len(v); st[1] += int((v.fillna(0) != 0).sum()); st[2] = max(st[2], float(v.abs().max()))
    # sign check of interconnector against published total
    comps = ["nuclear", "thermal_lng", "thermal_coal", "thermal_oil", "thermal_other", "hydro", "geothermal",
             "biomass", "solar", "wind", "pumped", "battery", "other"]
    base = out[comps].sum(axis=1, min_count=1)
    e_plus = (base + out.interconnector - out.total).abs().mean()
    e_minus = (base - out.interconnector - out.total).abs().mean()
    IC_CHECK.append((area, os.path.basename(path), round(e_plus, 1), round(e_minus, 1)))
    if flip_ic:
        out["interconnector"] = -out["interconnector"]
    out["thermal"] = out[["thermal_lng", "thermal_coal", "thermal_oil", "thermal_other"]].sum(axis=1, min_count=4)
    return out, ("end" if end_lab else "start"), enc


def finish(frames, area):
    df = pd.concat(frames, ignore_index=True)[["datetime"] + COLS].sort_values("datetime")
    dup = df.duplicated("datetime", keep="last").sum()
    df = df.drop_duplicates("datetime", keep="last").reset_index(drop=True)
    print(f"[{area}] duplicate timestamps dropped: {dup}")
    return df


def chugoku():
    frames = []
    m = {"需要": "demand", "原子力": "nuclear", "火力": "thermal", "水力": "hydro", "地熱": "geothermal",
         "バイオマス": "biomass", "太陽光(実績)": "solar", "太陽光(抑制量)": "solar_curtailed",
         "風力(実績)": "wind", "風力(抑制量)": "wind_curtailed", "揚水": "pumped", "連系線潮流": "interconnector"}
    for p in sorted(glob.glob(f"{RAW}/Chugoku/kako-*.csv")):
        txt, enc = read_text(p)
        df = pd.read_csv(io.StringIO(txt), skiprows=2, header=0, dtype=str, keep_default_na=False)
        df.columns = [nk(c) for c in df.columns]
        assert set(m) <= set(df.columns), (p, df.columns)
        df = df[df["DATE"].str.strip() != ""]
        dt = pd.to_datetime(df["DATE"].str.strip() + " " + df["TIME"].str.strip(), format="%Y/%m/%d %H:%M")
        out = pd.DataFrame({"datetime": dt.values})
        for k, v in m.items():
            out[v] = num(df[k]).values  # MWh per hour == MW average
        frames.append(out[out.datetime < CUTOVER])
        print("Chugoku", os.path.basename(p), enc, len(out), out.datetime.min(), out.datetime.max())
    for p in sorted(glob.glob(f"{RAW}/Chugoku/eria_jukyu_*_07.csv")):
        out, lab, enc = parse_new(p, "Chugoku")
        frames.append(out[out.datetime >= CUTOVER])
        print("Chugoku", os.path.basename(p), lab, enc, len(out))
    return finish(frames, "Chugoku")


def shikoku():
    frames = []
    pos = {2: "demand", 3: "nuclear", 4: "thermal", 5: "hydro", 6: "geothermal", 7: "biomass", 8: "solar",
           9: "solar_curtailed", 10: "wind", 11: "wind_curtailed", 12: "pumped", 13: "interconnector", 14: "total"}
    for p in sorted(glob.glob(f"{RAW}/Shikoku/jukyu*.xlsx")):
        raw = pd.read_excel(p, header=None, dtype=object)
        hdr = [nk(x) for x in raw.iloc[7].tolist()]
        assert hdr[3] == "原子力" and hdr[13] == "連系線" and hdr[14] == "合計", (p, hdr)
        assert nk(raw.iloc[8, 9]) == "制御量" and nk(raw.iloc[8, 11]) == "制御量"
        assert "万" in nk(raw.iloc[5, 14])
        body = raw.iloc[9:].copy()
        body = body[pd.to_datetime(body[0], errors="coerce").notna()]
        date = pd.to_datetime(body[0]).dt.normalize()
        tm = body[1].astype(str).str.extract(r"(\d{1,2}):(\d{2})").astype(int)
        dt = date + pd.to_timedelta(tm[0] * 60 + tm[1], unit="min")
        out = pd.DataFrame({"datetime": dt.values})
        for i, v in pos.items():
            out[v] = num(body[i]).values * 10.0  # 万kW -> MW
        out = out.dropna(subset=list(pos.values()), how="all")
        frames.append(out[out.datetime < CUTOVER])
        print("Shikoku", os.path.basename(p), len(out), out.datetime.min(), out.datetime.max())
    for p in sorted(glob.glob(f"{RAW}/Shikoku/eria_jukyu_*_08.csv")):
        out, lab, enc = parse_new(p, "Shikoku")
        frames.append(out[out.datetime >= CUTOVER])
        print("Shikoku", os.path.basename(p), lab, enc, len(out))
    return finish(frames, "Shikoku")


def kyushu():
    frames = []
    pos = ["demand", "nuclear", "thermal", "hydro", "geothermal", "biomass", "solar", "solar_curtailed",
           "wind", "wind_curtailed", "pumped", "interconnector"]
    for p in sorted(glob.glob(f"{RAW}/Kyushu/area_jyukyu_jisseki_*.csv")):
        txt, enc = read_text(p)
        df = pd.read_csv(io.StringIO(txt), skiprows=1, header=0, dtype=str, keep_default_na=False)
        assert len(df.columns) == 13 and nk(df.columns[0]) == "DATE_TIME", p
        df = df[df.iloc[:, 0].str.strip() != ""]
        dt = pd.to_datetime(df.iloc[:, 0].str.strip(), format="%Y/%m/%d %H:%M")
        out = pd.DataFrame({"datetime": dt.values})
        for i, v in enumerate(pos):
            out[v] = num(df.iloc[:, i + 1]).values  # MWh per hour == MW average
        frames.append(out[out.datetime < CUTOVER])
        print("Kyushu", os.path.basename(p), enc, len(out), out.datetime.min(), out.datetime.max())
    for p in sorted(glob.glob(f"{RAW}/Kyushu/eria_jukyu_*_09.csv")):
        out, lab, enc = parse_new(p, "Kyushu", flip_ic=True)  # published export-positive -> import-positive
        frames.append(out[out.datetime >= CUTOVER])
        print("Kyushu", os.path.basename(p), lab, enc, len(out))
    return finish(frames, "Kyushu")


def check(df, area):
    print(f"\n===== {area} =====")
    print("rows", len(df), "range", df.datetime.min(), "->", df.datetime.max())
    old, new = df[df.datetime < CUTOVER], df[df.datetime >= CUTOVER]
    for name, part, freq in [("hourly", old, "h"), ("30min", new, "30min")]:
        full = pd.date_range(part.datetime.min(), part.datetime.max(), freq=freq)
        miss = full.difference(part.datetime)
        print(f"  {name}: rows {len(part)} {part.datetime.min()} -> {part.datetime.max()}, missing stamps {len(miss)}",
              list(miss[:5]))
        allnan = part[COLS].isna().all(axis=1).sum()
        print(f"    rows with all values NaN: {allnan}; demand NaN: {part.demand.isna().sum()}")
    print("non-null share:", {c: round(df[c].notna().mean(), 3) for c in COLS})
    print("means:", df[["demand", "solar", "total"]].mean().round(1).to_dict())
    comps = ["nuclear", "thermal", "hydro", "geothermal", "biomass", "solar", "wind", "pumped", "battery",
             "interconnector", "other"]
    s = df[comps].sum(axis=1, min_count=1)
    for name, part in [("hourly", df.datetime < CUTOVER), ("30min", df.datetime >= CUTOVER)]:
        r = (df.demand - s)[part]
        rt = (df.demand - df.total)[part]
        print(f"  {name}: |demand - sum(components)| mean {r.abs().mean():.1f}, p99 {r.abs().quantile(.99):.1f}, "
              f"max {r.abs().max():.0f}; |demand - total| mean {rt.abs().mean():.1f} (n={rt.notna().sum()})")
    for day in ["2016-08-03", "2020-01-15", "2023-05-03", "2025-07-20", df.datetime.max().strftime("%Y-%m-%d")]:
        d = df[df.datetime.dt.strftime("%Y-%m-%d") == day]
        if len(d):
            print(f"  {day}: n={len(d)} demand {d.demand.mean():.0f} total {d.total.mean():.0f} "
                  f"sum(comp) {s[d.index].mean():.0f} solar max {d.solar.max():.0f}")


if __name__ == "__main__":
    areas = sys.argv[1:] or ["Chugoku", "Shikoku", "Kyushu"]
    fns = {"Chugoku": chugoku, "Shikoku": shikoku, "Kyushu": kyushu}
    for area in areas:
        df = fns[area]()
        check(df, area)
        out = df.copy()
        out["datetime"] = out.datetime.dt.strftime("%Y-%m-%dT%H:%M:%S")
        out.to_csv(f"{BASE}/{area}.csv.gz", index=False, compression="gzip")
    print("\nnon-numeric tokens:", BAD[:20])
    print("dropped columns (area, col): [n, nonzero, max abs]:", DROPSTAT)
    print("interconnector sign check (area, file, err if +ic, err if -ic):")
    for r in IC_CHECK:
        print("  ", r)
