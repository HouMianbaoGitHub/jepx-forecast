"""Build occto/reserve_margin.csv.gz from 広域予備率Web公表システム CSVs (kks_05 = 翌々日, kks_02 = 翌日・当日)."""
import glob, io, os, re, sys
import pandas as pd

root = sys.argv[1]  # folder holding the downloaded OCCTO files
AREA = {"北海道": "Hokkaido", "東北": "Tohoku", "東京": "Tokyo", "中部": "Chubu", "北陸": "Hokuriku",
        "関西": "Kansai", "中国": "Chugoku", "四国": "Shikoku", "九州": "Kyushu", "沖縄": "Okinawa"}


def read(fn):
    raw = open(fn, "rb").read().decode("utf-8-sig")
    first, rest = raw.split("\n", 1)
    upd = re.search(r"(\d{4}/\d{2}/\d{2} \d{2}:\d{2})", first).group(1)
    df = pd.read_csv(io.StringIO(rest), dtype=str)
    df["file_update_jst"] = upd
    return df


frames = []
for t, vint in [("05", "D-2 (翌々日)"), ("02", "D final (翌日・当日, last update)")]:
    fs = sorted(glob.glob(os.path.join(root, "raw", "kks", f"kks_{t}_*.csv")))
    df = pd.concat([read(f) for f in fs], ignore_index=True)
    df["source_type"] = t
    df["vintage"] = vint
    frames.append(df)
df = pd.concat(frames, ignore_index=True)

num = ["広域ブロック需要(MW)", "広域ブロック供給力(MW)", "広域ブロック予備力(MW)", "広域予備率(%)", "広域使用率(%)",
       "エリア需要(MW)", "エリア供給力(MW)", "エリア予備力(MW)"]
for c in num:
    df[c] = pd.to_numeric(df[c], errors="coerce")
# 時刻 is the END of the 30-min slot (00:30 ... 24:00) -> convert to slot start
hh = df["時刻"].str.slice(0, 2).astype(int); mm = df["時刻"].str.slice(3, 5).astype(int)
df["datetime"] = pd.to_datetime(df["対象年月日"], format="%Y/%m/%d") + pd.to_timedelta(hh * 60 + mm - 30, unit="m")
df["area"] = df["エリア名"].map(AREA).fillna(df["エリア名"])
out = pd.DataFrame({
    "datetime": df["datetime"].dt.strftime("%Y-%m-%d %H:%M"),
    "area": df["area"],
    "reserve_margin_pct": df["広域予備率(%)"],
    "vintage": df["vintage"],
    "supply_MW": df["エリア供給力(MW)"],
    "demand_forecast_MW": df["エリア需要(MW)"],
    "area_reserve_MW": df["エリア予備力(MW)"],
    "area_reserve_margin_pct_calc": (100 * (df["エリア供給力(MW)"] - df["エリア需要(MW)"]) / df["エリア需要(MW)"]).round(3),
    "block_no": df["ブロックNo"],
    "block_demand_MW": df["広域ブロック需要(MW)"],
    "block_supply_MW": df["広域ブロック供給力(MW)"],
    "block_reserve_MW": df["広域ブロック予備力(MW)"],
    "block_usage_rate_pct": df["広域使用率(%)"],
    "file_update_jst": df["file_update_jst"],
})
out = out.sort_values(["vintage", "datetime", "area"]).drop_duplicates(["vintage", "datetime", "area"], keep="last")
out.to_csv(os.path.join(root, "reserve_margin.csv.gz"), index=False, compression="gzip")
print(out.shape)
print(out.groupby("vintage")["datetime"].agg(["min", "max", "count"]))
print(out.groupby("vintage")["reserve_margin_pct"].describe())
# publication-time evidence for 翌々日 (one file per target day)
d05 = df[df.source_type == "05"].drop_duplicates("対象年月日")[["対象年月日", "file_update_jst"]].copy()
d05["target"] = pd.to_datetime(d05["対象年月日"]); d05["upd"] = pd.to_datetime(d05["file_update_jst"])
d05["lead_h_before_D-1_10am"] = ((d05["target"] - pd.Timedelta(days=1) + pd.Timedelta(hours=10)) - d05["upd"]).dt.total_seconds() / 3600
d05[["対象年月日", "file_update_jst", "lead_h_before_D-1_10am"]].to_csv(os.path.join(root, "raw", "kks_05_update_times.csv"), index=False)
print(d05["lead_h_before_D-1_10am"].describe())
print("hour-of-day of last update:", d05["upd"].dt.hour.value_counts().sort_index().to_dict())
print("update day relative to D:", ((d05["upd"].dt.normalize() - d05["target"]).dt.days).value_counts().to_dict())
