"""Probe ALFRED (St. Louis Fed real-time archive) to find when each observation first appeared.
For each requested vintage date V, record the latest non-null observation date and value in vintage V.
ALFRED's CSV endpoint returns at most 12 vintage columns; the first column behaves oddly, so we pad
with a dummy first vintage and ignore it.
Usage: python alfred_vintages.py SERIES mode outcsv
  mode = monthly  -> every 2nd day 2016-01-01..today
  mode = daily    -> every day in sampled windows (6 windows of 14 days per year)
"""
import sys, time, io, datetime as dt, urllib.request
import pandas as pd

ser, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
today = dt.date(2026, 12, 5)
if mode == "monthly":
    dates = [dt.date(2016, 1, 1) + dt.timedelta(days=i) for i in range(0, (today - dt.date(2016, 1, 1)).days + 1, 2)]
else:
    dates = []
    for y in range(2016, 2027):
        for m in (1, 3, 5, 7, 9, 11):
            d0 = dt.date(y, m, 3)
            dates += [d0 + dt.timedelta(days=i) for i in range(14)]
    dates = [d for d in dates if d <= today]

rows = []
chunk = 11
for k in range(0, len(dates), chunk):
    ds = dates[k:k + chunk]
    vd = [ds[0]] + ds
    url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=" + ",".join([ser] * len(vd))
           + "&vintage_date=" + ",".join(str(d) for d in vd))
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-data-client"})
            txt = urllib.request.urlopen(req, timeout=120).read().decode()
            break
        except Exception as e:
            print("retry", e, flush=True); time.sleep(10)
    else:
        continue
    df = pd.read_csv(io.StringIO(txt))
    cols = df.columns[2:]  # skip observation_date and dummy
    for c, d in zip(cols, ds):
        s = pd.to_numeric(df[c], errors="coerce")
        s.index = df["observation_date"]
        s = s.dropna()
        if len(s):
            rows.append((d, s.index[-1], s.iloc[-1]))
        else:
            rows.append((d, None, None))
    print(ser, ds[-1], flush=True)
    time.sleep(1.5)
pd.DataFrame(rows, columns=["vintage_date", "latest_obs", "latest_value"]).to_csv(out, index=False)
print("done", out)
