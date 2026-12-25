"""Download OCCTO 広域予備率Web公表システム CSVs (public download page, no login).
https://web-kohyo.occto.or.jp/kks-web-public/download
jhSybt: 05 block 翌々日, 02 block 翌日・当日, 06 interconnector 翌々日, 04 interconnector 翌日・当日
Max range 31 days; server only allows dates from April of the previous fiscal year.
"""
import sys, time, datetime as dt, urllib.request, os

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
start, end = dt.date(2025, 4, 1), dt.date(2026, 12, 8)
DAILY = ["05"]
types = sys.argv[2].split(",") if len(sys.argv) > 2 else ["05", "06", "02", "04"]
for t in types:
    d = start
    while d <= end:
        e = min(d + dt.timedelta(days=(0 if t in DAILY else 13)), end)
        fn = os.path.join(out, f"kks_{t}_{d:%Y%m%d}_{e:%Y%m%d}.csv")
        if not os.path.exists(fn):
            url = (f"https://web-kohyo.occto.or.jp/kks-web-public/download/downloadCsv?jhSybt={t}"
                   f"&tgtYmdFrom={d:%Y/%m/%d}&tgtYmdTo={e:%Y/%m/%d}")
            req = urllib.request.Request(url, headers={"User-Agent": "research-data-client"})
            r = urllib.request.urlopen(req, timeout=120)
            b = r.read()
            if b"<!doctype html>" in b[:200].lower():
                print("HTML (error?)", t, d, e, flush=True)
            else:
                open(fn, "wb").write(b)
                print(t, d, e, len(b), b[:40], flush=True)
            time.sleep(1.5)
        d = e + dt.timedelta(days=1)
