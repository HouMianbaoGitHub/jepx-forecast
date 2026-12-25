# -*- coding: utf-8 -*-
"""JEPX スポット市場 入札カーブ（売り・買い入札量の累積, MW）を受渡日ごとに取得して gzip 保存。
出典：日本卸電力取引所（JEPX）https://www.jepx.jp/electricpower/market-data/spot/bid_curves.html
（利用条件：出所を明示。公開は 2022-06-01 受渡分から）
列：電力受渡日, 商品コード(1-48), 入札価格(円/kWh), 売入札量累積(MW), 買入札量累積(MW), 分断エリア連番（空＝全国）
python fetch_bidcurves.py [--start 2022-06-01] [--end today+1] [--sleep 2]
既存ファイルはスキップ（再実行で続きから）。"""
import argparse, gzip, os, time, urllib.request
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2022-06-01"); ap.add_argument("--end", default=None); ap.add_argument("--sleep", type=float, default=2.0)
ap.add_argument("--kind", default="spot_bid_curves", choices=["spot_bid_curves", "spot_splitting_areas"])   # 後者：分断エリア連番→エリアグループ
args = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "jepx_bidcurves" if args.kind == "spot_bid_curves" else "jepx_splitting"); os.makedirs(OUT, exist_ok=True)
end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
URL = f"https://www.jepx.jp/js/csv_read.php?dir={args.kind}&file={args.kind}_" + "{}.csv"
HDR = {"User-Agent": "Mozilla/5.0 (research; jepx-forecast)", "Cache-Control": "no-cache",
       "Referer": "https://www.jepx.jp/electricpower/market-data/spot/bid_curves.html"}
ok = miss = skip = 0
for d in pd.date_range(args.start, end):
    k = d.strftime("%Y%m%d"); fn = os.path.join(OUT, f"{k}.csv.gz")
    if os.path.exists(fn): skip += 1; continue
    for attempt in range(4):
        try:
            b = urllib.request.urlopen(urllib.request.Request(URL.format(k), headers=HDR), timeout=60).read(); break
        except Exception as e:
            print(k, "retry", attempt, e, flush=True); time.sleep(10 * (attempt + 1)); b = b""
    if b.startswith("電力受渡日".encode("utf-8")) or b[3:].startswith("電力受渡日".encode("utf-8")):
        with gzip.open(fn, "wb") as f: f.write(b)
        ok += 1
    else:
        miss += 1; print(k, "no data", len(b), flush=True)
    if (ok + miss) % 50 == 0: print(f"{k} ok={ok} miss={miss} skip={skip}", flush=True)
    time.sleep(args.sleep)
print(f"done ok={ok} miss={miss} skip={skip}", flush=True)
