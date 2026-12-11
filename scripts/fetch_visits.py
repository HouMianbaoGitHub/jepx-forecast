# -*- coding: utf-8 -*-
"""GoatCounter の累計アクセス数を docs/data/visits.json に保存する（1 日 1 回まで）。
ページは自サイトのこのファイルを読むので、閲覧者側で goatcounter.com が遮断されていても表示できる。失敗しても何もしない。"""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepxfc import data as dt

P = os.path.join(dt.ROOT, "docs", "data", "visits.json")
today = str(dt.now_jst())[:10]
try:
    if json.load(open(P, encoding="utf-8")).get("date") == today:
        sys.exit(0)
except Exception:
    pass
try:
    with urllib.request.urlopen("https://jepx-forecast.goatcounter.com/counter/TOTAL.json", timeout=20) as r:
        n = int(str(json.load(r)["count"]).replace(",", "").replace("\u202f", "").replace(" ", ""))
    json.dump({"count": n, "date": today}, open(P, "w", encoding="utf-8"))
    print("visits:", n)
except Exception as e:
    print("visits: skipped", e)
