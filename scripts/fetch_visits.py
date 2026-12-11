# -*- coding: utf-8 -*-
"""GoatCounter の累計アクセス数を docs/data/visits.json に保存する（値が変わったときだけ書く）。
ページは自サイトのこのファイルを読むので、閲覧者側で goatcounter.com が遮断されていても表示できる。
全体（TOTAL）の集計は遅れることがあるため、3 言語のトップページのカウント合計との大きい方を使う。失敗しても何もしない。"""
import json, os, sys, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepxfc import data as dt

P = os.path.join(dt.ROOT, "docs", "data", "visits.json")
BASE = "https://jepx-forecast.goatcounter.com/counter/"
PAGES = [urllib.parse.quote(f"/jepx-forecast/{l}", safe="") for l in ("", "en/", "zh/")]
today = str(dt.now_jst())[:10]


def get(p):
    try:
        with urllib.request.urlopen(f"{BASE}{p}.json", timeout=20) as r:
            return int("".join(c for c in str(json.load(r)["count"]) if c.isdigit()) or 0)
    except Exception as e:
        print("visits:", p, "skipped", e)
        return None


pages = [v for v in map(get, PAGES) if v is not None]
vals = [v for v in (get("TOTAL"), sum(pages) if pages else None) if v is not None]
if vals:
    n = max(vals)
    try:
        old = json.load(open(P, encoding="utf-8")).get("count")
    except Exception:
        old = None
    if old is None or n > old:
        json.dump({"count": n, "date": today}, open(P, "w", encoding="utf-8"))
    print("visits:", n)
