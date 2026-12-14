# -*- coding: utf-8 -*-
"""GoatCounter のアクセス統計を日ごとに保存する。トークンが無ければ何もしない（環境変数 GOATCOUNTER_TOKEN）。

  python scripts/visit_log.py              → docs/data/visits_daily.csv に日別集計を追記（公開リポジトリ用；個人情報なし）
  python scripts/visit_log.py --detail DIR → DIR/YYYY-MM-DD.json に時間別・ページ別・参照元・地域・ブラウザ等の API 応答をそのまま保存（ローカル保存用）

日の区切りは UTC（JST 9 時〜翌 9 時）：地域・ブラウザ・OS・画面サイズ・言語は GoatCounter が UTC の日単位でしか持たないため、
全項目を UTC 日にそろえる（時間別の値は detail の hourly 配列で JST に組み替えられる）。
前回保存した日の翌日から昨日（UTC）まで埋める（取りこぼしても次回追いつく）。
GoatCounter は IP アドレスを保存しないので、どちらの出力にも IP は含まれない。"""
import csv, datetime as D, json, os, sys, time, urllib.error, urllib.parse, urllib.request

BASE = "https://jepx-forecast.goatcounter.com/api/v0"
FIRST = D.date(2026, 12, 1)          # 計測開始前から取っても 0 が並ぶだけ
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "docs", "data", "visits_daily.csv")
HOURLY = ["toprefs"]                                            # 時間単位で集計される項目
DAILY = ["locations", "browsers", "systems", "sizes", "languages"]  # 日単位：end の日付も含まれるので end = 当日
COLS = ["date", "total", "ja", "en", "zh", "top_refs", "top_locations", "top_systems", "top_browsers", "top_sizes"]
TOKEN = os.environ.get("GOATCOUNTER_TOKEN", "").strip()


def api(path, **q):
    url = f"{BASE}{path}?" + urllib.parse.urlencode(q, doseq=True)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
    for i in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                time.sleep(0.3)                      # 上限 4 回/秒
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < 3:
                time.sleep(2 + 2 * i); continue
            raise


def window(day):
    """時間単位の項目用 [当日 0:00, 当日 23:59:59] UTC と、日単位の項目用（end = 当日 0:00）。"""
    return ({"start": f"{day}T00:00:00Z", "end": f"{day}T23:59:59Z"}, {"start": f"{day}T00:00:00Z", "end": f"{day}T00:00:00Z"})


def lang(path):
    p = path.lower()
    return "zh" if "/zh" in p else "en" if "/en" in p else "ja"


def fetch(day):
    w, wd = window(day)
    out = {"date": str(day), "day_utc": True, "total": api("/stats/total", **w)}
    try:                                         # ページ別（各日の hourly 配列つき）；1 日 100 ページを超えることは想定しない
        r = api("/stats/hits", limit=100, group="hour", **w)
    except urllib.error.HTTPError:
        r = api("/stats/hits", limit=100, **w)
    out["hits"], out["hits_more"] = r.get("hits", []), r.get("more", False)
    for p in HOURLY:
        out[p] = api(f"/stats/{p}", limit=100, **w).get("stats", [])
    for p in DAILY:
        out[p] = api(f"/stats/{p}", limit=100, **wd).get("stats", [])
    return out


def top(rows, n=5):
    rows = sorted(rows, key=lambda x: -x.get("count", 0))[:n]
    return ";".join(f"{(r.get('name') or r.get('id') or '(direct)').replace(';', ',')}:{r.get('count', 0)}" for r in rows if r.get("count"))


def row(d):
    by = {"ja": 0, "en": 0, "zh": 0}
    for h in d["hits"]:
        if not h.get("event"):
            by[lang(h.get("path", ""))] += h.get("count", 0)
    return {"date": d["date"], "total": d["total"].get("total", sum(by.values())), **by,
            "top_refs": top(d["toprefs"]), "top_locations": top(d["locations"]), "top_systems": top(d["systems"], 3),
            "top_browsers": top(d["browsers"], 3), "top_sizes": top(d["sizes"], 3)}


def days_after(last):
    y = D.datetime.now(D.timezone.utc).date() - D.timedelta(days=1)
    d = max(FIRST, last + D.timedelta(days=1)) if last else FIRST
    while d <= y:
        yield d; d += D.timedelta(days=1)


def main():
    if not TOKEN:
        print("visit_log: no GOATCOUNTER_TOKEN, skipped"); return
    detail = sys.argv[sys.argv.index("--detail") + 1] if "--detail" in sys.argv else None
    try:
        if detail:
            os.makedirs(detail, exist_ok=True)
            have = sorted(f[:10] for f in os.listdir(detail) if f.endswith(".json"))
            last = D.date.fromisoformat(have[-1]) if have else None
            for day in days_after(last):
                json.dump(fetch(day), open(os.path.join(detail, f"{day}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                print("visit_log detail:", day)
        else:
            rows = list(csv.DictReader(open(CSV, encoding="utf-8"))) if os.path.exists(CSV) else []
            last = D.date.fromisoformat(rows[-1]["date"]) if rows else None
            new = [row(fetch(day)) for day in days_after(last)]
            if new:
                with open(CSV, "a" if rows else "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, COLS)
                    if not rows: w.writeheader()
                    w.writerows(new)
            print("visit_log: added", len(new), "days")
    except Exception as e:                      # 統計は付随機能：失敗しても採点ジョブを止めない
        print("visit_log: failed", type(e).__name__, e)


if __name__ == "__main__":
    main()
