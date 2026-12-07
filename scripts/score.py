# -*- coding: utf-8 -*-
"""約定後の採点（JST 10:10〜 数回）。ex_ante=True の予測だけを実績と比較し docs/data/track_record.json に追記。
python scripts/score.py [--no-download]"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from jepxfc import data as dt

DOCS = os.path.join(dt.ROOT, "docs", "data"); TR = os.path.join(DOCS, "track_record.json")
KEEP_SERIES = 60                                   # 時系列（実績・予測）を保持する日数
ap = argparse.ArgumentParser(); ap.add_argument("--no-download", action="store_true"); args = ap.parse_args()

if not args.no_download: dt.download_jepx()
dates, AP, _, _ = dt.load_prices()
idx = {str(d.date()): i for i, d in enumerate(dates)}
track = json.load(open(TR, encoding="utf-8")) if os.path.exists(TR) else {"days": []}
done = {d["date"] for d in track["days"]}
mae = lambda y, p: float(np.mean(np.abs(y - p)))
added = []
for f in sorted(glob.glob(os.path.join(DOCS, "forecasts", "*.json"))):
    j = json.load(open(f, encoding="utf-8")); t = j["target_date"]
    if not j.get("ex_ante") or t in done or t not in idx:
        continue
    y = AP[idx[t]]
    P = {m: np.array([v[a] for a in dt.AREAS]) for m, v in j["models"].items()}
    track["days"].append({
        "date": t, "issued_at": j["issued_at"],
        "mae": round(mae(y, P["transformer"]), 4), "mae_lear": round(mae(y, P["lear"]), 4),
        "mae_naive": round(mae(y, P["naive"]), 4),
        "mae_area": {a: round(mae(y[i], P["transformer"][i]), 4) for i, a in enumerate(dt.AREAS)},
        "actual": {a: [round(float(x), 2) for x in y[i]] for i, a in enumerate(dt.AREAS)},
        "forecast": j["models"]["transformer"]})
    added.append(t)

if not track["days"] or (not added and "nmae" in track.get("summary", {})):
    print("新たに採点できる予測はありません。"); sys.exit(0)        # 締切前に発行された予測がまだ無いときも正常終了
track["days"].sort(key=lambda d: d["date"])
for d in track["days"][:-KEEP_SERIES]:
    d.pop("actual", None); d.pop("forecast", None)
m = lambda k: float(np.mean([d[k] for d in track["days"]]))
track["summary"] = {"n": len(track["days"]), "first": track["days"][0]["date"], "last": track["days"][-1]["date"],
                    "mae": round(m("mae"), 4), "mae_lear": round(m("mae_lear"), 4), "mae_naive": round(m("mae_naive"), 4),
                    "rmae": round(m("mae") / m("mae_naive"), 4), "rmae_lear": round(m("mae_lear") / m("mae_naive"), 4)}
# nMAE = 平均絶対誤差 ÷ 同期間の平均実績価格（9 エリア・全コマ）。0.01 円の時間帯で発散する MAPE の代わり
pm = float(np.mean([AP[idx[d["date"]]].mean() for d in track["days"]]))
track["summary"].update(mean=round(pm, 4), nmae=round(m("mae") / pm, 4), nmae_lear=round(m("mae_lear") / pm, 4),
                        nmae_naive=round(m("mae_naive") / pm, 4))
track["source"] = "JEPX（日本卸電力取引所）スポット市場エリアプライス"
json.dump(track, open(TR, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("採点:", ", ".join(added) or "（再集計のみ）", "| 累計 MAE", track["summary"])
