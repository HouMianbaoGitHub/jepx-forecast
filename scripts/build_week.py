# -*- coding: utf-8 -*-
"""「直近 1 週間」ページ用データ docs/data/recent_week.json を作る（採点の後に実行）。
実績が公表済みの最新 7 日について、9 エリア × 48 コマの実績と予測を並べる。
予測の出所（優先順）：live = 締切前に発行した事前予測 > expost = 約定後に作った検証用予測 > backtest = バックテスト。
python scripts/build_week.py [--days 7]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from jepxfc import data as dt

DOCS = os.path.join(dt.ROOT, "docs", "data")
ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=7); args = ap.parse_args()

dates, AP, _, _ = dt.load_prices()
bt_path = os.path.join(DOCS, "backtest_daily.json")
bt = json.load(open(bt_path, encoding="utf-8"))["days"] if os.path.exists(bt_path) else {}


def forecast_for(day):
    f = os.path.join(DOCS, "forecasts", f"{day}.json")
    if os.path.exists(f):
        j = json.load(open(f, encoding="utf-8"))
        return j["models"]["transformer"], ("live" if j.get("ex_ante") else "expost")
    if day in bt:
        return bt[day]["transformer"], "backtest"
    return None, "none"


win = dates[-args.days:]
out = {"dates": [], "source": [], "unit": "JPY/kWh", "areas": {a: {"actual": [], "forecast": []} for a in dt.AREAS}}
err = {a: [] for a in dt.AREAS}
nerr = {a: [] for a in dt.AREAS}  # ナイーブ（Lago 他：月・土・日は 7 日前、他は前日）
for k, d in enumerate(win):
    day = str(d.date()); i = len(dates) - args.days + k
    fc, src = forecast_for(day)
    out["dates"].append(day); out["source"].append(src)
    for j, a in enumerate(dt.AREAS):
        act = [round(float(x), 2) for x in AP[i, j]]
        out["areas"][a]["actual"] += act
        if fc is None:
            out["areas"][a]["forecast"] += [None] * dt.S
        else:
            out["areas"][a]["forecast"] += fc[a]
            err[a] += list(np.abs(np.array(act) - np.array(fc[a])))
            lag = 7 if d.dayofweek in (0, 5, 6) else 1
            nerr[a] += list(np.abs(np.array(act) - AP[i - lag, j]))
out["mae"] = {a: (round(float(np.mean(e)), 3) if e else None) for a, e in err.items()}
allerr = sum(err.values(), [])
out["mae_all"] = round(float(np.mean(allerr)), 3) if allerr else None
out["naive_mae"] = {a: (round(float(np.mean(e)), 3) if e else None) for a, e in nerr.items()}
out["rmae"] = {a: (round(float(np.mean(err[a]) / np.mean(e)), 3) if e and np.mean(e) > 0 else None) for a, e in nerr.items()}
alln = sum(nerr.values(), [])
out["rmae_all"] = round(float(np.mean(allerr) / np.mean(alln)), 3) if alln and np.mean(alln) > 0 else None
out["generated_at"] = str(dt.now_jst())[:19]
out["source_note"] = "JEPX（日本卸電力取引所）スポット市場エリアプライス"
json.dump(out, open(os.path.join(DOCS, "recent_week.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("recent_week:", out["dates"][0], "~", out["dates"][-1], dict(zip(out["dates"], out["source"])), "MAE", out["mae_all"], "rMAE", out["rmae_all"])
