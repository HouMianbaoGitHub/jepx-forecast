# -*- coding: utf-8 -*-
"""「履歴」ページ用データ：実績価格と予測（Transformer・LEAR・Naive）と誤差を月ごとに書き出す（採点の後に実行）。
出力：docs/data/history/index.json（月別・日別の誤差サマリー）と docs/data/history/YYYY-MM.json（30 分値）。
予測の出所：live = 締切前に発行した事前予測 / expost = 約定後の検証用 / backtest = バックテスト（過去データでの検証）。
python scripts/build_history.py"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from jepxfc import data as dt

DOCS = os.path.join(dt.ROOT, "docs", "data"); OUT = os.path.join(DOCS, "history"); os.makedirs(OUT, exist_ok=True)
dates, AP, _, _ = dt.load_prices(); pos = {str(d.date()): i for i, d in enumerate(dates)}
bt = json.load(open(os.path.join(DOCS, "backtest_daily.json"), encoding="utf-8"))["days"]
live = {}
for f in glob.glob(os.path.join(DOCS, "forecasts", "*.json")):
    j = json.load(open(f, encoding="utf-8")); live[j["target_date"]] = j

r2 = lambda v: [round(float(x), 2) for x in v]
start = min(bt); days = [d for d in pos if d >= start]
months, daily = {}, []
for day in sorted(days):
    i = pos[day]
    if day in live:
        j = live[day]; src = "live" if j.get("ex_ante") else "expost"
        tf, le = j["models"]["transformer"], j["models"]["lear"]
    elif day in bt:
        src, tf, le = "backtest", bt[day]["transformer"], bt[day]["lear"]
    else:
        continue
    nv = AP[i - 7] if dates[i].dayofweek in (0, 5, 6) else AP[i - 1]     # Naive：月・土・日は前週同日、他は前日
    m = months.setdefault(day[:7], {"month": day[:7], "dates": [], "source": [],
                                    "areas": {a: {"actual": [], "tf": [], "lear": [], "naive": []} for a in dt.AREAS}})
    m["dates"].append(day); m["source"].append(src)
    e = {"tf": [], "lear": [], "naive": []}
    for k, a in enumerate(dt.AREAS):
        y = AP[i, k]; A = m["areas"][a]
        A["actual"] += r2(y); A["tf"] += r2(tf[a]); A["lear"] += r2(le[a]); A["naive"] += r2(nv[k])
        e["tf"].append(np.abs(y - np.array(tf[a])).mean()); e["lear"].append(np.abs(y - np.array(le[a])).mean())
        e["naive"].append(np.abs(y - nv[k]).mean())
    daily.append({"date": day, "source": src, "mean": round(float(AP[i].mean()), 2),
                  **{f"mae_{k}": round(float(np.mean(v)), 3) for k, v in e.items()},
                  "mae_area": {a: round(float(x), 3) for a, x in zip(dt.AREAS, e["tf"])}})

for key, m in months.items():
    json.dump(m, open(os.path.join(OUT, f"{key}.json"), "w", encoding="utf-8"), separators=(",", ":"))
D = pd.DataFrame(daily)
summ = []
for key, g in D.groupby(D.date.str[:7]):
    summ.append({"month": key, "days": len(g), "mean": round(g["mean"].mean(), 2),
                 "sources": {s: int(n) for s, n in g.source.value_counts().items()},
                 **{k: round(float(g[k].mean()), 3) for k in ["mae_tf", "mae_lear", "mae_naive"]},
                 "mae_area": {a: round(float(np.mean([x[a] for x in g.mae_area])), 3) for a in dt.AREAS}})
tot = {k: round(float(D[k].mean()), 3) for k in ["mae_tf", "mae_lear", "mae_naive"]}
tot["mean"] = round(float(D["mean"].mean()), 3)                          # nMAE = MAE ÷ 平均実績価格
tot.update({f"nmae_{k[4:]}": round(tot[k] / tot["mean"], 4) for k in ["mae_tf", "mae_lear", "mae_naive"]})
index = {"first": D.date.min(), "last": D.date.max(), "days": len(D), "total": tot,
         "months": summ, "daily": [{k: v for k, v in r.items() if k != "mae_area"} for r in daily],
         "generated_at": str(dt.now_jst())[:19], "source_note": "JEPX（日本卸電力取引所）スポット市場エリアプライス"}
json.dump(index, open(os.path.join(OUT, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"history: {D.date.min()} ~ {D.date.max()}，{len(D)} 日，{len(months)} か月，全期間 MAE {tot}")
