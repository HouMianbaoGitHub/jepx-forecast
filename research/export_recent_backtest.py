# -*- coding: utf-8 -*-
"""回测期最后 N 天的预测（Transformer＋气象预报、LEAR＋气象预报）导出到 docs/data/backtest_daily.json，
供「直近 1 週間」页面在事前预测尚未积累够 7 天时补位。只含我们自己的预测值，不含 JEPX 原始数据。
python research/export_recent_backtest.py <results_dir> [--days 28]"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from jepxfc import data as dt

ap = argparse.ArgumentParser(); ap.add_argument("res"); ap.add_argument("--days", type=int, default=28)
ap.add_argument("--test-end", default="2026-12-05"); args = ap.parse_args()
tf = np.mean([np.load(f) for f in sorted(glob.glob(os.path.join(args.res, "TF_weather_s?_fc.npy")))], 0)
lear = np.load(os.path.join(args.res, "LEAR_weather_fc.npy"))
assert tf.shape == lear.shape == (365, dt.NA, dt.S), tf.shape
days = pd.date_range(end=args.test_end, periods=365)
out = {"test_end": args.test_end, "note": "out-of-sample backtest; model trained up to 2025-08-07 (val to 2025-12-05)", "days": {}}
for k in range(365 - args.days, 365):
    out["days"][str(days[k].date())] = {
        "transformer": {a: [round(float(max(x, 0.01)), 2) for x in tf[k, i]] for i, a in enumerate(dt.AREAS)},
        "lear": {a: [round(float(max(x, 0.01)), 2) for x in lear[k, i]] for i, a in enumerate(dt.AREAS)}}
p = os.path.join(dt.ROOT, "docs", "data", "backtest_daily.json")
json.dump(out, open(p, "w", encoding="utf-8"), separators=(",", ":"))
print(p, len(out["days"]), "days", min(out["days"]), "~", max(out["days"]))
