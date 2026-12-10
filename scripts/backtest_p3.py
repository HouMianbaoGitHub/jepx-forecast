# -*- coding: utf-8 -*-
"""P3 の移植確認用バックテスト（研究 run_xp_tf.py --refit 30 と同じ設定）。ネット接続不要。
python scripts/backtest_p3.py --fold 2026-12-05 --members base nb skip h1 h2 h3 --seed 0 [--jepx DIR] [--threads 2]
  テスト期間 = fold 日までの 365 日。30 日ごとに、その日までの全データで再学習（最後の 120 日で早期終了）。
  正規化パラメータは fold 開始時のもので固定（研究と同じ）。出力 backtest/{fold}_{member}_s{seed}.npy"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from jepxfc import data as dt, models as md, p3, wweather as ww

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="2026-12-05"); ap.add_argument("--members", nargs="+", default=list(p3.MEMBERS))
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--jepx", default=None, help="spot_summary_*.csv と holidays.csv のあるフォルダ（省略時 cache/jepx）")
ap.add_argument("--refit", type=int, default=30); ap.add_argument("--out", default="backtest")
args = ap.parse_args(); torch.set_num_threads(args.threads)
if args.jepx:
    dt.CACHE = os.path.dirname(os.path.abspath(args.jepx)) if os.path.basename(args.jepx) == "jepx" else args.jepx
dates, AP, SP, V = dt.load_prices()
hol = set(pd.to_datetime(pd.read_csv(os.path.join(dt.CACHE, "jepx", "holidays.csv") if args.jepx else os.path.join(dt.CACHE, "holidays.csv")).iloc[:, 0], format="%Y/%m/%d"))
W = dt.to_daily(ww.history("era5", update=False), dates)
F1 = dt.to_daily(ww.history("fc_day1", update=False), dates)
WT = np.where(np.isnan(F1), W, F1)
CAL = md.calendar(dates, hol)
last = int(np.where(dates == pd.Timestamp(args.fold))[0][0]); test = np.arange(last - 364, last + 1)
trv0 = np.arange(p3.LOOK, test[0]); st = p3.Stats.fit(AP, V, W, trv0[:-120])
Y = p3.target(AP, st)
os.makedirs(args.out, exist_ok=True)
for m in args.members:
    fn = os.path.join(args.out, f"{args.fold}_{m}_s{args.seed}.npy")
    if os.path.exists(fn): continue
    t0 = time.time(); TOK, FUT = p3.tokens(AP, SP, V, W, WT, CAL, st, nb=p3.cfg(m)["nb"]); parts = []
    for i0 in range(0, len(test), args.refit):
        t = test[0] + i0; trv = np.arange(p3.LOOK, t)
        state, best = p3.train(m, TOK, FUT, Y, st, trv[:-120], trv[-120:], seed=args.seed, log=None)
        parts.append(p3.predict(m, state, TOK, FUT, Y, st, np.arange(t, min(t + args.refit, test[-1] + 1))))
        print(f"{m} {dates[t].date()} val {best:.3f} ({time.time() - t0:.0f}s)", flush=True)
    p = np.concatenate(parts); np.save(fn, p.astype(np.float32))
    print(f"== {m} fold {args.fold} s{args.seed}: MAE {np.abs(AP[test] - p).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
