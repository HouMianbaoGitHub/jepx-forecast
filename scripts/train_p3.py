# -*- coding: utf-8 -*-
"""P3（構造の異なる Transformer 6 本）の再学習（週 1 回）。直近 120 日で早期終了、残りで学習。
python scripts/train_p3.py --members base nb ... [--threads 1] [--no-download] [--weather-only]
  気象は人口・設備容量加重（jepxfc.wweather）。学習時の予測対象日の気象は前日発表の予報（無い日は実況）。
  出力 models/p3_stats.json, models/p3_{member}.pt, models/train_info.json（p3_* の項目）"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from jepxfc import data as dt, models as md, p3, wweather as ww

ap = argparse.ArgumentParser()
ap.add_argument("--members", nargs="+", default=list(p3.MEMBERS))
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-download", action="store_true", help="JEPX・気象を取得しない（キャッシュのみ）")
ap.add_argument("--weather-only", action="store_true", help="加重気象のキャッシュ更新だけ行う")
args = ap.parse_args(); torch.set_num_threads(args.threads)
log = lambda m: print(m, flush=True)
if args.weather_only:
    for k in ("era5", "fc_day1"):
        h = ww.history(k, update=True); log(f"加重気象 {k}: 〜{h.dropna().index.max()}")
    sys.exit(0)
os.makedirs(md.MODELS, exist_ok=True)
if not args.no_download: dt.download_jepx()
dates, AP, SP, V = dt.load_prices()
CAL = md.calendar(dates, dt.load_holidays())
W = dt.to_daily(ww.history("era5", update=False), dates)
F1 = dt.to_daily(ww.history("fc_day1", update=False), dates)
WT = np.where(np.isnan(F1), W, F1)
ok = ~np.isnan(W).any(axis=(1, 2, 3)); last = int(np.where(ok)[0].max())    # 実況が揃っている最終日まで
assert ok[p3.LOOK:last + 1].all(), "加重気象に欠損があります"
trv = np.arange(p3.LOOK, last + 1); tr, va = trv[:-120], trv[-120:]
log(f"学習 {dates[tr[0]].date()}〜{dates[tr[-1]].date()}，検証 {dates[va[0]].date()}〜{dates[va[-1]].date()}")
st = p3.Stats.fit(AP, V, W, tr)
st.save(os.path.join(md.MODELS, "p3_stats.json"))     # 並列実行でも同じデータなら同じ値（--weather-only で先に気象を更新しておく）
Y = p3.target(AP, st); info = {"p3_train_end": str(dates[tr[-1]].date()), "p3_val_end": str(dates[va[-1]].date())}
t0 = time.time()
for m in args.members:
    TOK, FUT = p3.tokens(AP, SP, V, W, WT, CAL, st, nb=p3.cfg(m)["nb"])
    state, best = p3.train(m, TOK, FUT, Y, st, tr, va, seed=args.seed, log=log)
    torch.save(state, os.path.join(md.MODELS, f"p3_{m}.pt"))
    info[f"p3_{m}_val_mae"] = round(best, 4); log(f"{m} 完了: val MAE {best:.3f} ({time.time() - t0:.0f}s)")
p = os.path.join(md.MODELS, f"train_info_p3_{'_'.join(args.members)}.json")
json.dump(info, open(p, "w"), indent=1, ensure_ascii=False)
log(f"完了 {time.time() - t0:.0f}s")
