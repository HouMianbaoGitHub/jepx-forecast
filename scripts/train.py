# -*- coding: utf-8 -*-
"""モデル再学習（週 1 回）。直近 120 日を検証用（早期終了）に使い、残りで学習。
python scripts/train.py [--seeds 0 1 2] [--threads 4] [--skip-lear] [--only-lear]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from jepxfc import data as dt, models as md

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--skip-lear", action="store_true"); ap.add_argument("--only-lear", action="store_true")
ap.add_argument("--no-download", action="store_true")
args = ap.parse_args()
torch.set_num_threads(args.threads)
log = lambda m: print(m, flush=True)
os.makedirs(md.MODELS, exist_ok=True)

if not args.no_download:
    log("JEPX をダウンロード…"); dt.download_jepx()
dates, AP, SP, V = dt.load_prices()
hol = dt.load_holidays()
log("気象（ERA5）を取得…")
W = dt.to_daily(dt.weather_history_cached(update=not args.no_download), dates)
ok = ~np.isnan(W).any(axis=(1, 2, 3))
last = int(np.where(ok)[0].max())               # 気象実況が揃っている最終日まで学習に使う
assert ok[:last + 1].all(), "気象データに欠損があります"
N_VAL = 120
trv = np.arange(md.LOOK, last + 1); tr, va = trv[:-N_VAL], trv[-N_VAL:]
log(f"学習 {dates[tr[0]].date()}〜{dates[tr[-1]].date()}，検証 {dates[va[0]].date()}〜{dates[va[-1]].date()}")

CAL = md.calendar(dates, hol)
st = md.Stats.fit(AP[:tr[-1] + 1], V[:tr[-1] + 1], W[:tr[-1] + 1])
WN = st.wnorm(np.nan_to_num(W, nan=0.0))
info = {"trained_at": str(dt.now_jst())[:19], "train_start": str(dates[tr[0]].date()), "train_end": str(dates[tr[-1]].date()),
        "val_start": str(dates[va[0]].date()), "val_end": str(dates[va[-1]].date())}
t0 = time.time()

st.save(os.path.join(md.MODELS, "stats.json"))
if not args.only_lear:
    TOK = md.tokens(AP, SP, V, WN, CAL, st); FUT = md.future_tokens(TOK)
    for s in args.seeds:
        state, best = md.train_transformer(TOK, FUT, AP, st, tr, va, s, log=log)
        torch.save(state, os.path.join(md.MODELS, f"tf_s{s}.pt"))
        info[f"tf_s{s}_val_mae"] = round(best, 4); log(f"seed {s} 完了: val MAE {best:.3f} ({time.time() - t0:.0f}s)")

if not args.skip_lear:
    P = md.train_lear(AP, SP, V, CAL, WN, trv, log=log)
    np.savez_compressed(os.path.join(md.MODELS, "lear.npz"), **P)
    info["lear_train_end"] = str(dates[trv[-1]].date())

p = os.path.join(md.MODELS, "train_info.json")
old = json.load(open(p)) if os.path.exists(p) else {}
old.update(info); json.dump(old, open(p, "w"), indent=1, ensure_ascii=False)
log(f"完了 {time.time() - t0:.0f}s")
