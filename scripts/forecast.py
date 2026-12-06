# -*- coding: utf-8 -*-
"""翌日予測（毎朝 JST 8:30 頃）。対象日 = 明日。入札締切（前日 10:00）前に発行したものだけを ex_ante=True とする。
python scripts/forecast.py [--target YYYY-MM-DD] [--force]
  --target を過去日にすると検証用のバックフィル（ex_ante=False，予測実績には含めない）。"""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from jepxfc import data as dt, models as md

DOCS = os.path.join(dt.ROOT, "docs", "data"); FCDIR = os.path.join(DOCS, "forecasts")
ap = argparse.ArgumentParser()
ap.add_argument("--target"); ap.add_argument("--force", action="store_true")
ap.add_argument("--no-download", action="store_true")
args = ap.parse_args()
os.makedirs(FCDIR, exist_ok=True)

now = dt.now_jst()
target = pd.Timestamp(args.target) if args.target else now.normalize() + pd.Timedelta(days=1)
tstr = str(target.date()); path = os.path.join(FCDIR, f"{tstr}.json")
if os.path.exists(path) and not args.force:
    print(f"{tstr} の予測は発行済み。スキップ。"); sys.exit(0)

if not args.no_download: dt.download_jepx()
dates, AP, SP, V = dt.load_prices()
published = target in dates
deadline = target - pd.Timedelta(days=1) + pd.Timedelta(hours=9, minutes=55)
ex_ante = (not published) and now < deadline
if not ex_ante and not args.force:
    print(f"{tstr}: 締切後または約定済みのため発行しません（now={now}, published={published}）。"); sys.exit(0)

prev = target - pd.Timedelta(days=1)
if dates[-1] < prev:
    sys.exit(f"JEPX データが古い：最新 {dates[-1].date()}，必要 {prev.date()}")
k = int(np.where(dates == prev)[0][0]) + 1
dates, AP, SP, V = dates[:k], AP[:k], SP[:k], V[:k]
# 予測対象日を末尾に追加（価格は未知 → 0。モデルには「予測対象」フラグ付きで渡す）
dx = dates.append(pd.DatetimeIndex([target]))
APx, SPx, Vx = (np.concatenate([X, np.zeros((1,) + X.shape[1:])]) for X in (AP, SP, V))
CAL = md.calendar(dx, dt.load_holidays())

# 気象：過去は ERA5 実況、ERA5 未公開の直近日は予報 API の解析値、対象日は最新予報
W = np.full((len(dx), dt.NA, 3, 24), np.nan)
lo = len(dx) - md.LOOK - 8
W[lo:] = dt.to_daily(dt.weather_history_cached(update=not args.no_download), dx[lo:])
fc = dt.to_daily(dt.weather_forecast(past_days=40, forecast_days=3), dx[lo:])
miss = np.isnan(W[lo:]); W[lo:][miss] = fc[miss]
W[-1] = fc[-1]
if np.isnan(W[-md.LOOK - 1:]).any() or np.isnan(W[-8:]).any():
    sys.exit("気象データに欠損があります")
st = md.Stats.load(os.path.join(md.MODELS, "stats.json"))
WN = st.wnorm(np.nan_to_num(W, nan=0.0))

d = len(dx) - 1
TOK = md.tokens(APx, SPx, Vx, WN, CAL, st); FUT = md.future_tokens(TOK)
states = [torch.load(p, map_location="cpu") for p in sorted(glob.glob(os.path.join(md.MODELS, "tf_s*.pt")))]
lear = dict(np.load(os.path.join(md.MODELS, "lear.npz")))
preds = {"transformer": md.predict_transformer(states, TOK, FUT, d, st),
         "lear": md.predict_lear(lear, APx, SPx, Vx, CAL, WN, d),
         "naive": md.predict_naive(APx, dx, d)}
preds = {m: np.clip(p, 0.01, None) for m, p in preds.items()}        # JEPX の下限 0.01 円
as_dict = lambda p: {a: [round(float(x), 2) for x in p[i]] for i, a in enumerate(dt.AREAS)}
info = json.load(open(os.path.join(md.MODELS, "train_info.json")))

out = {"target_date": tstr, "issued_at": str(now)[:19], "ex_ante": bool(ex_ante),
       "deadline": str(deadline)[:19], "main_model": "transformer",
       "model_label": f"Transformer ×{len(states)}",
       "trained_through": info.get("val_end"), "unit": "JPY/kWh",
       "models": {m: as_dict(p) for m, p in preds.items()}}
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
with open(os.path.join(FCDIR, f"{tstr}.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["date", "slot", "time", "area", "transformer", "lear", "naive"])
    for i, a in enumerate(dt.AREAS):
        for s in range(dt.S):
            w.writerow([tstr, s + 1, f"{s // 2:02d}:{30 * (s % 2):02d}", a] +
                       [round(float(preds[m][i, s]), 2) for m in ["transformer", "lear", "naive"]])
if ex_ante or not os.path.exists(os.path.join(DOCS, "forecast_latest.json")):
    latest = {"target_date": tstr, "issued_at": out["issued_at"], "model_label": out["model_label"], "ex_ante": out["ex_ante"],
              "forecast": out["models"]["transformer"], "lear": out["models"]["lear"],
              "reference_date": str(prev.date()), "reference": as_dict(AP[-1])}
    json.dump(latest, open(os.path.join(DOCS, "forecast_latest.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{tstr} 予測発行（ex_ante={ex_ante}）：全エリア平均 {preds['transformer'].mean():.2f} 円/kWh")
