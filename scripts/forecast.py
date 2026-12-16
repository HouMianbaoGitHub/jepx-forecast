# -*- coding: utf-8 -*-
"""翌日予測（毎朝 JST 6:15 頃）。対象日 = 明日。入札締切（前日 10:00）前に発行したものだけを ex_ante=True とする。
python scripts/forecast.py [--target YYYY-MM-DD] [--force]
  --target を過去日にすると検証用のバックフィル（ex_ante=False，予測実績には含めない）。"""
import argparse, csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, torch
from jepxfc import data as dt, models as md, om

DOCS = os.path.join(dt.ROOT, "docs", "data"); FCDIR = os.path.join(DOCS, "forecasts")
ap = argparse.ArgumentParser()
ap.add_argument("--target"); ap.add_argument("--force", action="store_true")
ap.add_argument("--no-download", action="store_true")
args = ap.parse_args()
os.makedirs(FCDIR, exist_ok=True)

now = dt.now_jst()
# GitHub の schedule が大幅に遅れて 0 時を過ぎると「明日」が 1 日先にずれ、古い気象で早すぎる予測を発行してしまう。6 時前は発行しない。
if not args.target and not args.force and now.hour < 6:
    print(f"JST 6 時前（{now:%H:%M}）の遅延起動のため発行しません。6:15 頃の回で発行します。"); sys.exit(0)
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
lo = len(dx) - md.LOOK - 16          # 参照 28 日 + 前日 + バイアス補正の後追い計算用 7 日
try:
    W[lo:] = dt.to_daily(dt.weather_archive(dx[lo], dx[-2]), dx[lo:])   # 直近 40 日分だけ取得
except Exception as e:                                                   # archive API が落ちても予報 API の解析値（過去 40 日）で続行
    print(f"警告：ERA5 archive の取得に失敗（{e}）。予報 API の解析値で代用します。")
# 予報が取れないときは cache/ のスナップショット（前日の採点時などに保存）で続行する（om.py）
wage = {}
raw, wage["area"] = om.with_snapshot(dt.CACHE, "area", lambda: dt.weather_forecast(past_days=46, forecast_days=3), target)
fc = dt.to_daily(raw, dx[lo:])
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
tf_raw = md.predict_transformer(states, TOK, FUT, d, st)
label = f"Transformer ×{len(states)}"
# P3（構造の異なる Transformer 6 本の平均、加重気象）。モデルが揃っていればこれを主予測にする。
# 加重気象の取得などで失敗した場合は旧 Transformer（tf_s*.pt）で発行を続ける（予測を出せない日を作らない）。
from jepxfc import p3, wweather as ww
use_p3 = False
if p3.available(md.MODELS):
    try:
        Ww = np.full((len(dx), dt.NA, 3, 24), np.nan)
        try:
            Ww[lo:] = dt.to_daily(ww.aggregate(ww.fetch_points("era5", dx[lo], dx[-2])), dx[lo:])
        except Exception as e:                             # ERA5 が取れなくても予報 API の解析値で P3 を続ける
            print(f"警告：加重 ERA5 の取得に失敗（{e}）。予報 API の解析値で代用します。", flush=True)
        raw, wage["weighted"] = om.with_snapshot(dt.CACHE, "weighted", lambda: ww.latest_forecast(past_days=46, forecast_days=3), target)
        fcw = dt.to_daily(raw, dx[lo:])
        miss = np.isnan(Ww[lo:]); Ww[lo:][miss] = fcw[miss]; Ww[-1] = fcw[-1]
        if np.isnan(Ww[-29:]).any():
            raise ValueError("加重気象データに欠損があります")
        sl = slice(lo, None)                               # 直近だけで十分（参照は最大 28 日 + 前日）
        tf_raw, p3_members = p3.forecast(md.MODELS, APx[sl], SPx[sl], Vx[sl], Ww[sl], Ww[sl], CAL[sl])
        label = f"Transformer ×{len(p3_members)}"; use_p3 = True
    except Exception as e:
        print(f"P3 を使えません（旧 Transformer で発行）: {e}", flush=True)
# バイアス補正（v2.5，研究 mk_final.py と同じ）：直近 7 日の「約定価格 − 補正前 P3」の中央値 × 0.5 をエリア × 3 時間帯ごとに足す。
# 補正前 P3 は docs/data/p3_raw.json に保存。履歴が無い日（導入直後など）はその日の前日までのデータで後から計算する（backfill）。
p3_raw, bias_info, corr_info, p3_corr, floor_p = None, None, None, None, None
if use_p3:
    from jepxfc import bias as bs
    RAWP = os.path.join(DOCS, "p3_raw.json"); store = bs.load(RAWP); p3_raw = tf_raw.copy()
    nfill = 0
    for j in range(len(dx) - 1 - bs.NDAY, len(dx) - 1):          # 対象日の 7 日前〜前日（約定価格は公表済み）
        k = str(dx[j].date())
        if k not in store:
            try:
                APj, SPj, Vj = (np.concatenate([X[lo:j], np.zeros((1,) + X.shape[1:])]) for X in (APx, SPx, Vx))
                pj, _ = p3.forecast(md.MODELS, APj, SPj, Vj, Ww[lo:j + 1], Ww[lo:j + 1], CAL[lo:j + 1])
                store[k] = {"raw": bs.to_dict(pj, dt.AREAS), "src": "backfill"}; nfill += 1
            except Exception as e:
                print(f"バイアス補正：{k} の後追い計算に失敗（{e}）", flush=True); continue
    # 修正層（v2.6，jepxfc/corr.py）：P3 の残差を XGBoost で補正（入札カーブ・OCCTO 予備率・HJKS 停止・天気の変化量）。
    # 研究と同じ順序：P3 → 修正層 → バイアス補正（修正層の出力に対して）→ 地板分類（P ≥ 0.5 なら 0.01 円）。
    # 失敗したら v2.5（P3 + バイアス補正）で発行を続ける。
    days = [str(dx[j].date()) for j in range(len(dx) - 1 - bs.NDAY, len(dx) - 1)]
    base, key, p3_corr, floor_p = p3_raw, "raw", None, None
    from jepxfc import corr as cr
    if cr.available(md.MODELS):
        try:
            Wf = np.full((len(dx), dt.NA, 3, 24), np.nan)          # 研究の修正層と同じ fc_day1（24 時間前予報）の加重気象
            try:
                Wf[lo:] = dt.to_daily(ww.aggregate(ww.fetch_points("fc_day1", dx[lo], dx[-1])), dx[lo:])
            except Exception as e:
                print(f"警告：24 時間前予報の取得に失敗（{e}）。最新の予報で代用します。", flush=True)
            miss = np.isnan(Wf[lo:])                               # 欠損のまま修正層に渡すと補正が過大になる（2026-12-17 の試験で確認）
            if miss.any():
                print(f"警告：24 時間前予報の欠損 {int(miss.sum())} 個を最新の予報で補います", flush=True)
                Wf[lo:][miss] = Ww[lo:][miss]
            CALx = md.calendar(dx.append(pd.DatetimeIndex([target + pd.Timedelta(days=1)])), dt.load_holidays())
            jj = list(range(len(dx) - 2 - bs.NDAY, len(dx)))      # バイアス用 7 日 + 対象日，それぞれ前日の値も使う
            hjks_recs = cr.hjks_events()
            HJa = cr.hjks_known(hjks_recs, dx[jj]); HJ = {j: HJa[n] for n, j in enumerate(jj)}
            RM = {j: cr.occto_d2(dx[j]) for j in jj}
            # v2.7：基本面モデル（jepxfc/fund.py，9 エリア LP）の特徴を加えた修正層 models/corr_f。
            # 基本面の計算に失敗したら v2.6 の修正層（models/corr）で続ける。
            from jepxfc import fund as fu
            cname, FUd, fund_log = "corr", {}, None
            if fu.available(md.MODELS) and cr.available(md.MODELS, "corr_f"):
                need = [len(dx) - 1] + [j for j in range(len(dx) - 1 - bs.NDAY, len(dx) - 1)
                                        if "corrf" not in store.get(str(dx[j].date()), {"corrf": 1})]
                try:
                    FUd, fund_log = fu.features(md.MODELS, dx, need, Ww, Wf, CALx, cr.occto_d2, hjks_recs,
                                                os.path.join(dt.CACHE, "fund"))
                    if len(dx) - 1 not in FUd:
                        raise ValueError("対象日の LP が解けません")
                    cname = "corr_f"
                    print(f"需給モデル：{len(FUd)} 日分の LP を解きました", flush=True)
                except Exception as e:
                    print(f"基本面モデルを使えません（v2.6 の修正層で続行）: {e}", flush=True)
            CM = cr.load(md.MODELS, cname)
            skey = "corrf" if cname == "corr_f" else "corr"
            def corr_day(j, tf):
                return cr.predict(CM, j, dx[j].month, APx, SPx, CALx, Wf, tf, RM, HJ, cr.bidcurve(dx[j - 1]),
                                  FU=FUd.get(j) if cname == "corr_f" else None)
            p3_corr, floor_p, ci, Xc, Xf = corr_day(len(dx) - 1, p3_raw)
            if ex_ante and os.environ.get("JEPX_DATA_DIR"):           # 月次再学習用の特徴量（非公開リポジトリ）
                try: cr.save_rows(os.environ["JEPX_DATA_DIR"], target, Xc, Xf, corr_name=cname)
                except Exception as e: print(f"特徴量の保存に失敗（{e}）", flush=True)
            for j in range(len(dx) - 1 - bs.NDAY, len(dx) - 1):
                k = str(dx[j].date())
                if k in store and skey not in store[k] and (skey == "corr" or j in FUd):
                    try:
                        store[k][skey] = bs.to_dict(corr_day(j, bs.to_arr(store[k], dt.AREAS))[0], dt.AREAS)
                    except Exception as e:
                        print(f"修正層：{k} の後追い計算に失敗（{e}）", flush=True)
            base, key = p3_corr, skey
            corr_info = {"model": cname, "train_end": CM["corr_meta"]["train_end"], "floor_slots": int((floor_p >= 0.5).sum()),
                         "mean_abs_correction": round(float(np.abs(p3_corr - p3_raw).mean()), 3), **ci}
            print(f"修正層：平均 |補正| {corr_info['mean_abs_correction']} 円，地板判定 {corr_info['floor_slots']} コマ", flush=True)
        except Exception as e:
            print(f"修正層を使えません（v2.5 = P3 + バイアス補正で発行）: {e}", flush=True)
            base, key, p3_corr, floor_p, corr_info = p3_raw, "raw", None, None, None
    R = [bs.to_arr(store[k], dt.AREAS, key) for k in days if key in store.get(k, {})]
    A = [APx[j] for j in range(len(dx) - 1 - bs.NDAY, len(dx) - 1) if key in store.get(str(dx[j].date()), {})]
    tf_raw = base.copy()
    if len(R) >= bs.MINDAY:
        corr = bs.correction(np.stack(R), np.stack(A)); tf_raw = base + corr
        bias_info = {"method": "rolling_median", "lam": bs.LAM, "days": len(R), "backfilled": nfill, "on": key,
                     "mean_abs_correction": round(float(np.abs(corr).mean()), 3)}
        print(f"バイアス補正（{key}）：{len(R)} 日（うち後追い {nfill}），平均 |補正| {np.abs(corr).mean():.3f} 円", flush=True)
    else:
        print(f"バイアス補正なし：有効日 {len(R)} < {bs.MINDAY}", flush=True)
    if floor_p is not None:
        tf_raw = np.where(floor_p >= 0.5, 0.01, tf_raw)
    if ex_ante or store.get(tstr, {}).get("src") != "live":     # 事前予測を優先して保存
        store[tstr] = {"raw": bs.to_dict(p3_raw, dt.AREAS), "src": "live" if ex_ante else "backfill"}
        if p3_corr is not None: store[tstr][key] = bs.to_dict(p3_corr, dt.AREAS)        # "corr"（v2.6）or "corrf"（v2.7）
    bs.save(RAWP, store, dt.AREAS)
preds = {"transformer": tf_raw,
         "lear": md.predict_lear(lear, APx, SPx, Vx, CAL, WN, d),
         "naive": md.predict_naive(APx, dx, d)}
if p3_raw is not None: preds["p3_raw"] = p3_raw                         # 補正前（参考・検証用）
if p3_corr is not None: preds["p3_corr"] = p3_corr                      # 修正層の後・バイアス補正前（参考・検証用）
preds = {m: np.clip(p, 0.01, None) for m, p in preds.items()}        # JEPX の下限 0.01 円
# 高価格アラート：予測値そのものが閾値以上のコマ（30 円以上＝警告、27.5 円以上＝注意）。
# 2026-12-11 に XGBoost の確率モデルから切り替え：同一サンプルの比較（research/xp/e89_alert.py）で予測値の方が良かったため。
spike_out = {"method": "forecast_threshold", "threshold": 30.0, "levels": {"high": 30.0, "watch": 27.5}}
spike_p = None
as_dict = lambda p: {a: [round(float(x), 2) for x in p[i]] for i, a in enumerate(dt.AREAS)}
info = json.load(open(os.path.join(md.MODELS, "train_info.json")))

out = {"target_date": tstr, "issued_at": str(now)[:19], "ex_ante": bool(ex_ante),
       "deadline": str(deadline)[:19], "main_model": "transformer",
       "model_label": label,
       "trained_through": info.get("p3_val_end" if use_p3 else "val_end"), "unit": "JPY/kWh",
       "models": {m: as_dict(p) for m, p in preds.items()}}
if max(wage.values()) > 0: out["weather_snapshot_age_h"] = round(max(wage.values()), 1)     # 予備の予報を使った日だけ記録
if spike_out: out["spike"] = spike_out
if corr_info: out["corr"] = corr_info; out["floor_p"] = {a: [round(float(x), 3) for x in floor_p[i]] for i, a in enumerate(dt.AREAS)}
if bias_info: out["bias"] = bias_info
out["model_label"] = label + (" + XGBoost" if corr_info else " + bias" if bias_info else "")   # 修正層あり＝修正層・バイアス補正・下限判定の一式
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
with open(os.path.join(FCDIR, f"{tstr}.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["date", "slot", "time", "area", "transformer", "lear", "naive"] + (["p_ge30"] if spike_p is not None else []))
    for i, a in enumerate(dt.AREAS):
        for s in range(dt.S):
            w.writerow([tstr, s + 1, f"{s // 2:02d}:{30 * (s % 2):02d}", a] +
                       [round(float(preds[m][i, s]), 2) for m in ["transformer", "lear", "naive"]] +
                       ([round(float(spike_p[i, s]), 3)] if spike_p is not None else []))
_lp = os.path.join(DOCS, "forecast_latest.json")
_old = json.load(open(_lp, encoding="utf-8")) if os.path.exists(_lp) else {}
# 事前予測は常に掲載。事後（ex_ante=False）でも，トップの予測より新しい対象日なら掲載（EX-POST 表示付き）
if ex_ante or not _old or (tstr > _old.get("target_date", "") and not (_old.get("ex_ante") and _old.get("target_date", "") >= tstr)):
    latest = {"target_date": tstr, "issued_at": out["issued_at"], "model_label": out["model_label"], "ex_ante": out["ex_ante"],
              "forecast": out["models"]["transformer"], "lear": out["models"]["lear"],
              "reference_date": str(prev.date()), "reference": as_dict(AP[-1])}
    if spike_out: latest["spike"] = spike_out
    json.dump(latest, open(os.path.join(DOCS, "forecast_latest.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{tstr} 予測発行（ex_ante={ex_ante}）：全エリア平均 {preds['transformer'].mean():.2f} 円/kWh")
