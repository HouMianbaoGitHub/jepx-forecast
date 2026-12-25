# -*- coding: utf-8 -*-
"""两阶段框架·第一阶段：预测各エリア逐小时的 需要・太陽光（含出力制御分）・風力（含出力制御分）。
只用发布时刻（D-1 10:00 前）可得的信息：目标日天气（训练用 ERA5 实况，测试用前日预报）、日历、截至 D-2 的 TSO 实绩。
python stage1.py --fold 2026-12-05 --train-w era5 --test-w fc_day1 [--tag single]
输出 out_stage1/{fold}_{tag}.npz：pred (N_TEST, NA, 3, 24)、actual、以及评估表（打印）。"""
import argparse, os, time
import numpy as np, pandas as pd, xgboost as xgb
from xpdata import Base, Fold, AREAS, NA, FVARS

ap = argparse.ArgumentParser()
ap.add_argument("--fold", default="2026-12-05"); ap.add_argument("--train-w", default="era5"); ap.add_argument("--test-w", default="fc_day1")
ap.add_argument("--tag", default="single"); ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--lr", type=float, default=0.03); ap.add_argument("--depth", type=int, default=7)
ap.add_argument("--ntree", type=int, default=3000); ap.add_argument("--es", type=int, default=150)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out_stage1"); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); B = Base(); Fd = Fold(B, args.fold)
Wtr = B._weather(args.train_w); Wte = B._weather(args.test_w) if args.test_w != args.train_w else Wtr
TG = ["demand", "solar_pot", "wind_pot"]; TI = [FVARS.index(t) for t in TG]
Y = B.F[:, :, TI, :]                                        # (D, NA, 3, 24) MW
cal = B.CAL; D = B.D


def feats(W, days, a, t):
    """(len(days)*24, nf) 特征。W[d] 为目标日天气；过去日子的天气一律用 ERA5 实况（Wtr 若为 era5）。"""
    rows = []
    hr = np.arange(24)
    for d in days:
        T, G, V = W[d, a, 0], W[d, a, 1], W[d, a, 2]
        Tp1, Tp2 = np.nanmean(Wtr[d - 1, a, 0]), np.nanmean(Wtr[d - 2, a, 0])
        y = Y[:, a, t]
        lvl = np.nanmean(y[d - 8:d - 1], 0)                  # d-8..d-2 的同小时平均（截至 D-2）
        wk = y[d - 7]                                        # 上周同日（d-7 ≤ d-2）
        g_past = Wtr[d - 15:d - 1, a, 1]; v_past = Wtr[d - 15:d - 1, a, 2] ** 3
        eff_s = np.nansum(Y[d - 15:d - 1, a, 1]) / max(np.nansum(g_past), 1.0)    # 光伏：有效规模（MW per W/m2）
        eff_w = np.nansum(Y[d - 15:d - 1, a, 2]) / max(np.nansum(v_past), 1.0)    # 风电：有效规模
        base = np.column_stack([
            hr, T, G, V, V ** 3, np.roll(T, 1), np.roll(G, 1), np.roll(G, -1),
            np.full(24, np.nanmean(T)), np.full(24, np.nanmax(T)), np.full(24, np.nanmin(T)),
            np.full(24, np.nansum(G)), np.full(24, np.nanmean(V)), np.full(24, Tp1), np.full(24, Tp2),
            lvl, wk, eff_s * G, eff_w * V ** 3, np.full(24, eff_s), np.full(24, eff_w),
            np.repeat(cal[d][None], 24, 0)])
        rows.append(base)
    return np.vstack(rows).astype(np.float32)


tr = np.concatenate([Fd.tr[Fd.tr >= 20], Fd.va])
tr_fit, va = tr[:-120], tr[-120:]
pred = np.full((len(Fd.test), NA, 3, 24), np.nan)
for a in range(NA):
    for t in range(3):
        y_tr = Y[tr_fit, a, t].ravel(); y_va = Y[va, a, t].ravel()
        if np.nanstd(y_tr) < 1: pred[:, a, t] = 0; continue     # 无风电的区域等
        Xtr, Xva = feats(Wtr, tr_fit, a, t), feats(Wtr, va, a, t)
        ok, okv = ~np.isnan(y_tr), ~np.isnan(y_va)
        m = xgb.XGBRegressor(n_estimators=args.ntree, learning_rate=args.lr, max_depth=args.depth, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=5, tree_method="hist", n_jobs=args.jobs, early_stopping_rounds=args.es,
                             objective="reg:absoluteerror")
        m.fit(Xtr[ok], y_tr[ok], eval_set=[(Xva[okv], y_va[okv])], verbose=False)
        p = m.predict(feats(Wte, Fd.test, a, t)).reshape(len(Fd.test), 24)
        if t > 0: p = np.clip(p, 0, None)
        pred[:, a, t] = p
    print(f"{AREAS[a]} done {time.time() - t0:.0f}s", flush=True)
act = Y[Fd.test]
np.savez_compressed(os.path.join(OUT, f"{args.fold}_{args.tag}.npz"), pred=pred.astype(np.float32), actual=act.astype(np.float32))

# 评估：MAE（MW）与相对误差 nMAE = MAE / 平均值；对比朴素方法（需要：上周同日；光伏/风电：D-2 同小时）
rows = []
for a, ar in enumerate(AREAS):
    for t, tg in enumerate(TG):
        y = act[:, a, t]; p = pred[:, a, t]; ok = ~np.isnan(y)
        nv = Y[Fd.test - 7, a, t] if t == 0 else Y[Fd.test - 2, a, t]
        mu = np.nanmean(y)
        if mu < 1: continue
        rows.append({"area": ar, "target": tg, "mean_MW": round(mu), "MAE_MW": round(np.nanmean(np.abs(y - p))),
                     "nMAE%": round(100 * np.nanmean(np.abs(y - p)) / mu, 1), "naive_nMAE%": round(100 * np.nanmean(np.abs(y - nv)) / mu, 1)})
R = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(f"\n测试期 {B.dates[Fd.test[0]].date()}~{B.dates[Fd.test[-1]].date()}，训练天气 {args.train_w}，测试天气 {args.test_w}")
print(R.pivot(index="area", columns="target", values="nMAE%").reindex(AREAS).round(1).to_string())
print("\n朴素方法 nMAE%"); print(R.pivot(index="area", columns="target", values="naive_nMAE%").reindex(AREAS).round(1).to_string())
R.to_csv(os.path.join(OUT, f"{args.fold}_{args.tag}_metrics.csv"), index=False)
print(f"total {time.time() - t0:.0f}s")
