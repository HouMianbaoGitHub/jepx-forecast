# -*- coding: utf-8 -*-
"""第 6 项：触底 / 触顶分类 + 条件回归（两部分模型，hurdle）。
地板价 0.01 円是一个“点质量”，高价是长尾；把它们和普通时段放在一个回归里，回归会被拉向中间。
做法（2026 测试年，每 30 天扩展窗口重训，特征与 spike_prob / stack_curve 相同，均为 D−1 08:30 可得）：
  P_f = P(y ≤ 0.011)、P_h = P(y ≥ 30) 两个分类器；
  条件回归：R_n 只用“非地板”样本训练（中位数回归）；R_h 只用 ≥30 円 样本训练；
  对 MAE 最优的是混合分布的中位数：P_f ≥ 0.5 → 0.01；否则用 R_n（中位数水平按 P_f 修正的近似：直接用 R_n）；
  P_h ≥ 0.5 → R_h。
对照：TF 单独、同特征的单一 XGB 中位数回归（不分开）。
python capfloor.py"""

import argparse, os
import numpy as np, pandas as pd, xgboost as xgb
from xpdata import Base, AREAS, FUELS

ap = argparse.ArgumentParser(); ap.add_argument("--no-curve", action="store_true"); ap.add_argument("--no-sup", action="store_true")
ap.add_argument("--refit", type=int, default=30)
ap.add_argument("--split-off", action="store_true", help="平日・休日で別モデル")
ap.add_argument("--hiw", type=float, default=0.0, help="高価格サンプルの重み: w = 1 + hiw * clip(y/ap28 - 1, 0, 2)")
ap.add_argument("--fund", action="store_true", help="基本面模型（ex ante）特征")
ap.add_argument("--m4", action="store_true", help="方法四（预测入札カーブ→交点）的系统价格特征")
ap.add_argument("--eval", nargs="+", default=None, help="只训练地板分类，对这些测试年输出 out_fc/capfloor_floor_{fe}.csv.gz")
ap.add_argument("--tfpat", default="", help="E102：TF 点预测模板（如 out_p3w/{f}_base_yt1x5_r30_s{s}.npy）；默认 {TFD}/{f}_base_r30_s{s}.npy")
ap.add_argument("--no-tq", action="store_true", help="E102：不用 TF 分位数特征（网站没有分位数 Transformer）")
ap.add_argument("--outdir", default="", help="E102：地板文件输出目录（默认 XP_TFDIR）")
ap.add_argument("--export", default="", help="网站用：全样本训练地板分类器，存 floor.json + floor_meta.json 后退出")
ap.add_argument("--dump-rows", default="", help="网站核对用：这些日期的特征行存 csv")
ap.add_argument("--tag", default=""); args = ap.parse_args()
TFD = os.environ.get("XP_TFDIR", "out"); LD = os.environ.get("XP_LEARDIR", "out_lear")
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
# 日历：CAL = [星期 one-hot ×7, 祝日, お盆, 年末年始, sin, cos]；休日 = 土日・祝日・お盆・年末年始
OFF = ((B.CAL[:, 5] + B.CAL[:, 6] + B.CAL[:, 7] + B.CAL[:, 8] + B.CAL[:, 9]) > 0).astype(float)
OFF_P = np.r_[0, OFF[:-1]]; OFF_N = np.r_[OFF[1:], 0]                       # 前日・翌日が休日
BRIDGE = ((OFF == 0) & (OFF_P == 1) & (OFF_N == 1)).astype(float)          # 飛び石（休日に挟まれた平日）
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
TF = np.full(B.AP.shape, np.nan); TQ = np.full(B.AP.shape + (9,), np.nan)
for f in FOLDS:                                        # 每个 fold 的测试期 = fold 日之前 365 天
    p = np.mean([np.load((args.tfpat or "{TFD}/{f}_base_r30_s{s}.npy").format(TFD=TFD, f=f, s=s)) for s in range(3)], 0)
    i1 = pos[pd.Timestamp(f)]; i0 = i1 - p.shape[0] + 1
    TF[i0:i1 + 1] = p
    if not args.no_tq: TQ[i0:i1 + 1] = np.mean([np.load(f"{TFD}/{f}_base_q_s{s}_Q.npy") for s in range(3)], 0)
W = B._weather(os.environ.get("XP_WTGT", "fc_day1_weighted"))  # 天气口径可切换（fc_day2_weighted = 严格 ex ante）

# 入札カーブ（全国）：受渡日 D-1 的值 → 作为 D 的特征
C = pd.read_csv("data/jepx_bidcurves_features.csv.gz", parse_dates=["date"])
C["head"] = C.sell_001 - C.buy_tot; C["margin"] = C.sell_tot - C.q_clear
CV = ["p_clear", "head", "margin", "slope_up", "sell_001", "buy_tot", "sell_tot", "sell_at_10", "sell_at_20", "buy_at_30"]
CUR = np.full((B.D, 48, len(CV)), np.nan)
for (d, s), r in C.set_index(["date", "slot"])[CV].iterrows():
    if d in pos: CUR[pos[d], s - 1] = r.values
# OCCTO 予備率（D-2 断面）
r = pd.read_csv("data/occto/reserve_margin.csv.gz", usecols=["datetime", "area", "reserve_margin_pct", "vintage", "supply_MW", "demand_forecast_MW"])
r = r[r.vintage.str.startswith("D-2") & r.area.isin(AREAS)]; r["datetime"] = pd.to_datetime(r.datetime)
RM = np.full((B.D, len(AREAS), 48, 3), np.nan)
for a, ar in enumerate(AREAS):
    g = r[r.area == ar]
    for t, rm, su, de in zip(g.datetime, g.reserve_margin_pct, g.supply_MW, g.demand_forecast_MW):
        d = t.normalize()
        if d in pos: RM[pos[d], a, t.hour * 2 + t.minute // 30] = (rm, su, de)

FU = None
if args.fund:                                           # 基本面模型 ex ante 输出（2024-04 起）
    fp = pd.read_csv("../fund/out/fund_prices_exante.csv.gz", parse_dates=["date"])
    FUV = ["price_fund", "margin", "headroom_MW", "netload_MW", "net_import_MW", "scarcity_MW", "vre_curt_MW"]
    FU = np.full((B.D, len(AREAS), 48, len(FUV)), np.nan); ai = {a: k for k, a in enumerate(AREAS)}
    fp = fp[fp.area.isin(ai) & fp.date.isin(pos)]
    FU[fp.date.map(pos).values, fp.area.map(ai).values, fp.slot.values - 1] = fp[FUV].values
M4 = None
if args.m4:                                             # 方法四：fold 2025（不重训）/ 2026（月重训）测试期的系统价格
    M4 = np.full((B.D, 48), np.nan)
    for f, mdl in [("2025-12-05", "m4"), ("2026-12-05", "m4_r30")]:
        p = np.mean([np.load(f"out_struct/{f}_{mdl}_s{s}_curve.npz")["sys"] for s in range(3)], 0)
        i1 = pos[pd.Timestamp(f)]; M4[i1 - p.shape[0] + 1:i1 + 1] = p

rows = []
idx = [i for i in range(B.D) if not np.isnan(TF[i]).all() and dates[i] >= pd.Timestamp("2022-06-03") and dates[i] <= pd.Timestamp("2026-12-05")]
for i in idx:
    for a in range(len(AREAS)):
        h = np.arange(48) // 2
        f = {"i": np.full(48, i), "a": np.full(48, a), "slot": np.arange(48), "y": B.AP[i, a], "tf": TF[i, a],
             **({} if args.no_tq else {f"q{k}": TQ[i, a, :, k] for k in range(9)}), "ap_l1": B.AP[i - 1, a], "ap_l7": B.AP[i - 7, a],
             "sys_l1": B.SP[i - 1] if B.SP.ndim == 2 else np.nan, "dow": np.full(48, dates[i].dayofweek), "mon": np.full(48, dates[i].month),
             "hol": np.full(48, B.CAL[i, 7]), "obon": np.full(48, B.CAL[i, 8]), "nye": np.full(48, B.CAL[i, 9]),
             "off": np.full(48, OFF[i]), "off_prev": np.full(48, OFF_P[i]), "off_next": np.full(48, OFF_N[i]), "bridge": np.full(48, BRIDGE[i]),
             "ap28": np.full(48, np.nanmean(B.AP[i - 28:i, a])), "G": W[i, a, 1, h], "T": W[i, a, 0, h], "Gsum": np.nansum(W[i, :, 1, h], 1), "dGsum": np.nansum(W[i, :, 1, h] - W[i - 1, :, 1, h], 1)}
        if not args.no_curve:
            f.update({f"c_{c}": CUR[i - 1, :, k] for k, c in enumerate(CV)})
        if not args.no_sup:
            f.update({"rm": RM[i, a, :, 0], "rm_min": np.nanmin(RM[i, :, :, 0], 0) if not np.isnan(RM[i, :, :, 0]).all() else np.full(48, np.nan),
                      "occ_res": np.nansum(RM[i, :, :, 1] - RM[i, :, :, 2], 0) if not np.isnan(RM[i, :, :, 1]).all() else np.full(48, np.nan),
                      **{f"hj_{fu}": np.full(48, B.HJ_known[i, :, j].sum()) for j, fu in enumerate(FUELS)},
                      **{f"hja_{fu}": np.full(48, B.HJ_known[i, a, j]) for j, fu in enumerate(FUELS)}})
        if FU is not None:
            f.update({f"fu_{k}": FU[i, a, :, k] for k in range(FU.shape[-1])})
            f["fu_dev"] = FU[i, a, :, 0] - TF[i, a]
        if M4 is not None:
            f.update({"m4_sys": M4[i], "m4_dev": M4[i] - np.nanmean(TF[i], 0)})
        rows.append(pd.DataFrame(f))
X = pd.concat(rows, ignore_index=True); X["d"] = dates[X.i.values]
feat = [c for c in X.columns if c not in ("i", "y", "d")]


if args.dump_rows == "all":
    X.drop(columns=["i"]).astype({c: "float32" for c in feat}).to_parquet(f"{args.export or TFD}/rows_all_floor.parquet", index=False)
    if not args.export: raise SystemExit
elif args.dump_rows:
    X[X.d.isin(pd.to_datetime(args.dump_rows.split(",")))].to_csv(f"{args.export or TFD}/rows_floor.csv.gz", index=False)
if args.export:
    import json
    os.makedirs(args.export, exist_ok=True); tr = X.y.notna() & X.tf.notna()
    PCe = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, tree_method="hist", n_jobs=16)
    xgb.XGBClassifier(**PCe, objective="binary:logistic").fit(X.loc[tr, feat], (X.y[tr] <= 0.011).astype(int)).save_model(f"{args.export}/floor.json")
    json.dump({"feat": feat, "params": PCe, "train_end": str(X.d[tr].max().date()), "n_rows": int(tr.sum()), "threshold": 0.5, "args": vars(args)},
              open(f"{args.export}/floor_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("exported floor", int(tr.sum())); raise SystemExit
from sklearn.metrics import roc_auc_score
PC = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
          tree_method="hist", n_jobs=16)
if args.eval:                                            # 只做地板分类（主线第 4 步），按测试年、每 30 天扩展窗口重训
    from runlog import record
    fl = (X.y <= 0.011).astype(float)
    for fe in args.eval:
        TE = pd.Timestamp(fe); TS = max(TE - pd.Timedelta(days=364), X.d.min() + pd.Timedelta(days=180))
        te_all = (X.d >= TS) & (X.d <= TE) & X.y.notna(); Pf = pd.Series(np.nan, index=X.index)
        for t0 in pd.date_range(TS, TE, freq="30D"):
            tr = (X.d < t0) & X.y.notna(); te = (X.d >= t0) & (X.d < t0 + pd.Timedelta(days=30)) & (X.d <= TE)
            Pf[te] = xgb.XGBClassifier(**PC, objective="binary:logistic").fit(X.loc[tr, feat], fl[tr]).predict_proba(X.loc[te, feat])[:, 1]
        T = X[te_all][["i", "a", "slot", "y", "tf"]].copy(); T["Pf"] = Pf[te_all].values
        out = f"{args.outdir or TFD}/capfloor_floor_{fe}.csv.gz"; os.makedirs(args.outdir or TFD, exist_ok=True); T.to_csv(out, index=False)   # E97b：随 XP_TFDIR（原版 out_fc）
        print(f"{fe}：评价 {TS.date()}〜{TE.date()}，地板 {(T.y <= 0.011).mean():.1%}，AUC {roc_auc_score(T.y <= 0.011, T.Pf):.3f}", flush=True)
        record(out, args, eval_from=str(TS.date()))
    raise SystemExit
TS, TE =pd.Timestamp("2025-12-06"), pd.Timestamp("2026-12-05")
te_all = (X.d >= TS) & (X.d <= TE) & X.y.notna()
PC = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
          tree_method="hist", n_jobs=16)
fl = (X.y <= 0.011).astype(float); hi = (X.y >= 30).astype(float)
R = {k: pd.Series(np.nan, index=X.index) for k in ["Pf", "Ph", "Rall", "Rn", "Rh", "Qn"]}
for t0 in pd.date_range(TS, TE, freq="30D"):
    tr = (X.d < t0) & X.y.notna(); te = (X.d >= t0) & (X.d < t0 + pd.Timedelta(days=30)) & (X.d <= TE)
    Xt = X.loc[te, feat]
    R["Pf"][te] = xgb.XGBClassifier(**PC, objective="binary:logistic").fit(X.loc[tr, feat], fl[tr]).predict_proba(Xt)[:, 1]
    R["Ph"][te] = xgb.XGBClassifier(**PC, objective="binary:logistic").fit(X.loc[tr, feat], hi[tr]).predict_proba(Xt)[:, 1]
    R["Rall"][te] = xgb.XGBRegressor(**PC, objective="reg:absoluteerror").fit(X.loc[tr, feat], X.y[tr]).predict(Xt)
    n = tr & (fl == 0); R["Rn"][te] = xgb.XGBRegressor(**PC, objective="reg:absoluteerror").fit(X.loc[n, feat], X.y[n]).predict(Xt)
    h = tr & (hi == 1); R["Rh"][te] = xgb.XGBRegressor(**PC, objective="reg:absoluteerror").fit(X.loc[h, feat], X.y[h]).predict(Xt)
    print("refit", t0.date(), flush=True)
T = X[te_all].copy()
for k, v in R.items(): T[k] = v[te_all].values
y = T.y.values; yf = (y <= 0.011); yh = (y >= 30)
print(f"\n测试期 2026：地板时段 {yf.mean() * 100:.1f}%，≥30円 {yh.mean() * 100:.2f}%")
print(f"分类 AUC：地板 {roc_auc_score(yf, T.Pf):.3f}，高价 {roc_auc_score(yh, T.Ph):.3f}")
def mae(p, m=None):
    e = np.abs(y - p); return e.mean() if m is None else e[m].mean()
C = {"TF（每月重训）": T.tf.values, "单一 XGB 中位数回归": T.Rall.values}
for tau in (0.4, 0.5, 0.6):
    C[f"TF + 地板分类(τ={tau})"] = np.where(T.Pf >= tau, 0.01, T.tf)
C["两部分：地板分类 + 非地板回归"] = np.where(T.Pf >= 0.5, 0.01, T.Rn)
C["单一 XGB + 地板分类"] = np.where(T.Pf >= 0.5, 0.01, T.Rall)
for tau in (0.5, 0.7):
    C[f"两部分 + 高价分类(τ={tau})"] = np.where(T.Ph >= tau, np.maximum(T.Rh, T.Rn), C["两部分：地板分类 + 非地板回归"])
    C[f"单一 XGB + 地板 + 高价(τ={tau})"] = np.where(T.Ph >= tau, np.maximum(T.Rh, T.Rall), C["单一 XGB + 地板分类"])
print(f"\n{'方法':34s} {'MAE':>7s} {'地板时段':>8s} {'≥30円':>8s} {'其他':>8s}")
for k, p in C.items():
    print(f"{k:34s} {mae(p):7.3f} {mae(p, yf):8.3f} {mae(p, yh):8.3f} {mae(p, ~yf & ~yh):8.3f}")
np.save("out_fc/capfloor_2026-12-05.npy", np.stack([T.Pf, T.Ph, T.Rall, T.Rn, T.Rh]).astype(np.float32))
T[["i", "a", "slot", "y", "tf", "Pf", "Ph", "Rall", "Rn", "Rh"]].to_csv("out_fc/capfloor_rows.csv.gz", index=False)
