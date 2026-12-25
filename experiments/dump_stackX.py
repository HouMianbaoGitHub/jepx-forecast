# -*- coding: utf-8 -*-
"""高价概率预测：用修正层同一套特征（D-1 8:30 可得），预测“明天这个区域这个时段是不是高价”。
原修正层说明：：在 Transformer（base_r30，月重训，样本外回测预测）之上，用入札カーブ・OCCTO 予備率・HJKS・天气预报
学习其残差。全部特征都是 D-1 8:30 可得：
  TF 点预测与分位数（base_q）、截至受渡日 D-1 的全国入札カーブ特征（D-2 公表）、D-1/D-7 的价格、
  D 日天气预报（加权, previous_day1）、OCCTO 広域予備率 翌々日断面（2025-04 起）、HJKS 已知停机、日历。
评价：2025-12-06〜2026-12-05，每 30 天用之前全部数据重训（扩展窗口），与 TF 单独比较。
python stack_curve.py [--no-curve] [--no-sup]"""
import argparse, os
import numpy as np, pandas as pd, xgboost as xgb
from xpdata import Base, AREAS, FUELS

ap = argparse.ArgumentParser(); ap.add_argument("--no-curve", action="store_true"); ap.add_argument("--no-sup", action="store_true")
ap.add_argument("--refit", type=int, default=30)
ap.add_argument("--split-off", action="store_true", help="平日・休日で別モデル")
ap.add_argument("--hiw", type=float, default=0.0, help="高価格サンプルの重み: w = 1 + hiw * clip(y/ap28 - 1, 0, 2)")
ap.add_argument("--fund", action="store_true", help="基本面模型（ex ante）特征")
ap.add_argument("--m4", action="store_true", help="方法四（预测入札カーブ→交点）的系统价格特征")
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
    p = np.mean([np.load(f"{TFD}/{f}_base_r30_s{s}.npy") for s in range(3)], 0)
    q = np.mean([np.load(f"{TFD}/{f}_base_q_s{s}_Q.npy") for s in range(3)], 0)
    i1 = pos[pd.Timestamp(f)]; i0 = i1 - p.shape[0] + 1
    TF[i0:i1 + 1] = p; TQ[i0:i1 + 1] = q
W = B._weather("fc_day1_weighted")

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
             **{f"q{k}": TQ[i, a, :, k] for k in range(9)}, "ap_l1": B.AP[i - 1, a], "ap_l7": B.AP[i - 7, a],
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


# 导出修正层特征表（2022-06 起所有行），供 GPU 上的 TabPFN 对照实验使用
np.savez_compressed("out_fc/stackX.npz", X=X[feat].values.astype(np.float32), y=X.y.values.astype(np.float32),
                    i=X.i.values, a=X.a.values, slot=X.slot.values, d=X.d.values.astype("datetime64[D]").astype(str), feat=np.array(feat))
print("saved", X.shape, len(feat))
