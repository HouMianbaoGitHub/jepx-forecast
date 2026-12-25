# -*- coding: utf-8 -*-
"""修正层（stacking）：在 Transformer（base_r30，月重训，样本外回测预测）之上，用入札カーブ・OCCTO 予備率・HJKS・天气预报
学习其残差。全部特征都是 D-1 8:30 可得：
  TF 点预测与分位数（base_q）、截至受渡日 D-1 的全国入札カーブ特征（D-2 公表）、D-1/D-7 的价格、
  D 日天气预报（加权, previous_day1）、OCCTO 広域予備率 翌々日断面（2025-04 起）、HJKS 已知停机、日历。
评价：2025-12-06〜2026-12-05，每 30 天用之前全部数据重训（扩展窗口），与 TF 单独比较。
python stack_curve.py [--no-curve] [--no-sup]
struct/stack_split.py = copy with --split: split-curve model (struct/run_split.py) features: split prob, group clearing price, national clearing.
  run from xp/: python struct/stack_split.py --split [--split-src 2025-12-05:m5,2026-12-05:m5_r30]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, xgboost as xgb
from xpdata import Base, AREAS, FUELS

ap = argparse.ArgumentParser(); ap.add_argument("--no-curve", action="store_true"); ap.add_argument("--no-sup", action="store_true")
ap.add_argument("--refit", type=int, default=30)
ap.add_argument("--split-off", action="store_true", help="平日・休日で別モデル")
ap.add_argument("--hiw", type=float, default=0.0, help="高価格サンプルの重み: w = 1 + hiw * clip(y/ap28 - 1, 0, 2)")
ap.add_argument("--fund", action="store_true", help="基本面模型（ex ante）特征")
ap.add_argument("--fund-src", default="exante", help="E106/E107：基本面输出的 tag（../fund/out/fund_prices_{tag}.csv.gz）")
ap.add_argument("--fund-cols", default="", help="E106：只用这些基本面列（逗号分隔，dev = price_fund − TF）；空 = 原来的 7 列 + fu_dev")
ap.add_argument("--fund-fc", action="store_true", help="E106：加第一阶段预测的需要/光伏/风电（../fund/out/exante_fc.parquet），前缀 fc_")
ap.add_argument("--m4", action="store_true", help="方法四（预测入札カーブ→交点）的系统价格特征")
ap.add_argument("--split", action="store_true", help="split-curve model features")
ap.add_argument("--split-src", default="2025-12-05:m5,2026-12-05:m5_r30")
ap.add_argument("--ic", action="store_true", help="连系线（OCCTO 翌々日断面）+ 其他区域的 TF 预测")
ap.add_argument("--spread", action="store_true", help="方向①：分断与区域价差特征（过去的区域−系统价差、分断频率、相邻连系线的进口/出口空容量、备用率相对全国）")
ap.add_argument("--delta", action="store_true", help="方向②：变化量特征（天气预报日变化、新公告停机、备用率日变化、需求/日射爬坡、昨日高价标记）")
ap.add_argument("--snow", action="store_true", help="降雪预报特征（previous_day1，按太阳能装机加权；目标日、D−1、D−2 的预报值）")
ap.add_argument("--sens", default="", help="事前敏感度特征 data/curve_feats_{sens}.npz（mk_curve_feats.py；D−1 交割的阶梯曲线：昨日交点与 TF 预测价处的 ±1/2 GW 价格变动）")
ap.add_argument("--tfpat", default="{TFD}/{f}_base_r30_s{s}.npy", help="TF 点预测文件模板（如 out_vst/{f}_base_yt1_r30_s{s}.npy）")
ap.add_argument("--tqpat", default="{TFD}/{f}_base_q_s{s}_Q.npy", help="TF 分位数文件模板（如 out_vst/{f}_base_q_yt1_r30_s{s}_Q.npy）")
ap.add_argument("--eval", nargs="+", default=["2026-12-05"], help="评价的测试年（fold 结束日）；默认只评价 2026")
ap.add_argument("--start", default="2022-06-03", help="修正层样本的起始日（默认与正式版一致）")
ap.add_argument("--burnin", type=int, default=180, help="测试期开头若训练样本不足 N 天则从 start+N 开始评价")
ap.add_argument("--quantiles", default="", help="分位数修正层：逗号分隔的分位数（如 0.05,0.1,0.25,0.5,0.75,0.9,0.95），XGBoost reg:quantileerror 学 TF 残差；另训超越概率分类器（--exceed）")
ap.add_argument("--exceed", default="20,30", help="超越概率阈值（円），与 --quantiles 一起使用")
ap.add_argument("--head", action="store_true", help="结构特征：前一日曲线上燃料边际成本以内的剩余卖量等（data/head_feats.npz，mk_head_feats.py）")
ap.add_argument("--structf", action="store_true", help="结构化曲线平移模型的样本外特征（data/struct_feats2.npz，struct_curve_fc.py；2025-06 起）")
ap.add_argument("--errlag", action="store_true", help="G1：近期 TF 误差特征（D−1/D−2/D−7 同时段、D−1 日均、9 区平均、EWMA、7 天同时段平均）")
ap.add_argument("--winavg", default="", help="G3：额外按最近 N 天窗口训练点模型并与全样本模型平均，如 180,365,730")
ap.add_argument("--intraday", action="store_true", help="G4：時間前市場特征 data/intraday_feats.npz（mk_intraday_feats.py）")
ap.add_argument("--imb", action="store_true", help="新变量：インバランス料金（data/imbalance_feats.npz，mk_imbalance_feats.py）")
ap.add_argument("--fuelx", action="store_true", help="新变量：燃料价格/日银汇率（data/fuel_feats.npz，mk_fuel_feats.py）")
ap.add_argument("--wxx", action="store_true", help="新变量：湿度/体感温度/降水/云量 前一日预报（data/weather/fc_day1_extra_weighted.csv）")
ap.add_argument("--wx48", action="store_true", help="30 分对齐插值天气（data/wx48.npz W48，mk_wx48.py）：G48/T48/WS48、全国日照、爬坡、日变化")
ap.add_argument("--xf", default="", help="通用新变量：逗号分隔的 npz（F 形状 (D,9,48,k) 或 (D,9,k) 或 (D,k)，cols 为名称），前缀 xf_")
ap.add_argument("--mono", default="", help="单调约束：'特征名:1,特征名:-1'（点预测与分位数模型），用于结构变量，如 xf_nx_dpg:1")
ap.add_argument("--group", default="", help="分组修正层：area（9 区各一）/ ew（东 3 区 / 西 6 区）/ fuel（LNG 为主：东北·东京·中部·关西 / 其余）")
ap.add_argument("--group-mix", action="store_true", help="点预测 = 0.5 ×（共享模型 + 分组模型）")
ap.add_argument("--xgbp", default="", help="覆盖 XGB 超参数：'max_depth=4,min_child_weight=100,n_estimators=800'")
ap.add_argument("--no-tq", action="store_true", help="不用 TF 分位数特征（网站精简版：没有分位数 Transformer）")
ap.add_argument("--export", default="", help="网站用：用全部样本（含 winavg 窗口）训练点修正模型，存 XGB json + 特征表到该目录后退出")
ap.add_argument("--dump-rows", default="", help="网站核对用：把这些日期（逗号分隔）的特征行存成 csv")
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
    p = np.mean([np.load(args.tfpat.format(TFD=TFD, f=f, s=s)) for s in range(3)], 0)
    i1 = pos[pd.Timestamp(f)]; i0 = i1 - p.shape[0] + 1
    TF[i0:i1 + 1] = p
    if not args.no_tq: TQ[i0:i1 + 1] = np.mean([np.load(args.tqpat.format(TFD=TFD, f=f, s=s)) for s in range(3)], 0)
W = B._weather(os.environ.get("XP_WTGT", "fc_day1_weighted"))  # 天气口径可切换（fc_day2_weighted = 严格 ex ante）
IMB = FUX = WXX = None
if args.imb:
    _b = np.load("data/imbalance_feats.npz"); IMB, IMC = _b["F"], list(_b["cols"])
if args.fuelx:
    _u = np.load("data/fuel_feats.npz"); FUX, FUC = _u["F"], list(_u["cols"])
W48 = X48 = None
if args.wx48 or args.wxx:
    _z = np.load("data/wx48.npz"); W48 = _z["W48"]; X48 = _z["X48"] if "X48" in _z.files else None
    if args.wxx and X48 is None: raise SystemExit("wx48.npz 中没有 X48：先跑 build_weather_extra.py 再跑 mk_wx48.py")
IDF = None
XFS = []
for _fn in [x for x in args.xf.split(",") if x]:
    _x = np.load(_fn); XFS.append((_x["F"], [str(c) for c in _x["cols"]]))
if args.intraday:
    _d = np.load("data/intraday_feats.npz"); IDF, IDC = _d["F"], list(_d["cols"])
if args.errlag:                                        # TF 误差（TF 为样本外；D−1 实际价 D−2 10 时已知）
    ETF = TF - B.AP; ED = np.nanmean(ETF, 2)                                     # (D,9,48), (D,9)
    EWM = pd.DataFrame(ED).ewm(halflife=7, ignore_na=True).mean().values         # EWM[i] 用到第 i 天
    ED9 = np.nanmean(ETF, 1)                                                     # (D,48) 9 区平均
SF = None
if args.structf:
    _s = np.load("data/struct_feats2.npz"); SF, SFC = _s["F"], list(_s["cols"])
HF = None
if args.head:
    _h = np.load("data/head_feats.npz"); HF, HFC = _h["F"], list(_h["cols"])
CF = None
if args.sens:
    _z = np.load(f"data/curve_feats_{args.sens}.npz"); CF, CFC = _z["F"], list(_z["cols"])
SN = None
if args.snow:                                          # (D, 9, 24) 每小时降雪预报 cm（MSM，2022-07 起）；缺失 = NaN（XGBoost 当作缺失值）
    sn = pd.read_csv("data/weather/snow_fc_weighted.csv", index_col=0, parse_dates=True)
    SN = np.full((B.D, len(AREAS), 24), np.nan)
    for k, a in enumerate(AREAS):
        v = sn[f"snowfall|{a}"]; g = v.groupby(v.index.normalize())
        for d, x in g:
            if d in pos and len(x) == 24 and x.notna().all(): SN[pos[d], k] = x.values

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
    fp = pd.read_csv(f"../fund/out/fund_prices_{args.fund_src}.csv.gz", parse_dates=["date"])
    FUV = ["price_fund", "margin", "headroom_MW", "netload_MW", "net_import_MW", "scarcity_MW", "vre_curt_MW"]
    if args.fund_cols:
        FUC_ = args.fund_cols.split(","); FUDEV = "dev" in FUC_; FUV = ["price_fund"] + [c for c in FUC_ if c not in ("dev", "price_fund")]
        FUKEEP = [k for k, c in enumerate(FUV) if c in FUC_]          # price_fund 只为算 dev 时读入，不一定作特征
    else: FUDEV, FUKEEP = True, list(range(len(FUV)))
    FU = np.full((B.D, len(AREAS), 48, len(FUV)), np.nan); ai = {a: k for k, a in enumerate(AREAS)}
    fp = fp[fp.area.isin(ai) & fp.date.isin(pos)]
    FU[fp.date.map(pos).values, fp.area.map(ai).values, fp.slot.values - 1] = fp[FUV].values
FCX = None
if args.fund_fc:
    fe = pd.read_parquet("../fund/out/exante_fc.parquet"); FCV = ["demand", "solar_av", "wind_av"]
    FCX = np.full((B.D, len(AREAS), 48, 3), np.nan); ai = {a: k for k, a in enumerate(AREAS)}
    fe = fe[fe.area.isin(ai) & fe.date.isin(pos)]
    FCX[fe.date.map(pos).values, fe.area.map(ai).values, fe.slot.values - 1] = fe[FCV].values
M4 = None
if args.m4:                                             # 方法四：fold 2025（不重训）/ 2026（月重训）测试期的系统价格
    M4 = np.full((B.D, 48), np.nan)
    for f, mdl in [("2025-12-05", "m4"), ("2026-12-05", "m4_r30")]:
        p = np.mean([np.load(f"out_struct/{f}_{mdl}_s{s}_curve.npz")["sys"] for s in range(3)], 0)
        i1 = pos[pd.Timestamp(f)]; M4[i1 - p.shape[0] + 1:i1 + 1] = p

SPF = None
if args.split:                                          # split-curve model: fold 2025 / 2026 test periods
    SPF = np.full((B.D, 9, 48, 3), np.nan)
    for src in args.split_src.split(","):
        f, mdl = src.split(":")
        z = [np.load(f"out_split/{f}_{mdl}_s{s}_split.npz") for s in range(3)]
        g = np.stack([np.mean([x["gp"] for x in z], 0), np.mean([x["prob"].astype(float) for x in z], 0),
                      np.repeat(np.mean([x["sys"] for x in z], 0)[:, None], 9, 1)], -1)
        i1 = pos[pd.Timestamp(f)]; SPF[i1 - g.shape[0] + 1:i1 + 1] = g
# 方向①：每个区域的相邻连系线（OCCTO D−2 断面，线 A-B 的 free_f = A→B 的空容量）。(线号, 该区进口方向 "f"/"r"/"b")
ICADJ = {0: [(0, "r")], 1: [(0, "f"), (1, "r")], 2: [(1, "f"), (2, "r")], 3: [(2, "f"), (3, "b")], 4: [(3, "b")],
         5: [(4, "r"), (5, "r"), (3, "b")], 6: [(4, "f"), (6, "r"), (7, "r")], 7: [(5, "f"), (6, "f")], 8: [(7, "f")]}
SPR = B.AP - B.SP[:, None, :]                            # 区域价 − 系统价（只用 d−1 及以前）
def icadj(i, a):
    r = B.IC[i, :192].reshape(8, 3, 8); blk = np.arange(48) // 6; imp, exp = [], []
    for l, d in ICADJ[a]:
        ff, fr = r[l, 0, blk], r[l, 1, blk]
        if d == "f": imp.append(ff); exp.append(fr)
        elif d == "r": imp.append(fr); exp.append(ff)
        else: imp.append(np.minimum(ff, fr)); exp.append(np.minimum(ff, fr))
    work = max(np.nan_to_num(B.IC[i, 192 + l]) for l, _ in ICADJ[a])
    return np.nanmin(imp, 0), np.nanmin(exp, 0), np.full(48, work)
rows = []
idx = [i for i in range(B.D) if not np.isnan(TF[i]).all() and dates[i] >= pd.Timestamp(args.start) and dates[i] <= pd.Timestamp("2026-12-05")]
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
            f.update({f"fu_{k}": FU[i, a, :, k] for k in FUKEEP})
            if FUDEV: f["fu_dev"] = FU[i, a, :, 0] - TF[i, a]
        if FCX is not None: f.update({f"fc_{c}": FCX[i, a, :, k] for k, c in enumerate(FCV)})
        if M4 is not None:
            f.update({"m4_sys": M4[i], "m4_dev": M4[i] - np.nanmean(TF[i], 0)})
        if SPF is not None:
            f.update({"sp_gp": SPF[i, a, :, 0], "sp_prob": SPF[i, a, :, 1], "sp_sys": SPF[i, a, :, 2],
                      "sp_dev": SPF[i, a, :, 0] - TF[i, a], "sp_spread": SPF[i, a, :, 0] - SPF[i, a, :, 2]})
        if args.ic:                                      # 目标日连系线断面（D−2 公布）：本时段所在 3 小时块的 8 线 × [正向空容量, 逆向空容量, 潮流] + 作业
            blk = np.arange(48) // 6; icr = B.IC[i, :192].reshape(8, 3, 8)
            f.update({f"ic{l}_{v}": icr[l, k, blk] for l in range(8) for k, v in enumerate(("ff", "fr", "fl"))})
            f.update({f"icw{l}": np.full(48, B.IC[i, 192 + l]) for l in range(8)})
            f.update({f"tfo_{k}": TF[i, k] for k in range(len(AREAS))})          # 9 区的 TF 预测（同一时段）
            f["tf_dev"] = TF[i, a] - np.nanmean(TF[i], 0)
        if args.spread:
            imp, exp, work = icadj(i, a)
            rmall = RM[i, :, :, 0]
            f.update({"spr_l1": SPR[i - 1, a], "spr_l7m": SPR[i - 7:i, a].mean(0), "spr_abs7": np.abs(SPR[i - 7:i, a]).mean(0),
                      "split7": (np.abs(SPR[i - 7:i, a]) > 0.01).mean(0), "split_l1d": np.full(48, (np.abs(SPR[i - 1, a]) > 0.01).mean()),
                      "spr_l1max": np.full(48, SPR[i - 1, a].max()), "spr_l1min": np.full(48, SPR[i - 1, a].min()),
                      "tf_dev9": TF[i, a] - np.nanmean(TF[i], 0), "tf_devmax": TF[i, a] - np.nanmax(TF[i], 0),
                      "ic_imp": imp, "ic_exp": exp, "ic_work": work,
                      "rm_rel": RM[i, a, :, 0] - (np.nanmean(rmall, 0) if not np.isnan(rmall).all() else np.nan)})
        if args.delta:
            hh = np.maximum(h - 1, 0); hj = B.HJ_known[i] - B.HJ_known[i - 1]
            dem = RM[i, a, :, 2]
            f.update({"dT": W[i, a, 0, h] - W[i - 1, a, 0, h], "dT7": W[i, a, 0, h] - np.nanmean(W[i - 7:i, a, 0, h], 0),
                      "dG": W[i, a, 1, h] - W[i - 1, a, 1, h], "dWS": W[i, a, 2, h] - W[i - 1, a, 2, h],
                      "Gramp": W[i, a, 1, h] - W[i, a, 1, hh], "Gsum_ramp": np.nansum(W[i, :, 1, h] - W[i, :, 1, hh], 1),
                      "dem_ramp": dem - np.r_[dem[:2], dem[:-2]], "dem_d1": dem - RM[i - 1, a, :, 2],
                      "rm_d1": RM[i, a, :, 0] - RM[i - 1, a, :, 0],
                      "rmmin_d1": (np.nanmin(RM[i, :, :, 0], 0) - np.nanmin(RM[i - 1, :, :, 0], 0)) if not (np.isnan(RM[i, :, :, 0]).all() or np.isnan(RM[i - 1, :, :, 0]).all()) else np.full(48, np.nan),
                      "hj_new": np.full(48, np.clip(hj, 0, None).sum()), "hja_new": np.full(48, np.clip(hj[a], 0, None).sum()),
                      "hj_d": np.full(48, hj.sum()), "hja_d": np.full(48, hj[a].sum()),
                      "hi_l1": (B.AP[i - 1, a] >= 30).astype(float), "hi_l1_any": np.full(48, float((B.AP[i - 1, a] >= 30).any())),
                      "hi7": (B.AP[i - 7:i, a] >= 30).mean(0), "ap_mom": B.AP[i - 1, a] - B.AP[i - 2, a],
                      "ap_dev7": B.AP[i - 1, a] - B.AP[i - 7:i, a].mean(0)})
        if SF is not None:
            f.update({f"sc_{c}": SF[i, :, k] for k, c in enumerate(SFC)})
        if HF is not None:
            f.update({f"st_{c}": HF[i, :, k] for k, c in enumerate(HFC)})
        if CF is not None:
            f.update({f"cf_{c}": CF[i, a, :, k] for k, c in enumerate(CFC)})
            f["cf_tw2"] = CF[i, a, :, CFC.index("tup2")] + CF[i, a, :, CFC.index("tdn2")]
        if SN is not None:
            day = SN[i, a]; dsum = day.sum()
            f.update({"sn_h": day[h], "sn_day": np.full(48, dsum), "sn_daytime": np.full(48, day[7:17].sum()),
                      "sn_l1": np.full(48, SN[i - 1, a].sum()), "sn_l2": np.full(48, SN[i - 2, a].sum()),
                      "sn_3d": np.full(48, dsum + SN[i - 1, a].sum() + SN[i - 2, a].sum()),
                      "sn_nat": np.full(48, SN[i].sum()), "sn_nat3": np.full(48, SN[i - 2:i + 1].sum())})
        if args.errlag:
            f.update({"e_l1": ETF[i - 1, a], "e_l2": ETF[i - 2, a], "e_l7": ETF[i - 7, a], "e_l1d": np.full(48, ED[i - 1, a]),
                      "e9_l1": ED9[i - 1], "e9_l1d": np.full(48, np.nanmean(ED9[i - 1])), "e_ewm": np.full(48, EWM[i - 1, a]),
                      "e_7s": np.nanmean(ETF[i - 7:i, a], 0), "e9_ewm": np.full(48, np.nanmean(EWM[i - 1]))})
        if IMB is not None:
            f.update({c: IMB[i, a, :, k] for k, c in enumerate(IMC)})
            f["ib_spr_nat"] = np.nanmean(IMB[i, :, :, 1], 0)
        for _F, _C in XFS:
            for k, c in enumerate(_C):
                v = _F[i, a, :, k] if _F.ndim == 4 else (np.full(48, _F[i, a, k]) if _F.ndim == 3 else np.full(48, _F[i, k]))
                f[f"xf_{c}"] = v
        if FUX is not None:
            f.update({f"fx_{c}": np.full(48, FUX[i, k]) for k, c in enumerate(FUC)})
        if args.wx48:
            g48 = W48[i, a, 1]; gs = np.nansum(W48[i, :, 1], 0)
            f.update({"G48": g48, "T48": W48[i, a, 0], "WS48": W48[i, a, 2], "Gsum48": gs, "Gramp48": g48 - np.r_[g48[0], g48[:-1]],
                      "Gsum_ramp48": gs - np.r_[gs[0], gs[:-1]], "dG48": g48 - W48[i - 1, a, 1], "dGsum48": gs - np.nansum(W48[i - 1, :, 1], 0)})
        if args.wxx:
            f.update({"wx_rh": X48[i, a, 0], "wx_at": X48[i, a, 1], "wx_at_minus_t": X48[i, a, 1] - W48[i, a, 0], "wx_pr": X48[i, a, 2],
                      "wx_pr_day": np.full(48, np.nansum(X48[i, a, 2]) / 2), "wx_cc": X48[i, a, 3], "wx_at_nat": np.nanmean(X48[i, :, 1], 0)})
        if IDF is not None:
            f.update({f"id_{c}": IDF[i, :, k] for k, c in enumerate(IDC)})
        rows.append(pd.DataFrame(f))
X = pd.concat(rows, ignore_index=True); X["d"] = dates[X.i.values]
feat = [c for c in X.columns if c not in ("i", "y", "d")]
X["res"] = X.y - X.tf
if args.dump_rows == "all":                             # 网站私有特征库的初始历史（全部样本，float32 parquet）
    X.drop(columns=["i", "res"]).astype({c: "float32" for c in feat}).to_parquet(f"{args.export or 'out_split'}/rows_all_{args.tag or 'x'}.parquet", index=False)
    if not args.export: raise SystemExit
elif args.dump_rows:
    X[X.d.isin(pd.to_datetime(args.dump_rows.split(",")))].to_csv(f"{args.export or 'out_split'}/rows_{args.tag or 'x'}.csv.gz", index=False)
P = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
         tree_method="hist", n_jobs=int(os.environ.get("XP_NJOBS", 16)), objective="reg:absoluteerror")
if os.environ.get("XP_XSEED"): P["random_state"] = int(os.environ["XP_XSEED"])   # 修正层种子（E85 规则：<0.5% 的差异用 ≥3 种子平均）
for kv in filter(None, args.xgbp.split(",")):
    k, v = kv.split("="); P[k] = float(v) if "." in v else int(v)
if args.xgbp: print("XGB 超参数：", P, flush=True)
if args.mono:
    _mc = dict((k, int(v)) for k, v in (x.split(":") for x in args.mono.split(",")))
    miss = [k for k in _mc if k not in feat]
    if miss: raise SystemExit(f"--mono 特征不存在：{miss}")
    P["monotone_constraints"] = "(" + ",".join(str(_mc.get(c, 0)) for c in feat) + ")"
    print("单调约束：", _mc, flush=True)
from runlog import record
if args.export:                                          # 网站用最终模型：全样本 + 最近 N 天窗口，预测时取平均（与回测的 winavg 相同）
    import json
    os.makedirs(args.export, exist_ok=True)
    tr = X.y.notna() & X.tf.notna(); tend = X.d[tr].max(); meta = {"feat": feat, "params": P, "train_end": str(tend.date()),
                                                                     "n_rows": int(tr.sum()), "models": [], "args": vars(args)}
    w = 1 + args.hiw * np.clip(X.loc[tr, "y"] / X.loc[tr, "ap28"] - 1, 0, 2)
    for nm, wd in [("full", None)] + [(f"w{v}", int(v)) for v in (args.winavg.split(",") if args.winavg else [])]:
        m_ = tr if wd is None else tr & (X.d > tend - pd.Timedelta(days=wd))
        xgb.XGBRegressor(**P).fit(X.loc[m_, feat], X.loc[m_, "res"], sample_weight=w[m_[tr]].values).save_model(f"{args.export}/corr_{nm}.json")
        meta["models"].append({"name": nm, "window": wd, "n_rows": int(m_.sum())}); print("exported", nm, int(m_.sum()), flush=True)
    json.dump(meta, open(f"{args.export}/corr_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    raise SystemExit
for FE in args.eval:
    TE = pd.Timestamp(FE); TS = max(TE - pd.Timedelta(days=364), pd.Timestamp(args.start) + pd.Timedelta(days=args.burnin))
    print(f"\n######## 测试年 {FE}：评价 {TS.date()} 〜 {TE.date()}", flush=True)
    pred = pd.Series(np.nan, index=X.index); pool_res = pd.Series(np.nan, index=X.index)
    QS = [float(q) for q in args.quantiles.split(",")] if args.quantiles else []; TH = [float(v) for v in args.exceed.split(",")] if QS else []
    qpred = np.full((len(X), len(QS)), np.nan); ppred = np.full((len(X), len(TH)), np.nan)
    for t0 in pd.date_range(TS, TE, freq=f"{args.refit}D"):
        tr = (X.d < t0) & X.y.notna(); te = (X.d >= t0) & (X.d < t0 + pd.Timedelta(days=args.refit)) & (X.d <= TE)
        w = 1 + args.hiw * np.clip(X.loc[tr, "y"] / X.loc[tr, "ap28"] - 1, 0, 2)
        groups = [X.off == 0, X.off == 1] if args.split_off else [pd.Series(True, index=X.index)]
        if args.group:
            GS = {"area": [[k] for k in range(9)], "ew": [[0, 1, 2], [3, 4, 5, 6, 7, 8]], "fuel": [[1, 2, 3, 5], [0, 4, 6, 7, 8]]}[args.group]
            pool = groups; groups = [g & X.a.isin(sa) for g in pool for sa in GS]
            if args.group_mix:
                for gmask in pool:
                    trg, teg = tr & gmask, te & gmask
                    if teg.sum() == 0: continue
                    pr_ = [xgb.XGBRegressor(**P).fit(X.loc[trg, feat], X.loc[trg, "res"], sample_weight=w[trg[tr]].values).predict(X.loc[teg, feat])]
                    for wd in ([int(v) for v in args.winavg.split(",")] if args.winavg else []):
                        trw = trg & (X.d >= t0 - pd.Timedelta(days=wd))
                        pr_.append(xgb.XGBRegressor(**P).fit(X.loc[trw, feat], X.loc[trw, "res"], sample_weight=w[trw[tr]].values).predict(X.loc[teg, feat]))
                    pool_res[teg] = np.mean(pr_, 0)
        for gmask in groups:
            trg, teg = tr & gmask, te & gmask
            if teg.sum() == 0: continue
            m = xgb.XGBRegressor(**P).fit(X.loc[trg, feat], X.loc[trg, "res"], sample_weight=w[trg[tr]].values)
            pr_ = [m.predict(X.loc[teg, feat])]
            for wd in ([int(v) for v in args.winavg.split(",")] if args.winavg else []):
                trw = trg & (X.d >= t0 - pd.Timedelta(days=wd))
                pr_.append(xgb.XGBRegressor(**P).fit(X.loc[trw, feat], X.loc[trw, "res"], sample_weight=w[trw[tr]].values).predict(X.loc[teg, feat]))
            pred[teg] = X.loc[teg, "tf"] + (0.5 * (np.mean(pr_, 0) + pool_res[teg].values) if args.group_mix else np.mean(pr_, 0))
            if QS:
                PQ = dict(P, objective="reg:quantileerror", quantile_alpha=np.array(QS))
                mq = xgb.XGBRegressor(**PQ).fit(X.loc[trg, feat], X.loc[trg, "res"])
                qpred[teg.values] = np.sort(X.loc[teg, "tf"].values[:, None] + mq.predict(X.loc[teg, feat]).reshape(-1, len(QS)), 1)
                for j, th in enumerate(TH):
                    PC = {k: v for k, v in P.items() if k != "objective"} | dict(objective="binary:logistic")
                    mc = xgb.XGBClassifier(**PC).fit(X.loc[trg, feat], (X.loc[trg, "y"] >= th).astype(int))
                    ppred[teg.values, j] = mc.predict_proba(X.loc[teg, feat])[:, 1]
    te = (X.d >= TS) & (X.d <= TE) & X.y.notna()
    e_tf = (X.y - X.tf).abs()[te]; e_st = (X.y - pred).abs()[te]
    tag = ("曲线" if not args.no_curve else "无曲线") + "+" + ("供给" if not args.no_sup else "无供给") + ("+基本面" if args.fund else "") + ("+方法四" if args.m4 else "") + ("+分断曲线" if args.split else "") + ("+连系线" if args.ic else "") + ("+价差" if args.spread else "") + ("+变化量" if args.delta else "") + ("+降雪" if args.snow else "") + ("+敏感度" if args.sens else "") + ("+结构余量" if args.head else "") + ("+结构曲线" if args.structf else "") + ("+误差滞后" if args.errlag else "") + ("+时间前" if args.intraday else "") + ("+不平衡" if args.imb else "") + ("+燃料" if args.fuelx else "") + ("+天气扩展" if args.wxx else "") + ("+30分天气" if args.wx48 else "") + (f"+窗口平均{args.winavg}" if args.winavg else "") + (f"+xf[{args.xf}]" if args.xf else "") + ("+分开平日休日" if args.split_off else "") + (f"+超参{args.xgbp}" if args.xgbp else "") + (f"+分组{args.group}" + ("混合" if args.group_mix else "") if args.group else "") + (f"+高价权重{args.hiw}" if args.hiw else "")
    print(f"[{tag}] 测试期 MAE：TF {e_tf.mean():.3f} → 修正后 {e_st.mean():.3f}（{100 * (1 - e_st.mean() / e_tf.mean()):+.1f}%）")
    print(pd.DataFrame({"TF": e_tf.groupby(X.a[te]).mean(), "修正": e_st.groupby(X.a[te]).mean()}).set_axis(AREAS).T.round(2).to_string())
    fl = X.y[te] <= 0.011; sk = X.y[te] >= 1.5 * X.groupby("d").y.transform("mean")[te]
    bins = pd.cut(X.y[te], [-1, 0.011, 5, 10, 15, 20, 30, 50, 1000], labels=["≤0.01", "0-5", "5-10", "10-15", "15-20", "20-30", "30-50", ">50"])
    print("按实际价格区间：MAE / 平均偏差(预测-实际)")
    print(pd.DataFrame({"TF_MAE": e_tf.groupby(bins, observed=True).mean(), "修正_MAE": e_st.groupby(bins, observed=True).mean(),
                        "TF_偏差": (X.tf - X.y)[te].groupby(bins, observed=True).mean(), "修正_偏差": (pred - X.y)[te].groupby(bins, observed=True).mean()}).round(2).T.to_string())
    off_te = X.off[te] == 1
    print(f"平日 MAE：TF {e_tf[~off_te].mean():.3f} → {e_st[~off_te].mean():.3f} ；休日 MAE：TF {e_tf[off_te].mean():.3f} → {e_st[off_te].mean():.3f}")
    print(f"地板时段 MAE：TF {e_tf[fl].mean():.2f} → {e_st[fl].mean():.2f} ；高价时段(≥1.5×当日均) MAE：TF {e_tf[sk].mean():.2f} → {e_st[sk].mean():.2f}")
    if args.tag:
        fn = f"out_split/stack_{FE}_{args.tag}.npy"; np.save(fn, pred[(X.d >= TS) & (X.d <= TE)].values)
        record(fn, args, fold=FE, eval_from=str(TS.date()), test_mae=float(e_st.mean()), tf_mae=float(e_tf.mean()))
    if QS:
        sel = ((X.d >= TS) & (X.d <= TE)).values; yv = X.y.values
        ok = sel & ~np.isnan(yv)
        for j, q in enumerate(QS):
            e = yv[ok] - qpred[ok, j]; pin = np.mean(np.maximum(q * e, (q - 1) * e))
            print(f"分位 {q:.2f}：覆盖率 {np.mean(yv[ok] <= qpred[ok, j]):.3f}  pinball {pin:.3f}")
        for j, th in enumerate(TH):
            yy = (yv[ok] >= th).astype(float); pp = ppred[ok, j]; bs = np.mean((pp - yy) ** 2); bs0 = np.mean((yy.mean() - yy) ** 2)
            print(f"超越 {th:.0f}円：正例率 {yy.mean():.4f}  Brier {bs:.4f}  BSS {1 - bs / bs0:.3f}")
        if args.tag:
            np.save(f"out_split/stack_{FE}_{args.tag}_Q.npy", qpred[sel]); np.save(f"out_split/stack_{FE}_{args.tag}_P.npy", ppred[sel])
