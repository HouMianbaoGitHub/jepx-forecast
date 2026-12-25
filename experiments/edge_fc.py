# -*- coding: utf-8 -*-
"""E42 区域分裂：按联络线（相邻两区）预测价差 Δ_ab = P_a − P_b，再与主线做最小二乘调和得到 9 区价格。
动机（split_diag.py）：2025–26 主线误差中“相对形状”（区域 − 9 区平均）误差 1.42 > 水平误差 1.18；已知真实形状 → MAE 1.81→1.18。
特征（全部事前，D−1 08:30 可得）：
  · 主线 final（yt1x5_dsensq+bias+floor，样本外）预测的 Δ̂_ab、P̂_a、P̂_b、9 区平均水平
  · 真实 Δ：D−1 / D−2 / D−7 同时段、D−1 全天平均 |Δ| 与阻塞率、过去 7 天同时段阻塞率与平均 Δ
  · OCCTO 连系线 D−2 策定（8 条 × 该时段所在 3 小时块）：正/逆向空容量比、计划潮流比；各线“作业”标志
  · 两端区域目标日天气预报（fc_day1：气温、日射、风）及差、两端 OCCTO 翌々日峰值/最低需求预测相对 D−1 的变化
  · 时段、星期、月
模型（每条线独立，XGB，2021-12 起扩展窗口，每 30 天重训，评价 2022-12-06〜2026-12-05）：
  L1：直接 L1 回归 Δ；HU：hurdle = 3 类（同价 / a>b / a<b）概率 × 条件 |Δ| 的 L1 回归 → 取混合分布中位数
调和：x = argmin Σ_k (x_a − x_b − Δ̂_k)² + λ Σ_a (x_a − P̂_a)²（每天每时段 9 维线性方程）
输出 out_edge/edge_{MODEL}.npz（i, 10 条线的 Δ̂、hurdle 概率）；python edge_fc.py"""
import os, numpy as np, pandas as pd, xgboost as xgb
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
NJ = int(os.environ.get("NJOBS", "16")); TOL = 0.005
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6), (5, 7), (6, 7), (6, 8)]
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
# 主线 final（样本外）
PM = np.full((B.D, 9, 48), np.nan)
for fe in FOLDS:
    i1 = pos[pd.Timestamp(fe)]; P = np.load(f"out_final/{fe}_yt1x5_dsensq_bias_floor.npy"); PM[i1 - len(P) + 1:i1 + 1] = P
Y = B.AP; DL = np.stack([Y[:, a] - Y[:, b] for a, b in EDGES], 1)                       # (D,10,48)
ST = np.where(np.abs(DL) < TOL, 0, np.sign(DL))
IC = np.nan_to_num(B.IC, nan=0.0); ICB = IC[:, :192].reshape(B.D, 8, 3, 8)              # 线 × (free_f, free_r, flow) × 块
WORK = IC[:, 192:]
pk = pd.read_csv("data/occto/area_peak_forecast_D-2.csv.gz"); pk = pk[pk.area.isin(AREAS)].copy(); pk["date"] = pd.to_datetime(pk.date)
pk = pk.drop_duplicates(["date", "area"], keep="last")
PKV = pk.pivot(index="date", columns="area", values="peak_demand_forecast_MW").reindex(index=dates, columns=AREAS).values
MNV = pk.pivot(index="date", columns="area", values="min_demand_forecast_MW").reindex(index=dates, columns=AREAS).values
WT = np.repeat(B.WT, 2, -1)                                                                # (D,9,3,48)
VER = os.environ.get("EVER", "1")
if VER == "2":   # v2：D−1 分断组曲线出清价/斜率、同组标志、D−3 Δ、3 天阻塞率、本线空容量相对 D−1 的变化
    z = np.load("data/jepx_splitcurves_grid.npz"); g = z["grid"]; zd = pd.to_datetime(z["dates"].astype(str))
    GS = np.maximum.accumulate(z["gsell"], -1); GB = np.minimum.accumulate(z["gbuy"], -1)
    def clear(s_, b_):
        x = s_ - b_; ok = (x >= 0).any(-1); k = np.where(ok, np.argmax(x >= 0, -1), len(g) - 1); k0 = np.maximum(k - 1, 0)
        x0 = np.take_along_axis(x, k0[..., None], -1)[..., 0]; x1 = np.take_along_axis(x, k[..., None], -1)[..., 0]
        w = np.where(k > 0, np.clip(-x0 / np.maximum(x1 - x0, 1e-9), 0, 1), 0.0); return g[k0] + w * (g[k] - g[k0])
    PC = np.full((B.D, 48, 9), np.nan, np.float32); SL = PC.copy(); GI = np.full((B.D, 48, 9), -1, np.int16)
    for c0 in range(0, len(zd), 200):
        sl_ = slice(c0, c0 + 200); ii = [pos[d] for d in zd[sl_]]
        PC[ii] = clear(GS[sl_], GB[sl_]); SL[ii] = clear(GS[sl_], GB[sl_] + 500) - clear(GS[sl_], GB[sl_] - 500)
        GI[ii] = z["gid"][sl_]
    LN = [0, 1, 2, 3, 3, 3, 4, 5, 6, 7]                                                     # 边 → OCCTO 线

def feats(i, k):
    a, b = EDGES[k]; s = np.arange(48); blk = s // 6
    f = {"dhat": PM[i, a] - PM[i, b], "pa": PM[i, a], "pb": PM[i, b], "lev": PM[i].mean(0),
         "d1": DL[i - 1, k], "d2": DL[i - 2, k], "d7": DL[i - 7, k], "s1": ST[i - 1, k],
         "d1abs": np.repeat(np.abs(DL[i - 1, k]).mean(), 48), "c1": np.repeat((ST[i - 1, k] != 0).mean(), 48),
         "c7": (ST[i - 7:i, k] != 0).mean(0), "m7": DL[i - 7:i, k].mean(0),
         "slot": s, "dow": np.repeat(dates[i].day_of_week, 48), "mon": np.repeat(dates[i].month, 48)}
    for l in range(8):
        for v, nm in enumerate(["ff", "fr", "fl"]): f[f"ic{l}{nm}"] = ICB[i, l, v, blk]
        f[f"wk{l}"] = np.repeat(WORK[i, l], 48)
    for v in range(3):
        f[f"wa{v}"] = WT[i, a, v]; f[f"wb{v}"] = WT[i, b, v]; f[f"wd{v}"] = WT[i, a, v] - WT[i, b, v]
    for nm, X in [("pk", PKV), ("mn", MNV)]:
        f[f"{nm}a"] = np.repeat(X[i, a] - X[i - 1, a], 48); f[f"{nm}b"] = np.repeat(X[i, b] - X[i - 1, b], 48)
    if VER == "2":
        l = LN[k]; f.update({"d3": DL[i - 3, k], "s2": ST[i - 2, k], "c3": (ST[i - 3:i, k] != 0).mean(0),
                  "pca": PC[i - 1, :, a], "pcb": PC[i - 1, :, b], "pcd": PC[i - 1, :, a] - PC[i - 1, :, b],
                  "sla": SL[i - 1, :, a], "slb": SL[i - 1, :, b], "same1": np.where(GI[i - 1, :, a] < 0, np.nan, (GI[i - 1, :, a] == GI[i - 1, :, b]).astype(float)),
                  "dff": ICB[i, l, 0, blk] - ICB[i - 1, l, 0, blk], "dfr": ICB[i, l, 1, blk] - ICB[i - 1, l, 1, blk],
                  "dpkab": np.repeat((PKV[i, a] - PKV[i - 1, a]) - (PKV[i, b] - PKV[i - 1, b]), 48)})
    return np.column_stack(list(f.values())).astype(np.float32)

i0 = pos[pd.Timestamp("2021-12-13")]; iE0 = pos[pd.Timestamp("2022-12-06")]; iE1 = pos[pd.Timestamp("2026-12-05")]
X = {k: np.stack([feats(i, k) for i in range(i0, iE1 + 1)]) for k in range(10)}          # (n,48,F)
idx = np.arange(i0, iE1 + 1)
OUT = {m: np.full((B.D, 10, 48), np.nan) for m in ["L1", "HU", "HUmean"]}; PR = np.full((B.D, 10, 48, 3), np.nan)
P = dict(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.7, min_child_weight=20,
         tree_method="hist", n_jobs=NJ)
for t0 in range(iE0, iE1 + 1, 30):
    t1 = min(t0 + 30, iE1 + 1); tr = (idx < t0); te = (idx >= t0) & (idx < t1)
    for k in range(10):
        Xtr = X[k][tr].reshape(-1, X[k].shape[-1]); Xte = X[k][te].reshape(-1, X[k].shape[-1])
        ytr = DL[idx[tr], k].reshape(-1); str_ = ST[idx[tr], k].reshape(-1)
        n_te = te.sum()
        m = xgb.XGBRegressor(objective="reg:absoluteerror", **P).fit(Xtr, ytr)
        OUT["L1"][idx[te], k] = m.predict(Xte).reshape(n_te, 48)
        # hurdle
        yc = (str_ + 1).astype(int); cls = np.unique(yc); pr = np.zeros((len(Xte), 3))   # 0: a<b, 1: 同价, 2: a>b
        if len(cls) == 1: pr[:, cls[0]] = 1.0
        else:
            c = xgb.XGBClassifier(**P).fit(Xtr, np.searchsorted(cls, yc)); pr[:, cls] = c.predict_proba(Xte)
        PR[idx[te], k] = pr.reshape(n_te, 48, 3)
        mag = {}
        for sg, cl in [(1, 2), (-1, 0)]:
            w = str_ == sg
            if w.sum() < 200: mag[sg] = np.zeros(len(Xte)); continue
            mag[sg] = np.maximum(xgb.XGBRegressor(objective="reg:absoluteerror", **P).fit(Xtr[w], np.abs(ytr[w])).predict(Xte), 0)
        # 混合分布中位数：点质量在 −m−、0、+m+（条件分布近似为点）→ 累积概率过 0.5 的点
        vals = np.stack([-mag[-1], np.zeros(len(Xte)), mag[1]], 1); cum = np.cumsum(pr, 1)
        OUT["HU"][idx[te], k] = vals[np.arange(len(Xte)), np.argmax(cum >= 0.5, 1)].reshape(n_te, 48)
        OUT["HUmean"][idx[te], k] = (pr[:, 2] * mag[1] - pr[:, 0] * mag[-1]).reshape(n_te, 48)
    print(dates[t0].date(), "done", flush=True)
os.makedirs("out_edge", exist_ok=True)
np.savez_compressed(f"out_edge/edge_v{VER}.npz", L1=OUT["L1"], HU=OUT["HU"], HUmean=OUT["HUmean"], PR=PR, PM=PM)
print("saved")
