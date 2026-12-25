# -*- coding: utf-8 -*-
"""区域价差的结构化预测（E36）：区域价 = 结构系统价（struct_curve_fc，XGB v2，样本外）+ 预测的区域−系统价差。
价差来自市场分断（连系线拥堵）：分断时区域价 = 其分断组的买卖曲线出清价。结构特征（全部事前，D−1 08:30 可得）：
  · 前一日（D−1）同时段：价差、是否分断、分断组大小；D−2、D−7 价差；过去 7 天该时段分断比例
  · D−1 本组曲线（jepx_splitcurves_grid，单区域组无曲线 → NaN）：出清价、斜率 dP/dQ（±500 MW）、
    组的净需求变化 × 斜率（线性化的组价格变化）、组曲线相对全国曲线的量
  · 区域 / 所在组的 ΔOCCTO 翌々日峰值・最低需求预测（D vs D−1）、Δ日射（该区域、所在组）
  · 相邻连系线目标日 D−2 公布的正逆向空容量、潮流、作业标志，及其相对 D−1 的变化
  · 结构系统价 P_struct、P_struct − 前日系统价；区域 one-hot、时段块、星期
模型：XGB（所有区域合并），目标 = 价差 − D−1 价差（MODE=d）或价差本身（MODE=l）；每 30 天扩展窗口重训。
评价：2026 测试年（2025-12-06〜2026-12-05）9 区价格 MAE；对照 naive、结构系统价+前日价差、最终流程 yt1x5_dsensq。
输出 data/struct_area_feats.npz（修正层特征：sp_hat、area_struct、P_split）、out_final/struct_area_2026-12-05.npz
python struct_area_fc.py"""
import os, sys, numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
MODE = os.environ.get("AMODE", "d"); NJ = int(os.environ.get("NJOBS", "32"))
LINES = [("Hokkaido-Honshu", [0, 1]), ("Tohoku-Tokyo", [1, 2]), ("Tokyo-Chubu_FC", [2, 3]), ("Hokuriku_fence", [3, 4, 5]),
         ("Kansai-Chugoku", [5, 6]), ("Kansai-Shikoku", [5, 7]), ("Chugoku-Shikoku", [6, 7]), ("Chugoku-Kyushu", [6, 8])]
ADJ = [[l for l, (_, e) in enumerate(LINES) if a in e] for a in range(9)]       # 每区最多 3 条线
# 分断组曲线
z = np.load("data/jepx_splitcurves_grid.npz"); g = z["grid"]; zd = pd.to_datetime(z["dates"].astype(str)); zi = {d: k for k, d in enumerate(zd)}
GID = z["gid"]; GS = np.maximum.accumulate(z["gsell"], -1); GB = np.minimum.accumulate(z["gbuy"], -1)   # 单区域组：NaN
def clear(s, b):
    x = s - b; ok = (x >= 0).any(-1); k = np.where(ok, np.argmax(x >= 0, -1), len(g) - 1); k0 = np.maximum(k - 1, 0)
    x0 = np.take_along_axis(x, k0[..., None], -1)[..., 0]; x1 = np.take_along_axis(x, k[..., None], -1)[..., 0]
    w = np.where(k > 0, np.clip(-x0 / np.maximum(x1 - x0, 1e-9), 0, 1), 0.0); return g[k0] + w * (g[k] - g[k0])
# 结构系统价（样本外，2024-06-01 起）
sz = np.load("out_final/struct_curve_2026-12-05_2024-06-01_v2xgb.npz")
PST = np.full((B.D, 48), np.nan)
for d, s, p in zip(pd.to_datetime(sz["date"]), sz["slot"], sz["P_struct"]): PST[pos[d], s] = p
# 区域 OCCTO 翌々日峰值 / 最低需求预测
pk = pd.read_csv("data/occto/area_peak_forecast_D-2.csv.gz"); pk = pk[pk.area.isin(AREAS)].copy(); pk["date"] = pd.to_datetime(pk.date)
pk = pk.drop_duplicates(["date", "area"], keep="last")
PKV = pk.pivot(index="date", columns="area", values="peak_demand_forecast_MW").reindex(columns=AREAS)
MNV = pk.pivot(index="date", columns="area", values="min_demand_forecast_MW").reindex(columns=AREAS)
def pkd(d):
    return (PKV.loc[d].values if d in PKV.index else np.full(9, np.nan)), (MNV.loc[d].values if d in MNV.index else np.full(9, np.nan))
rad = lambda i: np.repeat(B.WT[i, :, 1, :], 2, -1)                       # (9,48)
SPR = B.AP - B.SP[:, None, :]                                              # (D,9,48) 区域−系统价差
TS0 = pd.Timestamp("2024-06-08"); TE = pd.Timestamp("2026-12-05")
rows, Y, KEY = [], [], []
for d in pd.date_range(TS0, TE):
    if d not in pos or d - pd.Timedelta(days=1) not in zi: continue
    i = pos[d]; dp = d - pd.Timedelta(days=1); k1 = zi[dp]
    if np.isnan(PST[i]).any() or np.isnan(B.AP[i]).any(): continue
    p1, m1 = pkd(d); p0, m0 = pkd(dp); dpk, dmn = (p1 - p0) / 1e3, (m1 - m0) / 1e3
    dr = (rad(i) - rad(i - 1)) / 100; ic1 = B.IC[i, :192].reshape(8, 3, 8); ic0 = B.IC[i - 1, :192].reshape(8, 3, 8); icw = B.IC[i, 192:200]
    gid = GID[k1]                                                          # (48,9) D−1 的组
    for s in range(48):
        blk = s // 6
        Sg, Bg = GS[k1, s], GB[k1, s]                                      # (9,60)
        pc = clear(Sg, Bg); sl = (clear(Sg, Bg + 500) - clear(Sg, Bg - 500)) / 1000 * 1e3      # 円 / GW
        for a in range(9):
            mem = gid[s] == gid[s, a]; gsz = mem.sum()
            dng = np.nansum(dpk[mem]); drg = dr[mem, s].sum()
            ln = ADJ[a]; icf = [ic1[l, k, blk] for l in ln for k in range(3)] + [ic1[l, k, blk] - ic0[l, k, blk] for l in ln for k in range(2)] + [icw[l] for l in ln]
            icf += [np.nan] * (18 - len(icf))                             # 补齐到 3 条线 × 6
            x = np.r_[SPR[i - 1, a, s], SPR[i - 1, a].mean(), SPR[i - 2, a, s], SPR[i - 7, a, s], abs(SPR[i - 1, a, s]) > 0.01,
                      (np.abs(SPR[i - 7:i, a, s]) > 0.01).mean(), gsz, pc[a], sl[a], sl[a] * (dng - drg * 0.5),
                      np.nanmax(Sg[a]) / 1e3 if np.isfinite(Sg[a]).any() else np.nan,
                      dpk[a], dmn[a], dng, dr[a, s], drg, icf, PST[i, s], PST[i, s] - B.SP[i - 1, s], B.SP[i - 1, s],
                      np.eye(9)[a], np.eye(8)[blk], np.eye(7)[d.dayofweek], s]
            rows.append(x.astype(np.float64)); Y.append(SPR[i, a, s]); KEY.append((i, a, s))
X = np.array(rows); Y = np.array(Y); KEY = np.array(KEY); KD = dates[KEY[:, 0]]
L1 = X[:, 0]; print("样本", X.shape, "日数", len(set(KEY[:, 0])))
import xgboost as xgb
TT = Y - L1 if MODE == "d" else Y
PH = np.full(len(Y), np.nan); PSPL = np.full(len(Y), np.nan)
for t0 in pd.date_range("2025-03-01", TE, freq="30D"):
    tr = KD < t0 - pd.Timedelta(days=1); te = (KD >= t0) & (KD < t0 + pd.Timedelta(days=30))
    if te.sum() == 0: continue
    m = xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
                         objective="reg:absoluteerror", tree_method="hist", n_jobs=NJ).fit(X[tr], TT[tr])
    PH[te] = m.predict(X[te]) + (L1[te] if MODE == "d" else 0)
    c = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
                          tree_method="hist", n_jobs=NJ).fit(X[tr], (np.abs(Y[tr]) > 0.01).astype(int))
    PSPL[te] = c.predict_proba(X[te])[:, 1]; print(t0.date(), "训练", tr.sum(), "测试", te.sum(), flush=True)
# ---- 评价（2026 测试年）
ev = (KD >= "2025-12-06") & (KD <= TE)
ii, aa, ss = KEY[ev].T; yA = B.AP[ii, aa, ss]; sp = B.SP[ii, ss]
fin = np.load("out_final/2026-12-05_yt1x5_dsensq_bias_floor.npy"); t0i = pos[TE] - len(fin) + 1
FN = fin[ii - t0i, aa, ss]; PSs = PST[ii, ss]
V = {"naive 前日区域价": B.AP[ii - 1, aa, ss], "结构系统价+前日价差": PSs + L1[ev], "结构系统价+预测价差": PSs + PH[ev],
     "最终流程 yt1x5_dsensq": FN,
     "oracle：真系统价+预测价差": sp + PH[ev], "oracle：结构系统价+真价差": PSs + (yA - sp)}
pd.set_option("display.width", 220)
bins = pd.cut(yA, [-1, 0.011, 5, 10, 15, 20, 30, 1e9], labels=["≤0.01", "0-5", "5-10", "10-15", "15-20", "20-30", "≥30"])
tab = pd.DataFrame({k: pd.Series(np.abs(v - yA)).groupby(bins, observed=True).mean() for k, v in V.items()}).T
tab["全部"] = [np.mean(np.abs(v - yA)) for v in V.values()]
print("\n9 区价格 MAE（2026 测试年）"); print(tab.round(3).to_string())
e = {k: np.abs(v - yA) for k, v in V.items()}
print("按区域：\n", pd.DataFrame({k: pd.Series(v).groupby(aa).mean() for k, v in e.items()}).set_axis(AREAS).T.round(3).to_string())
print("价差 MAE：前日价差 %.3f  预测 %.3f" % (np.abs(L1[ev] - (yA - sp)).mean(), np.abs(PH[ev] - (yA - sp)).mean()))
from sklearn.metrics import roc_auc_score
yspl = np.abs(yA - sp) > 0.01; print("分断概率 AUC %.3f（前日分断 AUC %.3f）" % (roc_auc_score(yspl, PSPL[ev]), roc_auc_score(yspl, np.abs(L1[ev]) > 0.01)))
# 与最终流程的组合（固定权重网格，只报告；权重若采用需在 2025 年选）
for w in (0.2, 0.3, 0.5):
    print(f"组合 {1-w:.1f}·最终流程 + {w:.1f}·结构区域价：MAE %.4f" % np.abs((1 - w) * FN + w * (PSs + PH[ev]) - yA).mean())
v25 = (KD >= "2025-03-01") & (KD < "2025-12-06")
if v25.any():
    i2, a2, s2 = KEY[v25].T; y2 = B.AP[i2, a2, s2]
    print("2025-03〜12 期间：naive %.3f  结构区域价 %.3f" % (np.abs(B.AP[i2 - 1, a2, s2] - y2).mean(), np.abs(PST[i2, s2] + PH[v25] - y2).mean()))
np.savez_compressed("out_final/struct_area_2026-12-05.npz", i=KEY[:, 0], a=KEY[:, 1], s=KEY[:, 2], sp_hat=PH, p_split=PSPL)
F = np.full((B.D, 9, 48, 3), np.nan, np.float32); ok = np.isfinite(PH)
F[KEY[ok, 0], KEY[ok, 1], KEY[ok, 2], 0] = PH[ok]; F[KEY[ok, 0], KEY[ok, 1], KEY[ok, 2], 1] = PST[KEY[ok, 0], KEY[ok, 2]] + PH[ok]
F[KEY[ok, 0], KEY[ok, 1], KEY[ok, 2], 2] = PSPL[ok]
np.savez_compressed("data/struct_area_feats.npz", F=F, cols=np.array(["sp_hat", "area_struct", "p_split"])); print("完成")
