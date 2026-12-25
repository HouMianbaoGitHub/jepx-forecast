# -*- coding: utf-8 -*-
"""结构化价格：预测目标日买/卖曲线相对前一日的平移，再出清（E34 框架 ①–③）。
曲线：jepx_bidcurves_grid（系统，60 价格点，MW）。D−1 交割的曲线在 D−1 08:30 已公开。
买方平移 ΔB(p)、卖方平移 ΔS(p)（每个价格点一个输出）用多输出岭回归，特征（均为事前、D 相对 D−1 的差）：
  ΔOCCTO（9 区翌々日需求预测，同 vintage）、ΔOCCTO 日均、Δ日射（9 区 fc_day1 加权，该小时）、Δ气温偏离 18℃、
  HJKS 已知停机变化（火电、核电）、D 与 D−1 的星期 one-hot、时段块 one-hot，以及 ΔOCCTO×时段块。
训练：2025-04-03 起扩展窗口，每 30 天重训；评价：2025-12-06〜2026-12-05。
输出 out_final/struct_curve_2026-12-05.npz：P_struct、P_buy（只预测买方）、斜率、残差抽样的 P(≥20/30)。
python struct_curve_fc.py"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
z = np.load("data/jepx_bidcurves_grid.npz"); g = z["grid"]; zd = pd.to_datetime(z["dates"].astype(str)); zi = {d: k for k, d in enumerate(zd)}
SELL = np.maximum.accumulate(z["sell"], 2).astype(np.float64); BUY = np.minimum.accumulate(z["buy"], 2).astype(np.float64)
def clear(s, b):
    x = s - b; ok = (x >= 0).any(-1); k = np.where(ok, np.argmax(x >= 0, -1), len(g) - 1); k0 = np.maximum(k - 1, 0)
    x0 = np.take_along_axis(x, k0[..., None], -1)[..., 0]; x1 = np.take_along_axis(x, k[..., None], -1)[..., 0]
    w = np.where(k > 0, np.clip(-x0 / np.maximum(x1 - x0, 1e-9), 0, 1), 0.0); return g[k0] + w * (g[k] - g[k0])
fc = pd.read_csv("data/occto_slot_fc.csv.gz", index_col=0, parse_dates=True).demand_fc_MW   # occto_proxy.py：2025-04 起真实逐时段，之前用日峰值/最低 × 上周形状近似
def occ(d):
    v = fc.reindex(pd.date_range(d, periods=48, freq="30min")).values; return v if not np.isnan(v).any() else None
rad = lambda i: np.repeat(B.WT[i, :, 1, :], 2, -1)                      # (9,48) 目标日日射预报
tdev = lambda i: np.repeat(np.abs(B.WT[i, :, 0, :] - 18).mean(0), 2)    # (48,)
hj = lambda i: (B.HJ_known[i, :, 1:].sum(), B.HJ_known[i, :, 0].sum())
import os; FV = int(os.environ.get("FEATV", "1")); MODEL = os.environ.get("SMODEL", "ridge"); NOOCC = os.environ.get("NOOCC") == "1"
if NOOCC:     # 不用 OCCTO（2024-03 前不可得）：以上周同日 TSO 实际需求（已知）代替，可回溯到 2022-06
    def occ(d):
        i = pos.get(d); v = np.repeat(np.nansum(B.F[i - 7, :, 0, :], 0), 2) if i is not None else None
        return v if v is not None and not np.isnan(v).any() and v.sum() > 0 else None
rows, DB, DS, KEYS = [], [], [], []
for d in zd:
    dp = d - pd.Timedelta(days=1)
    if d < (pd.Timestamp("2022-06-10") if NOOCC else pd.Timestamp("2024-03-15")) or dp not in zi or d not in pos: continue
    i = pos[d]; f1, f0 = occ(d), occ(dp)
    if f1 is None or f0 is None: continue
    a, b = zi[d], zi[dp]; dr = rad(i) - rad(i - 1); dt = tdev(i) - tdev(i - 1); h1, h0 = hj(i), hj(i - 1)
    for s in range(48):
        x = np.r_[(f1[s] - f0[s]) / 1e3, (f1.mean() - f0.mean()) / 1e3, dr[:, s] / 100, dr[:, s].sum() / 100, dt[s], h1[0] - h0[0], h1[1] - h0[1],
                  np.eye(7)[d.dayofweek], np.eye(7)[dp.dayofweek], np.eye(8)[s // 6], np.eye(8)[s // 6] * (f1[s] - f0[s]) / 1e3]
        if FV >= 2:
            x = np.r_[x, np.eye(8)[s // 6] * dr[:, s].sum() / 100, np.eye(7)[d.dayofweek] * (f1[s] - f0[s]) / 1e3, f1[s] / 1e4, tdev(i)[s],
                      np.eye(8)[s // 6] * (h1[0] - h0[0])]
        rows.append(x); DB.append(BUY[a, s] - BUY[b, s]); DS.append(SELL[a, s] - SELL[b, s]); KEYS.append((d, s, a, b))
X = np.nan_to_num(np.array(rows)); DB = np.array(DB); DS = np.array(DS); KD = pd.DatetimeIndex([k[0] for k in KEYS])
print("样本", len(X), "特征", X.shape[1])
def ridge(X, Y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    I = np.eye(Z.shape[1]); I[0, 0] = 0; W = np.linalg.solve(Z.T @ Z + lam * len(X) * 1e-3 * I, Z.T @ Y)
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ W
import sys
TS = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2025-12-06"); TE = pd.Timestamp("2026-12-05")   # 样本外起点（特征文件用 2025-06-03）
PB, PS = np.full_like(DB, np.nan), np.full_like(DS, np.nan); RB, RS = [], []
for t0 in pd.date_range(TS, TE, freq="30D"):
    tr = KD < t0 - pd.Timedelta(days=1); te = (KD >= t0) & (KD < t0 + pd.Timedelta(days=30)) & (KD <= TE)
    if te.sum() == 0: continue
    if MODEL == "xgb":
        import xgboost as xgb
        def fitx(Y):
            m = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                                 tree_method="hist", multi_strategy="multi_output_tree", n_jobs=32).fit(X[tr], Y[tr][:, ::3])
            return lambda Xn: np.array([np.interp(np.arange(len(g)), np.arange(len(g))[::3], r) for r in m.predict(Xn)])
        mb, ms = fitx(DB), fitx(DS)
    else:
        mb, ms = ridge(X[tr], DB[tr]), ridge(X[tr], DS[tr])
    PB[te] = mb(X[te]); PS[te] = ms(X[te])
    if t0 == TS: RB, RS = DB[tr] - mb(X[tr]), DS[tr] - ms(X[tr])      # 残差库（用于抽样）
te = (KD >= TS) & (KD <= TE)
for nm, Yt, Yp in (("买方", DB, PB), ("卖方", DS, PS)):
    for p in (8, 12, 20, 30):
        k = np.argmin(np.abs(g - p)); y, yp = Yt[te, k], Yp[te, k]
        print(f"{nm} ΔQ@{p}円：样本外 R² {1 - np.mean((y - yp) ** 2) / np.var(y):.3f}（标准差 {y.std():.0f} MW）")
a_ = np.array([k[2] for k in KEYS]); b_ = np.array([k[3] for k in KEYS]); s_ = np.array([k[1] for k in KEYS])
idx = np.where(te)[0]
S0, B0 = SELL[b_[idx], s_[idx]], BUY[b_[idx], s_[idx]]; S1, B1 = SELL[a_[idx], s_[idx]], BUY[a_[idx], s_[idx]]
mono = lambda S, Bq: (np.maximum.accumulate(np.maximum(S, 0), -1), np.minimum.accumulate(np.maximum(Bq, 0), -1))
Sh, Bh = mono(S0 + PS[idx], B0 + PB[idx])
if os.environ.get("SAVECURVE") == "1":   # E96：只保存样本外预测曲线（目标日卖/买，60 价格点）后退出，不覆盖其它输出
    tg = str(TS.date()) + ("_noocc" if NOOCC else "") + f"_v{FV}{MODEL if MODEL != 'ridge' else ''}"
    np.savez_compressed(f"out_final/struct_pcurve_{tg}.npz", date=np.array([str(KD[j].date()) for j in idx]), slot=s_[idx], grid=g,
                        S=Sh.astype(np.float32), B=Bh.astype(np.float32), S0=S0.astype(np.float32), B0=B0.astype(np.float32))
    print("saved", f"out_final/struct_pcurve_{tg}.npz", Sh.shape); sys.exit(0)
sp = np.array([B.SP[pos[KD[j]], s_[j]] for j in idx]); sp0 = np.array([B.SP[pos[KD[j]] - 1, s_[j]] for j in idx])
V = {"前一日价（naive）": sp0, "前一日曲线出清": clear(S0, B0), "只预测买方": clear(*mono(S0, B0 + PB[idx])), "结构价格（买+卖）": clear(Sh, Bh),
     "oracle：真买方+前日卖方": clear(S0, B1), "oracle：前日买方+真卖方": clear(S1, B0), "当日曲线出清（网格误差）": clear(S1, B1)}
if TS == pd.Timestamp("2025-12-06"):
    fin = np.load("out_final/2026-12-05_yt1x5_dsens_bias_floor.npy"); nd = len(fin); t0i = pos[TE] - nd + 1
    V["最终流程（9 区平均）"] = np.array([fin[pos[KD[j]] - t0i, :, s_[j]].mean() for j in idx])
from sklearn.metrics import roc_auc_score
bins = pd.cut(sp, [-1, 5, 10, 15, 20, 30, 1e9], labels=["<5", "5–10", "10–15", "15–20", "20–30", "≥30"])
tab = pd.DataFrame({k: pd.Series(np.abs(v - sp)).groupby(bins, observed=True).mean() for k, v in V.items()}).T
tab["全部"] = [np.mean(np.abs(v - sp)) for v in V.values()]; tab["AUC≥30"] = [roc_auc_score(sp >= 30, v) for v in V.values()]
pd.set_option("display.width", 220); print("\n系统价 MAE（2026 测试年，按实际价格档）"); print(tab.round(3).to_string())
# 残差抽样 → 结构化的超越概率
rng = np.random.default_rng(0); K = 200; jb = rng.integers(0, len(RB), K); js = rng.integers(0, len(RS), K)
Pk = np.stack([clear(*mono(S0 + PS[idx] + RS[js[k]], B0 + PB[idx] + RB[jb[k]])) for k in range(K)], 0)
P20, P30 = (Pk >= 20).mean(0), (Pk >= 30).mean(0)
for th, P in ((20, P20), (30, P30)):
    y = (sp >= th).astype(float); bs = np.mean((P - y) ** 2); bs0 = np.mean((y.mean() - y) ** 2)
    print(f"结构化 P(≥{th}円)：AUC {roc_auc_score(y, P):.3f}  BSS {1 - bs / bs0:.3f}")
slope = (clear(*mono(S0 + PS[idx], B0 + PB[idx] + 1000)) - clear(*mono(S0 + PS[idx], B0 + PB[idx] - 1000))) / 2
tagf = ("" if TS == pd.Timestamp("2025-12-06") else "_" + str(TS.date())) + ("_noocc" if NOOCC else "")
np.savez_compressed(f"out_final/struct_curve_2026-12-05{tagf}_v{FV}{MODEL if MODEL != 'ridge' else ''}.npz", date=np.array([str(KD[j].date()) for j in idx]), slot=s_[idx], sp=sp,
                    P_struct=V["结构价格（买+卖）"], P_buy=V["只预测买方"], slope=slope, P20=P20, P30=P30, q10=np.quantile(Pk, .1, 0), q90=np.quantile(Pk, .9, 0))

# 修正层特征文件 data/struct_feats.npz：F (D,48,k)，样本外部分以外为 NaN
cols = ["P_struct", "P_buy", "slope", "P20", "P30", "q10", "q90", "dB12", "dS12", "dP_struct"]
F = np.full((B.D, 48, len(cols)), np.nan, np.float32); k12 = np.argmin(np.abs(g - 12))
vals = [V["结构价格（买+卖）"], V["只预测买方"], slope, P20, P30, np.quantile(Pk, .1, 0), np.quantile(Pk, .9, 0), PB[idx, k12], PS[idx, k12], V["结构价格（买+卖）"] - sp0]
for c, v in enumerate(vals):
    F[[pos[KD[j]] for j in idx], s_[idx], c] = v
np.savez_compressed("data/struct_feats.npz" if FV == 1 and not NOOCC else f"data/struct_feats_v{FV}{MODEL if MODEL != 'ridge' else ''}{'_noocc' if NOOCC else ''}.npz", F=F, cols=np.array(cols)); print("struct_feats 覆盖天数", int(np.isfinite(F[:, 0, 0]).sum()))
