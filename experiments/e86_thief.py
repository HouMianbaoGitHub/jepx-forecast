# -*- coding: utf-8 -*-
"""E86：时间层级（temporal hierarchy）修正 + 协调，作为 full 修正层（bias+floor 后）的后处理。
层级：日均（1）、3 小时块（8 块 × 6 时段）、30 分时段（48）。
步骤：① 在日、块两个层级上，各训练一个 XGB 预测"实绩聚合 − full 聚合"的残差（特征只用事前可得量：full/TF/LEAR 的聚合、D−1/D−7 实绩聚合、锚定陡峭度聚合、区域、星期、月份、块号）；
     只用样本外历史（2022-12-06 起），扩张窗、每 30 天重训，前 180 天只训练不评价。
② 三种落到时段的方式：A 日残差平移；B 块残差平移；C OLS 协调（48+8+1 层级，求和约束）。地板价时段（full = 0.01）保持不变。
评价：2023-06 起至 2026-12-05，HAC DM 对 full。python e86_thief.py（bigmem 上运行）"""
import numpy as np, pandas as pd, xgboost as xgb
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
idx = np.concatenate([span(fe) for fe in FOLDS]); ND = len(idx)
P = np.concatenate([ld_final_from_split("yt1x5_dsensq_wa_p3")(fe) for fe in FOLDS])
TF = np.concatenate([np.load(f"out_p3/{fe}_base_yt1x5_r30_s0.npy")[-365:] for fe in FOLDS])
LE = np.concatenate([ld_lear("base")(fe)[-365:] for fe in FOLDS])
Y = B.AP[idx]; D1 = B.AP[idx - 1]; D7 = B.AP[idx - 7]
z = np.load("data/curve_feats_yt1x5.npz"); c = list(z["cols"]); ST = (z["F"][..., c.index("tup2")] + z["F"][..., c.index("tdn2")])[idx]
assert P.shape == TF.shape == LE.shape == Y.shape == (ND, 9, 48), (P.shape, TF.shape, LE.shape)
dts = pd.DatetimeIndex(B.dates)[idx]; FLOOR = P <= 0.011
blk = lambda X: np.nanmean(X.reshape(ND, 9, 8, 6), -1)          # (ND, 9, 8)
day = lambda X: np.nanmean(X, -1, keepdims=True)                 # (ND, 9, 1)

def frame(agg, nb):
    cols = {"p": agg(P), "tf": agg(TF), "le": agg(LE), "d1": agg(D1), "d7": agg(D7), "st": agg(ST)}
    sh = cols["p"].shape; f = {k: v.ravel() for k, v in cols.items()}
    f["tf_p"] = f["tf"] - f["p"]; f["le_p"] = f["le"] - f["p"]; f["d1_p"] = f["d1"] - f["p"]
    f["area"] = np.broadcast_to(np.arange(9)[None, :, None], sh).ravel()
    f["blk"] = np.broadcast_to(np.arange(nb)[None, None, :], sh).ravel()
    f["dow"] = np.broadcast_to(dts.dayofweek.values[:, None, None], sh).ravel()
    f["mon"] = np.broadcast_to(dts.month.values[:, None, None], sh).ravel()
    f["di"] = np.broadcast_to(np.arange(ND)[:, None, None], sh).ravel()
    X = pd.DataFrame(f); y = (agg(Y) - agg(P)).ravel()
    return X, y, sh

PAR = dict(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=30,
           objective="reg:absoluteerror", tree_method="hist", n_jobs=16, random_state=0)
W0, RF = 180, 30
def resid(agg, nb):
    X, y, sh = frame(agg, nb); feats = [k for k in X.columns if k != "di"]; out = np.full(len(y), np.nan)
    for s in range(W0, ND, RF):
        tr = (X.di < s).values & ~np.isnan(y); te = ((X.di >= s) & (X.di < s + RF)).values
        m = xgb.XGBRegressor(**PAR).fit(X.loc[tr, feats], y[tr]); out[te] = m.predict(X.loc[te, feats])
    return out.reshape(sh)
Rd = resid(day, 1); Rb = resid(blk, 8)
print("残差模型（日层）MAE：不修正", np.nanmean(np.abs((day(Y) - day(P))[W0:])).round(4), "修正后", np.nanmean(np.abs((day(Y) - day(P) - Rd)[W0:])).round(4))
print("残差模型（块层）MAE：不修正", np.nanmean(np.abs((blk(Y) - blk(P))[W0:])).round(4), "修正后", np.nanmean(np.abs((blk(Y) - blk(P) - Rb)[W0:])).round(4))

# OLS 协调：S（57×48）= [日：全部 1；块：块内 1；时段：单位阵]，求和空间
S = np.vstack([np.ones((1, 48)), np.kron(np.eye(8), np.ones((1, 6))), np.eye(48)]); G = np.linalg.solve(S.T @ S, S.T)   # 48×57
def ols(Pd, Rd_, Rb_):
    yh = np.concatenate([(Pd.sum(-1, keepdims=True) + 48 * Rd_), (Pd.reshape(*Pd.shape[:-1], 8, 6).sum(-1) + 6 * Rb_), Pd], -1)
    return yh @ G.T
V = {"A 日平移": P + Rd, "B 块平移": P + np.repeat(Rb, 6, -1), "C OLS 协调": ols(P, Rd, Rb)}
E = slice(W0, ND); R = np.abs(P - Y)[E]
print(f"评价 {dts[W0].date()} 〜 {dts[-1].date()}；full {R.mean():.4f}")
for k, Q in V.items():
    Q = np.where(FLOOR, P, np.maximum(Q, 0.01)); A = np.abs(Q - Y)[E]
    d = (A - R).reshape(A.shape[0], -1).mean(1); yr = [f"{np.abs(Q - Y)[(dts.year == y) & (np.arange(ND) >= W0)].mean():.4f}" for y in (2023, 2024, 2025, 2026)]
    print(f"{k:10s} {A.mean():.4f}  {(A.mean() / R.mean() - 1) * 100:+.2f}%  p={dm_from_diff(d, 7)[1]:.3g}  按日历年 {' '.join(yr)}")
np.savez_compressed("out_split/e86_thief.npz", Rd=Rd, Rb=Rb, idx=idx)
