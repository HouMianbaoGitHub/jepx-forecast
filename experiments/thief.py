# -*- coding: utf-8 -*-
"""时间层级调和（THieF，Athanasopoulos et al. 2017；EPF 中见 Lipiecki et al. 2025）。
层级：日均价（1）← 3 小时块均价（8）← 半小时（48）。各层分别预测：
  半小时层 = Transformer（每月重训）；块层、日层 = XGBoost 直接预测（每 30 天扩展窗口重训），
  特征都只用 D−1 08:30 可得的信息（价格到 D−1、目标日天气预报、日历、燃料、HJKS 已知停机）。
再用 MinT 把三层调和成一致的预测（以“和”表示：块和 = 6×块均价，日和 = 48×日均价）：
  ỹ = S (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹ ŷ；W = 结构对角（WLS_s）或最近 60 天各节点残差方差（WLS_v）。
python thief.py"""
import numpy as np, pandas as pd, xgboost as xgb
from xpdata import Base, Fold, AREAS

B = Base(); dates = pd.DatetimeIndex(B.dates); NA = len(AREAS)
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
blk = np.arange(48) // 6
AP = B.AP; DM = np.nanmean(AP, 2)                                       # (D, 9) 日均价
BM = AP.reshape(len(AP), NA, 8, 6).mean(-1)                             # (D, 9, 8) 块均价
WB = B.WT.reshape(len(AP), NA, 3, 8, 3).mean(-1)                        # 目标日天气（前一日预报）按 3 小时块
P_XGB = dict(n_estimators=500, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
             tree_method="hist", n_jobs=16, objective="reg:absoluteerror")


def feats(i, a, b=None):
    """D 日、区域 a（、块 b）的特征。价格只用到 D−1。"""
    f = {"a": a, **{f"dm_l{k}": DM[i - k, a] for k in (1, 2, 3, 7)}, "dm_w": DM[i - 7:i, a].mean(), "dm_28": DM[i - 28:i, a].mean(),
         "sys_l1": np.nanmean(B.SP[i - 1]), "nat_l1": DM[i - 1].mean(),
         **{f"cal{k}": B.CAL[i, k] for k in range(12)}, **{f"fuel{k}": B.FUEL[i, k] for k in range(B.FUEL.shape[1])},
         **{f"hj{k}": B.HJ_known[i, a, k] for k in range(4)}, "hj_nat": B.HJ_known[i].sum()}
    if b is None:
        f.update({f"w{v}": np.nanmean(B.WT[i, a, v]) for v in range(3)}); f.update({f"wn{v}": np.nanmean(B.WT[i, :, v]) for v in range(3)})
    else:
        f.update({"b": b, **{f"bm_l{k}": BM[i - k, a, b] for k in (1, 7)}, "bm_w": BM[i - 7:i, a, b].mean()})
        f.update({f"w{v}": WB[i, a, v, b] for v in range(3)}); f.update({f"wn{v}": np.nanmean(WB[i, :, v, b]) for v in range(3)})
    return f


def table(days, level):
    rows = []
    for i in days:
        for a in range(NA):
            if level == "day": rows.append({"i": i, **feats(i, a), "y": DM[i, a]})
            else:
                for b in range(8): rows.append({"i": i, **feats(i, a, b), "y": BM[i, a, b]})
    return pd.DataFrame(rows)


first = 400                                                             # 留出足够的滞后期
ALL_D = table(range(first, len(AP)), "day"); ALL_B = table(range(first, len(AP)), "blk")
print("tables", ALL_D.shape, ALL_B.shape, flush=True)


def rolling(T, test, refit=30):
    fc = pd.Series(np.nan, index=T.index); X = [c for c in T.columns if c not in ("i", "y")]
    for k in range(0, len(test), refit):
        t0, t1 = test[k], test[min(k + refit, len(test)) - 1]
        tr = (T.i < t0) & T.y.notna(); te = (T.i >= t0) & (T.i <= t1)
        fc[te] = xgb.XGBRegressor(**P_XGB).fit(T.loc[tr, X], T.loc[tr, "y"]).predict(T.loc[te, X])
    return fc


# 层级矩阵（和）：节点顺序 = [日和 1, 块和 8, 半小时 48]
S = np.vstack([np.ones((1, 48)), (blk[None] == np.arange(8)[:, None]).astype(float), np.eye(48)])
def mint(yhat, w):
    Wi = np.diag(1 / w); G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi); return (S @ G @ yhat.T).T[:, 9:]   # 只取底层


res = []
for fe in FOLDS:
    Fd = Fold(B, fe); t = Fd.test; Y = AP[t]
    P = np.mean([np.load(f"out_fc/{fe}_base_r30_s{s}.npy") for s in range(3)], 0)
    fd = rolling(ALL_D, t); fb = rolling(ALL_B, t)
    D_ = ALL_D[ALL_D.i.isin(t)].assign(f=fd); B_ = ALL_B[ALL_B.i.isin(t)].assign(f=fb)
    FD = D_.pivot(index="i", columns="a", values="f").loc[t].values                       # (T, 9)
    FB = B_.pivot_table(index="i", columns=["a", "b"], values="f").loc[t].values.reshape(len(t), NA, 8)
    # 各层单独的精度
    print(f"\n== {fe}  日均价 MAE：TF 聚合 {np.abs(P.mean(2) - Y.mean(2)).mean():.3f} / XGB 日模型 {np.abs(FD - Y.mean(2)).mean():.3f}；"
          f"块均价 MAE：TF 聚合 {np.abs(P.reshape(-1, NA, 8, 6).mean(-1) - Y.reshape(-1, NA, 8, 6).mean(-1)).mean():.3f} / XGB 块模型 {np.abs(FB - Y.reshape(-1, NA, 8, 6).mean(-1)).mean():.3f}", flush=True)
    yh = np.concatenate([48 * FD[..., None], 6 * FB, P], -1)                                # (T, 9, 57)
    ytrue = np.concatenate([48 * Y.mean(2)[..., None], 6 * Y.reshape(-1, NA, 8, 6).mean(-1), Y], -1)
    out = {"TF（原）": P, "WLS_s": mint(yh.reshape(-1, 57), S.sum(1)).reshape(P.shape)}
    # WLS_v：最近 60 天各节点（按区域）残差方差；前 60 天用结构权重
    V = np.zeros_like(P)
    for k in range(len(t)):
        if k < 60: V[k] = mint(yh[k], S.sum(1))
        else:
            e = (ytrue[k - 60:k] - yh[k - 60:k]); w = np.maximum(e.var(0), 1e-3)          # (9, 57)
            V[k] = np.stack([mint(yh[k, a:a + 1], w[a])[0] for a in range(NA)])
    out["WLS_v"] = V
    for n, Q in out.items():
        e = np.abs(Y - Q); res.append(dict(fold=fe, method=n, MAE=e.mean(), day_MAE=np.abs(Y.mean(2) - Q.mean(2)).mean()))
        print(f"   {n:8s} 半小时 MAE {e.mean():.3f}  日均价 MAE {res[-1]['day_MAE']:.3f}", flush=True)
R = pd.DataFrame(res); print("\n== 5 年平均"); print(R.groupby("method", sort=False)[["MAE", "day_MAE"]].mean().round(3).to_string())
R.to_csv("out_fc/thief_summary.csv", index=False)
