# -*- coding: utf-8 -*-
"""E73b"同一方法、不同市场"：在 OMIE 上用 JEPX 修正层的曲线思路。在 epf_stack.py（通用 XGB 修正层）特征之外，
加入 D−2 已公布的 D−1 交割申报卖曲线（同小时）上的事前曲线特征（以 TF 预测价为锚）：
  c_tw1 / c_tw2 = p(v ± 1 / 2 GW) 差，c_up1 / c_dn1 = p(v + 1 GW) − p̂、p̂ − p(v − 1 GW)，c_v = 锚点卖量，
  c_low = ≤5 € 卖量，c_le50 / c_le100 = ≤50 / ≤100 € 卖量。
其他设置与 epf_stack.py 完全相同（同 XGB 超参、每 30 天重训、全样本 + 180/365/730 天窗口平均）→ out_epf/ES_stackc.npy。
python omie_stack_curve.py PROC [M=ES] [split]（第 3 个参数：只跑 vol / steep 两个拆分版）"""
import os, sys, json, numpy as np, pandas as pd, xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__)); PROC = sys.argv[1]; M = sys.argv[2] if len(sys.argv) > 2 else "ES"
P_ = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
          tree_method="hist", n_jobs=8, objective="reg:absoluteerror")
df = pd.read_csv(os.path.join(HERE, "data/epf_bench", f"{M}.csv"), index_col=0, parse_dates=True)
P = df.iloc[:, 0].values.reshape(-1, 24); X1 = df.iloc[:, 1].values.reshape(-1, 24); X2 = df.iloc[:, 2].values.reshape(-1, 24)
days = pd.DatetimeIndex(df.index[::24]); D = len(days); start = D - 1456; TEST0 = D - 728
tf = np.mean([np.load(os.path.join(HERE, "out_epf", f"{M}_tf_r30_skip_s{s}.npy")) for s in range(5)], 0)
Z = {}
for y in range(days[start].year - 1, days[-1].year + 1):
    fn = os.path.join(PROC, f"sell_curves_{y}.npz")
    if os.path.exists(fn):
        z = np.load(fn); Z.update({k: z[k] for k in z.files})


def pat(cv, pr, v):
    i = np.searchsorted(cv, v, side="left"); return pr[min(max(i, 0), len(pr) - 1)]


def cfeat(key, p):
    if key not in Z: return [np.nan] * 8
    cv, pr = Z[key]; k = min(np.searchsorted(pr, p, side="left"), len(cv) - 1); v = cv[k]
    up1, dn1 = pat(cv, pr, v + 1000), pat(cv, pr, max(v - 1000, 0)); up2, dn2 = pat(cv, pr, v + 2000), pat(cv, pr, max(v - 2000, 0))
    vol = lambda x: float(cv[pr <= x].max()) if (pr <= x).any() else 0.0
    return [up1 - dn1, up2 - dn2, up1 - p, p - dn1, v, vol(5), vol(50), vol(100)]


CN = ["c_tw1", "c_tw2", "c_up1", "c_dn1", "c_v", "c_low", "c_le50", "c_le100"]
rows = []
for k, d in enumerate(range(start, D)):
    dm1 = (days[d] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    C = np.array([cfeat(f"{dm1}_{h + 1}", tf[k, h]) for h in range(24)])
    r = pd.DataFrame({"k": k, "h": np.arange(24), "dow": days[d].day_of_week, "doy": days[d].day_of_year, "tf": tf[k], "y": P[d],
        "p1": P[d - 1], "p2": P[d - 2], "p7": P[d - 7], "p1m": P[d - 1].mean(), "p1max": P[d - 1].max(), "p1min": P[d - 1].min(),
        "p7m": P[d - 7].mean(), "x1": X1[d], "x2": X2[d], "dx1": X1[d] - X1[d - 1], "dx2": X2[d] - X2[d - 1], "dx1w": X1[d] - X1[d - 7],
        "x1m": X1[d].mean(), "x2m": X2[d].mean(), "dx1m": X1[d].mean() - X1[d - 1].mean(), "dx2m": X2[d].mean() - X2[d - 1].mean(),
        "tfm": tf[k].mean(), "tf_p1": tf[k] - P[d - 1]})
    for j, c in enumerate(CN): r[c] = C[:, j]
    rows.append(r)
X = pd.concat(rows, ignore_index=True); X["res"] = X.y - X.tf
res = {}
BF = [c for c in X.columns if c not in ("k", "y", "res") and not c.startswith("c_")]
VOL = ["c_v", "c_low", "c_le50", "c_le100"]; STP = ["c_tw1", "c_tw2", "c_up1", "c_dn1"]
VAR = [("base", BF), ("curve", BF + VOL + STP)] if len(sys.argv) < 4 else [("vol", BF + VOL), ("steep", BF + STP)]
for tag, feat in VAR:
    pred = np.full(len(X), np.nan)
    for t in range(TEST0 - start, D - start, 30):
        tr = X.k < t; te = (X.k >= t) & (X.k < t + 30)
        pr = [xgb.XGBRegressor(**P_).fit(X.loc[tr, feat], X.loc[tr, "res"]).predict(X.loc[te, feat])]
        for w in (180, 365, 730):
            trw = tr & (X.k >= t - w); pr.append(xgb.XGBRegressor(**P_).fit(X.loc[trw, feat], X.loc[trw, "res"]).predict(X.loc[te, feat]))
        pred[te.values] = X.loc[te, "tf"].values + np.mean(pr, 0)
    te = (X.k >= TEST0 - start).values; out = pred[te].reshape(-1, 24)
    np.save(os.path.join(HERE, "out_epf", f"{M}_stack{ {'curve': 'c', 'base': 'b'}.get(tag, '_' + tag)}.npy"), out.astype(np.float32))
    res[tag] = round(float(np.abs(X.y[te].values - pred[te]).mean()), 3)
print(M, json.dumps(dict(tf=round(float(np.abs(X.y[te] - X.tf[te]).mean()), 3), **res)), flush=True)
