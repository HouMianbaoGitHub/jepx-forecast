# -*- coding: utf-8 -*-
"""E55 交叉检验：开放基准上的 "TF + XGB 修正层"（JEPX 主线的通用版：没有曲线/基本面等日本特有输入）。
输入：out_epf/{M}_tf_r30_skip_s{0..4}.npy（OOS 起点 = 最后 1456 天）；特征只用 D 日前已知价格、D 日事前外生预测、日历。
修正层：XGB(reg:absoluteerror) 学 TF 残差；测试期（最后 728 天）每 30 天用此前全部 OOS 样本重训，另按最近 180/365/730 天窗口训练并平均（同 --winavg）。
python epf_stack.py NP PJM BE FR DE"""
import os, sys, json
import numpy as np, pandas as pd, xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
P_ = dict(n_estimators=400, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
          tree_method="hist", n_jobs=8, objective="reg:absoluteerror")
for M in sys.argv[1:]:
    df = pd.read_csv(os.path.join(HERE, "data/epf_bench", f"{M}.csv"), index_col=0, parse_dates=True)
    P = df.iloc[:, 0].values.reshape(-1, 24); X1 = df.iloc[:, 1].values.reshape(-1, 24); X2 = df.iloc[:, 2].values.reshape(-1, 24)
    days = pd.DatetimeIndex(df.index[::24]); D = len(days); start = D - 1456; TEST0 = D - 728
    tf = np.mean([np.load(os.path.join(HERE, "out_epf", f"{M}_tf_r30_skip_s{s}.npy")) for s in range(5)], 0)   # (1456, 24)
    rows = []
    for k, d in enumerate(range(start, D)):
        rows.append(pd.DataFrame({"k": k, "h": np.arange(24), "dow": days[d].dayofweek, "doy": days[d].dayofyear, "tf": tf[k], "y": P[d],
            "p1": P[d - 1], "p2": P[d - 2], "p7": P[d - 7], "p1m": P[d - 1].mean(), "p1max": P[d - 1].max(), "p1min": P[d - 1].min(),
            "p7m": P[d - 7].mean(), "x1": X1[d], "x2": X2[d], "dx1": X1[d] - X1[d - 1], "dx2": X2[d] - X2[d - 1], "dx1w": X1[d] - X1[d - 7],
            "x1m": X1[d].mean(), "x2m": X2[d].mean(), "dx1m": X1[d].mean() - X1[d - 1].mean(), "dx2m": X2[d].mean() - X2[d - 1].mean(),
            "tfm": tf[k].mean(), "tf_p1": tf[k] - P[d - 1]}))
    X = pd.concat(rows, ignore_index=True); feat = [c for c in X.columns if c not in ("k", "y")]; X["res"] = X.y - X.tf
    pred = np.full(len(X), np.nan)
    for t in range(TEST0 - start, D - start, 30):
        tr = X.k < t; te = (X.k >= t) & (X.k < t + 30)
        pr = [xgb.XGBRegressor(**P_).fit(X.loc[tr, feat], X.loc[tr, "res"]).predict(X.loc[te, feat])]
        for w in (180, 365, 730):
            trw = tr & (X.k >= t - w); pr.append(xgb.XGBRegressor(**P_).fit(X.loc[trw, feat], X.loc[trw, "res"]).predict(X.loc[te, feat]))
        pred[te.values] = X.loc[te, "tf"].values + np.mean(pr, 0)
    te = X.k >= TEST0 - start
    out = pred[te.values].reshape(-1, 24); np.save(os.path.join(HERE, "out_epf", f"{M}_stack.npy"), out.astype(np.float32))
    y = X.y[te].values; print(M, json.dumps(dict(tf=round(float(np.abs(y - X.tf[te]).mean()), 3), stack=round(float(np.abs(y - pred[te.values]).mean()), 3))), flush=True)
