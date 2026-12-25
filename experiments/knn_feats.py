# -*- coding: utf-8 -*-
"""E100 相似日（KNN）特征：对每个目标日 d、区域 a，在 d 之前的日子里找 K 个最相似的日子，
用它们的实际价格曲线做特征（修正层 --xf data/knn_feats.npz 读入）。

相似度向量（区域 a）：目标日天气预报 WT[d,a]（气温/日射/风 ×24h）、前一日价格曲线 asinh 标准化 AP[d-1,a]（48）、
日历（年内季节 sin/cos、平日/土曜/日祝）。候选日 j 用自己的 WT[j,a]、AP[j-1,a]、日历。
信息集：d−1 08:30 时 AP[≤d−1] 已知（D−1 交割价在 D−2 出清），候选只取 j ≤ d−1。
目标日天气：XP_WFILL=clim XP_WFILL_FROM=2021-12-06 → 测试期预报缺失处用气候值（E97 口径）。
标准化统计量只用 2021-12-06 之前的日子。

输出 data/knn_feats.npz：F (D,9,48,k)，cols，dates。
python knn_feats.py [--k 20] [--start 2021-06-01]
"""
import argparse, os, time
import numpy as np, pandas as pd

os.environ.setdefault("XP_WHIST", "era5_weighted"); os.environ.setdefault("XP_WTGT", "fc_day1_weighted")
os.environ.setdefault("XP_WFILL", "clim"); os.environ.setdefault("XP_WFILL_FROM", "2021-12-06")
from xpdata import Base, NA, S

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=20); ap.add_argument("--start", default="2021-06-01")
ap.add_argument("--out", default="data/knn_feats.npz")
args = ap.parse_args()

t0 = time.time(); B = Base(); D = B.D; dates = B.dates
cut = int(np.searchsorted(dates, pd.Timestamp("2021-12-06")))
P = B.AP                                                     # (D,9,48)
pm, ps = P[:cut].mean(), P[:cut].std()
Z = np.arcsinh((P - pm) / ps)
W = B.WT.reshape(D, NA, -1)                                  # (D,9,72)
wm, ws = np.nanmean(W[:cut], 0), np.nanstd(W[:cut], 0) + 1e-6
WZ = np.nan_to_num((W - wm) / ws)
doy = 2 * np.pi * dates.dayofyear.values / 365.25
hol = B.CAL[:, 7].astype(bool); dow = dates.dayofweek.values
typ = np.stack([(dow < 5) & ~hol, (dow == 5) & ~hol, (dow == 6) | hol], 1).astype(float)
CALV = np.column_stack([np.sin(doy), np.cos(doy), typ * 1.5])   # 日型权重略大
t_start = int(np.searchsorted(dates, pd.Timestamp(args.start)))
K = args.k
cols = ["knn_mean", "knn_med", "knn_q90", "knn_hi30", "knn_lvl", "knn_dist", "knn_dmean"]
F = np.full((D, NA, S, len(cols)), np.nan, np.float32)
for a in range(NA):
    # 第 j 天的特征向量（对应"以 j 为目标日"）：天气 j、价格 j−1、日历 j；各块按维数开方归一
    V = np.concatenate([WZ[:, a] / np.sqrt(72), np.vstack([np.zeros((1, S)), Z[:-1, a]]) / np.sqrt(S), CALV / np.sqrt(CALV.shape[1])], 1)
    for d in range(t_start, D):
        cand = np.arange(30, d)                              # j ≤ d−1（价格已知）
        dist = np.sqrt(((V[cand] - V[d]) ** 2).sum(1))
        nn_ = cand[np.argpartition(dist, K)[:K]]; dk = dist[np.isin(cand, nn_)]
        Y = P[nn_, a]                                        # (K,48) 邻居日的实际价格
        lvl = (Y - P[nn_ - 1, a].mean(1, keepdims=True)).mean(0) + P[d - 1, a].mean()
        F[d, a] = np.stack([Y.mean(0), np.median(Y, 0), np.quantile(Y, 0.9, 0), (Y >= 30).mean(0), lvl,
                            np.full(S, dk.mean()), np.full(S, Y.mean())], -1)
    print(f"area {a} done {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(args.out, F=F, cols=np.array(cols), dates=np.array([str(x.date()) for x in dates]))
print("saved", args.out, F.shape, f"{time.time() - t0:.0f}s")
