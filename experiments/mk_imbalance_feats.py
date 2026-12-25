# -*- coding: utf-8 -*-
"""新变量：インバランス料金単価（9 TSO 共同公表 imbalanceprices-cs.jp，2022-04 起，30 分，区域别）→ 目标日 D 的事前特征。
原始：data/imbalance_raw/YYYYMM_imbalance-price_01.csv（CP932，不再分发；著作権：関西電力送配電・中部電力PG・九州電力送配電）。
事前性：文件近实时更新（各时段结束后数分钟），D−1 08:30 时 D−2 全天、D−1 时段 1–14 已知。注意历史文件为修正后的值（实际运行时是速报值）→ 回测略乐观。
用"不足インバランス料金単価"。特征 (D,9,48,6)：ib_d2 同时段、ib_spr_d2 = ib_d2 − D−2 区域现货价、ib_d2_max、ib_d2_mean、
ib_d1e = D−1 时段 1–14 的 (imbalance − 现货) 平均、ib_7max = D−8〜D−2 的日最大值的最大。输出 data/imbalance_feats.npz"""
import glob, numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
JA = ["北海道", "東北", "東京", "中部", "北陸", "関西", "中国", "四国", "九州"]
IB = np.full((B.D, 9, 48), np.nan)
for f in sorted(glob.glob("data/imbalance_raw/*_imbalance-price_01.csv")):
    rows = [l.rstrip("\n").replace('"', "").split(",") for l in open(f, encoding="cp932") if l.startswith(("T,", "D,"))]
    hdr = rows[0]; X = pd.DataFrame(rows[1:], columns=range(len(hdr)))
    sh = [k for k, h in enumerate(hdr) if h in JA][9:18]                      # 后 9 列 = 不足インバランス料金
    d = pd.to_datetime(X[1], format="%Y%m%d"); s = X[2].astype(int).values - 1
    ok = d.isin(pos).values
    IB[d[ok].map(pos).values, :, s[ok]] = X.loc[ok, sh].apply(pd.to_numeric, errors="coerce").values
AP = B.AP; F = np.full((B.D, 9, 48, 6), np.nan, np.float32)
dmax = np.nanmax(np.where(np.isfinite(IB), IB, -np.inf), 2); dmax[~np.isfinite(dmax)] = np.nan
for i in range(9, B.D):
    d2 = IB[i - 2]; spr = d2 - AP[i - 2]; e = np.nanmean(IB[i - 1, :, :14] - AP[i - 1, :, :14], 1)
    with np.errstate(all="ignore"):
        F[i] = np.stack([d2, spr, np.repeat(np.nanmax(d2, 1)[:, None], 48, 1), np.repeat(np.nanmean(d2, 1)[:, None], 48, 1),
                         np.repeat(e[:, None], 48, 1), np.repeat(np.nanmax(dmax[i - 8:i - 1], 0)[:, None], 48, 1)], -1)
np.savez_compressed("data/imbalance_feats.npz", F=F, cols=np.array(["ib_d2", "ib_spr_d2", "ib_d2_max", "ib_d2_mean", "ib_d1e", "ib_7max"]))
v = np.isfinite(IB).mean((1, 2)); print("覆盖", dates[np.argmax(v > 0)].date(), "〜", dates[len(v) - 1 - np.argmax(v[::-1] > 0)].date(), "；有效天", int((v > 0.9).sum()))
print("|ib − 现货| 均值", np.nanmean(np.abs(IB - AP)), "；相关", pd.Series(IB.ravel()).corr(pd.Series(AP.ravel())))
