# -*- coding: utf-8 -*-
"""事前（ex-ante）敏感度特征：用 D−1 交割的全国阶梯入札カーブ（D−2 公布，D−1 08:30 可得）。
E(p) = 卖(p) − 买(p)（阶梯，单调不减）；P(q) = min{p : E(p) ≥ q}。
① 昨日交点处：up_k = P(+k) − P(0)，dn_k = P(0) − P(−k)（k = 1, 2 GW）
② 在昨日曲线上以 TF 预测价 p̂ 为中心：q̂ = E(p̂)，tup_k = P(q̂+k) − p̂，tdn_k = p̂ − P(q̂−k)（每个区域用自己的 TF 预测）
输出 data/curve_feats_{tag}.npz：F[D, 9, 48, 8]，cols。python mk_curve_feats.py out_vst/{f}_base_yt1_r30_s{s}.npy yt1
（NSEED=5 → 平均种子 0–4；现行 curve_feats_yt1x5 即 NSEED=5，E97b 核实：与原文件差 ≤0.03）"""
import glob, os, sys, numpy as np, pandas as pd
from xpdata import Base
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
pat, tag = sys.argv[1], sys.argv[2]
TF = np.full(B.AP.shape, np.nan)
for f in ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]:
    p = np.mean([np.load(pat.format(f=f, s=s)) for s in range(int(__import__("os").environ.get("NSEED", 3)))], 0); i1 = pos[pd.Timestamp(f)]; TF[i1 - len(p) + 1:i1 + 1] = p
K = np.array([1000.0, 2000.0]); cols = ["up1", "up2", "dn1", "dn2", "tup1", "tup2", "tdn1", "tdn2"]
F = np.full((B.D, 9, 48, len(cols)), np.nan)
D0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "jepx_bidcurves")
for fn in sorted(glob.glob(os.path.join(D0, "*.csv.gz"))):
    dd = pd.Timestamp(os.path.basename(fn)[:8])
    if dd not in pos: continue
    i = pos[dd] + 1                                       # 这条曲线（交割日 dd）用于目标日 dd+1
    if i >= B.D or np.isnan(TF[i]).all(): continue
    x = pd.read_csv(fn, encoding="utf-8", header=0, names=["d", "s", "p", "sell", "buy", "g"]); x = x[x.g.isna()]
    for s, g in x.groupby("s"):
        if not 1 <= s <= 48: continue
        p = g.p.values; E = g.sell.values - g.buy.values; o = np.argsort(p, kind="stable"); p, E = p[o], np.maximum.accumulate(E[o])
        P = lambda q: p[np.minimum(np.searchsorted(E, q, side="left"), len(p) - 1)]
        p0 = P(0.0); up, dn = P(K) - p0, p0 - P(-K)
        ph = TF[i, :, s - 1]; qh = E[np.clip(np.searchsorted(p, ph, side="right") - 1, 0, len(p) - 1)]
        tup = P(qh[:, None] + K[None]) - ph[:, None]; tdn = ph[:, None] - P(qh[:, None] - K[None])
        F[i, :, s - 1] = np.column_stack([np.repeat(up[None], 9, 0), np.repeat(dn[None], 9, 0), tup, tdn])
np.savez_compressed(f"data/curve_feats_{tag}.npz", F=F.astype(np.float32), cols=np.array(cols))
ok = ~np.isnan(F[..., 0]); print("filled days", ok.any((1, 2)).sum(), {c: float(np.nanmedian(F[..., k])) for k, c in enumerate(cols)})
