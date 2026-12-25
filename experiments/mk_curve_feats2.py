# -*- coding: utf-8 -*-
"""E82：宽版事前锚定陡峭度（mk_curve_feats.py 的扩展；同样用 D−1 交割的全国阶梯入札カーブ）。
E(p) = 卖(p) − 买(p)（单调不减）；P(q) = min{p : E(p) ≥ q}；p̂ = TF 预测价，q̂ = E(p̂)。
列：up/dn_k（昨日交点处，k = 0.5/1/2/4 GW）；tup/tdn_k（以 p̂ 为锚）；
qu_d = [E(p̂+d) − q̂]/1000、qd_d = [q̂ − E(p̂−d)]/1000（价格 ±1/3 円 时的量变化，GW）；gap0 = p̂ − 昨日交点价。
python mk_curve_feats2.py out_vst/{f}_base_yt1x5_r30_s{s}.npy yt1x5w"""
import glob, os, sys, numpy as np, pandas as pd
from xpdata import Base
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
pat, tag = sys.argv[1], sys.argv[2]
TF = np.full(B.AP.shape, np.nan)
for f in ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]:
    p = np.mean([np.load(pat.format(f=f, s=s)) for s in range(3)], 0); i1 = pos[pd.Timestamp(f)]; TF[i1 - len(p) + 1:i1 + 1] = p
K = np.array([500.0, 1000.0, 2000.0, 4000.0]); DP = np.array([1.0, 3.0]); ks = ["05", "1", "2", "4"]
cols = [f"up{k}" for k in ks] + [f"dn{k}" for k in ks] + [f"tup{k}" for k in ks] + [f"tdn{k}" for k in ks] + ["qu1", "qu3", "qd1", "qd3", "gap0"]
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
        Ep = lambda pp: E[np.clip(np.searchsorted(p, pp, side="right") - 1, 0, len(p) - 1)]
        p0 = P(0.0); up, dn = P(K) - p0, p0 - P(-K)
        ph = TF[i, :, s - 1]; qh = Ep(ph)
        tup = P(qh[:, None] + K[None]) - ph[:, None]; tdn = ph[:, None] - P(qh[:, None] - K[None])
        qu = (Ep(ph[:, None] + DP[None]) - qh[:, None]) / 1000; qd = (qh[:, None] - Ep(ph[:, None] - DP[None])) / 1000
        F[i, :, s - 1] = np.column_stack([np.repeat(up[None], 9, 0), np.repeat(dn[None], 9, 0), tup, tdn, qu, qd, ph - p0])
np.savez_compressed(f"data/curve_feats_{tag}.npz", F=F.astype(np.float32), cols=np.array(cols))
ok = ~np.isnan(F[..., 0]); print("filled days", ok.any((1, 2)).sum(), {c: round(float(np.nanmedian(F[..., k])), 3) for k, c in enumerate(cols)})
