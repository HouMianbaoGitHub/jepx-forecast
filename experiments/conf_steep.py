# -*- coding: utf-8 -*-
"""E83：按陡峭度分组（Mondrian）的共形分位回归（CQR）区间。
基础：full 修正层（yt1x5_dsensq_wa_p3）的 5%/95% 分位 → 名义 90% 区间。
得分 s = max(q05 − y, y − q95)；对每个交割日 d，用 [d−180, d−1] 的样本外得分取 (1−α) 分位数修正区间（d−1 的实绩在 D−1 早上已公布）。
分组：锚定陡峭度 tw2 = tup2 + tdn2（curve_feats_yt1x5，以 TF 预测为锚；事前可得），用校准窗内的三分位点。
对照：原始区间、全局 CQR、Mondrian CQR。评价期：样本外首 180 天之后（2023-06 起）至 2026-12-05。python conf_steep.py"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
idx = np.concatenate([span(fe) for fe in FOLDS])
Q = np.concatenate([np.load(f"out_split/stack_{fe}_yt1x5_dsensq_wa_p3_Q.npy").reshape(-1, 9, 48, 7) for fe in FOLDS])
lo, hi = Q[..., 0], Q[..., 6]; Y = B.AP[idx]
z = np.load("data/curve_feats_yt1x5.npz"); c = list(z["cols"]); S = (z["F"][..., c.index("tup2")] + z["F"][..., c.index("tdn2")])[idx]
sc = np.maximum(lo - Y, Y - hi); a = 0.10; W = 180; ND = len(idx)
out = {k: [np.full_like(lo, np.nan), np.full_like(lo, np.nan)] for k in ("raw", "cqr", "mondrian")}
for d in range(W, ND):
    cs, cS = sc[d - W:d].ravel(), S[d - W:d].ravel(); ok = ~np.isnan(cs)
    out["raw"][0][d], out["raw"][1][d] = lo[d], hi[d]
    qg = np.quantile(cs[ok], min(1, (1 - a) * (1 + 1 / ok.sum()))); out["cqr"][0][d], out["cqr"][1][d] = lo[d] - qg, hi[d] + qg
    okS = ok & ~np.isnan(cS); t1, t2 = np.quantile(cS[okS], [1 / 3, 2 / 3]); gC = np.digitize(cS, [t1, t2]); gD = np.digitize(np.nan_to_num(S[d], nan=np.nanmedian(cS)), [t1, t2])
    qm = np.array([np.quantile(cs[okS & (gC == g)], (1 - a) * (1 + 1 / (okS & (gC == g)).sum())) for g in range(3)])
    out["mondrian"][0][d], out["mondrian"][1][d] = lo[d] - qm[gD], hi[d] + qm[gD]
E = slice(W, ND); y = Y[E]; s = S[E]; ok = ~np.isnan(y) & ~np.isnan(s)
tq = np.nanquantile(s[ok], [1 / 3, 2 / 3]); G = np.digitize(s, tq)
def rep(L, H):
    L, H = L[E], H[E]; cov = (y >= L) & (y <= H); w = H - L; wink = w + 2 / a * (np.maximum(L - y, 0) + np.maximum(y - H, 0))
    r = [f"覆盖 {cov[ok].mean():.3f} 宽 {w[ok].mean():.2f} Winkler {wink[ok].mean():.2f}"]
    r += [f"陡{g}: 覆盖 {cov[ok & (G == g)].mean():.3f} 宽 {w[ok & (G == g)].mean():.2f}" for g in range(3)]
    return " | ".join(r), wink
print(f"评价 {B.dates[idx[W]]} 〜 {B.dates[idx[-1]]}，陡峭度三分位 {tq.round(2)}（0 = 平缓，2 = 陡峭）；名义覆盖 0.90")
WK = {}
for k, (L, H) in out.items(): t, WK[k] = rep(L, H); print(f"{k:9s} {t}")
from dm_hac import dm_from_diff
for a_, b_ in [("cqr", "raw"), ("mondrian", "cqr")]:
    dd = np.where(ok, WK[a_] - WK[b_], np.nan).reshape(len(y), -1); dd = np.nanmean(dd, 1)
    print(f"Winkler {a_} 对 {b_}: {(np.nanmean(WK[a_][ok]) / np.nanmean(WK[b_][ok]) - 1) * 100:+.2f}% p={dm_from_diff(dd, 7)[1]:.3g}")
