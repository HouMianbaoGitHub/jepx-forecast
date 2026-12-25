# -*- coding: utf-8 -*-
"""E101 极值理论（POT/GPD）补充 q95 以上的极端分位数。

输入：修正层分位数输出 out_split/stack_{fold}_{TAG}_Q.npy（0.05…0.95，样本外）。
标准化超出量 z = (y − q95) / w，w = max(q95 − q50, 0.5)。每个测试月只用该月之前的样本外数据：
  A  EVT：z>0 的部分拟合 GPD（scipy genpareto，loc=0），超出率 ζ 取经验值；q_τ = q95 + w·G⁻¹(1 − (1−τ)/ζ)
  B  经验（保形式）：q_τ = q95 + w·Quantile_τ(z)（全部样本，非参数）
  C  外推：q_τ = q95 + (q95 − q90)·k_τ（正态比例 k = (Φ⁻¹(τ) − Φ⁻¹(.95)) / (Φ⁻¹(.95) − Φ⁻¹(.90))）
τ ∈ {0.975, 0.99, 0.995}。指标：覆盖率、pinball（×2）、高风险子集（w 最高十分位）覆盖；超越 50 円概率的 Brier（A vs B）。
HAC DM（滞后 7，日均 pinball 差）。评价月：有 ≥90 天历史之后（2023-03 起）。
python evt_tail.py [--tag yt1x5_dsensq_wa_p3]
"""
import argparse
import numpy as np, pandas as pd
from scipy import stats
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="yt1x5_dsensq_wa_p3"); args = ap.parse_args()
FE = ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
Q, Y, DT = [], [], []
for f in FE:
    sp = span(f); Q.append(np.load(f"out_split/stack_{f}_{args.tag}_Q.npy").reshape(-1, 9, 48, 7)); Y.append(B.AP[sp]); DT.append(B.dates[sp])
Q, Y, DT = np.concatenate(Q), np.concatenate(Y), np.concatenate(DT)
q50, q90, q95 = Q[..., 3], Q[..., 5], Q[..., 6]
w = np.maximum(q95 - q50, 0.5); Z = (Y - q95) / w
TAUS = [0.975, 0.99, 0.995]; nd = len(DT)
mon = pd.DatetimeIndex(DT).to_period("M")
pred = {m: np.full((len(TAUS),) + Y.shape, np.nan) for m in "ABC"}
p50 = {m: np.full(Y.shape, np.nan) for m in "AB"}
zn = stats.norm.ppf; kC = [(zn(t) - zn(.95)) / (zn(.95) - zn(.90)) for t in TAUS]
gpd_log = []
for m in mon.unique():
    te = np.where(mon == m)[0]; tr = np.arange(te[0])
    if len(tr) < 90: continue
    z = Z[tr].ravel(); zeta = (z > 0).mean(); ex = z[z > 0]
    xi, _, beta = stats.genpareto.fit(ex, floc=0)
    gpd_log.append((str(m), len(ex), zeta, xi, beta))
    for k, t in enumerate(TAUS):
        zb = np.quantile(z, t); pred["B"][k, te] = q95[te] + w[te] * zb
        za = stats.genpareto.ppf(1 - (1 - t) / zeta, xi, 0, beta) if (1 - t) < zeta else zb   # 超出率不足时 τ 落在阈值以下 → 用经验值
        pred["A"][k, te] = q95[te] + w[te] * za
        pred["C"][k, te] = q95[te] + (q95[te] - q90[te]) * kC[k]
    zt = (50 - q95[te]) / w[te]                                   # 超越 50 円概率
    p50["A"][te] = np.where(zt <= 0, np.nan, zeta * stats.genpareto.sf(np.maximum(zt, 0), xi, 0, beta))
    zs = np.sort(z); p50["B"][te] = np.where(zt <= 0, np.nan, 1 - np.searchsorted(zs, zt, "right") / len(zs))
ok = ~np.isnan(pred["A"][0, :, 0, 0])
print(f"{args.tag}：评价 {int(ok.sum())} 天（{pd.Timestamp(DT[ok][0]).date()}〜{pd.Timestamp(DT[ok][-1]).date()}），≥q95 实际占比 {float((Y[ok] > q95[ok]).mean()):.4f}")
print("GPD 形状参数 ξ（最后 3 个月）：", [(g[0], round(g[3], 3), round(g[4], 3)) for g in gpd_log[-3:]])
hi = w >= np.quantile(w[ok], 0.9)
pin = lambda q, t: 2 * np.maximum(t * (Y - q), (t - 1) * (Y - q))
for k, t in enumerate(TAUS):
    print(f"\nτ={t}")
    L = {}
    for mth in "ABC":
        q = pred[mth][k]; L[mth] = pin(q, t)[ok].mean((1, 2))
        print(f"  {mth}  覆盖 {float((Y[ok] <= q[ok]).mean()):.4f}  pinball {L[mth].mean():.4f}  高风险十分位覆盖 {float((Y <= q)[ok[:, None, None] & hi].mean()):.4f}  平均宽(q−q95) {float((q - q95)[ok].mean()):.2f}")
    for a_, b_ in [("A", "B"), ("A", "C")]:
        zz, pp, mm = dm_from_diff(L[a_] - L[b_], 7); print(f"  DM {a_}−{b_}: 差 {mm:+.5f}  z {zz:+.2f}  p {pp:.3f}")
y50 = (Y >= 50).astype(float)
for mth in "AB":
    pz = np.nan_to_num(p50[mth], nan=1.0)                         # q95 ≥ 50 时视为 1
    print(f"P(y≥50) {mth}: Brier {float(((pz - y50)[ok]) .__pow__(2).mean()):.6f}  事件数 {int(y50[ok].sum())}  平均概率 {float(pz[ok].mean()):.5f}")
