# -*- coding: utf-8 -*-
"""E98 附：rg 状态混合头的 P(≥30)（base 成员单独，种子 0–2 平均）能否用于高价预警。
同 E89 的样本与指标：测试年 2025、2026；分数 = rg P(≥30)、P3 TF 预测值（网站现行规则 ≥30 报警 / ≥27.5 关注）、
网站旧 XGB 预警概率（spike_site_p3）、以及 rg 与 P3 的简单组合（两者秩平均）。ROC-AUC、AP、按 P3 规则同报警率下的命中率/捕捉率；
AP 差值按日区块 bootstrap 300 次。python e98_alert.py"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
rng = np.random.default_rng(0)
S, Ys, Ds = {}, [], []
for fe in ["2025-12-05", "2026-12-05"]:
    t = span(fe); Y = B.AP[t]; D = Y.shape[0]
    tf = np.mean([np.load(f"out_p3/{fe}_base_yt1x5_r30_s{s}.npy") for s in range(3)], 0)
    rg = np.mean([np.load(f"out_e98/{fe}_base_rg_yt1_r30_s{s}_P.npy")[..., 2] for s in range(3)], 0)
    xs = np.load(f"out_fc/spike_site_p3_{fe}.npy"); xg = xs[0].reshape(D, 9, 48)
    assert np.array_equal(xs[1].reshape(D, 9, 48).astype(bool), Y >= 30)
    for k, v in {"P3 预测值": tf, "rg P(≥30)": rg, "旧 XGB 概率": xg}.items(): S.setdefault(k, []).append(v)
    Ys.append(Y); Ds.append(D)
S = {k: np.concatenate(v).astype(np.float64) for k, v in S.items()}; Y = np.concatenate(Ys); yb = (Y >= 30)
S["P3+rg 秩平均"] = (rankdata(S["P3 预测值"].ravel()) + rankdata(S["rg P(≥30)"].ravel())).reshape(Y.shape)
n = Y.shape[0]; yv = yb.ravel()
def ap_days(s, idx): return average_precision_score(yb[idx].ravel(), s[idx].ravel())
alert_rate = (S["P3 预测值"] >= 30).mean(); watch_rate = (S["P3 预测值"] >= 27.5).mean()
print(f"样本 {yv.size}，实绩 ≥30 占 {yv.mean():.4f}；P3 规则报警率 {alert_rate:.4f}，关注率 {watch_rate:.4f}")
B_idx = [rng.integers(0, n, n) for _ in range(300)]
ref = "P3 预测值"
for k, s in S.items():
    sv = s.ravel(); line = f"{k:12s} AUC {roc_auc_score(yv, sv):.4f}  AP {average_precision_score(yv, sv):.4f}"
    for nm, rate in [("报警", alert_rate), ("关注", watch_rate)]:
        c = np.quantile(sv, 1 - rate); a = sv >= c; tp = (a & yv).sum()
        line += f"  {nm}率下 命中 {tp / max(a.sum(), 1):.3f} 捕捉 {tp / yv.sum():.3f}"
    if k != ref:
        d = np.array([ap_days(s, i) - ap_days(S[ref], i) for i in B_idx])
        line += f"  ΔAP vs P3 {average_precision_score(yv, sv) - average_precision_score(yv, S[ref].ravel()):+.4f} [{np.quantile(d, .025):+.4f}, {np.quantile(d, .975):+.4f}]"
    print(line)
