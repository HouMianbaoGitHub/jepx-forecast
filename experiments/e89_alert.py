# -*- coding: utf-8 -*-
"""E89：高价预警的同样本比较（外部建议：XGB 预警 vs「TF 报到 30 就预警」；再看幅度）。
同一批事前样本（测试年 2025、2026，每年 365 天 × 9 区 × 48 时段，均为样本外）：
  xgb   = 网站高价预警（spike_site.py，P3 输入，每 30 天扩展窗重训）的概率
  tf    = P3 预测值本身（3 种子平均）作为分数
  full  = 现行修正层 bias+floor 后的点预测作为分数
  pq30  = 修正层的超越概率 P(≥30)（stack_split_q --exceed）
  q90   = 修正层 0.9 分位作为分数
指标：ROC-AUC、平均精度 AP（PR 曲线下面积）、给定捕捉率下的命中率；差值用按日区块 bootstrap（同一天各区各时段整体重抽）。
事件：实绩 ≥30 与 ≥45。另：预警触发时段内的幅度（点预测与 q75/q90 的偏差、覆盖率）。python e89_alert.py"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
TAG = "yt1x5_dsensq_wa_p3"; QS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
rng = np.random.default_rng(0)


def prec_at_recall(y, s, r):
    o = np.argsort(-s, kind="stable"); tp = np.cumsum(y[o]); k = np.searchsorted(tp, r * y.sum()); return tp[k] / (k + 1)


def rec_prec_at(y, s, c):
    a = s >= c; tp = (a & y).sum(); return tp / max(a.sum(), 1), tp / y.sum()


for fe in ["2025-12-05", "2026-12-05"]:
    t = span(fe); Y = B.AP[t]; D = Y.shape[0]
    tf = np.mean([np.load(f"out_p3/{fe}_base_yt1x5_r30_s{s}.npy") for s in range(3)], 0)
    xs = np.load(f"out_fc/spike_site_p3_{fe}.npy"); xgbp = xs[0].reshape(D, 9, 48); yx = xs[1].reshape(D, 9, 48)
    assert tf.shape == Y.shape and np.array_equal(yx.astype(bool), Y >= 30), "样本不一致"
    full = ld_final_from_split(TAG)(fe)
    P = np.load(f"out_split/stack_{fe}_{TAG}_P.npy").reshape(D, 9, 48, -1); Q = np.load(f"out_split/stack_{fe}_{TAG}_Q.npy").reshape(D, 9, 48, -1)
    S = {"xgb": xgbp, "tf": tf, "full": full, "pq30": P[..., 1], "q90": Q[..., QS.index(0.9)]}
    print(f"\n######## 测试年 {fe}（{D} 天）")
    for thr in (30, 45):
        y = (Y >= thr)
        print(f"== 事件 实绩 ≥{thr}：正例 {y.sum()}（{y.mean():.2%}），涉及 {y.any((1, 2)).sum()} 天")
        base = {}
        for k, s in S.items():
            yy, ss = y.ravel(), np.nan_to_num(s.ravel(), nan=-1e9)
            base[k] = (roc_auc_score(yy, ss), average_precision_score(yy, ss), [prec_at_recall(yy, ss, r) for r in (0.4, 0.57, 0.7, 0.8)])
            print(f"  {k:5s} AUC {base[k][0]:.4f}  AP {base[k][1]:.4f}  命中率@捕捉率40/57/70/80% = " + " / ".join(f"{v:.3f}" for v in base[k][2]))
        # bootstrap：AP 差与 @57% 命中率差（xgb − 其他）
        B_ = 300; diffs = {k: [] for k in S if k != "xgb"}
        for _ in range(B_):
            dd = rng.integers(0, D, D); yy = y[dd].ravel()
            if yy.sum() == 0: continue
            sx = S["xgb"][dd].ravel(); ax = average_precision_score(yy, sx); px = prec_at_recall(yy, sx, 0.57)
            for k in diffs:
                sk = np.nan_to_num(S[k][dd].ravel(), nan=-1e9)
                diffs[k].append((ax - average_precision_score(yy, sk), px - prec_at_recall(yy, sk, 0.57)))
        for k, v in diffs.items():
            v = np.array(v); lo, hi = np.percentile(v, [2.5, 97.5], 0)
            print(f"  xgb − {k:5s}: ΔAP {base['xgb'][1] - base[k][1]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]  Δ命中率@57% {base['xgb'][2][1] - base[k][2][1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
        if thr == 30:
            for c in (0.5,): print(f"  网站规则 xgb≥{c}: 命中率/捕捉率 = %.3f / %.3f" % rec_prec_at(y, S["xgb"], c))
            for c in (30,): print(f"  简单规则 tf≥{c}: 命中率/捕捉率 = %.3f / %.3f" % rec_prec_at(y, S["tf"], c))
    # 幅度：预警触发（xgb≥0.5）的时段里，点预测与分位数相对实绩的情况
    al = S["xgb"] >= 0.5; a45 = al & (Y >= 45)
    print(f"== 幅度（xgb≥0.5 的 {al.sum()} 个时段；其中实绩≥45 的 {a45.sum()} 个）")
    for k, s in (("tf", tf), ("full", full), ("q75", Q[..., QS.index(0.75)]), ("q90", Q[..., QS.index(0.9)]), ("q95", Q[..., QS.index(0.95)])):
        print(f"  {k:4s} 预警时段 偏差 {(s - Y)[al].mean():+.2f} MAE {np.abs(s - Y)[al].mean():.2f} 覆盖率(实绩≤分数) {(Y <= s)[al].mean():.3f} | 其中实绩≥45：偏差 {(s - Y)[a45].mean():+.2f}")
    for lo, hi in ((30, 40), (40, 50), (50, 999)):
        m = (full >= lo) & (full < hi); print(f"  按修正层预测分档 [{lo},{hi})：n={m.sum()} 偏差 {(full - Y)[m].mean():+.2f}  q90 覆盖率 {(Y <= Q[..., QS.index(0.9)])[m].mean():.3f}")
