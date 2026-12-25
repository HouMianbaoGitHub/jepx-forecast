# -*- coding: utf-8 -*-
"""Transformer 分位数模型（base_q，3 seeds 平均）在系统价格事件上的分类成绩，作为入札カーブ模型的对照。
系统价格用 9 区预测的平均近似。分数：地板 = −中位数；高价 = 中位数 / q90。"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
QS = [0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98]
Q = np.mean([np.load(f"out/2026-12-05_base_q_s{s}_Q.npy") for s in range(3)], 0)   # (365, 9, 48, 9)
days = pd.date_range("2025-12-06", periods=Q.shape[0])
sp = pd.concat([pd.read_csv(f"data/jepx/spot_summary_{y}.csv") for y in (2025, 2026)]); sp["date"] = pd.to_datetime(sp.iloc[:, 0])
sp = sp.set_index(["date", "時刻コード"])["システムプライス(円/kWh)"]
y = np.array([[sp.get((d, s + 1), np.nan) for s in range(48)] for d in days])
dm = sp.groupby(level=0).mean(); ref = dm.shift(1).rolling(28).mean().reindex(days).values[:, None]   # D-1 截至的 28 日均值（D-1 价格在 D-2 已定）
qa = Q.mean(1)                                    # (365, 48, 9) 9 区平均
ok = ~np.isnan(y)
def rep(name, ev, score, alarm):
    ev, score, alarm = ev[ok], score[ok], alarm[ok]; tp = (alarm & ev).sum()
    print(f"[{name}] 发生率 {ev.mean():.1%} | AUC {roc_auc_score(ev, score):.3f} | 报警命中率 {tp / max(alarm.sum(), 1):.0%} 捕获率 {tp / max(ev.sum(), 1):.0%}")
med = qa[..., 4]
rep("地板价 ≤0.01 (中位数≤1)", y <= 0.011, -med, med <= 1)
rep("地板价 ≤0.01 (q25≤0.01)", y <= 0.011, -qa[..., 3], qa[..., 3] <= 0.011)
rep("高价 ≥20 (中位数≥20)", y >= 20, med, med >= 20)
rep("高价 ≥20 (q90≥20) ", y >= 20, qa[..., 6], qa[..., 6] >= 20)
rep("高价 ≥25 (中位数≥25)", y >= 25, med, med >= 25)
rep("尖峰 ≥1.5×28日均 (中位数)", y >= 1.5 * ref, med / ref, med >= 1.5 * ref)
rep("尖峰 ≥1.5×28日均 (q90)  ", y >= 1.5 * ref, qa[..., 6] / ref, qa[..., 6] >= 1.5 * ref)
