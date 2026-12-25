# -*- coding: utf-8 -*-
"""高价时刻一致率 F（按 Chen et al. 2026 ENECON 的定义）：
高价点 = 价格 >thr 的时段；高价带 = 每个高价点前后各 tol 个时段（30 分钟 = 1）的并集。
precision = |预测集 ∩ 实际集| / |预测集|，recall = |预测集 ∩ 实际集| / |实际集|，F = 调和平均。
F_tol = 另一种读法：预测高价点落在实际高价带内算命中（precision），实际高价点落在预测高价带内算命中（recall）。
每个区域把测试期连成连续序列；多个区域时合计后计算。返回 dict(F_point, F_band, P_point, R_point, n)。"""
import numpy as np
def _band(m, tol):
    b = m.copy()
    for k in range(1, tol + 1): b[k:] |= m[:-k]; b[:-k] |= m[k:]
    return b
def spike_f1(Y, P, thr=15.0, tol=1):
    if Y.ndim == 2: Y, P = Y[:, None], P[:, None]
    c = np.zeros((2, 3)); t = np.zeros(4)                # [点, 带] × [交集, 预测, 实际]；t = 容许匹配
    for a in range(Y.shape[1]):
        y = Y[:, a].ravel() > thr; p = P[:, a].ravel() > thr
        for r, (yy, pp) in enumerate([(y, p), (_band(y, tol), _band(p, tol))]):
            c[r] += [(yy & pp).sum(), pp.sum(), yy.sum()]
        t += [(p & _band(y, tol)).sum(), p.sum(), (y & _band(p, tol)).sum(), y.sum()]
    pr, rc = c[:, 0] / np.maximum(c[:, 1], 1), c[:, 0] / np.maximum(c[:, 2], 1)
    F = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    tp, tr = t[0] / max(t[1], 1), t[2] / max(t[3], 1)
    return dict(F_point=F[0], F_band=F[1], F_tol=2 * tp * tr / max(tp + tr, 1e-9), P_point=pr[0], R_point=rc[0], n=int(c[0, 2]))
