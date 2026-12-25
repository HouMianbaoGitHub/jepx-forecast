# -*- coding: utf-8 -*-
"""Diebold–Mariano 检验（HAC / Newey–West 方差，Bartlett 核，默认滞后 7 天）。
损失差按日聚合：d_t = 当日所有区域×时段的 |e_A| 均值 − |e_B| 均值；d>0 表示 B 更好。
用法：from dm_hac import dm;  z, p, mean = dm(PA, PB, Y)"""
import numpy as np
from scipy.stats import norm


def hac_var(d, L=7):
    d = d - d.mean(); n = len(d)
    g = [d @ d / n] + [d[k:] @ d[:-k] / n for k in range(1, L + 1)]
    return g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))


def dm_from_diff(d, L=7):
    d = np.asarray(d, float); z = d.mean() / np.sqrt(hac_var(d, L) / len(d))
    return z, 2 * (1 - norm.cdf(abs(z))), d.mean()


def dm(PA, PB, Y, L=7):
    """PA, PB, Y 形状 (天, ...)；返回 (DM 统计量, 双侧 p 值, 平均损失差 A−B)。"""
    n = len(Y); d = (np.abs(PA - Y) - np.abs(PB - Y)).reshape(n, -1).mean(1)
    return dm_from_diff(d, L)
