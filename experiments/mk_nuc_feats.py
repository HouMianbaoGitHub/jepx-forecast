# -*- coding: utf-8 -*-
"""核电启停专用特征（E48）。诊断（nuc_event.py）：核电下降日现主线平均低估 0.69 円、上升日高估 0.22 円，
而 HJKS 已知停机的变化与实际变化相关 0.85 → 信息在，但现有特征（停机水平 hj_*/hja_*）没把它变成"价格应变多少"。
全部截至 D−1 08:30 可得：TSO 核电实绩到 D−2（D−1 早上部分另有 d1m），HJKS 已知停机（B.HJ_known，同一截止时刻），
D−1 受渡的入札曲线（D−2 公表，curve_sens.npz：全国需求平移 δ 后的系统价）。
特征 (D,9,48,k)：
  nx_dhj      区域 HJKS 预告的可用核电变化（D 相对 D−2，GW，+ = 增加）
  nx_dhj1     同上，相对 D−1
  nx_exp      预期 D 日核电 = D−2 实绩 + nx_dhj（GW）
  nx_share    nx_dhj / 区域 D−2 平均需求
  nx_dhj_nb   邻接区域 nx_dhj 之和；nx_dhj_nat 全国之和；nx_exp_nat 全国预期
  nx_gap30    D−2 实绩 − 前 30 天最大（GW，≤0；表示有机组停着/爬升中）
  nx_dp       按 D−1 入札曲线把全国核电变化折算成系统价变化（円/kWh，每时段）
  nx_dp_abs   |nx_dp|；nx_ev 事件标志（|全国 Δ| ≥ 0.3 GW）
  v2（结构化，E48c）：
  nx_dpg      按 D−1 的价区分组买卖曲线重新出清：该区所在分组的供给曲线整体平移（组内各区 nx_dhj 之和，核电按 0.01 円投标），
              新出清价 − 原出清价（円/kWh，每时段）。分组与曲线来自 jepx_splitcurves_grid.npz（D−1 受渡，D−2 公表）
  nx_flr      平移后分组出清价是否 ≤ 0.01（0/1）；nx_flr0 平移前是否 ≤ 0.01
  nx_dpos / nx_dneg  nx_dhj 的正部 / 负部（启停不对称：事件研究中停机的价格效应约为启机的 2–3 倍）
输出 data/nuc_feats.npz"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS, FVARS, FUELS
B = Base(); dates = pd.DatetimeIndex(B.dates); D = B.D
NB = [[1], [0, 2], [1, 3], [2, 4, 5], [3, 5], [3, 4, 6, 7], [5, 7, 8], [5, 6], [6]]
NUC = np.nanmean(B.F[:, :, FVARS.index("nuclear")], -1) / 1000.0
DEM = np.nanmean(B.F[:, :, FVARS.index("demand")], -1) / 1000.0
HJ = B.HJ_known[:, :, FUELS.index("nuclear")]
z = np.load("data/curve_sens.npz"); cd = pd.to_datetime(z["dates"].astype(str)); DEL = z["deltas"]; PD = z["Pd"]
cpos = {d: k for k, d in enumerate(cd)}; i0 = list(DEL).index(0.0)
cols = ["nx_dhj", "nx_dhj1", "nx_exp", "nx_share", "nx_dhj_nb", "nx_dhj_nat", "nx_exp_nat", "nx_gap30", "nx_dp", "nx_dp_abs", "nx_ev",
        "nx_dpg", "nx_flr", "nx_flr0", "nx_dpos", "nx_dneg"]
zs = np.load("data/jepx_splitcurves_grid.npz"); sd = pd.to_datetime(zs["dates"].astype(str)); spos = {d: k for k, d in enumerate(sd)}
GRID = zs["grid"]; GID = zs["gid"]; GS = zs["gsell"]; GB = zs["gbuy"]
def clear(sell, buy):
    ex = sell - buy                                       # 随价格单调增
    if not np.isfinite(ex).all(): return np.nan
    if ex[0] >= 0: return GRID[0]
    j = np.argmax(ex >= 0)
    if ex[j] < 0: return GRID[-1]
    return GRID[j - 1] + (GRID[j] - GRID[j - 1]) * (-ex[j - 1]) / (ex[j] - ex[j - 1])
chk = []
F = np.full((D, 9, 48, len(cols)), np.nan, np.float32)
mx30 = pd.DataFrame(NUC).rolling(30, min_periods=10).max().values
for i in range(32, D):
    dhj = -(HJ[i] - HJ[i - 2]); dhj1 = -(HJ[i] - HJ[i - 1])
    exp = np.nan_to_num(NUC[i - 2]) + dhj; nat = dhj.sum()
    dp = np.full(48, np.nan)
    k = cpos.get(dates[i] - pd.Timedelta(days=1))
    if k is not None:                                    # 核电减少 = 需求增加 δ = −nat×1000 MW
        x = float(np.clip(-nat * 1000, DEL[0], DEL[-1]))
        dp = np.array([np.interp(x, DEL, PD[k, s]) - PD[k, s, i0] for s in range(48)])
    v = np.stack([dhj, dhj1, exp, dhj / np.maximum(DEM[i - 2], 0.1), np.array([dhj[n].sum() for n in NB]),
                  np.full(9, nat), np.full(9, np.nansum(exp)), NUC[i - 2] - mx30[i - 2]], -1)    # (9,8)
    F[i, :, :, :8] = v[:, None, :]
    F[i, :, :, 8] = dp[None, :]; F[i, :, :, 9] = np.abs(dp)[None, :]; F[i, :, :, 10] = float(abs(nat) >= 0.3)
    F[i, :, :, 14] = np.maximum(dhj, 0)[:, None]; F[i, :, :, 15] = np.minimum(dhj, 0)[:, None]
    k = spos.get(dates[i] - pd.Timedelta(days=1))
    if k is not None:
        for t in range(48):
            g = GID[k, t]
            for a in range(9):
                grp = np.where(g == g[a])[0]; sh = dhj[grp].sum() * 1000.0
                p0 = clear(GS[k, t, a], GB[k, t, a]); p1 = clear(GS[k, t, a] + sh, GB[k, t, a])
                F[i, a, t, 11] = p1 - p0; F[i, a, t, 12] = float(p1 <= 0.011); F[i, a, t, 13] = float(p0 <= 0.011)
                if a == 0 or g[a] != g[a - 1]: chk.append((p0, B.AP[i - 1, a, t]))
np.savez_compressed("data/nuc_feats.npz", F=F, cols=np.array(cols))
ev = np.abs(F[:, 0, 0, 5]) >= 0.3
print("全国 |Δ|≥0.3GW 的预告事件天数", int(ev.sum()), "；nx_dp 非空天数", int(np.isfinite(F[:, 0, 0, 8]).sum()))
dpm = np.nanmean(B.AP, (1, 2)) - np.nanmean(B.AP[np.r_[0, 0, np.arange(D - 2)]], (1, 2))      # 全国日均价 D − D−2
m = ev & np.isfinite(F[:, 0, :, 8].mean(1))
print("事件日：nx_dp 日均 与 全国日均价(D−D−2) 的相关", np.corrcoef(F[m, 0, :, 8].mean(1), dpm[m])[0, 1].round(2), "n=", int(m.sum()))
c = np.array(chk); m = np.isfinite(c).all(1)
print("复算 D−1 分组出清价 vs 实际区域价：MAE", np.abs(c[m, 0] - c[m, 1]).mean().round(3), "相关", np.corrcoef(c[m, 0], c[m, 1])[0, 1].round(3))
e = np.abs(F[..., 5]) >= 0.3
print("事件日 nx_dpg：均值", np.nanmean(F[..., 11][e]).round(3), "；|nx_dpg|>0.5 的区域时段比例", (np.abs(F[..., 11][e]) > 0.5).mean().round(3))
