# -*- coding: utf-8 -*-
"""价格日间变化的买卖分解（2022-12 起）：用网格化的系统卖/买曲线（jepx_bidcurves_grid）求交点。
P(S,B) = 卖(p) − 买(p) 首次 ≥ 0 的价格（网格间线性插值）。
ΔP = P(S_D,B_D) − P(S_{D−1},B_{D−1})；只换买方：P(S_{D−1},B_D) − P(S_{D−1},B_{D−1})；只换卖方：P(S_D,B_{D−1}) − P(S_{D−1},B_{D−1})。
另：Shapley 式对称分解（两种顺序平均）。按价格档汇总 |贡献|。
python curve_decomp.py"""
import numpy as np, pandas as pd
z = np.load("data/jepx_bidcurves_grid.npz"); g = z["grid"]; zd = pd.to_datetime(z["dates"].astype(str))
S = np.maximum.accumulate(z["sell"], 2); Bc = np.minimum.accumulate(z["buy"], 2)   # 卖曲线单调增、买曲线单调减
def clear(s, b):
    x = s - b                                                     # (…,60) 单调增
    k = np.argmax(x >= 0, -1); k = np.where((x >= 0).any(-1), k, len(g) - 1)
    k0 = np.maximum(k - 1, 0); x0 = np.take_along_axis(x, k0[..., None], -1)[..., 0]; x1 = np.take_along_axis(x, k[..., None], -1)[..., 0]
    w = np.where(k > 0, np.clip(-x0 / np.maximum(x1 - x0, 1e-9), 0, 1), 0.0)
    return g[k0] + w * (g[k] - g[k0])
P = clear(S, Bc)
from xpdata import Base
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
sp = np.array([B.SP[pos[d]] for d in zd]); print("网格交点 vs 实际系统价 MAE %.3f（网格近似误差）" % np.nanmean(np.abs(P - sp)))
ok = np.r_[False, (zd[1:] - zd[:-1]).days == 1] & (zd >= "2022-12-06")
i = np.where(ok)[0]; j = i - 1
P11, P00 = P[i], P[j]; Pb = clear(S[j], Bc[i]); Ps = clear(S[i], Bc[j])
dB = 0.5 * ((Pb - P00) + (P11 - Ps)); dS = 0.5 * ((Ps - P00) + (P11 - Pb)); dP = P11 - P00
d = pd.DataFrame({"sp": sp[i].ravel(), "dP": dP.ravel(), "dB": dB.ravel(), "dS": dS.ravel()})
d["档"] = pd.cut(d.sp, [-1, 5, 10, 15, 20, 30, 1e9], labels=["<5", "5–10", "10–15", "15–20", "20–30", "≥30"])
def summ(x):
    v = x.dP.var(); return pd.Series({"n": len(x), "|ΔP|": x.dP.abs().mean(), "|买方贡献|": x.dB.abs().mean(), "|卖方贡献|": x.dS.abs().mean(),
        "买方方差占比%": 100 * np.cov(x.dP, x.dB)[0, 1] / v, "卖方方差占比%": 100 * np.cov(x.dP, x.dS)[0, 1] / v})
print(pd.concat([summ(d).rename("全部"), d.groupby("档", observed=True).apply(summ).T], axis=1).T.round(2).to_string())
