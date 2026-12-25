# -*- coding: utf-8 -*-
"""相对误差为何稳定：价格误差 ≈ 量的误差 × 曲线斜率？用目标日真实入札曲线在出清点附近的斜率（円/kWh per GW，P(+1GW)−P(−1GW) 的一半），
把 9 区平均价格误差折算成"等效量误差"（GW）。若等效量误差跨年稳定而斜率随价格水平上升 → 相对误差稳定是结构性的。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
z = np.load("data/curve_sens.npz"); cd = pd.to_datetime(z["dates"].astype(str)); cpos = {d: k for k, d in enumerate(cd)}
DEL = list(z["deltas"]); PD = z["Pd"]; ip, im = DEL.index(1000.0), DEL.index(-1000.0)
f = ld_final_from_split("yt1x5_dsensq_wa"); dates = pd.DatetimeIndex(B.dates); rows = []
for fe in FOLDS:
    sp = span(fe); Y = B.AP[sp]; P = f(fe)
    k = np.array([cpos.get(dates[i], -1) for i in sp]); ok = k >= 0
    slope = (PD[k[ok], :, ip] - PD[k[ok], :, im]) / 2                       # (n,48) 円/kWh per GW，目标日真实曲线
    lerr = np.abs(P[ok].mean(1) - Y[ok].mean(1))                            # 9 区平均的误差
    lev = Y[ok].mean(1); m = slope > 0.05
    rows.append(dict(测试年=fe[:4], 平均价=lev.mean(), 水平误差=lerr.mean(), 相对水平误差=lerr.mean() / lev.mean(),
                     曲线斜率中位=np.median(slope), 斜率除以价格=np.median(slope / np.maximum(lev, 1)),
                     等效量误差GW中位=np.median(lerr[m] / slope[m]), 等效量误差GW均值_截尾=pd.Series(lerr[m] / slope[m]).clip(upper=10).mean()))
pd.set_option("display.width", 220); print(pd.DataFrame(rows).round(3).to_string(index=False))
