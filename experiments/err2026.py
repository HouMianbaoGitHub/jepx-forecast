# -*- coding: utf-8 -*-
"""2026 测试年误差为何变大（对照 2025）：按月、时段带、价格区间、星期，拆 MAE（水平 / 形状）、曲线斜率、等效量误差。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
z = np.load("data/curve_sens.npz"); cd = pd.to_datetime(z["dates"].astype(str)); cpos = {d: k for k, d in enumerate(cd)}
DEL = list(z["deltas"]); PD = z["Pd"]; ip, im = DEL.index(1000.0), DEL.index(-1000.0)
f = ld_final_from_split("yt1x5_dsensq_wa"); dates = pd.DatetimeIndex(B.dates)
R = []
for fe in FOLDS[2:]:
    sp = span(fe); Y = B.AP[sp]; P = f(fe)
    lvP, lvY = P.mean(1), Y.mean(1)                                          # (n,48)
    shape = np.abs((P - P.mean(1, keepdims=True)) - (Y - Y.mean(1, keepdims=True))).mean(1)
    k = np.array([cpos.get(dates[i], -1) for i in sp])
    sl = np.where(k[:, None] >= 0, (PD[np.maximum(k, 0), :, ip] - PD[np.maximum(k, 0), :, im]) / 2, np.nan)
    for j, i in enumerate(sp):
        for s in range(48):
            R.append((fe[:4], dates[i], s, np.abs(P[j, :, s] - Y[j, :, s]).mean(), abs(lvP[j, s] - lvY[j, s]), lvP[j, s] - lvY[j, s], shape[j, s], sl[j, s], lvY[j, s]))
R = pd.DataFrame(R, columns=["yr", "d", "s", "mae", "lerr", "lbias", "shape", "slope", "lev"])
R["dq"] = np.where(R.slope > 0.05, R.lerr / R.slope, np.nan)
R["m"] = R.d.dt.month; R["band"] = pd.cut(R.s, [-1, 11, 19, 31, 37, 43, 47], labels=["0-6时", "6-10时", "10-16时", "16-19时", "19-22时", "22-24时"])
R["pbin"] = pd.cut(R.lev, [-1, 5, 10, 15, 20, 30, 1000], labels=["<5", "5-10", "10-15", "15-20", "20-30", "≥30"])
agg = dict(n=("mae", "size"), 平均价=("lev", "mean"), MAE=("mae", "mean"), 水平误差=("lerr", "mean"), 水平偏差=("lbias", "mean"),
           形状误差=("shape", "mean"), 斜率中位=("slope", "median"), 等效量误差中位=("dq", "median"))
pd.set_option("display.width", 250)
for key in ("m", "band", "pbin"):
    T = R.groupby(["yr", key], observed=True).agg(**agg).round(3)
    print(f"\n=== 按 {key}"); print(T.unstack(0).swaplevel(axis=1).sort_index(axis=1).to_string() if key != "m" else T.to_string())
# 误差增量的分配：2026 − 2025 的总 MAE 差，按价格区间贡献（份额 × MAE）
a = R.groupby(["yr", "pbin"], observed=True).mae.agg(["size", "sum"]); tot = R.groupby("yr").mae.size()
c = (a["sum"].unstack(0) / tot.values); c["增量贡献"] = c["2026"] - c["2025"]
print("\n=== MAE 增量（2026−2025 = %.3f）按价格区间的贡献" % (R[R.yr == "2026"].mae.mean() - R[R.yr == "2025"].mae.mean())); print(c.round(3).to_string())
