# -*- coding: utf-8 -*-
"""2026-04 起形状误差（区域脱钩）为何变大：月度 区域间价差（区域−9区均值 的绝对值平均）、东西价差、各区对形状误差的贡献、燃料边际成本。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from xpdata import AREAS
dates = pd.DatetimeIndex(B.dates); f = ld_final_from_split("yt1x5_dsensq_wa")
sp = np.concatenate([span(fe) for fe in FOLDS[2:]]); P = np.concatenate([f(fe) for fe in FOLDS[2:]]); Y = B.AP[sp]
d = dates[sp]; mo = d.to_period("M")
dev = np.abs(Y - Y.mean(1, keepdims=True)).mean((1, 2))                         # 区域间离散
ew = (Y[:, :3].mean(1) - Y[:, 3:].mean(1)).mean(1)                              # 东（北海道/东北/东京）− 西
she = np.abs((P - P.mean(1, keepdims=True)) - (Y - Y.mean(1, keepdims=True)))   # (n,9,48)
fm = pd.read_csv("../fund/work/fuel_monthly.csv", parse_dates=["month"]).set_index("month")
mp = pd.read_csv("../fund/work/mc_params.csv").groupby("fuel")[["a", "b", "efficiency"]].median()
mc = {f_: mp.loc[f_, "a"] + mp.loc[f_, "b"] * fm[f_] / 1000 / mp.loc[f_, "efficiency"] for f_ in ("coal", "lng")}
T = pd.DataFrame({"区域离散": dev, "东减西": ew, "形状误差": she.mean((1, 2))}, index=d).groupby(mo).mean()
T["|东减西|"] = pd.Series(np.abs(ew), index=d).groupby(mo).mean()
T["煤mc"] = [mc["coal"].get((p - 2).to_timestamp(), np.nan) for p in T.index]; T["LNGmc"] = [mc["lng"].get((p - 2).to_timestamp(), np.nan) for p in T.index]
pd.set_option("display.width", 220); print(T.round(2).to_string())
C = pd.DataFrame(she.mean(2), index=d, columns=AREAS)
print("\n各区形状误差：2025-04〜11 vs 2026-04〜11")
a = C[(d >= "2025-04-01") & (d < "2025-12-01")].mean(); b = C[(d >= "2026-04-01") & (d < "2026-12-01")].mean()
print(pd.DataFrame({"2025": a, "2026": b, "增加": b - a}).round(2).T.to_string())
