# -*- coding: utf-8 -*-
"""为什么各区相对误差不同：平均价、变异系数、地板价比例、与系统价分开出清（分断）比例、分断时段的误差占比、地板时段误差。2025、2026 测试年。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from xpdata import AREAS
f = ld_final_from_split("yt1x5_dsensq_wa")
for fe in FOLDS[2:]:
    sp = span(fe); Y = B.AP[sp]; P = f(fe); e = np.abs(P - Y); SP = B.SP[sp][:, None, :]
    split = np.abs(Y - SP) > 0.01; flr = Y <= 0.011
    rows = []
    for a, ar in enumerate(AREAS):
        y, ee, sl, fl = Y[:, a], e[:, a], split[:, a], flr[:, a]
        rows.append(dict(区域=ar, 平均价=y.mean(), 变异系数=y.std() / y.mean(), 相对MAE=ee.mean() / y.mean(), MAE=ee.mean(),
                         地板价比例=fl.mean(), 分断比例=sl.mean(), 分断时段MAE=ee[sl].mean() if sl.any() else np.nan, 非分断时段MAE=ee[~sl].mean(),
                         分断误差占比=ee[sl].sum() / ee.sum(), 地板时段MAE=ee[fl].mean() if fl.any() else np.nan,
                         与系统价差的绝对值=np.abs(y - SP[:, 0]).mean()))
    print(f"\n==== 测试年 {fe[:4]}"); print(pd.DataFrame(rows).round(3).to_string(index=False))
