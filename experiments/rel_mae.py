# -*- coding: utf-8 -*-
"""各测试年：平均价格、MAE、相对 MAE（MAE/平均价）、相对朴素（D−7 同时段）的 rMAE；按区域。现主线 yt1x5_dsensq_wa + bias + floor。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from xpdata import AREAS
f = ld_final_from_split("yt1x5_dsensq_wa"); rows = []; ar = []
for fe in ["2022-12-05"] + FOLDS:
    try: P = f(fe)
    except Exception: continue
    sp = span(fe); Y = B.AP[sp]; N7 = B.AP[sp - 7]; e = np.abs(P - Y)
    rows.append(dict(测试年=f"{int(fe[:4])-1}-12〜{fe[:7]}", 平均价=Y.mean(), 价格标准差=Y.std(), MAE=e.mean(), 相对MAE=e.mean() / Y.mean(),
                     中位绝对误差=np.median(e), 朴素D7_MAE=np.abs(N7 - Y).mean(), rMAE=e.mean() / np.abs(N7 - Y).mean()))
    ar.append(pd.Series(e.mean((0, 2)) / Y.mean((0, 2)), index=AREAS, name=fe[:4]))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\n各区域 相对 MAE（MAE / 该区平均价）"); print(pd.concat(ar, axis=1).T.round(3).to_string())
