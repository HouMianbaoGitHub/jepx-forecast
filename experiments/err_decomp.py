# -*- coding: utf-8 -*-
"""误差来源分解（现主线 yt1x5_dsensq_wa + bias + floor）：
水平 = 9 区平均；形状 = 区域 − 9 区平均。oracle：用真实水平替换预测水平（只剩形状误差），或用真实形状替换（只剩水平误差）。
另：按"当天是否意外"拆分——日均价相对前一日的变化幅度分组，看误差集中在哪类日子。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
f = ld_final_from_split("yt1x5_dsensq_wa")
rows = []
for fe in FOLDS:
    sp = span(fe); Y = B.AP[sp]; P = f(fe)
    lv = lambda X: X.mean(1, keepdims=True)
    P_lv = P - lv(P) + lv(Y)          # 真实水平 + 预测形状
    P_sh = lv(P) + (Y - lv(Y))        # 预测水平 + 真实形状
    m = np.abs(P - Y).mean()
    rows.append(dict(测试年=fe[:4], 平均价=Y.mean(), MAE=m, 相对MAE=m / Y.mean(),
                     已知真实水平后MAE=np.abs(P_lv - Y).mean(), 已知真实形状后MAE=np.abs(P_sh - Y).mean(),
                     水平误差_日均=np.abs(P.mean((1, 2)) - Y.mean((1, 2))).mean()))
pd.set_option("display.width", 220); print(pd.DataFrame(rows).round(3).to_string(index=False))
# 误差按"意外程度"分组：9 区日均价相对前一日的变化
E, S = [], []
for fe in FOLDS:
    sp = span(fe); Y = B.AP[sp]; P = f(fe)
    E.append(np.abs(P - Y).mean((1, 2))); S.append(np.abs(Y.mean((1, 2)) - B.AP[sp - 1].mean((1, 2))))
E, S = np.concatenate(E), np.concatenate(S)
q = pd.qcut(S, [0, .5, .8, .95, 1], labels=["变化最小 50%", "50–80%", "80–95%", "变化最大 5%"])
g = pd.DataFrame({"E": E, "q": q}).groupby("q", observed=True).E
print("\n按日均价相对前一日的变化幅度分组（2023–26 合计）"); print(pd.DataFrame({"天数": g.size(), "日均MAE": g.mean(), "误差占比": g.sum() / E.sum()}).round(3).to_string())
