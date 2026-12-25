# -*- coding: utf-8 -*-
"""核电启停事件分析：现主线（yt1x5_dsensq_wa + bias + floor）在核电出力变化大的日子误差是否偏大、是否有系统偏差。
事件定义（事后，仅用于诊断）：区域核电日均出力 D 相对 D−2 的变化 |Δ| ≥ 0.3 GW（TSO 实绩）。
同时检查 HJKS 已知停机（截至 D−1 08:30）对这些变化的"预告率"：已知停机变化量能解释多少实际变化。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from xpdata import AREAS, FVARS, FUELS
dates = pd.DatetimeIndex(B.dates)
NUC = np.nanmean(B.F[:, :, FVARS.index("nuclear")], -1) / 1000.0       # (D,9) GW 日均
HJ = B.HJ_known[:, :, FUELS.index("nuclear")]                          # (D,9) GW（_hjks 已 /1000）
f = ld_final_from_split("yt1x5_dsensq_wa")
rows = []
for fe in FOLDS:
    sp = span(fe); P = f(fe); Y = B.AP[sp]
    e = P - Y                                                            # (n,9,48)
    for k, i in enumerate(sp):
        for a in range(9):
            rows.append(dict(fe=fe[:4], d=dates[i], a=AREAS[a], dn=NUC[i, a] - NUC[i - 2, a], dn_nat=np.nansum(NUC[i]) - np.nansum(NUC[i - 2]),
                             dhj=-(HJ[i, a] - HJ[i - 2, a]), mae=np.abs(e[k, a]).mean(), bias=e[k, a].mean(), nuc=NUC[i, a]))
R = pd.DataFrame(rows)
R["ev"] = np.select([R.dn >= 0.3, R.dn <= -0.3], ["上升≥0.3GW", "下降≥0.3GW"], "无事件")
print("== 区域级：核电日均出力 D vs D−2（TSO 实绩）")
print(R.groupby("ev").agg(n=("mae", "size"), MAE=("mae", "mean"), 平均偏差_预测减实际=("bias", "mean"), HJKS预告的Δ=("dhj", "mean"), 实际Δ=("dn", "mean")).round(3).to_string())
print("\n== 按年")
print(R.pivot_table(index="fe", columns="ev", values="mae", aggfunc="mean").round(3).to_string())
print(R.pivot_table(index="fe", columns="ev", values="mae", aggfunc="size").to_string())
# 全国级
N = R.drop_duplicates("d")[["d", "fe", "dn_nat"]].merge(R.groupby("d").agg(mae=("mae", "mean"), bias=("bias", "mean")).reset_index(), on="d")
N["ev"] = pd.cut(N.dn_nat, [-99, -1, -0.3, 0.3, 1, 99], labels=["≤−1", "−1〜−0.3", "±0.3", "0.3〜1", "≥1"])
print("\n== 全国级：核电合计 D vs D−2（GW）")
print(N.groupby("ev", observed=True).agg(n=("mae", "size"), MAE=("mae", "mean"), 平均偏差=("bias", "mean")).round(3).to_string())
# HJKS 预告能力：实际Δ 对 HJKS 已知Δ 的回归
m = R.ev != "无事件"
c = np.corrcoef(R.dn[m], R.dhj[m])[0, 1]
print(f"\n事件日：实际 Δ 与 HJKS 已知 Δ 的相关 {c:.2f}；|HJKS Δ| < 0.1 GW 的事件占比 {(np.abs(R.dhj[m]) < 0.1).mean():.0%}（= HJKS 没预告到的启停）")
print("\n== 未预告的事件（HJKS Δ 小）vs 预告的事件")
R["pre"] = np.where(np.abs(R.dhj) >= 0.1, "HJKS 已预告", "未预告")
print(R[m].groupby(["ev", "pre"]).agg(n=("mae", "size"), MAE=("mae", "mean"), 平均偏差=("bias", "mean"), 实际Δ=("dn", "mean"), HJKSΔ=("dhj", "mean")).round(3).to_string())
print("\n== 事件日最多的区域")
print(R[m].groupby(["a", "ev"]).size().unstack(fill_value=0).to_string())
