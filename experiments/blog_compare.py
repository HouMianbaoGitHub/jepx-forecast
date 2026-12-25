# -*- coding: utf-8 -*-
"""按 neurogica 博客的设定对比：2025 年度（2025-04-01〜2026-03-31），48 コマ 次日预测，rMAE = MAE / 前日persistence(d-1 同コマ) 的 MAE。
我们的模型用滚动回测的样本外预测（fold 2025-12-05 与 2026-12-05 拼接）。系统价格：用 9 区预测的平均近似。"""
import os
import numpy as np, pandas as pd
from xpdata import Base, AREAS
TFD = os.environ.get("XP_TFDIR", "out"); LD = os.environ.get("XP_LEARDIR", "out_lear")
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
def load(pattern_fn):
    out = np.full(B.AP.shape, np.nan)
    for f in ["2025-12-05", "2026-12-05"]:
        p = pattern_fn(f)
        if p is None: continue
        i1 = pos[pd.Timestamp(f)]; out[i1 - p.shape[0] + 1:i1 + 1] = p
    return out
M = {"Transformer（月重训）": load(lambda f: np.mean([np.load(f"{TFD}/{f}_base_r30_s{s}.npy") for s in range(3)], 0)),
     "Transformer（不重训）": load(lambda f: np.mean([np.load(f"{TFD}/{f}_base_s{s}.npy") for s in range(3)], 0)),
     "LEAR（周校准）": load(lambda f: np.stack([np.load(f"{LD}/{f}_base_a{a}.npy") for a in range(9)], 1))}
T = (dates >= "2025-04-01") & (dates <= "2026-03-31"); ix = np.where(T)[0]
Y = B.AP[ix]; SP = B.SP[ix]
base = {"前日persistence": B.AP[ix - 1], "週ラグ季節ナイーブ": B.AP[ix - 7]}
spb = {"前日persistence": B.SP[ix - 1], "週ラグ季節ナイーブ": B.SP[ix - 7]}
mae = lambda y, p: np.nanmean(np.abs(y - p))
pers = [mae(Y[:, a], base["前日persistence"][:, a]) for a in range(9)]; pers_sp = mae(SP, spb["前日persistence"])
rows = []
for name, P in list(base.items()) + [(k, v[ix]) for k, v in M.items()]:
    sp_pred = spb[name] if name in spb else P.mean(1)
    r = {"模型": name, "系统价格 MAE": mae(SP, sp_pred), "9区平均 MAE": np.mean([mae(Y[:, a], P[:, a]) for a in range(9)])}
    rr = [mae(Y[:, a], P[:, a]) / pers[a] for a in range(9)] + [mae(SP, sp_pred) / pers_sp]
    r["rMAE（10序列平均）"] = np.mean(rr); r["赢过persistence的序列数"] = int(sum(x < 1 for x in rr))
    rows.append(r)
pd.set_option("display.width", 200)
print(f"测试期 {dates[ix[0]].date()} ~ {dates[ix[-1]].date()}，{len(ix)} 天；系统价格均价 {np.nanmean(SP):.2f}")
print(pd.DataFrame(rows).set_index("模型").round(3).to_string())
print("\n参考（博客，同期间，rMAE vs 前日persistence）：Chronos-2 0.822, TimesFM 2.5 0.826, Granite TTM 0.934, LightGBM 1.090, ElasticNet 1.096, MSTL 1.118, 週ラグ季節ナイーブ 1.229")
