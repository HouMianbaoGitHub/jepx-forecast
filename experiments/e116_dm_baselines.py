# -*- coding: utf-8 -*-
"""E116：Transformer 对 XGBoost、LEAR 的 DM 检验（只用已有预测，不重训）。
损失 = 每天 9 区 × 48 コマ的平均 |误差|；HAC（Bartlett，滞后 7）DM，双侧。分年 + 合并。
  TF   = out_fc base_r30（单一结构，3 种子平均，每 30 天重训）
  P3   = out_p3w base_yt1x5_r30（6 结构集成，3 种子平均，去前视版；网站主预测的研究版）
  LEAR = out_lear113 base（每天重训，E113）；LEAR_m = out_lear_fc base（旧版）
  XGB  = out_bench xgb_r30（每 30 天重训，按区域；只有 2025、2026 两折）；LGBM 同。"""
import os, numpy as np, pandas as pd
from xpdata import Base, Fold
from dm_hac import dm_from_diff

B = Base(); FOLDS = ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]


def ld(f, kind):
    if kind == "tf":
        S = [np.load(f"out_fc/{f}_base_r30_s{s}.npy") for s in range(3)]; return np.mean(S, 0)
    if kind == "p3":
        S = [np.load(f"out_p3w/{f}_base_yt1x5_r30_s{s}.npy") for s in range(3)]; return np.mean(S, 0)
    d, pat = {"lear": ("out_lear113", "base_a{}"), "lear_m": ("out_lear_fc", "base_a{}"),
              "xgb": ("out_bench/parts", "xgb_r30_a{}"), "lgbm": ("out_bench/parts", "lgbm_r30_a{}")}[kind]
    p = [f"{d}/{f}_{pat.format(a)}.npy" for a in range(9)]
    if not all(os.path.exists(x) for x in p): return None
    return np.stack([np.load(x) for x in p], 1)


rows = []; D = {}
for f in FOLDS:
    t = Fold(B, f).test; Y = B.AP[t]
    P = {k: ld(f, k) for k in ["tf", "p3", "lear", "lear_m", "xgb", "lgbm"]}
    L = {k: np.abs(v.reshape(Y.shape) - Y).mean((1, 2)) for k, v in P.items() if v is not None}
    D[f] = L
    for a in ["tf", "p3"]:
        for b in ["xgb", "lgbm", "lear", "lear_m"]:
            if b not in L: continue
            d = L[a] - L[b]; z, p, m = dm_from_diff(d)
            rows.append(dict(fold=f[:4], A=a, B=b, MAE_A=L[a].mean(), MAE_B=L[b].mean(),
                             rel=L[a].mean() / L[b].mean() - 1, z=z, p=p, n=len(d)))
# 合并（可用的年份）
for a in ["tf", "p3"]:
    for b in ["xgb", "lgbm", "lear", "lear_m"]:
        fs = [f for f in FOLDS if b in D[f]]
        d = np.concatenate([D[f][a] - D[f][b] for f in fs]); z, p, m = dm_from_diff(d)
        la = np.concatenate([D[f][a] for f in fs]).mean(); lb = np.concatenate([D[f][b] for f in fs]).mean()
        rows.append(dict(fold="+".join(x[:4] for x in fs), A=a, B=b, MAE_A=la, MAE_B=lb, rel=la / lb - 1, z=z, p=p, n=len(d)))
R = pd.DataFrame(rows); R.to_csv("runs/e116_dm_baselines.csv", index=False)
pd.set_option("display.width", 200)
print(R.assign(rel=(R.rel * 100).round(1), MAE_A=R.MAE_A.round(3), MAE_B=R.MAE_B.round(3), z=R.z.round(2), p=R.p.map("{:.1e}".format)).to_string(index=False))
