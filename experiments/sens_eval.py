# -*- coding: utf-8 -*-
"""按价格敏感度分组看预测误差（E25）。敏感度来自 curve_sens.py：宽度 W(δ) = P(+δ) − P(−δ)，上调 up = P(+δ) − P0，下调 down = P0 − P(−δ)。
注意：这里用的是**目标日实际公布**的曲线，是事后诊断（解释误差来源），不是预测特征。python sens_eval.py [δ=2000]"""
import sys, numpy as np, pandas as pd
from xpdata import Base
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
z = np.load("data/curve_sens.npz"); DEL = list(z["deltas"]); dl = float(sys.argv[1]) if len(sys.argv) > 1 else 2000.0
ci = {pos[pd.Timestamp(str(d))]: k for k, d in enumerate(z["dates"]) if pd.Timestamp(str(d)) in pos}
P0 = z["Pd"][:, :, DEL.index(0)]; Pu = z["Pd"][:, :, DEL.index(dl)]; Pm = z["Pd"][:, :, DEL.index(-dl)]
rows = []
for y in range(2023, 2027):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]; t = np.arange(i1 - 364, i1 + 1)
    P = np.load(f"out_final/{fe}_yt1_delta_bias_floor.npy"); TFp = np.mean([np.load(f"out_vst/{fe}_base_yt1_r30_s{s}.npy") for s in range(3)], 0)
    for k, i in enumerate(t):
        if i not in ci: continue
        c = ci[i]
        rows.append(pd.DataFrame({"year": y, "slot": np.arange(48), "p0": P0[c], "sp": B.SP[i], "up": Pu[c] - P0[c], "down": P0[c] - Pm[c],
                                  "W": Pu[c] - Pm[c], "err": (P[k] - B.AP[i]).mean(0), "abs": np.abs(P[k] - B.AP[i]).mean(0),
                                  "abs_tf": np.abs(TFp[k] - B.AP[i]).mean(0), "abs_naive": np.abs(B.AP[i - 1] - B.AP[i]).mean(0),
                                  "hi": (B.AP[i] >= 30).any(0), "split": (np.abs(B.AP[i] - B.SP[i]) > 0.01).any(0)}))
X = pd.concat(rows, ignore_index=True)
print(f"交点校验：|P0 − 系统价| 平均 {np.abs(X.p0 - X.sp).mean():.4f}，完全一致比例 {(np.abs(X.p0 - X.sp) < 0.011).mean():.3f}，n={len(X)}")
bins = [-0.01, 0.25, 1, 2, 5, 10, 1e9]; lab = ["<0.25", "0.25-1", "1-2", "2-5", "5-10", ">10"]
X["bin"] = pd.cut(X.W, bins, labels=lab)
G = X.groupby("bin", observed=True).agg(share=("abs", "size"), price=("sp", "mean"), MAE=("abs", "mean"), MAE_TF=("abs_tf", "mean"),
                                         MAE_naive=("abs_naive", "mean"), bias=("err", "mean"), up=("up", "mean"), down=("down", "mean"),
                                         hi_share=("hi", "mean"), split_share=("split", "mean"))
G["share"] /= len(X); G["err_share"] = X.groupby("bin", observed=True)["abs"].sum() / X["abs"].sum()
G["skill_vs_naive"] = 1 - G.MAE / G.MAE_naive
pd.set_option("display.width", 220)
print(f"\n按敏感度宽度 W(±{dl/1000:g} GW) 分组（円/kWh；2023–26，新候选，9 区域平均误差）"); print(G.round(3).to_string())
print("\n|误差| 与 W 的 Spearman 相关", round(X[["abs", "W"]].corr("spearman").iloc[0, 1], 3), "；与 up", round(X[["abs", "up"]].corr("spearman").iloc[0, 1], 3))
X.to_parquet("out_final/sens_eval.parquet") if hasattr(X, "to_parquet") else None
