# -*- coding: utf-8 -*-
"""E55 汇总：开放基准测试期（最后 728 天）MAE / rMAE（周朴素）/ sMAPE，对照论文 Table 3。"""
import os, glob, json, numpy as np, pandas as pd
PAPER = {"NP": (1.667, 1.738, 1.952), "PJM": (2.779, 3.013, 3.095), "BE": (5.821, 6.140, 6.594), "FR": (3.910, 3.980, 4.250), "DE": (3.441, 3.609, 3.930)}  # DNN ens, LEAR ens, best LEAR
rows = []
for M in PAPER:
    df = pd.read_csv(f"data/epf_bench_raw/{M}.csv", index_col=0); P = df.iloc[:, 0].values.reshape(-1, 24); D = len(P); T0 = D - 728
    y = P[T0:]; naive = P[T0 - 7:D - 7]; nm = np.abs(y - naive).mean()
    def ld(pat, n=None):
        fs = sorted(glob.glob(f"out_epf/{pat}")); 
        if not fs: return None
        a = np.mean([np.load(f) for f in fs], 0); return a[-728:]
    C = {"LEAR(4窗)": ld(f"{M}_lear_w*_s0.npy"), "LEAR1456": ld(f"{M}_lear_w1456_s0.npy"), "MLP(4种子)": ld(f"{M}_mlp_r30_s[0-9].npy"),
         "TF原结构": ld(f"{M}_tf_r30_s[0-9].npy"), "TF直连": ld(f"{M}_tf_r30_skip_s[0-9].npy"), "TF直连+XGB": ld(f"{M}_stack.npy")}
    if C["TF直连"] is not None and C["LEAR(4窗)"] is not None: C["TF直连+LEAR 均"] = (C["TF直连"] + C["LEAR(4窗)"]) / 2
    if C["TF直连+XGB"] is not None and C["LEAR(4窗)"] is not None: C["(TF+XGB)+LEAR 均"] = (C["TF直连+XGB"] + C["LEAR(4窗)"]) / 2
    r = {"市场": M, "均价": y.mean(), "论文DNN集成": PAPER[M][0] / nm, "论文LEAR集成": PAPER[M][1] / nm}
    for k, v in C.items():
        if v is not None: r[k] = np.abs(y - v).mean() / nm
    rows.append(r)
pd.set_option("display.width", 250); t = pd.DataFrame(rows).set_index("市场").round(3); print("rMAE（周朴素）"); print(t.to_string()); print("\n平均"); print(t.drop(columns="均价").mean().round(3).to_string())
