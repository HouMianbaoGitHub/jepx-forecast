# OMIE rMAE：两种朴素预测口径（Lago：一/六/日 d−7，其余 d−1；以及 d−7）。测试期最后 728 天。
import glob, numpy as np, pandas as pd
df = pd.read_csv("data/epf_bench/ES.csv", index_col=0, parse_dates=True); P = df.iloc[:, 0].values.reshape(-1, 24)
days = pd.DatetimeIndex(df.index[::24]); D = len(days); T0 = D - 728; ix = np.arange(T0, D)
lag = np.where(np.isin(days[ix].day_of_week, [0, 5, 6]), 7, 1); Y = P[ix]
nl = np.abs(Y - P[ix - lag]).mean(); n7 = np.abs(Y - P[ix - 7]).mean()
L = lambda f: np.load("out_epf/" + f)[-728:]
LE = np.mean([L(f"ES_lear_w{w}_s0.npy") for w in (56, 84, 1092, 1456)], 0)
M = {"tf": np.mean([L(f"ES_tf_r30_skip_s{s}.npy") for s in range(5)], 0), "mlp": np.mean([L(f[8:]) for f in glob.glob("out_epf/ES_mlp_r30_s[0-9].npy")], 0),
     "lear": LE, "stackb": L("ES_stackb.npy"), "stackc": L("ES_stackc.npy")}
M["b+lear"] = (M["stackb"] + LE) / 2; M["c+lear"] = (M["stackc"] + LE) / 2
print(f"naive Lago MAE {nl:.3f}  naive d-7 MAE {n7:.3f}")
for k, v in M.items(): m = np.abs(Y - v).mean(); print(f"{k:8s} MAE {m:.3f}  rMAE_Lago {m / nl:.3f}  rMAE_d7 {m / n7:.3f}")
