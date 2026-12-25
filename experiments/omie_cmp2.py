# OMIE 曲线特征拆分的 DM 检验（E73c）：vol / steep / curve 各自对 base（通用修正层）
import numpy as np, pandas as pd
from dm_hac import dm_from_diff
df = pd.read_csv("data/epf_bench/ES.csv", index_col=0, parse_dates=True); Y = df.iloc[:, 0].values.reshape(-1, 24)[-728:]
L = lambda t: np.load(f"out_epf/ES_stack{t}.npy")[-728:]
M = {"base": L("b"), "vol": L("_vol"), "steep": L("_steep"), "curve": L("c")}
for k in ("vol", "steep", "curve"):
    d = (np.abs(M[k] - Y) - np.abs(M["base"] - Y)).mean(1); z, p = dm_from_diff(d, 7)[:2]
    print(f"{k:5s} MAE {np.abs(M[k] - Y).mean():.3f} 对 base {(np.abs(M[k] - Y).mean() / np.abs(M['base'] - Y).mean() - 1) * 100:+.2f}% p={p:.3g}")
for a, b in [("curve", "vol"), ("curve", "steep")]:
    d = (np.abs(M[a] - Y) - np.abs(M[b] - Y)).mean(1); print(a, "对", b, f"p={dm_from_diff(d, 7)[1]:.3g}")
