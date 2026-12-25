import numpy as np, pandas as pd
z = np.load("data/jepx_bidcurves_grid.npz"); G = z["grid"]; S = z["sell"]; Bv = z["buy"]
def clear(S, Bv):
    f = S - Bv; k = np.argmax(f >= 0, -1); anyc = (f >= 0).any(-1)
    k1 = np.clip(k, 1, None); f0 = np.take_along_axis(f, (k1 - 1)[..., None], -1)[..., 0]; f1 = np.take_along_axis(f, k1[..., None], -1)[..., 0]
    p = G[k1 - 1] + (G[k1] - G[k1 - 1]) * (-f0) / (f1 - f0 + 1e-9)
    return np.where(k == 0, G[0], np.where(anyc, p, G[-1]))
P = clear(S, Bv)
F = pd.read_csv("data/jepx_bidcurves_features.csv.gz")
pc = F.pivot(index="date", columns="slot", values="p_clear").values
print("grid-clear vs raw p_clear MAE", np.abs(P - pc[:len(P)]).mean(), "median", np.median(np.abs(P - pc[:len(P)])))
print("frac floor", (pc <= 0.011).mean(), "pred floor", (P <= 0.011).mean())
print("sell@0.01 mean GW", S[..., 0].mean()/1e3, "sell max", S[..., -1].mean()/1e3, "buy@0.01", Bv[..., 0].mean()/1e3, "buy@200", Bv[..., -1].mean()/1e3)
print("mean sell curve GW", np.round(S.mean((0,1))/1e3,1)); print("mean buy curve GW", np.round(Bv.mean((0,1))/1e3,1))
