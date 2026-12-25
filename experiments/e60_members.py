# E60：集成成员的 TF 层 MAE 与预先登记的组合（P3 = TF 族等权；P1/P2 待 DNN）
import numpy as np, os, sys
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
FE = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
C = {"base": "out_vst/{f}_base_yt1_r30_s{s}.npy", "nb": "out_nb/{f}_base_nb_yt1_r30_s{s}.npy",
     "skip": "out_skip/{f}_base_yt1_skip_r30_s{s}.npy", "h1": "out_arch/{f}_base_yt1_h1_r30_s{s}.npy",
     "h2": "out_arch/{f}_base_yt1_h2_r30_s{s}.npy", "h3": "out_arch/{f}_base_yt1_h3_r30_s{s}.npy"}
def load(pat, f):
    fs = [pat.format(f=f, s=s) for s in range(10) if os.path.exists(pat.format(f=f, s=s))]
    return (np.mean([np.load(x) for x in fs], 0), len(fs)) if fs else (None, 0)
P = {k: {f: load(p, f) for f in FE} for k, p in C.items()}
P["lear"] = {f: (np.stack([np.load(f"out_lear_fc/{f}_base_a{a}.npy") for a in range(9)], 1), 1) for f in FE}
Y = {f: B.AP[span(f)] for f in FE}
m = lambda p, f: float(np.nanmean(np.abs(Y[f] - p))) if p is not None else float("nan")
print("成员", *[f[:4] for f in FE])
for k in P: print(f"{k:5s}", " ".join(f"{m(P[k][f][0], f):.4f}(n{P[k][f][1]})" for f in FE))
TF = ["base", "nb", "skip", "h1", "h2", "h3"]
def comb(ks, f):
    xs = [P[k][f][0] for k in ks]
    return None if any(x is None for x in xs) else np.mean(xs, 0)
for name, ks in [("P3 TF族等权", TF), ("base+nb（参照）", ["base", "nb"])]:
    print(name, " ".join(f"{m(comb(ks, f), f):.4f}" for f in FE))
if "--save" in sys.argv:
    os.makedirs("out_p3", exist_ok=True)
    for f in FE:
        c = comb(TF, f)
        if c is not None:
            for s in range(3): np.save(f"out_p3/{f}_base_yt1x5_r30_s{s}.npy", c.astype(np.float32))
