# E97：天气修正后重跑的 TF 成员（out_wfix，折 2022–24）+ 原成员（折 2025–26）→ P3w，存 out_p3w 供修正层 --tfpat
import numpy as np, os, sys
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
FE = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
OLD = {"base": "out_vst/{f}_base_yt1_r30_s{s}.npy", "nb": "out_nb/{f}_base_nb_yt1_r30_s{s}.npy",
       "skip": "out_skip/{f}_base_yt1_skip_r30_s{s}.npy", "h1": "out_arch/{f}_base_yt1_h1_r30_s{s}.npy",
       "h2": "out_arch/{f}_base_yt1_h2_r30_s{s}.npy", "h3": "out_arch/{f}_base_yt1_h3_r30_s{s}.npy"}
NEW = {k: "out_wfix/" + v.split("/", 1)[1] for k, v in OLD.items()}
def load(pat, f):
    fs = [pat.format(f=f, s=s) for s in range(10) if os.path.exists(pat.format(f=f, s=s))]
    return (np.mean([np.load(x) for x in fs], 0), len(fs)) if fs else (None, 0)
Y = {f: B.AP[span(f)] for f in FE}
m = lambda p, f: float(np.nanmean(np.abs(Y[f] - p)))
print("成员  折  旧MAE(n)  新MAE(n)")
comb = {}
for f in FE:
    ps_old, ps_new = [], []
    for k in OLD:
        o, no = load(OLD[k], f); n, nn = load(NEW[k], f)
        ps_old.append(o); ps_new.append(n if n is not None else o)
        print(f"{k:5s} {f[:4]} {m(o,f):.4f}(n{no}) " + (f"{m(n,f):.4f}(n{nn})" if n is not None else "  —"))
    po, pn = np.mean(ps_old, 0), np.mean(ps_new, 0)
    print(f"P3    {f[:4]} {m(po,f):.4f}       {m(pn,f):.4f}")
    comb[f] = pn
if "--save" in sys.argv:
    os.makedirs("out_p3w", exist_ok=True)
    for f, c in comb.items():
        for s in range(3): np.save(f"out_p3w/{f}_base_yt1x5_r30_s{s}.npy", c.astype(np.float32))
    print("saved out_p3w")
