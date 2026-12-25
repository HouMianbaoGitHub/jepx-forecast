# E99：P3 六成员（各自种子平均）样本外预测的分歧特征 → data/md_feats.npz（--xf 用，F (D,9,48,k)）
# 折 2022–24 用 out_wfix（E97 天气修正版），2025–26 用原成员；测试期以外 NaN
import numpy as np, os
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
FE = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
OLD = {"base": "out_vst/{f}_base_yt1_r30_s{s}.npy", "nb": "out_nb/{f}_base_nb_yt1_r30_s{s}.npy",
       "skip": "out_skip/{f}_base_yt1_skip_r30_s{s}.npy", "h1": "out_arch/{f}_base_yt1_h1_r30_s{s}.npy",
       "h2": "out_arch/{f}_base_yt1_h2_r30_s{s}.npy", "h3": "out_arch/{f}_base_yt1_h3_r30_s{s}.npy"}
def load(pat, f):
    fs = [pat.format(f=f, s=s) for s in range(10) if os.path.exists(pat.format(f=f, s=s))]
    return np.mean([np.load(x) for x in fs], 0) if fs else None
cols = ["md_mean", "md_min", "md_max", "md_std", "md_rng"] + [f"md_dev_{k}" for k in OLD]
D = len(B.dates); F = np.full((D, 9, 48, len(cols)), np.nan, np.float32)
for f in FE:
    M = []
    for k, p in OLD.items():
        x = load("out_wfix/" + p.split("/", 1)[1], f) if f < "2025" else None
        M.append(x if x is not None else load(p, f))
    M = np.stack(M, -1)                                   # (n,9,48,6)
    mu = M.mean(-1)
    F[span(f)] = np.concatenate([np.stack([mu, M.min(-1), M.max(-1), M.std(-1), M.max(-1) - M.min(-1)], -1), M - mu[..., None]], -1)
    print(f, M.shape, "mean std", float(np.nanmean(M.std(-1))))
np.savez_compressed("data/md_feats.npz", F=F, cols=np.array(cols), dates=np.array([str(x.date()) for x in B.dates]))
print("saved", F.shape, "non-NaN days", int((~np.isnan(F[:, 0, 0, 0])).sum()))
