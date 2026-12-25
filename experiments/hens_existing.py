import numpy as np, os, glob, itertools
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
FE = ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
C = {"base": "out_vst/{f}_base_yt1_r30_s{s}.npy", "yt0.5": "out_vst/{f}_base_yt0.5_r30_s{s}.npy", "yt2": "out_vst/{f}_base_yt2_r30_s{s}.npy",
     "r7": "out_vst/{f}_base_yt1_r7_s{s}.npy", "r14": "out_vst/{f}_base_yt1_r14_s{s}.npy", "nb": "out_nb/{f}_base_nb_yt1_r30_s{s}.npy",
     "fn": "out_fn/{f}_base_fn_yt1_r30_s{s}.npy", "hw3": "out_hiw/{f}_base_yt1_hw3_r30_s{s}.npy", "ens": "out_vst/{f}_base_ens_r30_s{s}.npy",
     "w4": "out_vst/{f}_base_w4_r30_s{s}.npy", "qmed": "out_vst/{f}_base_q_yt1_r30_s{s}.npy"}
P = {}
for k, pat in C.items():
    try:
        P[k] = {f: np.mean([np.load(x) for x in [pat.format(f=f, s=s) for s in range(10)] if os.path.exists(x)], 0) for f in FE}
        assert all(P[k][f].shape == (365, 9, 48) for f in FE)
    except Exception as e: P.pop(k, None); print("skip", k, e)
Y = {f: B.AP[span(f)] for f in FE}
mae = lambda d: [float(np.nanmean(np.abs(Y[f] - d[f]))) for f in FE]
for k in P: print(f"{k:6s}", " ".join(f"{v:.4f}" for v in mae(P[k])), f"avg {np.mean(mae(P[k])):.4f}")
# 等权组合：base + 其余任一；以及贪心前向选择（按 2023–25 选，2026 看样本外）
ks = list(P)
avg = lambda S: {f: np.mean([P[k][f] for k in S], 0) for f in FE}
for k in ks:
    if k != "base": m = mae(avg(["base", k])); print(f"base+{k:6s}", " ".join(f"{v:.4f}" for v in m))
S = ["base"]
while True:
    best = None
    for k in ks:
        m = mae(avg(S + [k])); sc = np.mean(m[:3])
        if best is None or sc < best[0]: best = (sc, k, m)
    if best[0] >= np.mean(mae(avg(S))[:3]) - 1e-4: break
    S.append(best[1]); print("贪心加入", best[1], " ".join(f"{v:.4f}" for v in best[2]))
print("最终", S)
# 异质：加 LEAR（out_lear_fc，lag_hjks / base）按权重组合
for cfg in ("base", "lag_hjks"):
    L = {f: np.stack([np.load(f"out_lear_fc/{f}_{cfg}_a{a}.npy") for a in range(9)], 1) for f in FE}
    print("LEAR", cfg, " ".join(f"{v:.4f}" for v in mae(L)))
    for w in (0.1, 0.2, 0.3):
        print(f"  base+nb 与 LEAR {w}", " ".join(f"{v:.4f}" for v in mae({f: (1 - w) * avg(['base', 'nb'])[f] + w * L[f] for f in FE})))
