import sys, os; sys.path.insert(0, os.getcwd()); import sys; sys.argv=["x", os.environ.get("EF","out_edge/edge_v1.npz")]; exec(open("edge_eval.py",encoding="utf-8").read().split('print("== 价差层')[0])
# 验证 = 2023+2024 folds，测试 = 2025+2026 folds；组合：调和(src, λ) → 同价投影(τ)
VAL, TST = FOLDS[1:3], FOLDS[3:]
cat = lambda fes, X: np.concatenate([X[T[f]] for f in fes])
def run(fes, src, lam, tau):
    P = cat(fes, PM); Q = recon(P, cat(fes, Z[src]), lam) if lam else P
    if tau: Q = project(Q, cat(fes, Z["PR"])[..., 1] >= tau)
    return P, Q, cat(fes, Y)
res = []
for src in ["L1", "HU", "HUmean"]:
    for lam in [None, 1, 3, 10]:
        for tau in [None, 0.8, 0.9, 0.95]:
            if lam is None and src != "L1": continue
            P, Q, Yv = run(VAL, src, lam, tau); res.append((np.abs(Q - Yv).mean(), src, lam, tau))
res.sort(key=lambda r: r[0]); print("验证 2023–24 主线 %.4f；前 5:" % np.abs(cat(VAL, PM) - cat(VAL, Y)).mean()); [print("  %.4f %s λ=%s τ=%s" % r) for r in res[:5]]
_, src, lam, tau = res[0]
for lab, fes in [("2025", [FOLDS[3]]), ("2026", [FOLDS[4]]), ("2025–26", TST)]:
    P, Q, Yt = run(fes, src, lam, tau); z, p, _ = dm(P, Q, Yt)
    print(f"测试 {lab}: 主线 {np.abs(P - Yt).mean():.4f} → {np.abs(Q - Yt).mean():.4f} (DM z={z:.2f} p={p:.3f}); ≥30円 {np.abs(P-Yt)[Yt>=30].mean():.2f}→{np.abs(Q-Yt)[Yt>=30].mean():.2f}")
    rel = lambda X: X - X.mean(1, keepdims=True)
    print(f"   形状误差 {np.abs(rel(P)-rel(Yt)).mean():.4f} → {np.abs(rel(Q)-rel(Yt)).mean():.4f}; 水平误差 {np.abs(P.mean(1)-Yt.mean(1)).mean():.4f} → {np.abs(Q.mean(1)-Yt.mean(1)).mean():.4f}")
