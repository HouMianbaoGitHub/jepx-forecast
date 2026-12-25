# -*- coding: utf-8 -*-
"""E73 第一版：OMIE 上"误差随报价曲线陡峭度上升"（论文结果 1 的跨市场复现）。
预测 = LEAR 4 窗口平均（epf_cross.py，测试期最后 728 天 2023-10-04〜2025-09-30）；朴素 = D−7 同时段。
事前陡峭度 tw（D−2 已公布的 D−1 交割申报卖曲线，同小时）：在该曲线上找到价格达到预测价 p̂ 的卖量 v，
  tw1 = p(v + 1 GW) − p(v − 1 GW)，tw2 = p(v + 2 GW) − p(v − 2 GW)（€/MWh）。以价格为锚：OMIE 申报曲线含被剔除的复杂报价，按量定位会偏。
事后陡峭度 W2：D 日自身申报卖曲线，在实际出清价处 ±2 GW。
输出：五分位 MAE、Spearman（|误差| vs tw2）、最陡/最平比；分年。
python omie_steep.py PROC CSV OUTEPF"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import spearmanr

PROC, CSV, OE = sys.argv[1:4]
df = pd.read_csv(CSV, index_col=0, parse_dates=True)
P = df.Price.values.reshape(-1, 24); days = pd.DatetimeIndex(df.index[::24]); D = len(days); T0 = D - 728
import glob
FC = sys.argv[4] if len(sys.argv) > 4 else "lear"
LE = np.mean([np.load(os.path.join(OE, f"ES_lear_w{w}_s0.npy"))[-728:] for w in (56, 84, 1092, 1456)], 0)
ld = lambda pat: np.mean([np.load(f)[-728:] for f in sorted(glob.glob(os.path.join(OE, pat)))], 0)
Y = P[T0:]; NV = P[T0 - 7:D - 7]
MOD = {"lear": LE, "mlp": ld("ES_mlp_r30_s[0-9].npy"), "tf": ld("ES_tf_r30_skip_s[0-9].npy"), "stack": ld("ES_stack.npy")}
MOD["tf+lear"] = (MOD["tf"] + LE) / 2; MOD["stack+lear"] = (MOD["stack"] + LE) / 2
nm = np.abs(NV - Y).mean()
for k, v in MOD.items(): print(f"  {k:<11} MAE {np.abs(v - Y).mean():.3f}  rMAE {np.abs(v - Y).mean() / nm:.3f}")
F = MOD[FC]; print("== 用于陡峭度分析：", FC)
print(f"LEAR ens MAE {np.abs(F - Y).mean():.3f}  naive7 {np.abs(NV - Y).mean():.3f}  rMAE {np.abs(F - Y).mean() / np.abs(NV - Y).mean():.3f}")
for w in (56, 84, 1092, 1456):
    f = np.load(os.path.join(OE, f"ES_lear_w{w}_s0.npy"))[-728:]; print(f"  w{w}: {np.abs(f - Y).mean():.3f}")

Z = {}
for y in range(2023, 2026):
    z = np.load(os.path.join(PROC, f"sell_curves_{y}.npz")); Z.update({k: z[k] for k in z.files})


def price_at(cv, pr, v):
    i = np.searchsorted(cv, v, side="left"); return pr[min(max(i, 0), len(pr) - 1)]


def slope(key, p_anchor, dv):
    if key not in Z: return np.nan
    cv, pr = Z[key]; k = np.searchsorted(pr, p_anchor, side="left"); k = min(k, len(cv) - 1)
    v = cv[k]; return float(price_at(cv, pr, v + dv) - price_at(cv, pr, max(v - dv, 0)))


rows = []
for i in range(728):
    d = days[T0 + i]; dm1 = (d - pd.Timedelta(days=1)).strftime("%Y-%m-%d"); d0 = d.strftime("%Y-%m-%d")
    for h in range(24):
        rows.append(dict(date=d0, h=h, y=Y[i, h], f=F[i, h], nv=NV[i, h],
                         tw1=slope(f"{dm1}_{h + 1}", F[i, h], 1000), tw2=slope(f"{dm1}_{h + 1}", F[i, h], 2000),
                         W2=slope(f"{d0}_{h + 1}", Y[i, h], 2000)))
R = pd.DataFrame(rows); R["ae"] = (R.y - R.f).abs(); R["ae_nv"] = (R.y - R.nv).abs(); R["yr"] = R.date.str[:4]
R.to_csv(os.path.join(PROC, f"steep_{FC}.csv"), index=False)
print("missing tw2", R.tw2.isna().mean().round(4))


def quint(sub, col, lab):
    s = sub.dropna(subset=[col]).copy(); s["q"] = pd.qcut(s[col].rank(method="first"), 5, labels=False)
    m = s.groupby("q").ae.mean().values; rho = spearmanr(s[col], s.ae).correlation
    print(f"{lab:<22} {col}: 五分位 MAE " + " / ".join(f"{x:.2f}" for x in m) + f" | 最陡/最平 {m[-1] / m[0]:.2f} | Spearman {rho:.3f} | n {len(s)}")


print("\n== 事前陡峭度（LEAR 误差）")
quint(R, "tw2", "全部"); quint(R, "tw1", "全部")
for y, g in R.groupby("yr"): quint(g, "tw2", f"{y}")
print("\n== 价格五分位内（控制价格水平）：事前 tw2 最陡/最平五分位 MAE 比")
R["pq"] = pd.qcut(R.f.rank(method="first"), 5, labels=False)
for q, g in R.groupby("pq"):
    s = g.dropna(subset=["tw2"]).copy(); s["q"] = pd.qcut(s.tw2.rank(method="first"), 5, labels=False); m = s.groupby("q").ae.mean()
    print(f"  预测价五分位 {q}（均价 {g.f.mean():.0f}）: 平 {m.iloc[0]:.2f} → 陡 {m.iloc[-1]:.2f}（×{m.iloc[-1] / m.iloc[0]:.2f}）")
print("\n== 事后陡峭度 W2")
quint(R, "W2", "全部")
