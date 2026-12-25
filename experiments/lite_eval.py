# -*- coding: utf-8 -*-
"""E72 精简版修正层评价（网站移植候选）：P3 TF 输入，--no-tq（不用 TF 分位数模型）。
  p3lite   = 无曲线、无供给（OCCTO 等）    p3litec = + 报价曲线    p3litecs = + 曲线 + 供给
对照：c = P3 TF + 偏差修正 + 地板（无 XGB）；full = 完整修正层 yt1x5_dsensq_wa_p3。后处理一律 mk_final（bias + floor）。
另报分位数层（_Q：0.05…0.95）的 pinball×2、90% 覆盖、90% 宽度。HAC DM（滞后 7）。
python lite_eval.py → runs/lite_eval.md"""
import sys, numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
exec(open("h1_bias_vs_xgb.py", encoding="utf-8").read().split("tf = lambda")[0].split("from dm_hac import dm_from_diff")[1])  # bias, floor

QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
Y = {fe: B.AP[span(fe)] for fe in FOLDS}
tf = lambda fe: np.load(f"out_p3/{fe}_base_yt1x5_r30_s0.npy")
M = {"c P3 + 偏差修正 + 地板（无修正层）": {fe: floor(bias(tf(fe), Y[fe]), fe) for fe in FOLDS}}
for tg, nm in [("p3lite_q_wa", "lite（无曲线、无供给）"), ("p3litec_q_wa", "lite + 曲线"), ("p3litecs_q_wa", "lite + 曲线 + 供给"),
               ("p3litecsd_q_wa", "lite + 曲线 + 供给 + delta + 陡峭度"), ("p3litecsdf_q_wa", "lite + … + 基本面"),
               ("yt1x5_dsensq_wa_p3", "full 完整修正层")]:
    f = ld_final_from_split(tg); M[nm] = {fe: f(fe) for fe in FOLDS}
FULL = "full 完整修正层"; C0 = "c P3 + 偏差修正 + 地板（无修正层）"


def dmz(A, Bq, Yt):
    d = (np.abs(A - Yt) - np.abs(Bq - Yt)).reshape(len(Yt), -1).mean(1)
    z, p = dm_from_diff(d, 7)[:2]; return z, p


L = ["# E72 精简版修正层（lite_eval.py 生成，勿手改）", "", "## 点预测 MAE（円/kWh，bias + floor 后）", "",
     "| 方法 | 2023 | 2024 | 2025 | 2026 | 2023–26 | 对 c | 对 full |", "|---|---|---|---|---|---|---|---|"]
for nm, P in M.items():
    yrs = [np.abs(P[fe] - Y[fe]).mean() for fe in FOLDS]
    A = np.concatenate([P[fe] for fe in FOLDS]); Yt = np.concatenate([Y[fe] for fe in FOLDS])
    cells = []
    for ref in (C0, FULL):
        if ref == nm: cells.append("—"); continue
        R = np.concatenate([M[ref][fe] for fe in FOLDS]); z, p = dmz(R, A, Yt)
        cells.append(f"{(np.abs(A - Yt).mean() / np.abs(R - Yt).mean() - 1) * 100:+.2f}% (z={z:.1f}, p={p:.3g})")
    L.append(f"| {nm} | " + " | ".join(f"{v:.4f}" for v in yrs) + f" | {np.abs(A - Yt).mean():.4f} | " + " | ".join(cells) + " |")

L += ["", "## 分位数层（_Q，未做 bias/floor）", "", "| 方法 | 年 | pinball×2 | 90% 覆盖 | 90% 宽度 |", "|---|---|---|---|---|"]
for tg, nm in [("p3lite_q_wa", "lite"), ("p3litec_q_wa", "lite + 曲线"), ("p3litecs_q_wa", "lite + 曲线 + 供给"), ("p3litecsd_q_wa", "+delta+陡峭度"), ("p3litecsdf_q_wa", "+基本面"), ("yt1x5_dsensq_wa_p3", "full")]:
    for lab, fes in [(fe[:4], [fe]) for fe in FOLDS] + [("2023–26", FOLDS)]:
        try:
            Q = np.concatenate([np.load(f"out_split/stack_{fe}_{tg}_Q.npy").reshape(-1, 9, 48, len(QS)) for fe in fes])
        except (FileNotFoundError, ValueError) as e:
            L.append(f"| {nm} | {lab} | 缺 ({type(e).__name__}) | | |"); break
        Yt = np.concatenate([Y[fe] for fe in fes])[..., None]
        Q = np.sort(Q, -1); e = Yt - Q
        pin = 2 * np.mean(np.maximum(QS * e, (QS - 1) * e))
        cov = np.mean((Yt[..., 0] >= Q[..., 0]) & (Yt[..., 0] <= Q[..., -1])); w = np.mean(Q[..., -1] - Q[..., 0])
        L.append(f"| {nm} | {lab} | {pin:.3f} | {cov * 100:.1f}% | {w:.2f} |")
open("runs/lite_eval.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
