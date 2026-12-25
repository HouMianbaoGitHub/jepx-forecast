# -*- coding: utf-8 -*-
"""论文结果 3 核心图：基本面冲击「能解释价格」(a) 但「不能改进预测」(b)。（2026-12-10）
(a) 事件研究：失去 1 GW 可用容量时本区电价的变化（円/kWh），区间 = 估计 ± 1.96 × 安慰剂 SD
    来源 runs/nuc_event_effects.csv（核电，每 GW 增加的效应取反号）、runs/thermal_event_effects.csv（火电停机）
(b) 预测增量：加入该信息后 MAE 的改善（%，= −Δ%），95% HAC 区间；来源 runs/fund_increment_table.csv（E63）
    蓝 = 基本面细节（结果 3 的主张），橙 = 已在流程中的对照模块（显示「可检测的改进」长什么样）
python fig_result3.py  → ../../paper/figures/fig3_explain_vs_forecast.{png,pdf}"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("..", "..", "paper", "figures", "fig3_explain_vs_forecast")
BLUE, ORANGE = "#257de0", "#f47230"            # dataviz 参考调色板 slot 1/2（已校验）
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "Arial", "font.size": 9.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.size": 0,
                     "svg.fonttype": "none", "pdf.fonttype": 42})

# ---------- (a) 事件研究
N = pd.read_csv("runs/nuc_event_effects.csv"); T = pd.read_csv("runs/thermal_event_effects.csv")
BAND = [("夜间0-5", "night 0–5 h"), ("白天10-15", "day 10–15 h"), ("傍晚17-21", "evening 17–21 h")]
A = []
for src, df, col, sgn in [("Nuclear", N, "每GW效应", -1), ("Thermal", T, "每GW停机的效应", 1)]:
    for zh, en in BAND:
        r = df[(df["时段"] == zh) & (df["变量"] == "本区电价")].iloc[0]
        A.append(dict(lab=f"{src} outage, {en}", est=sgn * r[col], half=1.96 * r["安慰剂SD"], p=r["p"]))
A = pd.DataFrame(A)

# ---------- (b) 预测增量
F = pd.read_csv("runs/fund_increment_table.csv")
ROWS_B = [("Nuclear on/off features", "Nuclear availability", BLUE),
          ("Nuclear re-clearing, monotone", "Nuclear, re-cleared on curves", BLUE),
          ("Unit-level nuclear + thermal", "Unit-level outages", BLUE),
          ("Fuel shock x regional fuel mix", "Fuel shock × regional fuel mix", BLUE),
          ("Marginal fuel x fuel price", "Marginal fuel × fuel price", BLUE),
          ("Daily fuel prices and FX", "Daily fuel prices and FX", BLUE),
          ("Fundamental-model block", "Zonal fundamental model", ORANGE),
          ("Split-model block", "Market-splitting model", ORANGE),
          ("Bid-curve steepness", "D−1 bid-curve steepness", ORANGE)]
Bv = []
for key, lab, c in ROWS_B:
    r = F[F.name == key].iloc[0]
    Bv.append(dict(lab=lab, gain=-r.delta_pct, lo=-r.ci_hi, hi=-r.ci_lo, p=r.p, c=c, yrs=r.years))
Bv = pd.DataFrame(Bv)

fig = plt.figure(figsize=(7.1, 6.2))
ax1 = fig.add_axes([0.36, 0.61, 0.5, 0.32]); ax2 = fig.add_axes([0.36, 0.15, 0.5, 0.31])

def style(ax, n):
    ax.set_ylim(n - 0.4, -0.6); ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)

# (a)
y = np.arange(len(A)); style(ax1, len(A))
ax1.hlines(y, A.est - A.half, A.est + A.half, color=BLUE, lw=2, zorder=2)
ax1.scatter(A.est, y, s=36, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3, marker="o")
ax1.set_yticks(y, A.lab)
for i, r in A.iterrows():
    ax1.text(1.03, i, f"p = {r.p:.2f}", va="center", ha="left", fontsize=8.5, color=INK2, transform=ax1.get_yaxis_transform())
ax1.set_xlabel("Own-area price change per GW lost (JPY/kWh)", color=INK)
fig.text(0.005, 0.965, "a  Outages move prices", fontweight="bold", fontsize=10.5, color=INK)
ax1.set_xlim(-0.8, 1.4); ax1.set_xticks([-0.5, 0, 0.5, 1])

# (b)
y = np.arange(len(Bv)); style(ax2, len(Bv))
for i, r in Bv.iterrows():
    mk = "o" if r.c == BLUE else "s"
    ax2.hlines(i, r.lo, r.hi, color=r.c, lw=2, zorder=2)
    ax2.scatter(r.gain, i, s=36, color=r.c, edgecolor="white", linewidth=1.2, zorder=3, marker=mk)
ax2.set_yticks(y, [l + (" (2025–26)" if yr.startswith("2025") else "") for l, yr in zip(Bv.lab, Bv.yrs)])
ax2.axhline(5.5, color=GRID, lw=0.8, zorder=1)
ax2.set_xlabel("Forecast accuracy gain when added (% of MAE)", color=INK)
fig.text(0.005, 0.49, "b  …but adding them does not improve forecasts", fontweight="bold", fontsize=10.5, color=INK)
ax2.set_xlim(-0.8, 1.2); ax2.set_xticks([-0.5, 0, 0.5, 1])
h = [plt.Line2D([], [], color=BLUE, marker="o", lw=2, ms=6, mec="white", label="Added fundamental detail"),
     plt.Line2D([], [], color=ORANGE, marker="s", lw=2, ms=6, mec="white", label="Block already in pipeline (removal test)")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=2, frameon=False, fontsize=8.5)

fig.text(0.005, -0.045, "Intervals: (a) estimate ± 1.96 × SD of 2,000 (nuclear) or 1,000 (thermal) placebo dates;\n"
         "(b) 95% HAC (Newey–West, 7 lags) on daily loss differences, test years 2023–26 unless marked.", fontsize=8, color=INK2)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
pd.concat([A.assign(panel="a"), Bv.drop(columns="c").assign(panel="b")]).to_csv(f"{OUT}_source.csv", index=False, encoding="utf-8-sig")
print("saved", OUT)
