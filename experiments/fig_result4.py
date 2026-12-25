# -*- coding: utf-8 -*-
"""论文结果 4 核心图（2026-12-10）：上限可以事前识别。数据：results4.py 输出。
a 事前陡峭度五分位的 90% 区间宽度（柱上为实际覆盖率）；b 超越 20 / 30 円 概率的可靠性图；c 按事前风险（当日平均 90% 区间宽度）十分位的日 MAE
python fig_result4.py [TAG] → ../../paper/figures/fig4_exante.{png,pdf}"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq_wa_p3"
R = lambda k, **kw: pd.read_csv(f"runs/results4_{TAG}_{k}.csv", **kw)
OUT = os.path.join("..", "..", "paper", "figures", "fig4_exante")
SEQ5 = ["#b6d5f8", "#6aabf1", "#257de0", "#1b64be", "#0e3d7e"]
SEQ10 = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BLUE, ORANGE = "#257de0", "#f47230"; INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "Arial", "font.size": 9.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
def clean(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)

a = R("4a", index_col=0); a = a.drop(index="全部"); b = R("4b"); by = R("4bY"); c = R("4c", index_col=0)
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.1, 3.3), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1, 1.1]))

x = np.arange(len(a))
ax1.bar(x, a["90%宽"], 0.62, color=SEQ5, zorder=2)
for i, (w, cv) in enumerate(zip(a["90%宽"], a["90%覆盖"])):
    ax1.text(i, w + 0.2, f"{100 * cv:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
ax1.set_xticks(x, [f"Q{i+1}" for i in x]); ax1.set_ylim(0, 14); clean(ax1)
ax1.set_xlabel("Ex-ante steepness quintile", color=INK); ax1.set_ylabel("Width of 90% interval (JPY/kWh)", color=INK)
ax1.set_title("a  Intervals\n    widen", loc="left", fontweight="bold", fontsize=10.5, color=INK)
ax1.text(-0.4, 13.3, "labels: share of prices inside", fontsize=8, color=INK2)

ax2.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
for th, col, mk in [(20, BLUE, "o"), (30, ORANGE, "s")]:
    r = b[b["阈值"] == th]; bss = by[(by["阈值"] == th) & (by.year == "2023–26")].BSS.iloc[0]
    ax2.plot(r["预测概率均值"], r["实际频率"], color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, zorder=3,
             label=f"≥ {th}  (BSS {bss:.2f})")
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); clean(ax2, "both")
ax2.set_xlabel("Forecast probability", color=INK); ax2.set_ylabel("Observed frequency", color=INK)
ax2.legend(frameon=False, fontsize=8, loc="lower right", borderaxespad=0.1, handlelength=1.2, title="Threshold (JPY/kWh)", title_fontsize=8, alignment="left")
ax2.set_title("b  Reliable spike\n    probabilities", loc="left", fontweight="bold", fontsize=10.5, color=INK)

x = np.arange(len(c))
ax3.bar(x, c["日MAE"], 0.7, color=SEQ10, zorder=2)
for i in (0, len(c) - 1):
    ax3.text(i, c["日MAE"].iloc[i] + 0.05, f"{c['日MAE'].iloc[i]:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax3.set_xticks(x, [str(i + 1) for i in x]); ax3.set_ylim(0, 3.2); clean(ax3)
ax3.set_xlabel("Ex-ante risk decile of the day", color=INK); ax3.set_ylabel("Daily MAE (JPY/kWh)", color=INK)
ax3.set_title("c  Bad days known\n    ex ante", loc="left", fontweight="bold", fontsize=10.5, color=INK)
fig.text(0.0, -0.1, "Test years 2023–26, nine areas × 48 half-hours. a, quintiles of D−1 curve steepness at the forecast price.\n"
         "c, days ranked by their mean predicted 90% interval width.", fontsize=8, color=INK2)
for ext in ("png", "pdf"): fig.savefig(f"{OUT}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
pd.concat([a.reset_index().assign(panel="a"), b.assign(panel="b"), c.reset_index().assign(panel="c")]).to_csv(f"{OUT}_source.csv", index=False, encoding="utf-8-sig")
print("saved", OUT)
