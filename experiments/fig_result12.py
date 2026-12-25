# -*- coding: utf-8 -*-
"""论文结果 1、2 核心图（2026-12-10）。数据：results12.py / results2_edge.py 的输出（runs/results12_{TAG}_*.csv）。
图 1：误差随报价曲线陡峭度上升  a 价格五分位内 平/中/陡 三等分的 MAE；b 事前陡峭度 tw2 五分位的 MAE
图 2：分断扩散使区域形状成为主要误差  a 分年水平 / 形状误差（+ 联络线调和后的形状）；b 每时段平均价格区数
python fig_result12.py [TAG] → ../../paper/figures/fig1_steepness.{png,pdf}, fig2_splitting.{png,pdf}"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq_wa_p3"
R = lambda k: pd.read_csv(f"runs/results12_{TAG}_{k}.csv")
FIG = os.path.join("..", "..", "paper", "figures")
SEQ3 = ["#84b9f3", "#257de0", "#0e3d7e"]                        # 参考调色板蓝色色阶 250/450/700（平→陡）
SEQ5 = ["#b6d5f8", "#6aabf1", "#257de0", "#1b64be", "#0e3d7e"]  # 150/300/450/550/700
BLUE, ORANGE, NEUTRAL = "#257de0", "#f47230", "#7a7a7a"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "Arial", "font.size": 9.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})

def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)

def save(fig, name, src):
    for ext in ("png", "pdf"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=600, bbox_inches="tight", facecolor="white")
    src.to_csv(os.path.join(FIG, f"{name}_source.csv"), index=False, encoding="utf-8-sig"); print("saved", name)

# ================= 图 1
b = R("1b"); c = R("1c"); d = R("1d")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.5), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.15))
x = np.arange(len(b)); w = 0.26
for j, (col, lab) in enumerate([("MAE_平", "Flattest third"), ("MAE_中", "Middle third"), ("MAE_陡", "Steepest third")]):
    ax1.bar(x + (j - 1) * (w + 0.02), b[col], w, color=SEQ3[j], label=lab, zorder=2)
ax1.set_xticks(x, [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(b["min"], b["max"])])
ax1.set_xlabel("System price quintile (JPY/kWh)", color=INK); ax1.set_ylabel("MAE of area prices (JPY/kWh)", color=INK)
for i, r in b.iterrows():
    ax1.text(i + (w + 0.02), r["MAE_陡"] + 0.06, f"×{r['陡/平']:.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
ax1.legend(frameon=False, fontsize=8.5, loc="upper left", title="Ex-post curve steepness within quintile", title_fontsize=8.5, alignment="left")
ax1.set_ylim(0, 3.9); clean(ax1)
ax1.set_title("a  Steeper curves, larger errors\n    at every price level", loc="left", fontweight="bold", fontsize=10.5, color=INK)

x = np.arange(len(c))
ax2.bar(x, c["MAE"], 0.62, color=SEQ5, zorder=2)
for i, r in c.iterrows():
    ax2.text(i, r["MAE"] + 0.05, f"{r['MAE']:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax2.set_xticks(x, [f"Q{i+1}\n{m:.1f}" for i, m in enumerate(c["tw2中位"])])
ax2.set_xlabel("Ex-ante steepness quintile\n(median Δprice for ±2 GW, JPY/kWh)", color=INK)
ax2.set_ylim(0, 3.9); clean(ax2)
ax2.set_title("b  Known the day\n    before", loc="left", fontweight="bold", fontsize=10.5, color=INK)
fig.text(0.0, -0.13, f"Test years 2023–26. Equivalent bid-quantity error (|level error| ÷ curve slope):\nmedian "
         f"{', '.join(f'{int(y)} {v:.2f}' for y, v in zip(d['year'], d['等效量误差GW中位']))} GW.", fontsize=8, color=INK2)
save(fig, "fig1_steepness", pd.concat([b.assign(panel="a"), c.assign(panel="b")]))

# ================= 图 2
a = R("2a"); a = a[a.year.astype(str).str.fullmatch(r"\d{4}")].copy(); a["year"] = a.year.astype(int)
e = R("2e"); ee = e[e.version == "final+edge"].set_index("year")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.4), gridspec_kw=dict(width_ratios=[1.4, 1], wspace=0.32))
yr = a.year.values
ax1.plot(yr, a["水平误差"], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2, zorder=3)
ax1.plot(yr, a["形状误差"], color=ORANGE, lw=2, marker="s", ms=6, mec="white", mew=1.2, zorder=3)
ax1.plot(yr, ee.loc[yr, "shape"], color=ORANGE, lw=1.4, ls=(0, (3, 2)), marker="s", ms=5, mfc="white", mec=ORANGE, zorder=3)
ax1.text(yr[-1] + 0.08, a["水平误差"].iloc[-1], "National level", color=INK, va="center", fontsize=8.5)
ax1.text(yr[-1] + 0.08, a["形状误差"].iloc[-1], "Zonal shape", color=INK, va="center", fontsize=8.5)
ax1.set_xticks(yr, [str(y) for y in yr]); ax1.set_xlim(yr[0] - 0.3, yr[-1] + 0.9); ax1.set_ylim(0, 2.6); ax1.set_yticks(np.arange(0, 2.01, 0.5))
ax1.set_ylabel("MAE component (JPY/kWh)", color=INK); ax1.set_xlabel("Test year", color=INK); clean(ax1)
for i, r in a.iterrows():
    ax1.text(r.year, 0.12, f"{r['形状误差'] / r['水平误差']:.2f}", ha="center", fontsize=8, color=INK2)
ax1.text(yr[0] - 0.28, 0.3, "shape ÷ level", fontsize=8, color=INK2)
h = [plt.Line2D([], [], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="National level error"),
     plt.Line2D([], [], color=ORANGE, lw=2, marker="s", ms=5, mec="white", label="Zonal shape error"),
     plt.Line2D([], [], color=ORANGE, lw=1.4, ls=(0, (3, 2)), marker="s", ms=4.5, mfc="white", label="Shape error, + interconnector model")]
ax1.legend(handles=h, frameon=False, fontsize=8, loc="upper left", ncol=1)
ax1.set_title("a  Shape overtakes level as splitting spreads", loc="left", fontweight="bold", fontsize=10.5, color=INK)

ax2.bar(yr, a["平均分组数"], 0.6, color=NEUTRAL, zorder=2)
for i, r in a.iterrows():
    ax2.text(r.year, r["平均分组数"] + 0.06, f"{r['平均分组数']:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax2.text(r.year, 0.12, f"{100 * r['全国同价时段']:.0f}%", ha="center", va="bottom", fontsize=8, color="white")
ax2.set_xticks(yr, [str(y) for y in yr]); ax2.set_ylim(0, 4.2); clean(ax2)
ax2.set_ylabel("Price zones per half-hour (mean)", color=INK); ax2.set_xlabel("Test year", color=INK)
ax2.set_title("b  Market splitting spreads", loc="left", fontweight="bold", fontsize=10.5, color=INK)
fig.text(0.0, -0.12, "Level = error of the nine-area mean; shape = error of each area's deviation from that mean.\n"
         "Percentages in b: half-hours with a single national price. Interconnector model tuned on 2023–24; 2025–26 out of sample.",
         fontsize=8, color=INK2)
save(fig, "fig2_splitting", a.merge(ee[["shape", "MAE", "dm_p"]].add_prefix("edge_"), left_on="year", right_index=True))
