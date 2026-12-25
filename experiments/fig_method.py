# -*- coding: utf-8 -*-
"""方法示意图：日 token Transformer（TF 族等权）→ XGBoost 残差修正层 → 滚动偏差修正 → 地板价分类。
数字与代码一致：run_xp_tf.py（LOOK=28，d=64，2 层，4 头，asinh），e60_members.py（6 个 TF 变体等权），
struct/stack_split_q.py（reg:absoluteerror，--winavg 180,365,730，分位数 0.05–0.95，超越 20/30），mk_final.py（bias：7 天、区域×3 h、×0.5），
capfloor.py（P_floor ≥ 0.5 → 0.01）。python fig_method.py → paper/figures/fig0_pipeline.{png,pdf}"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join("..", "..", "paper", "figures", "fig0_pipeline")
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GREY, LGREY, LBLUE = "#191919", "#666666", "#7a7a7a", "#efefef", "#dcebfb"
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none"})

fig = plt.figure(figsize=(7.1, 5.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 80); ax.axis("off")

def box(x, y, w, h, text, fc="white", ec=INK2, lw=0.8, fs=8.5, color=INK, weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 1.2
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, fontweight=weight, linespacing=1.35)

def arrow(p, q, color=INK2, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, shrinkA=0, shrinkB=0))

# ---------- 信息时间轴
Y0 = 76
ax.fill_between([3, 62], Y0 - 0.6, Y0 + 0.6, color=LBLUE, lw=0)
ax.plot([3, 97], [Y0, Y0], color=GREY, lw=0.8)
for x, lab, hot in [(4, "D−28", False), (62, "D−1, 08:30\nauction gate closure", True), (93, "D\ndelivery day", False)]:
    ax.plot([x, x], [Y0 - 0.9, Y0 + 0.9], color=INK if hot else GREY, lw=1.6 if hot else 0.8)
    ax.text(x, Y0 + 1.6, lab, ha="center", va="bottom", fontsize=8, color=INK if hot else INK2, fontweight="bold" if hot else "normal")
ax.text(32.5, Y0 - 1.6, "all inputs are known before gate closure", ha="center", va="top", fontsize=8, color=INK2, style="italic")

# ---------- a  Transformer
ax.text(1, 68.5, "a  Stage 1: day-token Transformer (one model shared by the nine areas)", fontsize=10.5, fontweight="bold", color=INK, va="center")
YB = 52.5; H = 13; YC = YB + H / 2
for x, l in zip([3, 7, 11, 19, 23], ["D−28", "", "", "D−2", "D−1"]):
    box(x, YC - 3.25, 3.4, 6.5, "", fc=LGREY, ec=GREY)
    ax.text(x + 1.7, YC - 4.4, l, ha="center", va="top", fontsize=7.5, color=INK2)
ax.text(16.7, YC, "···", ha="center", va="center", fontsize=11, color=INK2)
box(28.5, YC - 3.25, 3.4, 6.5, "", fc=LBLUE, ec=BLUE, lw=1.1)
ax.text(30.2, YC - 4.4, "D", ha="center", va="top", fontsize=7.5, color=BLUE, fontweight="bold")
ax.text(1.5, 50.0, "Past-day token (per area): area price ×48,\nsystem price ×48, volume ×48, weather ×96, calendar",
        fontsize=8, color=INK, va="top", linespacing=1.3)
ax.text(1.5, 44.2, "Target-day token: weather forecast, calendar; prices masked", fontsize=8, color=BLUE, va="top")
arrow((33, YC), (37, YC))
box(37, YB, 20, H, "Transformer encoder\n2 layers · 4 heads · d = 64\n+ area embedding\n+ position embedding")
arrow((57, YC), (60.5, YC))
box(60.5, YB, 16, H, "Read out token D\n→ 48 half-hourly\nprices\n(asinh-scaled target)")
arrow((76.5, YC), (80, YC))
box(80, YB, 19, H, "Equal-weight mean\nof 6 architecture\nvariants × 3–5 seeds;\nrefit every 30 days", fc=LBLUE, ec=BLUE, lw=1.1)
ax.text(89.5, YB - 1.2, "Transformer forecast ŷ$^{TF}$", ha="center", va="top", fontsize=8.5, color=BLUE, fontweight="bold")

# ---------- b  修正层
ax.text(1, 38.5, "b  Stage 2: gradient-boosted correction of the Transformer error, then post-processing", fontsize=10.5, fontweight="bold", color=INK, va="center")
feats = [("ŷ$^{TF}$ and Transformer quantiles", LGREY, GREY),
         ("D−1 bid curves: price change for ±1, ±2 GW at ŷ$^{TF}$", LBLUE, BLUE),
         ("Market-splitting model: split probability, zonal price", LBLUE, BLUE),
         ("Zonal fundamental model (ex-ante supply–demand)", LBLUE, BLUE),
         ("Reserve margin, outages, daily changes, calendar", LGREY, GREY)]
for i, (t, fc, ec) in enumerate(feats):
    y = 29.5 - i * 5.6
    box(1, y, 40.5, 4.6, t, fc=fc, ec=ec, fs=8, ha="left")
    ax.plot([41.5, 43.5], [y + 2.3, y + 2.3], color=INK2, lw=0.8)
YM = 29.5 - 2 * 5.6 + 2.3
ax.plot([43.5, 43.5], [29.5 - 4 * 5.6 + 2.3, 29.5 + 2.3], color=INK2, lw=0.8)
arrow((43.5, YM), (46, YM))
box(46, YM - 11, 22, 22, "XGBoost on the residual\nr = y − ŷ$^{TF}$\n\nrow = area × half-hour\nL1 loss\nfull history + 180-, 365-,\n730-day windows, averaged;\nrefit every 30 days",
    ec=BLUE, lw=1.2, fs=8)
arrow((68, YM), (70.5, YM))
box(70.5, YM - 7, 14, 14, "Rolling bias\ncorrection:\n7-day median\nper area × 3 h,\n× 0.5", fs=8)
arrow((84.5, YM), (86, YM))
box(86, YM - 7, 14, 14, "Floor classifier:\nP(floor) ≥ 0.5\n→ 0.01 JPY/kWh", fs=8)
ax.text(93, YM - 8.2, "point forecast", ha="center", va="top", fontsize=8.5, color=INK, fontweight="bold")
ax.text(57, YM - 12.2, "point: ŷ$^{TF}$ + r̂;  also quantiles 5–95 %\n(pinball loss) and P(y ≥ 20), P(y ≥ 30 JPY/kWh)",
        ha="center", va="top", fontsize=8, color=INK2, linespacing=1.3)
# ŷ_TF 从 a 进入 b
ax.plot([89.5, 89.5, 57], [YB - 4.6, 34.5, 34.5], color=BLUE, lw=1.0)
arrow((57, 34.5), (57, YM + 11), color=BLUE)
ax.text(58, 35.2, "ŷ$^{TF}$", fontsize=8.5, color=BLUE, va="bottom")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
print("saved", OUT)
