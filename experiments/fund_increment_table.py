# -*- coding: utf-8 -*-
"""论文结果 3 汇总表：基本面 / 结构信息加入预测流程后的增量（2026-12-10）。

每行 = 在某一基线上加入（或去掉）一组信息，与同一环境、同一基线比较。
终值口径：修正层输出 + 滚动偏差修正 + 地板分类（master_table.ld_final_from_split，与 mk_final 相同）；
TF 层的行（结构 token）只比较 TF 输出（同种子平均）。
指标（合并可用测试年，按日损失差）：
  MAE 基线 / 加入后，Δ% = (加入后 − 基线) / 基线（负 = 改善），
  HAC DM（Newey–West 滞后 7）z、p，Δ 的 95% 置信区间（%），
  MDE80：双侧 5%、功效 80% 时可检测的最小 |Δ|（= 2.80 × SE，%）。
  分年：显著改善 / 显著变差（p<0.05）的年份。
Holm 校正：只对“基本面”组（panel A）做。
python fund_increment_table.py  → runs/fund_increment_table.csv + .md"""
import numpy as np, pandas as pd
from scipy.stats import norm

exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import hac_var

ALL = FOLDS                       # 2023–26
LATE = FOLDS[2:]                  # 2025–26

def ld_tf(cfg, seeds=(0, 1, 2), d="out_vst"):
    return lambda fe: np.mean([np.load(f"{d}/{fe}_base_{cfg}_r30_s{s}.npy") for s in seeds], 0)

F = ld_final_from_split
# (panel, 名称, 说明, 实验, 基线 loader, 处理 loader, 年份, 方向) 方向 +1 = 加入，−1 = 去掉（消融，表中仍报“加入该块”的效果）
ROWS = [
 ("A", "Nuclear on/off features", "核电启停：HJKS 预告变化、份额、全国合计、D−1 曲线折算价格（16 列）", "E48", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_nuc"), ALL, 1),
 ("A", "Nuclear re-clearing, monotone", "同上 + D−1 分组曲线重新出清（单调约束）", "E48c", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_nuc2"), ALL, 1),
 ("A", "Unit-level nuclear + thermal", "机组级核电 + 火电停机，按燃料边际成本平移供给（29 列）", "E49", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_unit"), ALL, 1),
 ("A", "Fuel shock x regional fuel mix", "燃料冲击 × 区域电源结构（12 列）", "E51", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_fuelshock"), ALL, 1),
 ("A", "Marginal fuel x fuel price", "边际燃料 × 燃料价（动态，15 列）+ 燃料冲击", "E52", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_margfuel"), LATE, 1),
 ("A", "Daily fuel prices and FX", "燃料日度价格（Brent/HH/LNG/煤）与汇率", "E46", F("yt1x5_dsensq_el_wx48"), F("yt1x5_dsensq_el_fuelx"), LATE, 1),
 ("A", "Imbalance prices", "不平衡电价", "E46", F("yt1x5_dsensq_el_wx48"), F("yt1x5_dsensq_el_imb"), LATE, 1),
 ("A", "D-1 morning TSO actuals", "D−1 0–7 时 TSO 实绩变化（需求、核电、火电、揚水、连系线、风电）", "E47", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_d1m"), LATE, 1),
 ("A", "Storage, PV and thermal capacity", "TSO 实绩推算的蓄电池/光伏/风电/火电能力", "E47", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_structx"), LATE, 1),
 ("A", "Economic indicators", "景気ウォッチャー DI、国债利率", "E47", F("yt1x5_dsensq_wa"), F("yt1x5_dsensq_wa_econ"), LATE, 1),
 ("A", "Half-hourly weather", "30 分天气（按变量定义对齐）", "E46", F("yt1x5_dsensq_el"), F("yt1x5_dsensq_el_wx48"), LATE, 1),
 ("A", "Extra weather variables", "湿度、体感温度、降水、云量", "E46", F("yt1x5_dsensq_el_wx48"), F("yt1x5_dsensq_el_wxx"), LATE, 1),
 ("A", "Snowfall", "降雪（按光伏装机加权）", "E25", F("yt1_delta"), F("yt1_dsnow"), ALL, 1),
 ("B", "Fuel-grouped correction layer", "按燃料结构分两组（对同特征的共享修正层）", "E53", F("yt1x5_dsensq_wa_margfuel"), F("yt1x5_dsensq_wa_mfgfuel"), LATE, 1),
 ("B", "Area-specific correction layer", "九区各自独立（对同特征的共享修正层）", "E53", F("yt1x5_dsensq_wa_margfuel"), F("yt1x5_dsensq_wa_mfgarea"), LATE, 1),
 ("B", "Area + shared mix", "九区模型与共享模型各半（对同特征的共享修正层）", "E53", F("yt1x5_dsensq_wa_margfuel"), F("yt1x5_dsensq_wa_mfgareamix"), LATE, 1),
 ("C", "Fundamental-model block", "区域基本面模型输出（消融：去掉后变差 → 表中为加入效果）", "E26", F("abl_nofund"), F("yt1_dsens"), ALL, -1),
 ("C", "Split-model block", "分断曲线模型（消融）", "E26", F("abl_nosplit"), F("yt1_dsens"), ALL, -1),
 ("C", "Bid-curve block", "入札曲线特征（消融）", "E26", F("abl_nocurve"), F("yt1_dsens"), ALL, -1),
 ("C", "Supply / reserve block", "供给、备用率（消融）", "E26", F("abl_nosup"), F("yt1_dsens"), ALL, -1),
 ("C", "Bid-curve steepness", "D−1 曲线 ±δ 平移的价格敏感度", "E25", F("yt1_delta"), F("yt1_dsens"), ALL, 1),
 ("C", "Residual supply below fuel cost", "D−1 曲线上燃料成本以内的剩余卖量（13 列）", "E32", F("yt1x5_dsensq"), F("yt1x5_dsensqh"), ALL, 1),
 ("C", "Structural curve-shift model (no OCCTO)", "曲线平移结构模型输出（上周实绩代 OCCTO）", "E38", F("yt1x5_dsensq"), F("yt1x5_dsensqno"), ALL, 1),
 ("C", "Structural curve-shift model (OCCTO)", "曲线平移结构模型输出（OCCTO 需求预测）", "E35", F("yt1x5_dsensq"), F("yt1x5_dsensqsc2"), LATE, 1),
 ("D", "Structural tokens in Transformer", "结构模型输出作为 TF 输入（全部 6 组，TF 层）", "E38", ld_tf("yt1"), ld_tf("st_yt1", d="out_st"), ["2024-12-05", "2025-12-05", "2026-12-05"], 1),
 ("D", "Structural price token in Transformer", "只加结构价格 48 维（TF 层）", "E38", ld_tf("yt1"), ld_tf("st_yt1_stp", d="out_st"), LATE, 1),
]


def row(panel, name, zh, xp, fb, ft, years, sign):
    D, MA, MT, per = [], [], [], []
    for fe in years:
        y = B.AP[span(fe)]; a, t = fb(fe), ft(fe)
        ea, et = np.abs(a - y).reshape(len(y), -1).mean(1), np.abs(t - y).reshape(len(y), -1).mean(1)
        d = et - ea; D.append(d); MA.append(ea); MT.append(et)
        se = np.sqrt(hac_var(d) / len(d)); z = d.mean() / se; p = 2 * (1 - norm.cdf(abs(z)))
        per.append((fe[:4], 100 * d.mean() / ea.mean(), p))
    d, ea, et = map(np.concatenate, (D, MA, MT)); m0 = ea.mean()
    se = np.sqrt(hac_var(d) / len(d)); z = d.mean() / se; p = 2 * (1 - norm.cdf(abs(z)))
    pct = lambda v: 100 * v / m0
    return dict(panel=panel, name=name, zh=zh, xp=xp, years=f"{years[0][:4]}–{years[-1][:4]}", n_days=len(d),
                mae_base=ea.mean(), mae_with=et.mean(), delta_pct=pct(d.mean()),
                ci_lo=pct(d.mean() - 1.96 * se), ci_hi=pct(d.mean() + 1.96 * se), z=z, p=p, mde80_pct=pct(2.80 * se),
                yrs_better=",".join(y for y, dp, pp in per if pp < 0.05 and dp < 0),
                yrs_worse=",".join(y for y, dp, pp in per if pp < 0.05 and dp > 0),
                per_year=" ".join(f"{y}:{dp:+.2f}%(p={pp:.3f})" for y, dp, pp in per))


T = pd.DataFrame([row(*r) for r in ROWS])
# Holm（panel A）
A = T.panel == "A"; ps = T.loc[A, "p"].values; o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
for k, i in enumerate(o):
    run = max(run, min(1, (m - k) * ps[i])); adj[i] = run
T["p_holm"] = np.nan; T.loc[A, "p_holm"] = adj
T.to_csv("runs/fund_increment_table.csv", index=False, encoding="utf-8-sig")

TITLE = {"A": "A. 基本面与外部信息加入修正层（基线 = 当时主线；imb/fuelx/wxx 叠加在 30 分天气上，基线为 el_wx48）",
         "B": "B. 按燃料结构 / 区域分组的修正层（基线 = 同特征的共享修正层 margfuel）",
         "C": "C. 对照：来自 D−1 价格与入札曲线的信息（含消融）",
         "D": "D. 结构信息直接输入 Transformer（TF 层，未经修正层）"}
L = ["# 结果 3 汇总表：信息增量（fund_increment_table.py 生成，勿手改）", "",
     "Δ% = (加入后 − 基线)/基线，负 = 改善；CI 与 MDE80 为 Δ 的百分比；HAC DM 滞后 7，按日损失差，合并所列年份。",
     "MDE80 = 功效 80%、双侧 5% 时可检测的最小效应。panel C 消融行已换算为「加入该块」的效果。", ""]
for pnl, g in T.groupby("panel"):
    L += [f"## {TITLE[pnl]}", "", "| 信息 | 实验 | 年份 | MAE 基线 → 加入 | Δ% [95% CI] | p | Holm p | MDE80 | 显著改善 / 变差年 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        hp = "" if np.isnan(r.p_holm) else f"{r.p_holm:.3f}"
        L.append(f"| {r.name}<br>{r.zh} | {r.xp} | {r.years} | {r.mae_base:.4f} → {r.mae_with:.4f} | {r.delta_pct:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | {r.p:.3f} | {hp} | {r.mde80_pct:.2f} | {r.yrs_better or '–'} / {r.yrs_worse or '–'} |")
    L.append("")
open("runs/fund_increment_table.md", "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
