# -*- coding: utf-8 -*-
"""论文「验证」一节的验证表（2026-12-10）。只读：不重写任何数据文件。
本脚本重算：V1 由阶梯入札曲线复现 JEPX 系统价；V2 天气时点（目标日天气：提前 24 h vs 48 h 预报，TF 层）。
其余各项的数字取自所列脚本的运行结果（实验日志 E 编号）；会重写数据文件的脚本（mk_nuc_feats / mk_unit_timeline）不在此重跑，定稿前统一重跑。
python validation.py → runs/validation_table.md / .csv"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])

# ---------- V1 曲线出清复现
z = np.load("data/curve_sens.npz"); DEL = list(z["deltas"]); P0 = z["Pd"][:, :, DEL.index(0)]
cd = pd.to_datetime(z["dates"].astype(str)); idx = np.array([pos.get(d, -1) for d in cd]); ok = idx >= 0
d0 = P0[ok] - B.SP[idx[ok]]; m = np.isfinite(d0)
v1 = dict(mae=np.abs(d0[m]).mean(), exact=np.mean(np.abs(d0[m]) < 0.011), p99=np.quantile(np.abs(d0[m]), 0.99), n=int(m.sum()),
          start=str(cd[ok][0].date()), end=str(cd[ok][-1].date()))

# ---------- V2 天气时点（TF 层，5 种子平均）
V2 = []
for fe in FOLDS:
    t = span(fe); Y = B.AP[t]
    a = np.mean([np.load(f"out_vst/{fe}_base_yt1_r30_s{s}.npy") for s in range(5)], 0)
    b = np.mean([np.load(f"out_d2/{fe}_base_yt1_r30_s{s}.npy") for s in range(5)], 0)
    zz, p, _ = dm(a, b, Y); V2.append((fe[:4], np.abs(a - Y).mean(), np.abs(b - Y).mean(), p))
A = np.mean([r[1] for r in V2]); Bm = np.mean([r[2] for r in V2])
v2 = "；".join(f"{y} {x:.3f}→{w:.3f}（{100 * (w / x - 1):+.1f}%）" for y, x, w, _ in V2)

# ---------- V2b 天气时点（修正层 yt1x5_dsensq_wa + 偏差修正 + 地板；day2 = TF 与修正层目标日天气都换成提前 48 h）
F1, F2 = ld_final_from_split("yt1x5_dsensq_wa"), ld_final_from_split("yt1x5_dsensq_wa_d2")
V2b, E1, E2 = [], [], []
for fe in FOLDS:
    t = span(fe); Y = B.AP[t]; a, b = F1(fe), F2(fe)
    zz, p, _ = dm(a, b, Y); V2b.append((fe[:4], np.abs(a - Y).mean(), np.abs(b - Y).mean(), p))
    E1.append(np.abs(a - Y).ravel()); E2.append(np.abs(b - Y).ravel())
A2, B2 = np.concatenate(E1).mean(), np.concatenate(E2).mean()
from dm_hac import dm_from_diff
DD = np.concatenate([(np.abs(F2(fe) - B.AP[span(fe)]) - np.abs(F1(fe) - B.AP[span(fe)])).reshape(len(span(fe)), -1).mean(1) for fe in FOLDS])
Z2, P2 = dm_from_diff(DD)[:2]
v2b = "；".join(f"{y} {x:.3f}→{w:.3f}（{100 * (w / x - 1):+.1f}%，p={pp:.2f}）" for y, x, w, pp in V2b)

ROWS = [
 ("信息集", "目标日天气预报的发布时点", "回测用 Open-Meteo previous_day1（提前 24 h）；D−1 08:30 实际可得的提前量约 16–40 h",
  "提前 48 h 预报（previous_day2，一定可得）", "MAE：TF 层（5 种子）与修正层终值（含偏差修正、地板），HAC DM",
  f"TF 层：{v2}；四年 {A:.3f}→{Bm:.3f}（{100 * (Bm / A - 1):+.1f}%）。修正层（含偏差修正、地板）：{v2b}；四年 {A2:.3f}→{B2:.3f}（{100 * (B2 / A2 - 1):+.1f}%，HAC DM p={P2:.3f}）",
  "validation.py；E54", "已重算"),
 ("信息集", "天气来源", "Open-Meteo best_match 前一日预报", "JMA MSM（同一模型）", "逐点一致性",
  "除北海道外与 MSM 完全一致", "E24", "日志"),
 ("市场数据", "由阶梯入札曲线复现出清", "JEPX 公开的 30 分阶梯式汇总买卖曲线，求交点", "JEPX 公布的系统价", "|交点价 − 系统价|",
  f"平均 {v1['mae']:.3f} 円/kWh；完全一致 {100 * v1['exact']:.0f}%；99% 分位 {v1['p99']:.2f}（{v1['start']}〜{v1['end']}，{v1['n']:,} 时段）", "validation.py；E25", "已重算"),
 ("市场数据", "分组曲线重新出清（核电变化的价格换算）", "D−1 价区分组买卖曲线复算出清", "实际区域价", "MAE / 相关",
  "MAE 0.161 円/kWh，相关 0.999", "mk_nuc_feats.py；E48c", "日志"),
 ("机组数据", "核电机组可用容量时间线", "HJKS 停机事件构建的机组 × 日可用容量（按区合计）", "TSO 区域核电发电实绩", "日相关 / 平均绝对差",
  "各区日相关 0.979–0.999；关西平均绝对差 0.125 GW", "mk_unit_timeline.py；E48d", "日志"),
 ("天气数据", "30 分天气对齐", "按 Open-Meteo 变量定义对齐后插值到 30 分", "九州 / 东京 TSO 30 分光伏出力", "相关",
  "0.855/0.868（阶梯）→ 0.922/0.943（对齐后）", "mk_wx48.py；E46", "日志"),
 ("需求数据", "OCCTO 逐时段需求预测的代理（仅用于结构模型补充）", "翌々日峰 / 谷预测 × 上周同日形状", "OCCTO 真实逐时段预测（重叠期）", "MAPE / 日变化相关",
  "水平 MAPE 2.0%；日变化相关 0.94", "occto_proxy.py；E35", "日志"),
 ("方法", "预测流程的国际可比性", "同一通用流程（TF + XGB 修正层 + LEAR 等权）在 Lago 等 (2021) 公开基准五市场上重跑", "论文 DNN / LEAR 集成", "rMAE（周朴素）",
  "rMAE 定义复算与论文一致（0.404/0.442/0.575/0.533/0.378 vs 0.403/0.439/0.573/0.533/0.377）；五市场平均 0.478 vs 论文 LEAR 0.489 / DNN 0.466；我们复现的 LEAR 比论文差约 4%",
  "epf_eval.py；E55、E58", "已重算"),
 ("方法", "事件研究的零分布", "同区随机非事件日期（核电 2000 次、火电 1000 次）", "—", "安慰剂 SD、p 值", "见图 3 与 SI Note 5", "nuc_event_study.py / thermal_event_study.py", "已重算"),
]
T = pd.DataFrame(ROWS, columns=["类别", "验证对象", "我们的数据或方法", "外部基准", "指标", "结果", "来源", "状态"])
T.to_csv("runs/validation_table.csv", index=False, encoding="utf-8-sig")
NG = ["- 参与者的报价决策（买方报价量）没有真值：只能用汇总曲线推断，等效报价量误差（约 1 GW）是近似下限，不是可观测量。",
      "- 事前陡峭度是代理量：在 D−1 曲线上于预测价格处测得，目标日曲线未知。",
      "- 机组可用容量来自事后全量 HJKS 记录：回测中「D−1 已知」的部分按估计的公告时刻（published_est_jst）截取，公告时刻本身与之后的修订都无法完全复原。",
      "- 软件版本：同一配置 xgboost 3.2 与 3.4 在 2023 年相差约 1.2%；论文所有数字须在同一环境下重算（定稿前）。"]
L = ["# 验证表（validation.py 生成，勿手改）", "", "状态：已重算 = 本脚本或只读评价脚本本次重算；日志 = 取自实验日志，定稿前统一重跑；部分 = 尚有待补。", "",
     T.to_markdown(index=False), "", "## 没有真值的部分", ""] + NG + [""]
open("runs/validation_table.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
