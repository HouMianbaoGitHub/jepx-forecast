# -*- coding: utf-8 -*-
"""E68 グロス・ビディング（GB）停止前后的分段检查（2026-12-10）。只读。
断点 BRK = 2023-10-01（METI 监视报告：旧一般电气事业者 GB 停止；日期待核实）。测试期 2022-12-06〜2026-12-05 分为 前 / 后。
A  曲线构成：出清量、总卖量、总买量、0.01 円卖量，2022/23 与 2023/24 同月对比（10〜3 月）
B  事前陡峭度 tw2（D−1 曲线在 TF 预测价处 ±2 GW 的价格变动）的分布：前 / 后
C  结果 1：最终流程（TAG）误差 vs tw2 —— 各段内五分位 MAE、最陡/最平之比、Spearman；事后陡峭度 W 在价格五分位内的陡/平之比
D  修正层中曲线信息的价值：陡峭度特征（yt1_delta → yt1_dsens）、曲线块（abl_nocurve → yt1_dsens），各段 ΔMAE% 与 HAC DM
python regime_gb.py [TAG] → runs/regime_gb.md"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
TAG = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq_wa_p3"
BRK = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2023-10-01"); dates = pd.DatetimeIndex(B.dates)
L = [f"# 制度断点前后的分段检查（regime_gb.py 生成，勿手改；最终流程 {TAG}；断点 {BRK.date()}）", "",
     f"前 = 2022-12-06〜{(BRK - pd.Timedelta(days=1)).date()}，后 = {BRK.date()}〜2026-12-05（测试期内）。", ""]
tbl = lambda d: d.to_markdown(floatfmt=".3f")

# ---------- A 曲线构成
C = pd.read_csv("data/jepx_bidcurves_features.csv.gz", parse_dates=["date"])
C["ym"] = C.date.dt.to_period("M")
m = C.groupby("ym")[["q_clear", "sell_tot", "buy_tot", "sell_001"]].mean() / 1000
rows = []
for k in range(8):
    pb = pd.Period(BRK, "M") + k; pa = pb - 12
    if pb not in m.index or pa not in m.index: continue
    a, b = m.loc[pa], m.loc[pb]
    rows.append({"月": str(pb), **{f"{c} 前": a[c] for c in m.columns}, **{f"{c} 后": b[c] for c in m.columns},
                 **{f"{c} 变化%": 100 * (b[c] / a[c] - 1) for c in m.columns}})
TA = pd.DataFrame(rows).set_index("月")
L += ["## A 曲线构成（GW，日内 48 时段平均；断点后各月对一年前同月的变化）", "",
      tbl(TA[[c for c in TA.columns if "变化" in c]]), "",
      f"出清量同比平均 {TA['q_clear 变化%'].mean():+.1f}%，总卖量 {TA['sell_tot 变化%'].mean():+.1f}%，"
      f"总买量 {TA['buy_tot 变化%'].mean():+.1f}%，0.01 円卖量 {TA['sell_001 变化%'].mean():+.1f}%。", ""]

# ---------- 误差与陡峭度
f = ld_final_from_split(TAG)
cf = np.load("data/curve_feats_yt1x5.npz"); CFC = list(cf["cols"]); TW = cf["F"][..., CFC.index("tup2")] + cf["F"][..., CFC.index("tdn2")]
z = np.load("data/curve_sens.npz"); DEL = list(z["deltas"]); cpos = {pd.Timestamp(str(d)): k for k, d in enumerate(z["dates"])}
Pu2, Pm2 = (z["Pd"][:, :, DEL.index(v)] for v in (2000.0, -2000.0))
A, S = [], []
for fe in FOLDS:
    sp = span(fe); Y = B.AP[sp]; e = f(fe) - Y; per = np.where(dates[sp] < BRK, "前", "后")
    A.append(pd.DataFrame({"per": np.repeat(per, 9 * 48), "tw2": TW[sp].ravel(), "abs": np.abs(e).ravel()}))
    k = np.array([cpos.get(dates[i], -1) for i in sp]); ok = k >= 0
    S.append(pd.DataFrame({"per": np.repeat(per[ok], 48), "W": (Pu2[k] - Pm2[k])[ok].ravel(), "sp": B.SP[sp][ok].ravel(),
                           "abs": np.abs(e).mean(1)[ok].ravel()}))
A = pd.concat(A, ignore_index=True); A = A[np.isfinite(A.tw2)]; S = pd.concat(S, ignore_index=True); S = S[np.isfinite(S.W)]

# ---------- B tw2 分布
TB = A.groupby("per").tw2.describe(percentiles=[.1, .25, .5, .75, .9])[["count", "10%", "25%", "50%", "75%", "90%"]].loc[["前", "后"]]
L += ["## B 事前陡峭度 tw2 的分布（円/kWh，区域×时段）", "", tbl(TB), ""]

# ---------- C 结果 1 分段
rows = []
for p, d in A.groupby("per"):
    d = d.copy(); d["q"] = pd.qcut(d.tw2.rank(method="first"), 5, labels=["Q1 最平", "Q2", "Q3", "Q4", "Q5 最陡"])
    g = d.groupby("q", observed=True)
    rows.append(pd.Series({**{f"MAE {q}": v for q, v in g["abs"].mean().items()}, "最陡/最平": g["abs"].mean().iloc[-1] / g["abs"].mean().iloc[0],
                           "Spearman": spearmanr(d["abs"], d.tw2).statistic, "n": len(d)}, name=p))
TC = pd.DataFrame(rows).loc[["前", "后"]]
# 同一组切点（全期五分位）
cut = np.quantile(A.tw2, [.2, .4, .6, .8]); A["qa"] = np.digitize(A.tw2, cut)
TC2 = A.groupby(["per", "qa"])["abs"].mean().unstack().loc[["前", "后"]]; TC2.columns = [f"全期切点 Q{i + 1}" for i in TC2.columns]
TC2["share 前/后 in Q5"] = A.groupby("per").qa.apply(lambda s: (s == 4).mean()).loc[["前", "后"]]
rows = []
for p, d in S.groupby("per"):
    d = d.copy(); d["pq"] = pd.qcut(d.sp, 5, labels=False)
    d["wt"] = d.groupby("pq").W.transform(lambda w: pd.qcut(w.rank(method="first"), 3, labels=False))
    r = d.groupby(["pq", "wt"])["abs"].mean().unstack()
    rows.append(pd.Series({f"P{i + 1} 陡/平": r.loc[i, 2] / r.loc[i, 0] for i in range(5)}, name=p))
TC3 = pd.DataFrame(rows).loc[["前", "后"]]
L += ["## C 结果 1 分段", "", "C1 各段内 tw2 五分位（区域×时段）的 MAE：", "", tbl(TC), "",
      "C2 全期同一组切点的 MAE（及落入最陡档的比例）：", "", tbl(TC2), "",
      "C3 事后陡峭度 W（目标日真实曲线 ±2 GW）在系统价五分位内三等分，陡/平 MAE 之比：", "", tbl(TC3), ""]

# ---------- D 修正层中曲线信息的价值
def dm_sub(a, b, Y, mask):
    d = (np.abs(b - Y) - np.abs(a - Y)).reshape(len(Y), -1).mean(1)[mask]          # 处理 − 基线（日损失差）
    from dm_hac import dm_from_diff
    zz, p = dm_from_diff(d)[:2]
    return 100 * d.mean() / np.abs(a - Y).reshape(len(Y), -1).mean(1)[mask].mean(), zz, p
rows = []
for nm, base, trt in [("陡峭度特征（加入）", "yt1_delta", "yt1_dsens"), ("曲线块（加入）", "abl_nocurve", "yt1_dsens"),
                      ("最终流程 vs 去曲线块（参照）", "abl_nocurve", TAG)][:2]:
    fa, fb = ld_final_from_split(base), ld_final_from_split(trt)
    for p in ["前", "后"]:
        DA, DB, DY = [], [], []
        for fe in FOLDS:
            sp = span(fe); msk = (dates[sp] < BRK) if p == "前" else (dates[sp] >= BRK)
            if msk.sum() == 0: continue
            DA.append(fa(fe)[msk]); DB.append(fb(fe)[msk]); DY.append(B.AP[sp][msk])
        a, b, Y = np.concatenate(DA), np.concatenate(DB), np.concatenate(DY)
        dp, zz, pp = dm_sub(a, b, Y, np.ones(len(Y), bool))
        rows.append({"信息": nm, "段": p, "天数": len(Y), "MAE 基线": np.abs(a - Y).mean(), "MAE 加入后": np.abs(b - Y).mean(), "Δ%": dp, "z": zz, "p": pp})
TD = pd.DataFrame(rows).set_index(["信息", "段"])
L += ["## D 修正层中曲线信息的价值（终值口径：含偏差修正、地板；HAC DM，滞后 7；负 Δ = 改善）", "", tbl(TD), ""]
open("runs/regime_gb.md" if BRK == pd.Timestamp("2023-10-01") else f"runs/regime_{BRK.date()}.md", "w", encoding="utf-8").write("\n".join(L))
print("saved")
