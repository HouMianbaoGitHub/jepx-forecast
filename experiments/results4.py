# -*- coding: utf-8 -*-
"""论文结果 4：上限可以事前识别（2026-12-10）。最终流程 TAG（默认 E60 P3）的分位数层 _Q 与超越概率 _P（修正层原始输出）。
4a 事前陡峭度 tw2 五分位：点预测 MAE（bias+floor 终值）、90%/80% 区间宽度与覆盖率、pinball
4b 超越 20 / 30 円：Brier、BSS（气候基准 = 该测试年正例率）、可靠性表；分年 BSS
4c 日层面的事前风险分数（当日平均 90% 区间宽度；另：当日平均 tw2）对当日实际 MAE 的排序：Spearman、十分位、最高风险 20% 日子的误差占比
python results4.py [TAG] → runs/results4_{TAG}.md 与 _4a/_4b/_4bY/_4c.csv"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
TAG = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq_wa_p3"
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]); TH = [20, 30]
cf = np.load("data/curve_feats_yt1x5.npz"); CFC = list(cf["cols"]); TW = cf["F"][..., CFC.index("tup2")] + cf["F"][..., CFC.index("tdn2")]
fin = ld_final_from_split(TAG); rows, days = [], []
for fe in FOLDS:
    t = span(fe); n = len(t); Y = B.AP[t]
    Q = np.load(f"out_split/stack_{fe}_{TAG}_Q.npy").reshape(n, 9, 48, len(QS)); Pp = np.load(f"out_split/stack_{fe}_{TAG}_P.npy").reshape(n, 9, 48, len(TH))
    Q = np.sort(Q, -1); P = fin(fe)
    rows.append(pd.DataFrame({"year": int(fe[:4]), "y": Y.ravel(), "pt": P.ravel(), "tw2": TW[t].ravel(),
                              **{f"q{q:g}": Q[..., k].ravel() for k, q in enumerate(QS)}, **{f"p{th}": Pp[..., j].ravel() for j, th in enumerate(TH)}}))
    days.append(pd.DataFrame({"year": int(fe[:4]), "date": B.dates[t], "mae": np.abs(P - Y).mean((1, 2)),
                              "w90": (Q[..., 6] - Q[..., 0]).mean((1, 2)), "tw2": np.nanmean(TW[t], (1, 2))}))
d = pd.concat(rows, ignore_index=True); d = d[np.isfinite(d.y)]; D = pd.concat(days, ignore_index=True)
L = [f"# 结果 4：上限可以事前识别（results4.py，最终流程 {TAG}，勿手改）", "", "测试年 2023–26；分位数与超越概率为修正层原始输出，点预测为 bias + floor 终值。", ""]

def summ(g):
    pin = [np.mean(np.maximum(q * (g.y - g[f"q{q:g}"]), (q - 1) * (g.y - g[f"q{q:g}"]))) for q in QS]
    return pd.Series({"n": len(g), "MAE": np.abs(g.y - g.pt).mean(), "90%宽": (g["q0.95"] - g["q0.05"]).mean(),
                      "90%覆盖": np.mean((g.y >= g["q0.05"]) & (g.y <= g["q0.95"])), "80%宽": (g["q0.9"] - g["q0.1"]).mean(),
                      "80%覆盖": np.mean((g.y >= g["q0.1"]) & (g.y <= g["q0.9"])), "pinball×2": 2 * np.mean(pin)})
d2 = d[np.isfinite(d.tw2)].copy(); d2["q"] = pd.qcut(d2.tw2.rank(method="first"), 5, labels=["最平", "2", "3", "4", "最陡"])
T4a = d2.groupby("q", observed=True).apply(summ); T4a.loc["全部"] = summ(d2)
T4a.insert(1, "tw2中位", list(d2.groupby("q", observed=True).tw2.median()) + [d2.tw2.median()])
L += ["## 4a 按事前陡峭度 tw2 五分位（区域×时段）", "", T4a.round(3).to_markdown(), ""]
TY = d.groupby("year").apply(summ); L += ["分年：", "", TY.round(3).to_markdown(), ""]
T4a.to_csv(f"runs/results4_{TAG}_4a.csv", encoding="utf-8-sig")

R, RY = [], []
for th in TH:
    yy = (d.y >= th).astype(float); p = d[f"p{th}"].clip(0, 1)
    bins = pd.cut(p, [0, .05, .1, .2, .3, .5, .7, .9, 1.0001], include_lowest=True)
    r = pd.DataFrame({"预测概率均值": p.groupby(bins, observed=True).mean(), "实际频率": yy.groupby(bins, observed=True).mean(),
                      "n": yy.groupby(bins, observed=True).size()}); r["阈值"] = th; R.append(r.reset_index(drop=True))
    for y, g in d.groupby("year"):
        o = (g.y >= th).astype(float); q = g[f"p{th}"].clip(0, 1); bs = np.mean((q - o) ** 2); b0 = np.mean((o.mean() - o) ** 2)
        RY.append(dict(阈值=th, year=y, 正例率=o.mean(), Brier=bs, BSS=1 - bs / b0))
    bs = np.mean((p - yy) ** 2); b0 = np.mean((yy.mean() - yy) ** 2)
    RY.append(dict(阈值=th, year="2023–26", 正例率=yy.mean(), Brier=bs, BSS=1 - bs / b0))
    L += [f"## 4b 超越 {th} 円：Brier {bs:.4f}，BSS {1 - bs / b0:.3f}（正例率 {yy.mean():.4f}）", "", r.round(3).to_markdown(), ""]
R = pd.concat(R, ignore_index=True); RY = pd.DataFrame(RY)
L += ["分年 BSS：", "", RY.round(3).to_markdown(index=False), ""]
R.to_csv(f"runs/results4_{TAG}_4b.csv", index=False, encoding="utf-8-sig"); RY.to_csv(f"runs/results4_{TAG}_4bY.csv", index=False, encoding="utf-8-sig")

D["dec"] = pd.qcut(D.w90.rank(method="first"), 10, labels=[f"D{i}" for i in range(1, 11)])
g = D.groupby("dec", observed=True)
T4c = pd.DataFrame({"区间宽中位": g.w90.median(), "日MAE": g.mae.mean(), "误差占比": g.mae.sum() / D.mae.sum()})
top = D.w90 >= D.w90.quantile(0.8)
L += ["## 4c 日层面：当日平均 90% 区间宽度（事前）对当日 MAE 的排序", "", T4c.round(3).to_markdown(), "",
      f"Spearman（区间宽 vs 日 MAE）{spearmanr(D.w90, D.mae).statistic:.3f}；分年 " +
      "，".join(f"{y} {spearmanr(g_.w90, g_.mae).statistic:.3f}" for y, g_ in D.groupby('year')),
      f"Spearman（当日平均 tw2 vs 日 MAE）{spearmanr(D.tw2, D.mae, nan_policy='omit').statistic:.3f}",
      f"风险最高 20% 的日子：误差占比 {D.mae[top].sum() / D.mae.sum():.3f}，日 MAE {D.mae[top].mean():.3f} vs 其余 {D.mae[~top].mean():.3f}", ""]
T4c.to_csv(f"runs/results4_{TAG}_4c.csv", encoding="utf-8-sig"); D.to_csv(f"runs/results4_{TAG}_days.csv", index=False, encoding="utf-8-sig")
open(f"runs/results4_{TAG}.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
