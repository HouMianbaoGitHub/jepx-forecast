# -*- coding: utf-8 -*-
"""分位数修正层（stack_split.py --quantiles）的评价：覆盖率、区间宽度、pinball；按实际价格档、事前陡峭度（cf_tw2）五分位、
以及与 TF 分位数 + 保形校准（E08）的对照。超越概率：Brier / BSS / 可靠性表。
python quantile_eval.py yt1x5_dsensq"""
import sys, os, numpy as np, pandas as pd
from xpdata import Base
tag = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq"
QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]); TH = [20, 30]
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
cf = np.load("data/curve_feats_yt1x5.npz"); CFC = list(cf["cols"]) if "cols" in cf.files else None
rows = []
for y in range(2023, 2027):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]
    Q = np.load(f"out_split/stack_{fe}_{tag}_Q.npy"); Pp = np.load(f"out_split/stack_{fe}_{tag}_P.npy"); nd = len(Q) // 432
    t = np.arange(i1 - nd + 1, i1 + 1); Yv = B.AP[t]
    Q = Q.reshape(nd, 9, 48, len(QS)); Pp = Pp.reshape(nd, 9, 48, len(TH))
    df = pd.DataFrame({"fold": y, "y": Yv.ravel(), **{f"q{q:g}": Q[..., k].ravel() for k, q in enumerate(QS)},
                       **{f"p{th}": Pp[..., j].ravel() for j, th in enumerate(TH)}})
    if CFC:
        X = cf["F"][t]; tw = X[..., CFC.index("tup2")] + X[..., CFC.index("tdn2")]; df["tw2"] = tw.ravel()
    rows.append(df)
d = pd.concat(rows, ignore_index=True); d = d[d.y.notna()]
def summ(g):
    out = {"n": len(g), "90%区间覆盖": np.mean((g.y >= g["q0.05"]) & (g.y <= g["q0.95"])),
           "80%区间覆盖": np.mean((g.y >= g["q0.1"]) & (g.y <= g["q0.9"])),
           "90%区间宽": (g["q0.95"] - g["q0.05"]).mean(), "中位数MAE": np.abs(g.y - g["q0.5"]).mean()}
    pin = [np.mean(np.maximum(q * (g.y - g[f"q{q:g}"]), (q - 1) * (g.y - g[f"q{q:g}"]))) for q in QS]
    out["平均pinball"] = np.mean(pin); return pd.Series(out)
pd.set_option("display.width", 200)
print("== 2023–26 合并，按年"); print(d.groupby("fold").apply(summ).round(3).to_string())
d["档"] = pd.cut(d.y, [-1, 1, 5, 10, 15, 20, 30, 1e9], labels=["<1", "1–5", "5–10", "10–15", "15–20", "20–30", "≥30"])
print("\n== 按实际价格档（事后分组，只为看条件覆盖）"); print(d.groupby("档", observed=True).apply(summ).round(3).to_string())
if "tw2" in d:
    d["陡峭度五分位"] = pd.qcut(d.tw2.rank(method="first"), 5, labels=["最平", "2", "3", "4", "最陡"])
    print("\n== 按事前陡峭度五分位"); print(d.groupby("陡峭度五分位", observed=True).apply(summ).round(3).to_string())
for th in TH:
    yy = (d.y >= th).astype(float); p = d[f"p{th}"]
    bins = pd.cut(p, [0, .05, .1, .2, .3, .5, .7, .9, 1.0001], include_lowest=True)
    rel = pd.DataFrame({"预测概率均值": p.groupby(bins, observed=True).mean(), "实际频率": yy.groupby(bins, observed=True).mean(), "n": yy.groupby(bins, observed=True).size()})
    bs = np.mean((p - yy) ** 2); bs0 = np.mean((yy.mean() - yy) ** 2)
    print(f"\n== 超越 {th} 円：Brier {bs:.4f}  BSS {1 - bs / bs0:.3f}  可靠性表"); print(rel.round(3).to_string())
