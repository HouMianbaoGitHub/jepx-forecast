# -*- coding: utf-8 -*-
"""E76 双重机器学习（DML，部分线性模型，Chernozhukov et al. 2018）：核电可用容量 / 火电计划外停机 → 区域价格。
Y = θ(X)·T + g(W) + ε，T = m(W) + v。g、m 用 XGBoost，按月分块交叉拟合（5 折 GroupKFold，减轻时间自相关造成的泄漏）。
最终阶段：Ỹ ~ T̃（平均效应），Ỹ ~ T̃ + T̃·(X − X̄)（BLP：线性 CATE 的异质性斜率）；按周聚类的稳健标准误。
预先登记（journal E76）：
  处理：nuc（核电，样本 = 有核电的 6 区）、thu（火电计划外停机，9 区）。
  结果：p（本区）、pnb（邻区，溢出）、pn（9 区平均）；时段带 day / eve / night 分别估计。
  W：dem、pv、wd、月、星期、年、趋势 t、燃料（M−1）、区域哑变量，以及其他处理变量（本身外生，不是坏控制）。
  不放入：联络线余量、备用率、火电出力（受处理影响）。
  异质性 X：rd（残余需求）、pvsh（光伏占比）、east、季节；探索性 steep（D−1 曲线陡峭度，可能受处理影响）。
  安慰剂：结果换成 14 天前的价格（处理持续性强，只作参考）。
python causal_dml.py PANEL OUT"""
import sys, numpy as np, pandas as pd, statsmodels.api as sm, xgboost as xgb, json
from sklearn.model_selection import GroupKFold
P = pd.read_csv(sys.argv[1], parse_dates=["d"]); OUT = sys.argv[2]
P = P.sort_values(["area", "band", "d"]).reset_index(drop=True)
P["p_l14"] = P.groupby(["area", "band"]).p.shift(14)
AR = pd.get_dummies(P.area, prefix="a").astype(float); P = pd.concat([P, AR], axis=1)
TRT = ["nuc", "nuc_nb", "nuc_nat", "thu", "thp", "thu_nb"]
BASEW = ["dem", "pv", "wd", "month", "dow", "year", "t", "brent", "lng", "coal"] + list(AR.columns)
XP = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, tree_method="hist", n_jobs=16)


def crossfit(df, y, W):
    g = (df.year * 12 + df.month).values; r = np.full(len(df), np.nan)
    for tr, te in GroupKFold(5).split(df, groups=g):
        r[te] = df[y].values[te] - xgb.XGBRegressor(**XP).fit(df[W].iloc[tr], df[y].iloc[tr]).predict(df[W].iloc[te])
    return r


def ols(yr, X, cl):
    return sm.OLS(yr, X).fit(cov_type="cluster", cov_kwds={"groups": cl})


res = []
for T, areas in [("nuc", ["Kansai", "Kyushu", "Shikoku", "Chugoku", "Tohoku", "Tokyo"]), ("thu", None)]:
    for bn in ("day", "eve", "night"):
        df = P[(P.band == bn) & (P.area.isin(areas) if areas else True)].dropna(subset=["p_l14"]).reset_index(drop=True)
        W = BASEW + [c for c in TRT if c != T]
        tt = crossfit(df, T, W)
        for y in ("p", "pnb", "pn", "p_l14"):
            yy = crossfit(df, y, W); m = ols(yy, tt[:, None], df.week.values)
            r = dict(T=T, band=bn, y=y, n=len(df), theta=m.params[0], se=m.bse[0], p=m.pvalues[0], sd_T=float(np.std(df[T])), sd_Tres=float(np.std(tt)))
            if y == "p":
                for xv in ("rd", "pvsh", "east", "steep"):
                    ok = df[xv].notna().values; xc = (df[xv] - df[xv][ok].mean()).values / (df[xv][ok].std() or 1)
                    mb = ols(yy[ok], np.c_[tt[ok], tt[ok] * xc[ok]], df.week.values[ok])
                    r[f"blp_{xv}"] = mb.params[1]; r[f"blp_{xv}_p"] = mb.pvalues[1]
                se = pd.get_dummies(df.season).astype(float).values
                ms = ols(yy, tt[:, None] * se, df.week.values)
                for j, s in enumerate(sorted(df.season.unique())): r[f"season_{s}"] = ms.params[j]; r[f"season_{s}_se"] = ms.bse[j]
                if T == "nuc":
                    for ar in areas:
                        k = (df.area == ar).values
                        if np.std(tt[k]) > 0.05:
                            ma = ols(yy[k], tt[k][:, None], df.week.values[k]); r[f"area_{ar}"] = ma.params[0]; r[f"area_{ar}_se"] = ma.bse[0]
            res.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False), flush=True)
pd.DataFrame(res).to_csv(OUT, index=False)
