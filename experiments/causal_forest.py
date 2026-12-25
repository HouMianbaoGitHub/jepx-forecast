# -*- coding: utf-8 -*-
"""E76b CausalForestDML（EconML）：核电可用容量 → 本区价格的异质性效应。只跑 nuc（有核电的 6 区），时段带 day / night / eve。
nuisance 同 causal_dml.py（XGBoost，按月分块 5 折）；X = rd、pvsh、steep、月、区域编号（数值，供森林分裂）。
输出：ATE（森林）、按预先登记维度的 GATES（rd、pvsh、steep 的四分位组平均 CATE ± 按周聚类 bootstrap 区间不另算，报 econml 区间），
以及“处理移位安慰剂”：把核电序列整体移 ±364 天（同区、同季节，但不同年份的停机日程），效应应接近 0。
python causal_forest.py PANEL OUT"""
import sys, numpy as np, pandas as pd, xgboost as xgb, json
from sklearn.model_selection import GroupKFold
from econml.dml import CausalForestDML
P = pd.read_csv(sys.argv[1], parse_dates=["d"]); OUT = sys.argv[2]
AREAS6 = ["Kansai", "Kyushu", "Shikoku", "Chugoku", "Tohoku", "Tokyo"]
P = P[P.area.isin(AREAS6)].sort_values(["area", "band", "d"]).reset_index(drop=True)
P["aid"] = P.area.map({a: i for i, a in enumerate(AREAS6)})
for k in (364, -364): P[f"nuc_s{k}"] = P.groupby(["area", "band"]).nuc.shift(k)
AR = pd.get_dummies(P.area, prefix="a").astype(float); P = pd.concat([P, AR], axis=1)
W = ["dem", "pv", "wd", "dow", "year", "t", "brent", "lng", "coal", "nuc_nb", "nuc_nat", "thu", "thp", "thu_nb"] + list(AR.columns)
X = ["rd", "pvsh", "steep", "month", "aid"]
XP = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, tree_method="hist", n_jobs=16)
res = []
for bn in ("night", "day", "eve"):
    for T in ("nuc", "nuc_s364", "nuc_s-364"):
        df = P[P.band == bn].dropna(subset=[T, "steep"]).reset_index(drop=True)
        g = (df.year * 12 + df.month).values
        cv = list(GroupKFold(5).split(df, groups=g))
        est = CausalForestDML(model_y=xgb.XGBRegressor(**XP), model_t=xgb.XGBRegressor(**XP), cv=cv, n_estimators=2000,
                              min_samples_leaf=50, max_samples=0.45, discrete_treatment=False, random_state=0, n_jobs=16)
        est.fit(df.p.values, df[T].values, X=df[X].values, W=df[W].values)
        ate = est.ate_inference(X=df[X].values); lo, hi = ate.conf_int_mean()
        r = dict(band=bn, T=T, n=len(df), ate=float(ate.mean_point), lo=float(lo), hi=float(hi))
        if T == "nuc":
            cate = est.effect(df[X].values)
            for xv in ("rd", "pvsh", "steep"):
                q = pd.qcut(df[xv].rank(method="first"), 4, labels=False)
                for k in range(4): r[f"gates_{xv}_q{k + 1}"] = float(cate[q.values == k].mean())
            for ar in AREAS6: r[f"cate_{ar}"] = float(cate[(df.area == ar).values].mean())
            fi = est.feature_importances_; r.update({f"imp_{x}": float(v) for x, v in zip(X, fi)})
        res.append(r); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
pd.DataFrame(res).to_csv(OUT, index=False)
