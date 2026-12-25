# -*- coding: utf-8 -*-
"""E77 IV-DML（部分线性 IV 模型，Chernozhukov et al. 2018 §4.2）：核电可用容量 → 价格，工具 = 法定定检周期推算的停机容量 z。
Y = θ·T + g(W) + ε，Z ⟂ ε | W。对 Y、T、Z 分别用 XGBoost 对 W 交叉拟合残差（按月分块 5 折），θ = Σ Z̃Ỹ / Σ Z̃T̃。
推断：影响函数 ψ = Z̃(Ỹ − θT̃) / mean(Z̃T̃)，按周聚类。第一阶段：T̃ ~ Z̃ 的聚类 F。
W：dem、pv、wd、月、星期、年、趋势、燃料（M−1）、区域哑变量、cap_ins（已投运容量，吸收长期重启进程）、其他处理（邻区 / 全国核电、火电停机）。
样本：有核电的 6 区，2021-04〜2026-11；时段带 day / eve / night；结果 p（本区）、pnb（邻区）、pn（9 区平均）、p_l14（安慰剂：14 天前价格）。
安慰剂工具：z 平移 ±182 天（z_p182、z_m182）→ 简化式应接近 0。
预先登记的判断（journal E77）：θ_night(p) 的 95% 区间不含 0，且两个平移安慰剂的简化式都不显著（p>0.05）→ 核电夜间降价效应可作因果证据。
python causal_iv.py PANEL OUT [not]
E77b（登记后的偏离，因第一阶段 F≈6）：不带 t 的 IV-DML，并加线性 2SLS（区域 + 年 + 月 + 星期 FE + 天气 / 燃料 / cap_ins 等线性控制），按周聚类。"""
import sys, numpy as np, pandas as pd, xgboost as xgb, json
from sklearn.model_selection import GroupKFold
P = pd.read_csv(sys.argv[1], parse_dates=["d"]); OUT = sys.argv[2]
A6 = ["Kansai", "Kyushu", "Shikoku", "Chugoku", "Tohoku", "Tokyo"]
P = P[P.area.isin(A6)].sort_values(["area", "band", "d"]).reset_index(drop=True)
P["p_l14"] = P.groupby(["area", "band"]).p.shift(14)
AR = pd.get_dummies(P.area, prefix="a").astype(float); P = pd.concat([P, AR], axis=1)
NOT = len(sys.argv) > 3 and sys.argv[3] == "not"          # E77b：W 去掉趋势 t（z 是区域 × 日期的确定函数，t 会让树模型直接拟合出 z → 弱工具）
W = ["dem", "pv", "wd", "month", "dow", "year"] + ([] if NOT else ["t"]) + ["brent", "lng", "coal", "cap_ins", "nuc_nb", "nuc_nat", "thu", "thp", "thu_nb"] + list(AR.columns)
XP = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, tree_method="hist", n_jobs=16)


def res(df, y, cv):
    r = np.full(len(df), np.nan)
    for tr, te in cv: r[te] = df[y].values[te] - xgb.XGBRegressor(**XP).fit(df[W].iloc[tr], df[y].iloc[tr]).predict(df[W].iloc[te])
    return r


def clus_se(psi, g):
    s = pd.Series(psi).groupby(g).sum().values; return float(np.sqrt((s ** 2).sum()) / len(psi))


out = []
for bn in ("night", "day", "eve"):
    df = P[P.band == bn].dropna(subset=["p_l14", "z", "z_p182", "z_m182"]).reset_index(drop=True)
    cv = list(GroupKFold(5).split(df, groups=(df.year * 12 + df.month).values)); g = df.week.values
    T = res(df, "nuc", cv); R = {z: res(df, z, cv) for z in ("z", "z_p182", "z_m182")}
    Z = R["z"]; b1 = (Z @ T) / (Z @ Z); e1 = T - b1 * Z; se1 = clus_se(Z * e1 / np.mean(Z * Z), g)
    r0 = dict(band=bn, n=len(df), fs_coef=b1, fs_F=(b1 / se1) ** 2)
    for y in ("p", "pnb", "pn", "p_l14"):
        Y = res(df, y, cv); th = (Z @ Y) / (Z @ T); se = clus_se(Z * (Y - th * T) / np.mean(Z * T), g)
        r = dict(r0, y=y, theta=th, se=se, lo=th - 1.96 * se, hi=th + 1.96 * se)
        for zz in ("z", "z_p182", "z_m182"):                      # 简化式（Y 对工具），安慰剂工具应为 0
            Q = R[zz]; rf = (Q @ Y) / (Q @ Q); r[f"rf_{zz}"] = rf; r[f"rf_{zz}_se"] = clus_se(Q * (Y - rf * Q) / np.mean(Q * Q), g)
        out.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
if NOT:                                                        # 线性 2SLS 对照（FE 部分去除，Frisch–Waugh）
    import statsmodels.formula.api as smf
    for bn in ("night", "day", "eve"):
        df = P[P.band == bn].dropna(subset=["p_l14", "z", "z_p182", "z_m182"]).reset_index(drop=True)
        ctl = "dem + pv + wd + brent + lng + coal + cap_ins + nuc_nb + nuc_nat + thu + thp + thu_nb + C(area) + C(year) + C(month) + C(dow)"
        rz = lambda v: smf.ols(f"{v} ~ {ctl}", df).fit().resid.values
        T, Z = rz("nuc"), rz("z"); g = df.week.values
        b1 = (Z @ T) / (Z @ Z); se1 = clus_se(Z * (T - b1 * Z) / np.mean(Z * Z), g)
        for y in ("p", "pnb", "pn", "p_l14"):
            Y = rz(y); th = (Z @ Y) / (Z @ T); se = clus_se(Z * (Y - th * T) / np.mean(Z * T), g)
            r = dict(band=bn, y=y, method="2SLS_FE", fs_coef=b1, fs_F=(b1 / se1) ** 2, theta=th, se=se, lo=th - 1.96 * se, hi=th + 1.96 * se)
            for zz in ("z_p182", "z_m182"):
                Q = rz(zz); rf = (Q @ Y) / (Q @ Q); r[f"rf_{zz}"] = rf; r[f"rf_{zz}_se"] = clus_se(Q * (Y - rf * Q) / np.mean(Q * Q), g)
            out.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
pd.DataFrame(out).to_csv(OUT, index=False)
