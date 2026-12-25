# -*- coding: utf-8 -*-
"""论文结果 1、2：用同一「最终流程」重算误差来源（2026-12-10）。
最终流程 = out_split/stack_{fe}_{TAG}.npy + 滚动偏差修正 + 地板分类（master_table.ld_final_from_split，与 mk_final 同）。
默认 TAG = yt1x5_dsensq_wa_p3（E60 P3，当前最好的候选）；主结果定稿后换 TAG 重跑：python results12.py <TAG>

结果 1（误差随报价曲线陡峭度上升）：
  1a 事后陡峭度 W = P(+2GW) − P(−2GW)，目标日真实系统阶梯曲线（curve_sens.npz）；分档 MAE、偏差、误差占比、对 D−1 朴素的技能
  1b 控制价格水平：系统价五分位 × 档内 W 三等分，MAE 与偏差；陡/平之比
  1c 事前陡峭度 tw2（D−1 曲线上在 TF 预测价处 ±2 GW 的价格变动，curve_feats_yt1x5.npz；区域×时段）五分位
  1d 等效报价量误差（GW）= |9 区平均误差| / 目标日真实曲线斜率（±1 GW 的一半），分年中位
结果 2（区域分断：形状误差 > 水平误差）：
  2a 分年：MAE；已知真实 9 区水平（只剩形状）/ 已知真实形状（只剩水平）后的 MAE；水平、形状误差
  2b 分年：区域价 = 系统价的比例；全部 9 区同价的时段比例
  2c 分区域：MAE / 已知水平 / 已知形状 / |区域价 − 系统价|
  2d 已知真实分组 → 组内平均（oracle）
输出：runs/results12_{TAG}.md 与 runs/results12_{TAG}_*.csv（作图用）"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from xpdata import AREAS
TAG = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq_wa_p3"
f = ld_final_from_split(TAG); dates = pd.DatetimeIndex(B.dates)
z = np.load("data/curve_sens.npz"); DEL = list(z["deltas"]); cpos = {pd.Timestamp(str(d)): k for k, d in enumerate(z["dates"])}
P0, Pu2, Pm2 = (z["Pd"][:, :, DEL.index(v)] for v in (0, 2000.0, -2000.0)); Pu1, Pm1 = (z["Pd"][:, :, DEL.index(v)] for v in (1000.0, -1000.0))
cf = np.load("data/curve_feats_yt1x5.npz"); CFC = list(cf["cols"]); TW = cf["F"][..., CFC.index("tup2")] + cf["F"][..., CFC.index("tdn2")]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (5, 6), (5, 7), (6, 7), (6, 8)]; TOL = 0.005

S, A = [], []          # S：系统层（日×时段），A：区域层（日×区域×时段）
LV, SH, SPLIT, PRED = [], [], [], {}
for fe in FOLDS:
    sp = span(fe); Y = B.AP[sp]; P = f(fe); y = int(fe[:4]); PRED[y] = (P, Y, sp)
    k = np.array([cpos.get(dates[i], -1) for i in sp]); ok = k >= 0
    e = P - Y
    S.append(pd.DataFrame({"year": y, "W": (Pu2[k] - Pm2[k])[ok].ravel(), "slope1": ((Pu1[k] - Pm1[k]) / 2)[ok].ravel(),
                           "sp": B.SP[sp][ok].ravel(), "abs": np.abs(e).mean(1)[ok].ravel(), "err": e.mean(1)[ok].ravel(),
                           "abs_naive": np.abs(B.AP[sp - 1] - Y).mean(1)[ok].ravel(),
                           "lerr": np.abs(P.mean(1) - Y.mean(1))[ok].ravel(), "lev": Y.mean(1)[ok].ravel()}))
    A.append(pd.DataFrame({"year": y, "tw2": TW[sp].ravel(), "abs": np.abs(e).ravel(), "err": e.ravel()}))
S = pd.concat(S, ignore_index=True); A = pd.concat(A, ignore_index=True)
L = [f"# 结果 1、2：最终流程 {TAG}（results12.py 生成，勿手改）", "",
     f"最终流程 = {TAG} + bias + floor；测试年 2023–26，各 365 天。MAE 单位 円/kWh。", ""]
tbl = lambda df, fmt=3: df.round(fmt).to_markdown()
L += [f"总 MAE：" + "，".join(f"{y} {np.abs(PRED[y][0] - PRED[y][1]).mean():.4f}" for y in PRED) +
      f"；2023–26 {np.mean([np.abs(PRED[y][0] - PRED[y][1]).mean() for y in PRED]):.4f}", ""]

# ---------- 1a
bins = [-0.01, 0.25, 1, 2, 5, 10, 1e9]; lab = ["<0.25", "0.25–1", "1–2", "2–5", "5–10", ">10"]
S["Wbin"] = pd.cut(S.W, bins, labels=lab)
g = S.groupby("Wbin", observed=True)
T1a = pd.DataFrame({"时段占比": g.size() / len(S), "系统价均值": g.sp.mean(), "MAE": g["abs"].mean(), "偏差": g.err.mean(),
                    "误差占比": g["abs"].sum() / S["abs"].sum(), "对D−1朴素技能": 1 - g["abs"].mean() / g.abs_naive.mean()})
rho = spearmanr(S["abs"], S.W).statistic
L += ["## 1a 事后陡峭度 W(±2 GW) 分档（目标日真实曲线；系统层，9 区平均误差）", "", tbl(T1a), "",
      f"|误差| 与 W 的 Spearman 相关 {rho:.3f}；W>5 时段占 {np.mean(S.W > 5):.3f}，贡献误差 {S['abs'][S.W > 5].sum() / S['abs'].sum():.3f}", ""]
T1a.to_csv(f"runs/results12_{TAG}_1a.csv", encoding="utf-8-sig")

# ---------- 1b
S["pq"] = pd.qcut(S.sp, 5, labels=[f"P{i}" for i in range(1, 6)])
S["wt"] = S.groupby("pq", observed=True).W.transform(lambda w: pd.qcut(w.rank(method="first"), 3, labels=["平", "中", "陡"]))
M = S.pivot_table(index="pq", columns="wt", values="abs", aggfunc="mean", observed=True)
Bi = S.pivot_table(index="pq", columns="wt", values="err", aggfunc="mean", observed=True)
rng = S.groupby("pq", observed=True).sp.agg(["min", "max"])
T1b = pd.concat([rng, M.add_prefix("MAE_"), Bi.add_prefix("偏差_")], axis=1); T1b["陡/平"] = M["陡"] / M["平"]
L += ["## 1b 控制价格水平：系统价五分位 × 档内 W 三等分", "", tbl(T1b), ""]
T1b.to_csv(f"runs/results12_{TAG}_1b.csv", encoding="utf-8-sig")

# ---------- 1c
A2 = A[np.isfinite(A.tw2)].copy(); A2["q"] = pd.qcut(A2.tw2.rank(method="first"), 5, labels=["最平", "2", "3", "4", "最陡"])
g = A2.groupby("q", observed=True)
T1c = pd.DataFrame({"tw2中位": g.tw2.median(), "MAE": g["abs"].mean(), "偏差": g.err.mean(), "误差占比": g["abs"].sum() / A2["abs"].sum()})
L += ["## 1c 事前陡峭度 tw2 五分位（D−1 曲线，区域×时段）", "", tbl(T1c), "",
      f"|误差| 与 tw2 的 Spearman 相关 {spearmanr(A2['abs'], A2.tw2).statistic:.3f}（n={len(A2)}）；"
      f"分年：" + "，".join(f"{y} {spearmanr(d['abs'], d.tw2).statistic:.3f}" for y, d in A2.groupby('year')), ""]
T1c.to_csv(f"runs/results12_{TAG}_1c.csv", encoding="utf-8-sig")

# ---------- 1d
m = S.slope1 > 0.05; S["eqGW"] = np.where(m, S.lerr / S.slope1.where(m), np.nan)
g = S.groupby("year")
T1d = pd.DataFrame({"平均价": g.lev.mean(), "水平误差": g.lerr.mean(), "相对水平误差": g.lerr.mean() / g.lev.mean(),
                    "曲线斜率中位(円/GW)": g.slope1.median(), "等效量误差GW中位": g.eqGW.median()})
L += ["## 1d 等效报价量误差（|9 区平均误差| ÷ 目标日真实曲线斜率）", "", tbl(T1d), "",
      f"2023–26 合并等效量误差中位 {S.eqGW.median():.3f} GW", ""]
T1d.to_csv(f"runs/results12_{TAG}_1d.csv", encoding="utf-8-sig")

# ---------- 2a / 2b / 2c / 2d
def groups(Y):
    n = len(Y); lab = np.tile(np.arange(9)[None, :, None], (n, 1, 48))
    for _ in range(9):
        for a, b in EDGES:
            eq = np.abs(Y[:, a] - Y[:, b]) < TOL; mm = np.minimum(lab[:, a], lab[:, b])
            lab[:, a] = np.where(eq, mm, lab[:, a]); lab[:, b] = np.where(eq, mm, lab[:, b])
    return lab
def proj(P, lab):
    Q = np.empty_like(P)
    for gg in range(9):
        mk = lab == gg; cnt = mk.sum(1, keepdims=True); s = np.where(mk, P, 0).sum(1, keepdims=True)
        Q = np.where(mk, s / np.maximum(cnt, 1), Q)
    return Q
R2, AR = [], []
for y, (P, Y, sp) in PRED.items():
    lvP, lvY = P.mean(1, keepdims=True), Y.mean(1, keepdims=True); SPy = B.SP[sp][:, None, :]
    Gr = groups(Y); ng = np.array([[len(np.unique(Gr[i, :, s])) for s in range(48)] for i in range(len(Y))])
    R2.append(dict(year=y, MAE=np.abs(P - Y).mean(), 已知水平后MAE=np.abs(P - lvP + lvY - Y).mean(), 已知形状后MAE=np.abs(lvP + Y - lvY - Y).mean(),
                   已知分组后MAE=np.abs(proj(P, Gr) - Y).mean(), 水平误差=np.abs(lvP - lvY).mean(), 形状误差=np.abs((P - lvP) - (Y - lvY)).mean(),
                   区域价等于系统价=np.mean(np.abs(Y - SPy) < 0.011), 全国同价时段=np.mean(ng == 1), 平均分组数=ng.mean()))
    AR.append(pd.DataFrame({"area": np.repeat(np.arange(9)[None], len(Y), 0).ravel(), "year": y,
                            "abs": np.abs(P - Y).mean(2).ravel(), "abs_lv": np.abs(P - lvP + lvY - Y).mean(2).ravel(),
                            "abs_sh": np.abs(lvP + Y - lvY - Y).mean(2).ravel(), "dsys": np.abs(Y - SPy).mean(2).ravel(), "price": Y.mean(2).ravel()}))
T2 = pd.DataFrame(R2).set_index("year"); T2.loc["2023–26"] = T2.mean()
L += ["## 2a/2b/2d 水平与形状分解、分断比例（9 区平均 = 水平，区域 − 平均 = 形状）", "", tbl(T2), ""]
T2.to_csv(f"runs/results12_{TAG}_2a.csv", encoding="utf-8-sig")
AR = pd.concat(AR, ignore_index=True); g = AR.groupby("area")
T2c = pd.DataFrame({"区域": [AREAS[a] for a in g.size().index], "平均价": g.price.mean().values, "MAE": g["abs"].mean().values,
                    "已知水平后": g.abs_lv.mean().values, "已知形状后": g.abs_sh.mean().values, "|区域−系统价|": g.dsys.mean().values})
T2c["形状占比"] = T2c["已知水平后"] / T2c["MAE"]
L += ["## 2c 分区域（2023–26 合并）", "", T2c.round(3).to_markdown(index=False), ""]
T2c.to_csv(f"runs/results12_{TAG}_2c.csv", index=False, encoding="utf-8-sig")
S.to_parquet(f"out_final/results12_{TAG}_sys.parquet"); A2[["year", "tw2", "abs", "err"]].to_parquet(f"out_final/results12_{TAG}_area.parquet")
open(f"runs/results12_{TAG}.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
