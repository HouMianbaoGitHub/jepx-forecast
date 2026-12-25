# -*- coding: utf-8 -*-
"""E96：预测余量能否识别"突然高价"（预登记见 journal E96）。只做评估。
预测余量 m = Ŝ(mc_oil) − B̂(mc_oil)（E35 结构模型岭 v2 的样本外预测曲线，out_final/struct_pcurve_2024-06-01_v2.npz），
mc_oil 取 data/head_feats.npz（M−2 燃料价推算的石油成本上沿）。对象：系统价，测试年 2025、2026。
python e96_margin.py"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
TAG = "yt1x5_dsensq_wa_p3"; FES = ["2025-12-05", "2026-12-05"]; rng = np.random.default_rng(0)
dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
z = np.load("out_final/struct_pcurve_2024-06-01_v2.npz"); g = z["grid"]
hf = np.load("data/head_feats.npz"); hc = list(hf["cols"]); H = hf["F"]
M = np.full((B.D, 48), np.nan); M30 = np.full((B.D, 48), np.nan); MP = np.full((B.D, 48), np.nan)
zd = pd.to_datetime(z["date"].astype(str))
for k, (d, s) in enumerate(zip(zd, z["slot"])):
    i = pos[d]; p = H[i, s, hc.index("mc_oil")]
    if not np.isfinite(p): continue
    S, Bq = z["S"][k], z["B"][k]
    M[i, s] = np.interp(p, g, S) - np.interp(p, g, Bq)
    M30[i, s] = np.interp(30, g, S) - np.interp(30, g, Bq)
    MP[i, s] = np.interp(p, g, z["S0"][k]) - np.interp(p, g, z["B0"][k])      # 前一日曲线在同一成本处的余量（对照）
data = {}
for fe in FES:
    t = span(fe); idx = np.arange(B.D)[t]
    sp = B.SP[idx]; sp1 = B.SP[idx - 1]; pipe = ld_final_from_split(TAG)(fe).mean(1)
    data[fe] = dict(sp=sp, sp1=sp1, pipe=pipe, m=M[idx], m30=M30[idx], mprev=MP[idx], hd=H[idx, :, hc.index("hd_oil")], day=np.repeat(np.arange(len(idx))[:, None], 48, 1))
for fe, d in data.items():
    ok = np.isfinite(d["m"]) & np.isfinite(d["hd"]); print(f"\n######## {fe}：可用 {ok.mean():.1%}（{ok.sum()} 时段）  ≥30 占 {np.mean(d['sp'][ok] >= 30):.2%}")
    y = d["sp"] >= 30; sud = d["sp1"] < 30
    for nm, sub in (("全体", ok), ("突然子样本（前日同时段<30）", ok & sud)):
        yy = y[sub]; print(f"== {nm}：n={sub.sum()} 正例 {yy.sum()}")
        if yy.sum() < 5: continue
        for k, s in (("流程", d["pipe"]), ("−预测余量@石油", -d["m"]), ("−预测余量@30円", -d["m30"]), ("−前日曲线余量@石油", -d["mprev"]), ("−前日实际余量 hd_oil", -d["hd"])):
            print(f"  {k:18s} AUC {roc_auc_score(yy, s[sub]):.4f}  AP {average_precision_score(yy, s[sub]):.4f}")


def feats(d, use_m):
    X = [d["pipe"], np.log1p(np.maximum(d["pipe"], 0))]
    if use_m: X += [d["m"] / 1e3, np.minimum(d["m"], 0) / 1e3]
    return np.stack([x.ravel() for x in X], 1)


print("\n######## B：逻辑回归增量（突然子样本）")
for tr, te in ((FES[0], FES[1]), (FES[1], FES[0])):
    A, T = data[tr], data[te]
    oka = (np.isfinite(A["m"]) & (A["sp1"] < 30)).ravel(); okt = (np.isfinite(T["m"]) & (T["sp1"] < 30)).ravel()
    ya, yt = (A["sp"] >= 30).ravel(), (T["sp"] >= 30).ravel(); dt = T["day"].ravel()[okt]
    P = {}
    for use in (False, True):
        lr = LogisticRegression(max_iter=2000).fit(feats(A, use)[oka], ya[oka]); P[use] = lr.predict_proba(feats(T, use)[okt])[:, 1]
    y = yt[okt]; base = (roc_auc_score(y, P[False]), average_precision_score(y, P[False])); new = (roc_auc_score(y, P[True]), average_precision_score(y, P[True]))
    days = np.unique(dt); bs = []
    for _ in range(500):
        sel = np.concatenate([np.where(dt == x)[0] for x in rng.choice(days, len(days))])
        if y[sel].sum() == 0: continue
        bs.append(average_precision_score(y[sel], P[True][sel]) - average_precision_score(y[sel], P[False][sel]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{tr}→{te}：n={len(y)} 正例 {y.sum()}  流程 AUC {base[0]:.4f} AP {base[1]:.4f}；+预测余量 AUC {new[0]:.4f} AP {new[1]:.4f}；ΔAP {new[1] - base[1]:+.4f} [{lo:+.4f}, {hi:+.4f}]")

print("\n######## C：幅度（实绩 ≥30）")
for fe, d in data.items():
    sel = np.isfinite(d["m"]) & (d["sp"] >= 30); r = d["sp"][sel] - d["pipe"][sel]; x = -d["m"][sel]; dd = d["day"][sel]
    rho = spearmanr(x, r)[0]; days = np.unique(dd); bs = []
    for _ in range(500):
        s_ = np.concatenate([np.where(dd == q)[0] for q in rng.choice(days, len(days))]); bs.append(spearmanr(x[s_], r[s_])[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    print(f"{fe}：n={sel.sum()}  Spearman(−m, 实绩−流程) {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]  ；Spearman(−m, 实绩) {spearmanr(x, d['sp'][sel])[0]:+.3f}")
    q = pd.qcut(x, 4, labels=False, duplicates="drop")
    for k in range(int(q.max()) + 1):
        print(f"   余量四分位 {k + 1}（越大越紧）：n={np.sum(q == k)}  预测余量均 {-x[q == k].mean():8.0f} MW  实绩均 {d['sp'][sel][q == k].mean():.2f}  流程均 {d['pipe'][sel][q == k].mean():.2f}  残差均 {r[q == k].mean():+.2f}")
