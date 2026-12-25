# -*- coding: utf-8 -*-
"""E52 诊断：现主线误差（实际 − 预测）按边际燃料 × LNG 变化分组，2025–26。"""
import numpy as np, pandas as pd
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
z = np.load("data/margfuel_feats.npz"); F = z["F"]; C = list(z["cols"])
f = ld_final_from_split("yt1x5_dsensq_wa")
for fe in [x for x in FOLDS if x[:4] in ("2025", "2026")]:
    sp = span(fe); E = B.AP[sp] - f(fe); G = F[sp]
    print("==", fe, "整体误差均值 %+.3f MAE %.3f" % (np.nanmean(E), np.nanmean(np.abs(E))))
    names = {0: "VRE", 1: "煤", 2: "LNG", 3: "油", 5: "他区"}
    for k, (c, n) in enumerate(zip(["mf_vre", "mf_coal", "mf_lng", "mf_oil", "mf_imp"], ["VRE", "煤", "LNG", "油", "他区"])):
        m = (G[..., C.index(c)] == 1) & np.isfinite(E)
        if m.sum() < 100: continue
        print(f"  边际={n:3s} 占比 {m.mean():.2f} 误差均值 {E[m].mean():+.3f} MAE {np.abs(E[m]).mean():.3f}")
    d = G[..., C.index("mf_lng_d90")]; lng = G[..., C.index("mf_lng")] == 1
    for lab, s in [("LNG边际&LNG涨>0.1", lng & (d > 0.1)), ("LNG边际&LNG跌<−0.1", lng & (d < -0.1)), ("LNG边际&平", lng & (np.abs(d) <= 0.1))]:
        s = s & np.isfinite(E)
        if s.sum() > 100: print(f"  {lab:18s} n={s.sum():6d} 误差均值 {E[s].mean():+.3f}")
    for c in ("mf_lngfrac_d", "mf_fc_bind", "mf_nbind", "mf_head_ratio", "mf_lngfrac_d_x_d90"):
        x = G[..., C.index(c)].ravel(); e = E.ravel(); m = np.isfinite(x) & np.isfinite(e)
        print(f"  corr({c}, 误差) {np.corrcoef(x[m], e[m])[0, 1]:+.3f}")
