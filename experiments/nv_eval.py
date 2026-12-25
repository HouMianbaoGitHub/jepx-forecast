# -*- coding: utf-8 -*-
"""E46 新变量（30 分天气 wx48、不平衡电价 imb、燃料 fuelx、湿度等 wxx；均叠加在 errlag 上）对 el 基准，2025–26，bias + floor 后 HAC DM。"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
FS = ["2025-12-05", "2026-12-05"]; Y = {fe: B.AP[span(fe)] for fe in FS}
L = lambda tg: {fe: ld_final_from_split(tg)(fe) for fe in FS}
el = L("yt1x5_dsensq_el")
prev = el
for tg in ["yt1x5_dsensq_el_wx48", "yt1x5_dsensq_el_imb", "yt1x5_dsensq_el_fuelx", "yt1x5_dsensq_el_wxx"]:
    P = L(tg); ref = el if tg.endswith("wx48") else L("yt1x5_dsensq_el_wx48")
    out = []
    for lab, fes in [("2025", FS[:1]), ("2026", FS[1:]), ("2025–26", FS)]:
        A = np.concatenate([ref[f] for f in fes]); Q = np.concatenate([P[f] for f in fes]); Yt = np.concatenate([Y[f] for f in fes])
        z, p, _ = dm(A, Q, Yt); out.append(f"{lab} {np.abs(A-Yt).mean():.4f}→{np.abs(Q-Yt).mean():.4f} (z={z:.2f} p={p:.3f})")
    print(tg.replace("yt1x5_dsensq_", ""), "对", "el" if tg.endswith("wx48") else "el_wx48", " | ".join(out))
