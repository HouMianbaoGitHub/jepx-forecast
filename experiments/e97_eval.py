# -*- coding: utf-8 -*-
"""E97：天气前视修正后的流程（yt1x5_dsensq_wa_p3w）vs 现行（yt1x5_dsensq_wa_p3），bias+floor，2023–26 各年与合并 MAE，HAC DM（滞后 7）。"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
import sys
TAGS = sys.argv[1:] or ["yt1x5_dsensq_wa_p3w"]
Y = {fe: B.AP[span(fe)] for fe in FOLDS}
REF = __import__("os").environ.get("REF", "yt1x5_dsensq_wa_p3")
_rt, _rf = (REF.split("@") + ["out_fc"])[:2]   # E102：REF 也可写 tag@floordir
ref = {fe: ld_final_from_split(_rt, _rf)(fe) for fe in FOLDS}
def show(name, P):
    Ea = np.concatenate([np.abs(P[fe] - Y[fe]) for fe in FOLDS]); Er = np.concatenate([np.abs(ref[fe] - Y[fe]) for fe in FOLDS])
    yr = " ".join(f"{fe[:4]}:{np.abs(P[fe]-Y[fe]).mean():.4f}" for fe in FOLDS)
    s = f"{name:28s} {Ea.mean():.4f}  [{yr}]"
    if P is not ref:
        d = (Ea - Er).reshape(len(Ea), -1).mean(1); z, p = dm_from_diff(d, 7)[:2]
        s += f"  Δ {(Ea.mean()/Er.mean()-1)*100:+.2f}% z={z:+.2f} p={p:.3g}"
        for fe in FOLDS:
            dd = (np.abs(P[fe]-Y[fe]) - np.abs(ref[fe]-Y[fe])).reshape(len(Y[fe]), -1).mean(1); zz, pp = dm_from_diff(dd, 7)[:2]
            s += f"\n    {fe[:4]} Δ {(np.abs(P[fe]-Y[fe]).mean()/np.abs(ref[fe]-Y[fe]).mean()-1)*100:+.2f}% p={pp:.3g}"
    print(s)
show(REF + " (对照)", ref)
for t in TAGS:   # 'tag@floordir' → 用指定目录的地板分类（E97b：out_fcw）
    tg, fd = (t.split("@") + ["out_fc"])[:2]
    show(t, {fe: ld_final_from_split(tg, fd)(fe) for fe in FOLDS})
