# -*- coding: utf-8 -*-
"""E105：TF 层 base_fuel（日度燃料 token）vs base，3 种子平均，各年 MAE + HAC DM（滞后 7），2023–26 合并；2022 单独。"""
import numpy as np, sys
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
from dm_hac import dm_from_diff
OUT = sys.argv[1] if len(sys.argv) > 1 else "out_fuelj"
ld = lambda fe, c: np.mean([np.load(f"{OUT}/{fe}_{c}_yt1_r30_s{s}.npy") for s in range(3)], 0)
EA, EB = [], []
for fe in ["2022-12-05"] + FOLDS:
    y = B.AP[span(fe)]; a = np.abs(ld(fe, "base") - y); b = np.abs(ld(fe, "base_fuel") - y)
    d = (b - a).reshape(len(y), -1).mean(1); z, p = dm_from_diff(d, 7)[:2]
    print(f"{fe[:4]}  base {a.mean():.4f}  base_fuel {b.mean():.4f}  Δ {(b.mean()/a.mean()-1)*100:+.2f}%  z={z:+.2f} p={p:.3g}")
    if fe != "2022-12-05": EA.append(a); EB.append(b)
a, b = np.concatenate(EA), np.concatenate(EB); d = (b - a).reshape(len(a), -1).mean(1); z, p = dm_from_diff(d, 7)[:2]
print(f"2023–26  base {a.mean():.4f}  base_fuel {b.mean():.4f}  Δ {(b.mean()/a.mean()-1)*100:+.2f}%  z={z:+.2f} p={p:.3g}")
