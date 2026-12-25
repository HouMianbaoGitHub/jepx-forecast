# -*- coding: utf-8 -*-
"""TF 变体对比（3 seed 平均）：MAE、≥30円 时段 MAE、R²、高价 F（Chen 定义）。python xp_cmp.py 基线模板 变体模板...
模板中 {fe} {s} 会被替换，例如 out_vst/{fe}_base_yt1_r30_s{s}.npy"""
import sys, os, numpy as np, pandas as pd
from xpdata import Base
from spike_f1 import spike_f1
B = Base(); pos = {d: i for i, d in enumerate(pd.DatetimeIndex(B.dates))}
rows = []
for y in range(2022, 2027):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]; Y = B.AP[i1 - 364:i1 + 1]
    for pat in sys.argv[1:]:
        fs = [pat.format(fe=fe, s=s) for s in range(3)]
        if not all(os.path.exists(f) for f in fs): continue
        P = np.mean([np.load(f) for f in fs], 0); hi = Y >= 30; f = spike_f1(Y, P)
        rows.append(dict(year=y, run=pat.split('/')[0] + ':' + pat.split('_', 2)[-1].replace('_s{s}.npy', ''), MAE=np.abs(Y - P).mean(), hi30=np.abs(Y - P)[hi].mean(),
                         R2=1 - ((Y - P) ** 2).sum() / ((Y - Y.mean()) ** 2).sum(), F_point=f['F_point'], F_tol=f['F_tol']))
D = pd.DataFrame(rows); pd.set_option('display.width', 200)
print(D.pivot_table(index='run', columns='year', values='MAE').round(3).to_string())
print(D.groupby('run').mean(numeric_only=True).drop(columns='year').round(3).to_string())
