# -*- coding: utf-8 -*-
"""fund_prices_{tag}.csv.gz -> data/fund_feats_{tag}.npz (price_fund, margin: (D, 9, 48) aligned to xpdata Base.dates) for run_xp_tf_fund.py
python make_fund_feats.py exante"""
import os, sys
import numpy as np, pandas as pd
from xpdata import Base, AREAS
tag = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
B = Base(); pos = {d: i for i, d in enumerate(B.dates)}
f = pd.read_csv(os.path.join(HERE, "..", "fund", "out", f"fund_prices_{tag}.csv.gz"), usecols=["date", "slot", "area", "price_fund", "margin"], parse_dates=["date"])
f = f[f.date.isin(pos)]
out = {}
for c in ["price_fund", "margin"]:
    x = np.full((B.D, 9, 48), np.nan, np.float32)
    x[f.date.map(pos).values, f.area.map({a: i for i, a in enumerate(AREAS)}).values, f.slot.values - 1] = f[c].values
    out[c] = x
np.savez_compressed(os.path.join(HERE, "data", f"fund_feats_{tag}.npz"), **out)
print(tag, "days with fund:", int((~np.isnan(out["price_fund"]).all((1, 2))).sum()))
