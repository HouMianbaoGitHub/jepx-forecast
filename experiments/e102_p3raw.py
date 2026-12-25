# -*- coding: utf-8 -*-
"""E102：把 P3（out_p3w 三个文件平均）本身写成修正层格式 out_split/stack_{fe}_p3w_raw.npy，作为 bias+floor 评价的对照（网站现行 = P3 + bias，+地板）。"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
for fe in FOLDS:
    t = span(fe); i1 = pos[pd.Timestamp(fe)]
    p = np.mean([np.load(f"out_p3w/{fe}_base_yt1x5_r30_s{s}.npy") for s in range(3)], 0)
    p = p[len(p) - len(t):]
    np.save(f"out_split/stack_{fe}_p3w_raw.npy", p.reshape(-1)); print(fe, p.shape)
