# -*- coding: utf-8 -*-
"""部分评价：每个 tag 在已完成的测试年上对 yt1x5_dsensq_wa（同样 bias + floor）做 MAE 与 HAC DM；最后合并已完成年份。
python pe.py tag ..."""
import sys, numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
import os
base = ld_final_from_split(os.environ.get("PE_BASE", "yt1x5_dsensq_wa"))
for tg in sys.argv[1:]:
    f = ld_final_from_split(tg); A, Q, Yt, out = [], [], [], []
    for fe in FOLDS:
        try: q = f(fe)
        except Exception: continue
        a = base(fe); y = B.AP[span(fe)]; z, p, _ = dm(a, q, y)
        out.append(f"{fe[:4]}: {np.abs(a-y).mean():.4f}→{np.abs(q-y).mean():.4f} (z={z:+.2f}, p={p:.3f})"); A.append(a); Q.append(q); Yt.append(y)
    if len(A) > 1:
        a, q, y = map(np.concatenate, (A, Q, Yt)); z, p, _ = dm(a, q, y); out.append(f"合并: {np.abs(a-y).mean():.4f}→{np.abs(q-y).mean():.4f} (z={z:+.2f}, p={p:.3f})")
    print(f"== {tg}: " + " | ".join(out))
