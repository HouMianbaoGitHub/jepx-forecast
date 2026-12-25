# -*- coding: utf-8 -*-
"""E53b 按区域调参（group area，AOBA xgb 3.2）：2025 为每区挑 XGB 超参，2026 样本外评价（均含 bias + floor）。"""
import numpy as np
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
CF = ["d6m20", "d4m20", "d8m20", "d6m100", "d4m100"]
F = {c: ld_final_from_split(f"yt1x5_dsensq_wa_aoba_ga_{c}") for c in CF}
E = {}
for fe in ("2025-12-05", "2026-12-05"):
    y = B.AP[span(fe)]
    E[fe] = {c: np.abs(F[c](fe) - y).mean((0, 2)) for c in CF}      # (9,) 每区 MAE
    print(fe, " ".join(f"{c} {E[fe][c].mean():.4f}" for c in CF))
pick = [CF[int(np.argmin([E["2025-12-05"][c][a] for c in CF]))] for a in range(9)]
print("2025 选出的每区参数：", pick)
y = B.AP[span("2026-12-05")]
P = np.stack([F[pick[a]]("2026-12-05")[:, a] for a in range(9)], 1)
base = F["d6m20"]("2026-12-05"); z, p, _ = dm(base, P, y)
print(f"2026 样本外：默认 d6m20 {np.abs(base - y).mean():.4f} → 分区选参 {np.abs(P - y).mean():.4f} (z={z:+.2f}, p={p:.3f})")
