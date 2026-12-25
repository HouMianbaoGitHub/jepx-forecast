# E98b：P3w 六成员 + lw3（折 2022–24 out_e98w，2025–26 out_e98）七成员等权 → out_p3l
import numpy as np, os
exec(open("master_table.py", encoding="utf-8").read().split("ROWS = [")[0])
FE = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
for f in FE:
    p3w = np.load(f"out_p3w/{f}_base_yt1x5_r30_s0.npy")
    d = "out_e98w" if f < "2025" else "out_e98"
    lw = np.mean([np.load(f"{d}/{f}_base_lw3_yt1_r30_s{s}.npy") for s in range(3)], 0)
    c = (6 * p3w + lw) / 7; y = B.AP[span(f)]
    print(f[:4], f"P3w {np.abs(p3w-y).mean():.4f}  lw3 {np.abs(lw-y).mean():.4f}  P3l {np.abs(c-y).mean():.4f}")
    for s in range(3): np.save(f"out_p3l/{f}_base_yt1x5_r30_s{s}.npy", c.astype(np.float32))
