# -*- coding: utf-8 -*-
"""结果 2 补充：最终流程 + E42 联络线调和（HUmean λ=3 τ=0.95，2023–24 选定）后的水平 / 形状误差（2026-12-10）。
注意：调和参数在 2023–24 上选定，因此只有 2025–26 是严格样本外；2023–24 只作参考。
python results2_edge.py [TAG=yt1x5_dsensq_wa_p3] → runs/results12_{TAG}_2e.csv"""
import sys, os; sys.path.insert(0, os.getcwd())
TAG = sys.argv[1] if len(sys.argv) > 1 else "yt1x5_dsensq_wa_p3"
sys.argv = ["x", "out_edge/edge_v1.npz"]; exec(open("edge_eval.py", encoding="utf-8").read().split('print("== 价差层')[0])
src = open("master_table.py", encoding="utf-8").read(); exec(src[src.index("def span"):src.index("ROWS = [")].split("def ld_split")[0])
exec("def ld_final_from_split" + src.split("def ld_final_from_split")[1].split("ROWS = [")[0])
import pandas as pd
f = ld_final_from_split(TAG); rows = []
for fe in ["2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]:
    P = f(fe); Q = project(recon(P, Z["HUmean"][T[fe]], 3), Z["PR"][T[fe]][..., 1] >= 0.95); Yt = Y[T[fe]]
    z, p, _ = dm(P, Q, Yt)
    for nm, X in [("final", P), ("final+edge", Q)]:
        lv, lvY = X.mean(1, keepdims=True), Yt.mean(1, keepdims=True)
        rows.append(dict(year=int(fe[:4]), version=nm, MAE=np.abs(X - Yt).mean(), level=np.abs(lv - lvY).mean(),
                         shape=np.abs((X - lv) - (Yt - lvY)).mean(), dm_z=z if nm == "final+edge" else np.nan, dm_p=p if nm == "final+edge" else np.nan,
                         oos=fe[:4] in ("2025", "2026")))
R = pd.DataFrame(rows); R.to_csv(f"runs/results12_{TAG}_2e.csv", index=False, encoding="utf-8-sig"); print(R.round(4).to_string(index=False))
