"""汇总 results_v2/*.npy：各区域 MAE、整体 MAE/RMSE/rMAE、Diebold-Mariano 检验。"""
import os, glob, numpy as np, pandas as pd
from math import erf, sqrt
from common import AP, AREAS, test_days, dates, RES

Y = AP[test_days]
P = {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob(os.path.join(RES, "*.npy"))}
# Transformer：3 个种子取平均作为最终预测，同时记录单个种子的误差范围
for cfg in ["price", "weather_fc", "weather_oracle"]:
    c, *src = cfg.split("_")
    seeds = [v for k, v in P.items() if k.startswith(f"TF_{c}_s") and (k.endswith("_" + src[0]) if src else k.count("_") == 2)]
    if seeds:
        P[f"Transformer_{cfg}"] = np.mean(seeds, 0)
        P[f"Transformer_{cfg}"+"_seedMAEs"] = [np.mean(np.abs(Y - s)) for s in seeds]
seed_info = {k: v for k, v in P.items() if k.endswith("_seedMAEs")}
P = {k: v for k, v in P.items() if not k.startswith("TF_") and not k.endswith("_seedMAEs")}

ORDER = ["Naive", "LEAR_price", "XGBoost_price", "Transformer_price",
         "LEAR_weather_fc", "XGBoost_weather_fc", "Transformer_weather_fc",
         "LEAR_weather_oracle", "XGBoost_weather_oracle", "Transformer_weather_oracle"]
ORDER = [k for k in ORDER if k in P]
mae = lambda p: np.mean(np.abs(Y - p))
rows = []
for k in ORDER:
    p = P[k]; r = {"model": k}
    for a, n in enumerate(AREAS): r[n] = np.mean(np.abs(Y[:, a] - p[:, a]))
    r["MAE"] = mae(p); r["RMSE"] = np.sqrt(np.mean((Y - p) ** 2)); r["rMAE"] = r["MAE"] / mae(P["Naive"])
    rows.append(r)
res = pd.DataFrame(rows).set_index("model")
pd.set_option("display.width", 250)
print(f"测试期 {dates[test_days[0]].date()} ~ {dates[test_days[-1]].date()}，单位 円/kWh（MAE/RMSE），rMAE = 相对 Naive")
print(res.round(3).to_string())
for k, v in seed_info.items(): print(f"  {k.replace('_seedMAEs','')} 单个种子 MAE: {np.round(v, 3)}")
res.to_csv(os.path.join(RES, "metrics.csv"), encoding="utf-8-sig")

# Diebold-Mariano（Lago et al. 2021 的多变量版本：每天的平均绝对误差作为损失序列）
def dm(a, b):
    """H1: 模型 a 比 b 更准。返回 p 值。"""
    la = np.abs(Y - P[a]).mean(axis=(1, 2)); lb = np.abs(Y - P[b]).mean(axis=(1, 2))
    d = lb - la; t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return 1 - 0.5 * (1 + erf(t / sqrt(2)))
main = [k for k in ORDER if "oracle" not in k]
pm = pd.DataFrame(index=main, columns=main, dtype=float)
for a in main:
    for b in main:
        if a != b: pm.loc[a, b] = dm(a, b)
print("\nDM 检验 p 值（行模型比列模型更准；< 0.05 表示显著）")
print(pm.round(3).to_string())
pm.to_csv(os.path.join(RES, "dm_pvalues.csv"), encoding="utf-8-sig")
