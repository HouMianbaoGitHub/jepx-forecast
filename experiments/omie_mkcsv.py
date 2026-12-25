# -*- coding: utf-8 -*-
"""E73 OMIE（西班牙）→ epftoolbox 格式 data/epf_bench/ES.csv，供 epf_cross.py（LEAR / MLP / TF）使用。
样本 2019-01-01〜2025-09-30（逐小时 24 段；2025-10 起 15 分钟出清不纳入）。夏令时：23 小时日复制前一小时，25 小时日两段取平均。
列：Price（OMIE 官方出清价，缺失用成交曲线价 p_match 补）、
    Exog1 = REE 需求预测（REData demanda-tiempo-real 'Prevista'，小时平均；注意：存档值可能不是 D−1 早上的版本 → 简化版口径）、
    Exog2 = D−1 交割拍卖（D−2 已公布）申报卖曲线上 ≤5 €/MWh 的卖量（逐小时，严格事前；REData 无逐时风光）。
python omie_mkcsv.py PROC REDATA OUTCSV"""
import sys, os, glob, json, numpy as np, pandas as pd

PROC, RED, OUTCSV = sys.argv[1:4]
H = pd.read_csv(os.path.join(PROC, "omie_hourly.csv"))
H = H[H.n_per <= 25].copy(); H["price"] = H.price.fillna(H.p_match)
days = pd.date_range("2019-01-01", "2025-09-30", freq="D")
P = np.full((len(days), 24), np.nan); di = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(days)}
for d, g in H.groupby("date"):
    if d not in di: continue
    v = g.sort_values("period").price.values
    if len(v) == 23: v = np.insert(v, 2, v[1])                 # 春季：缺 02 时
    elif len(v) == 25: v = np.r_[v[:2], (v[2] + v[3]) / 2, v[4:]]  # 秋季：重复 02 时
    if len(v) == 24: P[di[d]] = v

# 需求预测（5 分钟 → 本地小时平均）
rows = []
for f in sorted(glob.glob(os.path.join(RED, "demand", "demand_*.json"))):
    for x in json.load(open(f, encoding="utf-8"))["included"]:
        if x["type"] != "Prevista": continue
        for v in x["attributes"]["values"]:
            rows.append((v["datetime"][:13], v["value"]))
Dm = pd.DataFrame(rows, columns=["dh", "v"]).groupby("dh").v.mean()
X1 = np.full((len(days), 24), np.nan)
for dh, v in Dm.items():
    d, h = dh[:10], int(dh[11:13])
    if d in di: X1[di[d], h] = v
# 风光日发电（实绩）→ D−2
g = {}
for f in sorted(glob.glob(os.path.join(RED, "gen_daily", "gen_*.json"))):
    for x in json.load(open(f, encoding="utf-8"))["included"]:
        t = x["attributes"]["title"]
        if t.startswith("E") and "lica" in t and "Hidro" not in t or t == "Solar fotovoltaica":
            for v in x["attributes"]["values"]:
                g[v["datetime"][:10]] = g.get(v["datetime"][:10], 0) + v["value"]
RES = pd.Series(g).reindex([d.strftime("%Y-%m-%d") for d in days]).values   # 仅记录：逐日值使 LARS 列重复，未用
# Exog2（逐小时、严格事前）：D−1 交割拍卖（D−2 已公布）的申报卖曲线上 ≤ 5 €/MWh 的卖量（≈ 可再生 + 必须运行），赋给 D 日
LV = np.full((len(days), 24), np.nan)
for y in range(2018, 2026):
    fn = os.path.join(PROC, f"sell_curves_{y}.npz")
    if not os.path.exists(fn): continue
    Z = np.load(fn)
    for key in Z.files:
        d, k = key.rsplit("_", 1); k = int(k)
        if d not in di: continue
        cv, pr = Z[key]; v = float(cv[pr <= 5].max()) if (pr <= 5).any() else 0.0
        if k <= 24: LV[di[d], k - 1] = v               # 夏令时日：23 段留 NaN 由插值补，25 段丢最后一段
X2 = np.r_[np.full((1, 24), np.nan), LV[:-1]]

def fill(A):                      # 少量缺失：同小时前后插值
    return pd.DataFrame(A).interpolate(limit_direction="both").values
nanP, nan1, nan2 = np.isnan(P).sum(), np.isnan(X1).sum(), np.isnan(X2).sum()
P, X1, X2 = fill(P), fill(X1), fill(X2)
idx = pd.date_range(days[0], periods=len(days) * 24, freq="h")
out = pd.DataFrame({"Price": P.ravel(), "Exog1": X1.ravel(), "Exog2": X2.ravel()}, index=idx)
os.makedirs(os.path.dirname(OUTCSV), exist_ok=True); out.to_csv(OUTCSV)
print(f"days {len(days)}; filled NaN: price {nanP}, demand {nan1}, res {nan2}; price mean {P.mean():.2f}; test start {days[-728].date()}")
