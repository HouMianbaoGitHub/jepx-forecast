# -*- coding: utf-8 -*-
"""价格误差的“不可约下限”分解（2025-04 起，OCCTO 翌々日 30 分需求预测可得的时期）。
ε = OCCTO D−2 需求预测 − TSO 实际需求（9 区合计，MW）。在目标日的真实阶梯入札曲线上把买方曲线平移 ε（curve_sens.npz 的
P(δ)，δ∈±3 GW，线性插值，超出范围截断），得到仅由需求误差引起的系统价变化 ΔP_dem = P(ε) − P(0)。
与最终流程（yt1x5_dsens_bias_floor，9 区平均作为系统价预测）的系统价误差比较。
假设：需求误差 1:1 平移净买入曲线（大电力公司的剩余卖量随自身需求增减）；卖方曲线不变。
python error_floor.py"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
oc = pd.read_csv("data/occto/reserve_margin.csv.gz", usecols=["datetime", "area", "vintage", "demand_forecast_MW"])
oc = oc[oc.vintage.str.startswith("D-2") & oc.area.isin(AREAS)]
oc["datetime"] = pd.to_datetime(oc.datetime); fc = oc.groupby("datetime").demand_forecast_MW.sum()
fc = fc[fc.groupby(fc.index.normalize()).transform("size") == 48]
cs = np.load("data/curve_sens.npz"); DL = cs["deltas"]; PD = cs["Pd"]; cd = pd.to_datetime(cs["dates"].astype(str)); ci = {d: k for k, d in enumerate(cd)}
rows = []
for y in (2025, 2026):
    fe = f"{y}-12-05"; i1 = pos[pd.Timestamp(fe)]; P = np.load(f"out_final/{fe}_yt1x5_dsens_bias_floor.npy"); nd = len(P)
    for k in range(nd):
        i = i1 - nd + 1 + k; d = dates[i]
        if d not in ci: continue
        f = fc.reindex(pd.date_range(d, periods=48, freq="30min")).values
        if np.isnan(f).any(): continue
        act = np.repeat(np.nansum(B.F[i, :, 0, :], 0), 2)                 # TSO 实际需求（小时均值 → 两个 30 分）
        if np.isnan(act).any() or (act == 0).any(): continue
        eps = f - act; c = PD[ci[d]]
        for s in range(48):
            if np.isnan(c[s]).any(): continue
            dp = np.interp(np.clip(eps[s], DL[0], DL[-1]), DL, c[s]) - c[s][DL == 0][0]
            rows.append((y, d, s, B.SP[i, s], eps[s], act[s], dp, P[k, :, s].mean()))
d = pd.DataFrame(rows, columns=["年", "date", "slot", "sp", "eps", "dem", "dP_dem", "pred"])
d["model_err"] = (d.pred - d.sp).abs(); d["floor"] = d.dP_dem.abs()
print(f"样本 {len(d)} 时段（{d.date.min().date()} 〜 {d.date.max().date()}）")
print(f"需求误差：MAPE {100*np.mean(np.abs(d.eps)/d.dem):.2f}%  平均绝对 {np.mean(np.abs(d.eps)):.0f} MW  偏差 {d.eps.mean():+.0f} MW")
print(f"系统价：模型 MAE {d.model_err.mean():.3f}  需求误差引起的价格误差 {d.floor.mean():.3f}  → 占比 {100*d.floor.mean()/d.model_err.mean():.0f}%")
print(f"相关：|模型误差| 与 |需求引起误差| Spearman {d.model_err.corr(d.floor, method='spearman'):.3f}")
d["档"] = pd.cut(d.sp, [-1, 5, 10, 15, 20, 30, 1e9], labels=["<5", "5–10", "10–15", "15–20", "20–30", "≥30"])
g = d.groupby("档", observed=True).agg(n=("sp", "size"), 模型MAE=("model_err", "mean"), 需求引起=("floor", "mean"))
g["占比%"] = (100 * g.需求引起 / g.模型MAE).round(0); print(g.round(3).to_string())
d["方向一致"] = np.sign(d.pred - d.sp) == np.sign(d.dP_dem)
nz = d.floor > 0.05
print(f"需求引起误差 >0.05 円 的时段中，模型误差方向与之相同的比例 {100*d.loc[nz,'方向一致'].mean():.1f}%（独立则约 50%）")
# 反事实：若把需求引起的部分从模型误差中扣除
res = (d.pred - d.sp) - d.dP_dem
print(f"反事实（扣除需求误差的影响）：MAE {d.model_err.mean():.3f} → {res.abs().mean():.3f}")
d.to_parquet("out_final/error_floor.parquet")
