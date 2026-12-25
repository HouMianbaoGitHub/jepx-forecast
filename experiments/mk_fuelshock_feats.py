# -*- coding: utf-8 -*-
"""E51 燃料冲击 × 区域电源结构（东西价差的结构变量）。
诊断（E50）：2026-04 起区域间离散由 ~1.5 升至 3.5–5.7 円，与 LNG 成本约翻倍同步；东部 LNG 依赖高，西部有核电与煤。
区域火电装机结构：fund/work/unit_master.csv（OCCTO 机组，cap_model 按燃料合计，静态）。东京 LNG 占 81%、中部 66%、关西 57%、
东北 54%；四国 14%、北海道 12%。
燃料价：① 月度边际成本 mc_f（fund/work/mc_params + fuel_monthly，M−2 月，同 mk_unit_feats）；
        ② 日度可得的亚洲 LNG 指数（data/fuel_feats.npz 的 lng_asia_jpy，对数，已按公表日处理）及其 30/90 日变化。
特征 (D,9,k)，前缀 fs_：
  fs_lngsh        区域 LNG 占火电装机比例；fs_lngsh_dev 相对全国（装机加权）之差
  fs_mc_area      区域加权边际成本 Σ share_f·mc_f；fs_mc_dev 相对全国；fs_mc_ew 东（北海道/东北/东京）− 西
  fs_spread_lc    mc_LNG − mc_煤；fs_spread_x_dev = fs_spread_lc × fs_lngsh_dev
  fs_lng_lv       日度 LNG 指数（对数）；fs_lng_d30 / fs_lng_d90 30/90 日变化
  fs_shock_dev    fs_lng_d90 × fs_lngsh_dev；fs_shock_ew = fs_lng_d90 × (东 − 西 LNG 比例)
输出 data/fuelshock_feats.npz"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); D = B.D
EAST = [0, 1, 2]; WEST = [3, 4, 5, 6, 7, 8]
u = pd.read_csv("../fund/work/unit_master.csv")
cap = u[u.fuel.isin(["coal", "lng", "oil"])].pivot_table(index="area", columns="fuel", values="cap_model", aggfunc="sum").reindex(AREAS).fillna(0) / 1000
sh = cap.div(cap.sum(1), axis=0); tot = cap.sum(1)
nat = lambda v: float((v * tot).sum() / tot.sum())
mp = pd.read_csv("../fund/work/mc_params.csv").groupby("fuel")[["a", "b", "efficiency"]].median()
fm = pd.read_csv("../fund/work/fuel_monthly.csv", parse_dates=["month"]).set_index("month")
m2 = (dates.to_period("M") - 2).to_timestamp()
MC = {}
for f in ("coal", "lng", "oil"):
    s = mp.loc[f, "a"] + mp.loc[f, "b"] * fm[f] / 1000 / mp.loc[f, "efficiency"]
    s2 = s.reindex(s.index.union(m2.unique())).sort_index().bfill().ffill(); MC[f] = s2.reindex(m2).values
zf = np.load("data/fuel_feats.npz"); lv = pd.Series(zf["F"][:, list(zf["cols"]).index("lng_asia_jpy")], index=dates).ffill()
d30 = (lv - lv.shift(30)).values; d90 = (lv - lv.shift(90)).values
cols = ["fs_lngsh", "fs_lngsh_dev", "fs_mc_area", "fs_mc_dev", "fs_mc_ew", "fs_spread_lc", "fs_spread_x_dev", "fs_lng_lv", "fs_lng_d30", "fs_lng_d90",
        "fs_shock_dev", "fs_shock_ew"]
F = np.full((D, 9, len(cols)), np.nan, np.float32)
L = sh["lng"].values; Ldev = L - nat(sh["lng"]); ew_sh = L[EAST].mean() - L[WEST].mean()
for i in range(D):
    mca = sh["coal"].values * MC["coal"][i] + sh["lng"].values * MC["lng"][i] + sh["oil"].values * MC["oil"][i]
    spr = MC["lng"][i] - MC["coal"][i]
    F[i, :, 0] = L; F[i, :, 1] = Ldev; F[i, :, 2] = mca; F[i, :, 3] = mca - nat(pd.Series(mca, index=AREAS))
    F[i, :, 4] = mca[EAST].mean() - mca[WEST].mean(); F[i, :, 5] = spr; F[i, :, 6] = spr * Ldev
    F[i, :, 7] = lv.values[i]; F[i, :, 8] = d30[i]; F[i, :, 9] = d90[i]; F[i, :, 10] = d90[i] * Ldev; F[i, :, 11] = d90[i] * ew_sh
np.savez_compressed("data/fuelshock_feats.npz", F=F, cols=np.array(cols))
print("区域 LNG 比例", dict(zip(AREAS, L.round(2))))
# 检验：fs_mc_dev 与实际"区域 − 9 区均价"（日均）的关系，按年
dev = np.nanmean(B.AP, 2) - np.nanmean(B.AP, (1, 2))[:, None]
for y in range(2022, 2027):
    m = (dates.year == y)
    x = F[m, :, 3].ravel(); yv = dev[m].ravel(); ok = np.isfinite(x) & np.isfinite(yv)
    ew_act = (np.nanmean(B.AP[m][:, EAST], (1, 2)) - np.nanmean(B.AP[m][:, WEST], (1, 2)))
    print(y, f"corr(fs_mc_dev, 区域−均价) {np.corrcoef(x[ok], yv[ok])[0, 1]:+.2f}  fs_mc_ew 均值 {np.nanmean(F[m, 0, 4]):+.2f}  实际东−西 均值 {ew_act.mean():+.2f}")
