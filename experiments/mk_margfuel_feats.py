# -*- coding: utf-8 -*-
"""E52 边际燃料 × 燃料价（发电结构 × 燃料费的交叉项，动态版）。
E51 的 fs_ 特征只用静态火电装机比例；这里用基本面模型的事前（ex-ante，D−1 可得输入）逐区逐时段结果：
"该区该时段谁在边际"（marg_fuel：0 VRE/汲水, 1 煤, 2 LNG, 3 油, 4 稀缺, 5 由他区/联络线决定）、联络线是否顶格、火电余量。
与燃料价交叉：边际燃料的月度边际成本（M−2）、日度 LNG 指数 90 日变化。
基本面事前输出始于 2024-04-03，之前为 NaN（XGB 原生处理缺失）。
特征 (D,9,48,k)，前缀 mf_：
  mf_coal / mf_lng / mf_oil / mf_vre / mf_imp   边际燃料 one-hot
  mf_mc          边际燃料的月度边际成本（煤/LNG/油；VRE=0；其余 NaN）
  mf_lng_mc      mf_lng × mc_LNG；mf_lng_d90 = mf_lng × LNG 指数 90 日变化；mf_coal_mc = mf_coal × mc_煤
  mf_lngfrac_d   该区当日 LNG 在边际的时段比例；mf_lngfrac_nat 该时段 9 区中 LNG 在边际的比例
  mf_lngfrac_d_x_d90  mf_lngfrac_d × d90
  mf_fc_bind     东京–中部（FC）是否顶格；mf_nbind 该区相邻联络线顶格条数
  mf_head_ratio  火电余量 / 可用火电
输出 data/margfuel_feats.npz"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); D = B.D
z = np.load("data/fuelshock_feats.npz"); fc = list(z["cols"]); FS = z["F"]
d90 = FS[:, 0, fc.index("fs_lng_d90")]
mp = pd.read_csv("../fund/work/mc_params.csv").groupby("fuel")[["a", "b", "efficiency"]].median()
fm = pd.read_csv("../fund/work/fuel_monthly.csv", parse_dates=["month"]).set_index("month")
m2 = (dates.to_period("M") - 2).to_timestamp(); MC = {}
for f in ("coal", "lng", "oil"):
    s = mp.loc[f, "a"] + mp.loc[f, "b"] * fm[f] / 1000 / mp.loc[f, "efficiency"]
    MC[f] = s.reindex(s.index.union(m2.unique())).sort_index().bfill().ffill().reindex(m2).values
fp = pd.read_csv("../fund/out/fund_prices_exante.csv.gz", parse_dates=["date"])
pos = {d: i for i, d in enumerate(dates)}; ai = {a: k for k, a in enumerate(AREAS)}
fp = fp[fp.date.isin(pos.keys()) & fp.area.isin(AREAS)]
di = fp.date.map(pos).values; aa = fp.area.map(ai).values; ss = fp.slot.values - 1
def grid(v):
    G = np.full((D, 9, 48), np.nan, np.float32); G[di, aa, ss] = v; return G
MF = grid(fp.marg_fuel.values)
lines = [c[5:] for c in fp.columns if c.startswith("bind_")]
NB = np.zeros(len(fp), np.float32)
for ln in lines:
    a1, a2 = ln.split("_"); b = (fp["bind_" + ln].values != 0)
    NB += b * (fp.area.str.lower().isin([a1, a2]).values)
cols = ["mf_coal", "mf_lng", "mf_oil", "mf_vre", "mf_imp", "mf_mc", "mf_lng_mc", "mf_lng_d90", "mf_coal_mc",
        "mf_lngfrac_d", "mf_lngfrac_nat", "mf_lngfrac_d_x_d90", "mf_fc_bind", "mf_nbind", "mf_head_ratio"]
F = np.full((D, 9, 48, len(cols)), np.nan, np.float32); ok = np.isfinite(MF)
for k, code in enumerate([1, 2, 3, 0, 5]):
    F[..., k] = np.where(ok, (MF == code).astype(np.float32), np.nan)
mc3 = lambda f: np.asarray(MC[f], np.float32)[:, None, None]
F[..., 5] = np.where(MF == 1, mc3("coal"), np.where(MF == 2, mc3("lng"), np.where(MF == 3, mc3("oil"), np.where(MF == 0, 0, np.nan))))
F[..., 6] = F[..., 1] * mc3("lng"); F[..., 7] = F[..., 1] * d90[:, None, None]; F[..., 8] = F[..., 0] * mc3("coal")
fr = np.nanmean(F[..., 1], 2, keepdims=True); F[..., 9] = np.broadcast_to(fr, (D, 9, 48))
F[..., 10] = np.broadcast_to(np.nanmean(F[..., 1], 1, keepdims=True), (D, 9, 48))
F[..., 11] = F[..., 9] * d90[:, None, None]
F[..., 12] = grid((fp.bind_tokyo_chubu.values != 0).astype(np.float32))
F[..., 13] = grid(NB)
F[..., 14] = grid(fp.headroom_MW.values / np.maximum(fp.thermal_av_MW.values, 1))
np.savez_compressed("data/margfuel_feats.npz", F=F, cols=np.array(cols))
print("覆盖天数", int(np.isfinite(F[:, 0, 0, 0]).sum()), "/", D)
# 诊断：模型残差（wa 基线）与 mf 特征的关系
import glob, os
