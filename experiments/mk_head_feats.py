# -*- coding: utf-8 -*-
"""结构特征（事前）：前一日（D−1 交割）系统卖/买曲线上，相对燃料边际成本的“剩余卖量”。
D−1 交割的曲线在 D−2 公布，D−1 08:30 已可得；燃料价格为当时已公开的海关月度单价（fuel_daily 已按公开日对齐）。
特征（目标日 i 的 48 个时段）：
  hd_oil, hd_steam, hd_ccgt : 前一日同时段，石油/LNG 汽轮机/LNG 联合循环成本上沿以内尚未出清的卖量（MWh/30 分）
  hd_all : 前一日同时段全部剩余卖量；q_l1 : 前一日出清量
  hd_oil_min : 前一日 48 时段中 hd_oil 的最小值；sp_oil_l1 : 前一日系统价 − 石油成本上沿
  s30_l1, s50_l1 : 前一日卖曲线在 30 / 50 円 处的累计量 − 出清量
  mc_oil, mc_steam, mc_ccgt, mc_coal : 目标日的燃料边际成本上沿（円/kWh）
→ data/head_feats.npz  F (D,48,k), cols
python mk_head_feats.py"""
import numpy as np, pandas as pd
from xpdata import Base
B = Base(); dates = pd.DatetimeIndex(B.dates); D = len(dates)
fu = pd.read_csv("data/fuel/fuel_daily.csv.gz", index_col=0, parse_dates=True).reindex(dates).ffill()
mc = lambda p, gj, eta: (p / (gj * 1e3) * 3.6 / eta).values
MC = {"oil": mc(fu["JP_customs_crude_JPY_per_kl"], 38.3, .35), "steam": mc(fu["JP_customs_LNG_JPY_per_t"], 54.6, .36),
      "ccgt": mc(fu["JP_customs_LNG_JPY_per_t"], 54.6, .50), "coal": mc(fu["JP_customs_steamcoal_JPY_per_t"], 25.97, .38)}
z = np.load("data/jepx_bidcurves_grid.npz"); g = z["grid"]; zd = pd.to_datetime(z["dates"].astype(str)); zi = {d: k for k, d in enumerate(zd)}
sell = np.maximum.accumulate(z["sell"], axis=2); buy = z["buy"]
cols = ["hd_oil", "hd_steam", "hd_ccgt", "hd_all", "q_l1", "hd_oil_min", "sp_oil_l1", "s30_l1", "s50_l1", "mc_oil", "mc_steam", "mc_ccgt", "mc_coal"]
F = np.full((D, 48, len(cols)), np.nan, np.float32)
for i in range(1, D):
    for k, c in enumerate(cols[9:]): F[i, :, 9 + k] = MC[c[3:]][i]
    dp = dates[i - 1]
    if dp not in zi: continue
    a = zi[dp]; sp = B.SP[i - 1]
    q = np.array([np.interp(sp[s], g, buy[a, s]) for s in range(48)])
    S = lambda p: np.array([np.interp(p, g, sell[a, s]) for s in range(48)])
    F[i, :, 0] = S(MC["oil"][i - 1]) - q; F[i, :, 1] = S(MC["steam"][i - 1]) - q; F[i, :, 2] = S(MC["ccgt"][i - 1]) - q
    F[i, :, 3] = sell[a, :, -1] - q; F[i, :, 4] = q; F[i, :, 5] = np.nanmin(F[i, :, 0]); F[i, :, 6] = sp - MC["oil"][i - 1]
    F[i, :, 7] = S(30.0) - q; F[i, :, 8] = S(50.0) - q
np.savez_compressed("data/head_feats.npz", F=F, cols=np.array(cols))
print("ok", np.isfinite(F[..., 0]).mean().round(3))
