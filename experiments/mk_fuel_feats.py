# -*- coding: utf-8 -*-
"""新变量：燃料价格直接进修正层（此前只经基本面模型间接使用）。全部按公布时刻对齐到 D−1 08:30。
来源：data/fuel/fuel_daily.csv.gz（EIA/FRED/IMF/海关，行 d = d 日 0 时已公开的最新值，用 D−1 行）；
      日本銀行 時系列統計データ検索サイト API（FM08 FXERD04 東京市場 ドル・円 スポット 17 時，raw/boj/FXERD04.csv）：
      观测 t 在 t + 2 营业日 8:50 左右入库 → 目标日 D 可用条件 t + 2 营业日 ≤ D − 2（保守）。
特征 (D,k)：log 日元计 Brent、HH、亚洲 LNG（IMF 月）、海关 LNG / 煤；日银 USD/JPY；Brent 20 日变化、汇率 5 日变化、亚洲 LNG 环比、
      油价挂钩 LNG 代理（Brent×汇率 的 3–6 个月前平均，对数）；输出 data/fuel_feats.npz"""
import numpy as np, pandas as pd
from xpdata import Base
B = Base(); dates = pd.DatetimeIndex(B.dates)
hol = pd.to_datetime(pd.read_csv("data/jepx/holidays.csv").iloc[:, 0], errors="coerce").dropna()
bd = pd.offsets.CustomBusinessDay(holidays=hol)
r = [l.strip().split(",") for l in open("data/fuel/raw/boj/FXERD04.csv") if l.startswith("FXERD04")]
fx = pd.Series([float(x[-1]) if x[-1] not in ("", "ND", "null") else np.nan for x in r], index=pd.to_datetime([x[-2] for x in r])).dropna()
avail = fx.index + 2 * bd                                   # 入库日（8:50）
fxa = pd.Series(fx.values, index=avail + pd.Timedelta(days=2)).groupby(level=0).last()   # 可用于目标日 ≥ avail+2
FXB = fxa.reindex(fxa.index.union(dates)).ffill().reindex(dates).values
f = pd.read_csv("data/fuel/fuel_daily.csv.gz", parse_dates=["date"]).set_index("date").reindex(dates - pd.Timedelta(days=1)).ffill()
f.index = dates; fxu = np.where(np.isfinite(FXB), FXB, f.DEXJPUS.values)
br = np.log(f.DCOILBRENTEU.values * fxu); hh = np.log(f.DHHNGSP.values * fxu); lng = np.log(f.PNGASJPUSDM.values * fxu)
cl = np.log(f.JP_customs_LNG_JPY_per_t.values); co = np.log(f.JP_customs_coal_JPY_per_t.values)
sh = lambda x, k: np.r_[np.full(k, np.nan), x[:-k]]
oil_idx = pd.Series(br).rolling(90).mean().shift(90).values     # 3–6 个月前 Brent(日元) 平均
F = np.c_[br, hh, lng, cl, co, np.log(fxu), br - sh(br, 20), np.log(fxu) - sh(np.log(fxu), 5), lng - sh(lng, 30), oil_idx, lng - oil_idx].astype(np.float32)
cols = ["brent_jpy", "hh_jpy", "lng_asia_jpy", "lng_customs", "coal_customs", "usdjpy_boj", "brent_d20", "fx_d5", "lng_d30", "oil_idx_lng", "lng_spot_prem"]
np.savez_compressed("data/fuel_feats.npz", F=F, cols=np.array(cols))
i = dates.get_loc(pd.Timestamp("2026-12-07")); print(dict(zip(cols, np.round(F[i], 3)))); print("日银汇率覆盖比例", np.isfinite(FXB).mean().round(3))
