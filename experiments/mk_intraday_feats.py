# -*- coding: utf-8 -*-
"""G4：JEPX 時間前市場（全国，30 分）→ 目标日 D 的事前特征 data/intraday_feats.npz（F: (D,48,k)，与 Base.dates 对齐）。
出典：日本卸電力取引所（JEPX）時間前市場 取引結果（data/jepx_intraday_raw/intraday_YYYY.csv，原始文件不再分发）。
事前性：D−1 08:30 时 D−2 全天已成交（各时段闸门 = 交割前 1 小时，CSV 随成交更新）；D−1 只用时段 1–14（交割 07:00 前开始，闸门 ≤06:00）。
特征：id_d2 D−2 同时段时间前均价；prem_d2 = id_d2 − D−2 现货系统价；prem_d2_day 日均溢价；vol_d2 log 成交量；
      prem_d1e = D−1 时段 1–14 的时间前均价 − 同时段现货系统价（平均）；prem_d1e_max；id_d2_hl D−2 同时段高−低。"""
import glob, numpy as np, pandas as pd
from xpdata import Base
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
R = pd.concat([pd.read_csv(f, encoding="cp932") for f in sorted(glob.glob("data/jepx_intraday_raw/intraday_*.csv"))])
R.columns = ["date", "slot", "o", "h", "l", "c", "avg", "vol", "n"]; R["date"] = pd.to_datetime(R.date)
R = R.drop_duplicates(["date", "slot"], keep="last"); R = R[R.date.isin(pos)]
A = np.full((B.D, 48, 3), np.nan)                       # avg, vol, high−low
A[R.date.map(pos).values, R.slot.values - 1] = np.c_[R.avg.values, R.vol.values, (R.h - R.l).values]
SP = B.SP; D = B.D; F = np.full((D, 48, 7), np.nan, np.float32)
for i in range(2, D):
    d2 = A[i - 2]; prem = d2[:, 0] - SP[i - 2]
    e = A[i - 1, :14, 0] - SP[i - 1, :14]
    F[i] = np.c_[d2[:, 0], prem, np.full(48, np.nanmean(prem) if np.isfinite(prem).any() else np.nan), np.log1p(np.nan_to_num(d2[:, 1])),
                 np.full(48, np.nanmean(e) if np.isfinite(e).any() else np.nan), np.full(48, np.nanmax(e) if np.isfinite(e).any() else np.nan), d2[:, 2]]
cols = np.array(["id_d2", "prem_d2", "prem_d2_day", "vol_d2", "prem_d1e", "prem_d1e_max", "id_d2_hl"])
np.savez_compressed("data/intraday_feats.npz", F=F, cols=cols)
ok = np.isfinite(F[..., 0]).mean(1); print("覆盖：", dates[np.argmax(ok > 0)].date(), "起；最近", dates[-1].date(), "；有效天比例", round(float((ok > 0.5).mean()), 3))
print("prem_d2 中位数", np.nanmedian(F[..., 1]), "；|prem| 均值", np.nanmean(np.abs(F[..., 1])))
