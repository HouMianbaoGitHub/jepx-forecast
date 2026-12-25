# -*- coding: utf-8 -*-
"""慢变量（经济 + 供给结构）→ 目标日 D 的事前特征。两个输出：
1) data/econ_feats.npz  (D,9,k)
   · 景気ウォッチャー（内閣府，季節調整値，地域別）现状 DI 与先行き DI。原始 data/econ_raw/watcher5.xlsx（不再分发）。
     事前性：调查月 M 于 M+1 月第 6–9 个营业日公表 → 保守地从 M+1 月 15 日起可用。季调值会被事后修订 → 回测略乐观。
     地区对应：北海道/東北/関東(→東京)/東海(→中部)/北陸/近畿(→関西)/中国/四国/九州。
     特征：w_cur、w_out、w_cur_d（较上月）、w_gap = 先行き − 现状、w_cur_nat、w_out_nat
   · 国債金利（財務省 jgbcm_all.csv / jgbcm.csv，每日，翌営業日 09:30 公表）。事前性：基准日 t 在 next_bday(t) ≤ D−2 时可用。
     特征：jgb10、jgb2、jgb10_d20（较 20 个营业日前）、jgb_slope = 10y − 2y
2) data/structx_feats.npz (D,9,k)：由 TSO 实绩（截至 D−2）推算的供给结构
   · bat_max28 = 蓄电池出力 28 日最大值（GW，代表装机增长）；bat_rng_d2 = D−2 蓄电池出力 max − min
   · pv_max28 = 光伏（含抑制量）28 日最大值（GW）；pv_g365 = pv_max28 / 365 日前的同值 − 1
   · wd_max28 = 风电（含抑制量）28 日最大值；nuc_d2 = D−2 核电平均（GW）；th_max28 = 火力 28 日最大值
   python mk_slow_feats.py"""
import os, numpy as np, pandas as pd
from xpdata import Base, AREAS
B = Base(); dates = pd.DatetimeIndex(B.dates); D = B.D
RAW = "data/econ_raw"

# ---------------------------------------------------------------- 景気ウォッチャー
REG = {"Hokkaido": 4, "Tohoku": 5, "Tokyo": 6, "Chubu": 11, "Hokuriku": 12, "Kansai": 13, "Chugoku": 14, "Shikoku": 15, "Kyushu": 16}
def watcher(sheet):
    d = pd.read_excel(os.path.join(RAW, "watcher5.xlsx"), sheet_name=sheet, header=None)
    d = d.iloc[6:]; d = d[pd.to_numeric(d[2], errors="coerce").notna()].copy()
    yr = d[1].astype(str).str.extract(r"(\d{4})")[0].astype(float).ffill()
    d["m"] = pd.to_datetime(dict(year=yr.astype(int), month=d[2].astype(int), day=1))
    out = pd.DataFrame({a: pd.to_numeric(d[c], errors="coerce").values for a, c in REG.items()}, index=d["m"].values)
    out["nat"] = pd.to_numeric(d[3], errors="coerce").values
    return out
cur, outl = watcher("地域別（現状)"), watcher("地域別（先行き)")
avail = lambda m: m + pd.offsets.MonthBegin(1) + pd.Timedelta(days=14)    # 调查月 → 可用日
def asof(series_df):                                                       # 每个 D：D−1 当天已公表的最新月
    s = series_df.copy(); s.index = [avail(pd.Timestamp(m)) for m in s.index]; s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(dates)).sort_index().ffill().reindex(dates - pd.Timedelta(days=1)).set_axis(dates)
C, O = asof(cur), asof(outl)
Cp = asof(cur.shift(1))
# ---------------------------------------------------------------- 国債金利
def era(s):
    g = {"S": 1925, "H": 1988, "R": 2018}[s[0]]; y, m, dd = s[1:].split(".")
    return pd.Timestamp(int(y) + g, int(m), int(dd))
J = []
for fn in ("jgbcm_all.csv", "jgbcm.csv"):
    p = os.path.join(RAW, fn)
    if os.path.exists(p):
        t = pd.read_csv(p, encoding="cp932", skiprows=1)
        t = t[t.iloc[:, 0].astype(str).str.match(r"^[SHR]\d+\.\d+\.\d+$")]
        t.index = [era(x) for x in t.iloc[:, 0]]
        J.append(t[["2年", "10年"]].apply(pd.to_numeric, errors="coerce"))
J = pd.concat(J); J = J[~J.index.duplicated(keep="last")].sort_index()
bd = pd.offsets.BusinessDay(1)
J["pub"] = [t + bd for t in J.index]                                       # 翌営業日 09:30 公表（节假日未计 → 偏保守不足处可接受）
J["d20"] = J["10年"] - J["10年"].shift(20)
jj = J.set_index("pub")[["2年", "10年", "d20"]]; jj = jj[~jj.index.duplicated(keep="last")]
jj = jj.reindex(jj.index.union(dates)).sort_index().ffill().reindex(dates - pd.Timedelta(days=2)).set_axis(dates)  # pub ≤ D−2
ecols = ["w_cur", "w_out", "w_cur_d", "w_gap", "w_cur_nat", "w_out_nat", "jgb10", "jgb2", "jgb10_d20", "jgb_slope"]
E = np.full((D, 9, len(ecols)), np.nan, np.float32)
for a, ar in enumerate(AREAS):
    E[:, a, 0] = C[ar].values; E[:, a, 1] = O[ar].values; E[:, a, 2] = C[ar].values - Cp[ar].values
    E[:, a, 3] = O[ar].values - C[ar].values; E[:, a, 4] = C["nat"].values; E[:, a, 5] = O["nat"].values
    E[:, a, 6] = jj["10年"].values; E[:, a, 7] = jj["2年"].values; E[:, a, 8] = jj["d20"].values
    E[:, a, 9] = jj["10年"].values - jj["2年"].values
np.savez_compressed("data/econ_feats.npz", F=E, cols=np.array(ecols))
print("econ：最后可用 watcher 月份", cur.index.max().date(), "；JGB 至", J.index.max().date())
print(pd.DataFrame(E[-5:, 2, :], index=dates[-5:].date, columns=ecols).round(2).to_string())

# ---------------------------------------------------------------- 供给结构（TSO）
V = ["battery", "pv", "wind", "nuclear", "thermal"]
H = np.full((D, 9, len(V), 24), np.nan); pos = {d: i for i, d in enumerate(dates)}
for a, ar in enumerate(AREAS):
    t = pd.read_csv(os.path.join("data", "tso", f"{ar}.csv.gz"))
    t["datetime"] = pd.to_datetime(t["datetime"].str.slice(0, 19)); z = lambda c: t[c].fillna(0.0)
    t["pv"] = z("solar") + z("solar_curtailed"); t["wind"] = z("wind") + z("wind_curtailed")
    h = t.set_index("datetime")[V].resample("h").mean() / 1000.0
    di = np.array([pos.get(x, -1) for x in h.index.normalize()]); ok = di >= 0
    for k, v in enumerate(V): H[di[ok], a, k, h.index.hour.values[ok]] = h[v].values[ok]
with np.errstate(all="ignore"):
    dmax = np.nanmax(H, -1); dmin = np.nanmin(H, -1); dmean = np.nanmean(H, -1)          # (D,9,V)
roll = lambda x, w: pd.DataFrame(x).rolling(w, min_periods=max(3, w // 4)).max().values[:, 0]
scols = ["bat_max28", "bat_rng_d2", "pv_max28", "pv_g365", "wd_max28", "nuc_d2", "th_max28"]
S = np.full((D, 9, len(scols)), np.nan, np.float32)
for a in range(9):
    bm = roll(dmax[:, a, 0], 28); pm = roll(dmax[:, a, 1], 28); wm = roll(dmax[:, a, 2], 28); tm = roll(dmax[:, a, 4], 28)
    sh = lambda x, k=2: np.r_[np.full(k, np.nan), x[:-k]]                                    # 截至 D−2
    S[:, a, 0] = sh(bm); S[:, a, 1] = sh(dmax[:, a, 0] - dmin[:, a, 0]); S[:, a, 2] = sh(pm)
    S[:, a, 3] = sh(pm / np.r_[np.full(365, np.nan), pm[:-365]] - 1); S[:, a, 4] = sh(wm)
    S[:, a, 5] = sh(dmean[:, a, 3]); S[:, a, 6] = sh(tm)
np.savez_compressed("data/structx_feats.npz", F=S, cols=np.array(scols))
yy = [pd.Timestamp(f"{y}-06-30") for y in range(2021, 2027)]
for k in (0, 2):
    print(scols[k], "（各年 6/30，9 区）"); print(pd.DataFrame(S[[pos[y] for y in yy], :, k], index=[y.year for y in yy], columns=AREAS).round(2).to_string())
