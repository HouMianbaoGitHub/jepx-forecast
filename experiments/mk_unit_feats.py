# -*- coding: utf-8 -*-
"""大型机组启停的结构化特征（E49）：在核电 v2（nuc_feats.npz）之上加入火力（煤 / LNG / 石油）停机。
机理：核电以 0.01 円投标 → 停开相当于整条供给曲线平移；火电以边际成本投标 → 停机只拿走"价格 ≥ 该燃料边际成本"的那一段。
边际成本 mc_f = a_f + b_f × 燃料价（円/MWh_th）/1000 / 效率_f，参数取基本面模型 revealed-preference 校准（fund/work/mc_params.csv）的
燃料中位数；燃料价取 fund/work/fuel_monthly.csv 的 M−2 月（保守的事前口径）。
HJKS 已知停机（B.HJ_known，截至 D−1 08:30，长期停止不计）：Δ_f = −(停机_D｜D−1 08:30 已知 − 停机_D−1｜D−2 10:00 已知)（GW，+ = 可用增加）：相对于形成 D−1 入札曲线时的信息，新增了什么。
新特征 (D,9,48,k)：
  tx_d_coal / tx_d_lng / tx_d_oil   区域该燃料可用变化（GW）；tx_d_th = 三者之和；tx_d_th_nat 全国；tx_d_th_nb 邻区
  tx_mc_coal / tx_mc_lng            当月边际成本估计（円/kWh）
  tx_dpg_th   只平移火电（按 mc 分段）后分组重新出清的价格变化
  tx_dpg_all  核电 + 火电一起平移后的价格变化；tx_flr_all 平移后是否 ≤ 0.01
  tx_d_nuc_v / tx_dpg_nuc_v  核电可用变化与重新出清价格变化的"同一截止时刻"版（nuc_feats 中 nx_* 为 B.HJ_known 差分版）
输出 data/unit_feats.npz（含 nuc_feats 的全部列）"""
import numpy as np, pandas as pd
from xpdata import Base, AREAS, FUELS
B = Base(); dates = pd.DatetimeIndex(B.dates); D = B.D
NB = [[1], [0, 2], [1, 3], [2, 4, 5], [3, 5], [3, 4, 6, 7], [5, 7, 8], [5, 6], [6]]
zn = np.load("data/nuc_feats.npz"); FN, CN = zn["F"], list(zn["cols"])
mp = pd.read_csv("../fund/work/mc_params.csv").groupby("fuel")[["a", "b", "efficiency"]].median()
fm = pd.read_csv("../fund/work/fuel_monthly.csv", parse_dates=["month"]).set_index("month")
TH = ["coal", "lng", "oil"]
MC = {}
for f in TH:
    s = mp.loc[f, "a"] + mp.loc[f, "b"] * fm[f] / 1000 / mp.loc[f, "efficiency"]
    m = (dates.to_period("M") - 2).to_timestamp()                       # M−2 月
    s2 = s.reindex(s.index.union(m.unique())).sort_index().bfill().ffill(); MC[f] = s2.reindex(m).values
# 同一截止时刻（D−1 08:30）下，D 与 D−2 两天的已知停机（GW）：避免"D−2 用 D−3 时点的已知量"造成的系统偏差
ev = pd.read_csv("data/hjks_units/outage_events.csv.gz", parse_dates=["start_dt", "published_est_jst"],
                 usecols=["unit_key", "area", "fuel", "reduction_MW", "start_dt", "effective_end_date", "flag_bad_start", "published_est_jst", "longterm"])
ev = ev[~ev.flag_bad_start.astype(bool) & ev.start_dt.notna() & ~ev.longterm.astype(bool) & ev.fuel.isin(TH + ["nuclear"])].copy()
ev["s"] = np.where(ev.start_dt.dt.hour < 12, ev.start_dt.dt.normalize(), ev.start_dt.dt.normalize() + pd.Timedelta(days=1))
ev["s"] = pd.to_datetime(ev["s"]); ev["end"] = pd.to_datetime(ev.effective_end_date)
ev = ev[(ev.end >= dates[0]) & ev.area.isin(AREAS)]
S_, E_, P_ = ev.s.values, ev.end.values, ev.published_est_jst.values
R_ = ev.reduction_MW.values / 1000.0; A_ = ev.area.map({a: k for k, a in enumerate(AREAS)}).values; U_ = pd.factorize(ev.unit_key)[0]
FU = ["nuclear"] + TH; F_ = ev.fuel.map({f: k for k, f in enumerate(FU)}).values
OUT = np.zeros((D, 2, 9, len(FU)))
# [:,0] = 目标日 D 的停机（截至 D−1 08:30 已知）；[:,1] = D−1 的停机（截至 D−2 10:00 已知 = 形成 D−1 入札曲线时的信息）
for i in range(2, D):
    for j, (t, cut) in enumerate(((dates[i], dates[i] - pd.Timedelta(days=1) + pd.Timedelta(hours=8, minutes=30)),
                                  (dates[i] - pd.Timedelta(days=1), dates[i] - pd.Timedelta(days=2) + pd.Timedelta(hours=10)))):
        tt = np.datetime64(t); m = (P_ <= np.datetime64(cut)) & (S_ <= tt) & (E_ >= tt)
        if not m.any(): continue
        u = pd.DataFrame({"u": U_[m], "a": A_[m], "f": F_[m], "r": R_[m]}).groupby(["u", "a", "f"]).r.max().groupby(level=[1, 2]).sum()
        OUT[i, j][u.index.get_level_values(0).astype(int), u.index.get_level_values(1).astype(int)] = u.values
HJ = {f: None for f in TH}
DLT = {f: -(OUT[:, 0, :, FU.index(f)] - OUT[:, 1, :, FU.index(f)]) for f in FU}   # 可用变化（GW，+ = 增加）
zs = np.load("data/jepx_splitcurves_grid.npz"); sd = pd.to_datetime(zs["dates"].astype(str)); spos = {d: k for k, d in enumerate(sd)}
GRID = zs["grid"]; GID = zs["gid"]; GS = zs["gsell"]; GB = zs["gbuy"]
def clear(sell, buy):
    ex = sell - buy
    if not np.isfinite(ex).all(): return np.nan
    if ex[0] >= 0: return GRID[0]
    j = np.argmax(ex >= 0)
    if ex[j] < 0: return GRID[-1]
    return GRID[j - 1] + (GRID[j] - GRID[j - 1]) * (-ex[j - 1]) / (ex[j] - ex[j - 1])
cols = ["tx_d_nuc_v", "tx_dpg_nuc_v", "tx_d_coal", "tx_d_lng", "tx_d_oil", "tx_d_th", "tx_d_th_nat", "tx_d_th_nb", "tx_mc_coal", "tx_mc_lng", "tx_dpg_th", "tx_dpg_all", "tx_flr_all"]
F = np.full((D, 9, 48, len(cols)), np.nan, np.float32)
for i in range(32, D):
    d = {f: DLT[f][i] for f in TH}; dn = DLT["nuclear"][i]
    th = d["coal"] + d["lng"] + d["oil"]
    v = np.stack([d["coal"], d["lng"], d["oil"], th, np.full(9, th.sum()), np.array([th[n].sum() for n in NB]),
                  np.full(9, MC["coal"][i]), np.full(9, MC["lng"][i])], -1)
    F[i, :, :, 2:10] = v[:, None, :]; F[i, :, :, 0] = dn[:, None]
    k = spos.get(dates[i] - pd.Timedelta(days=1))
    if k is None: continue
    step = {f: (GRID >= MC[f][i]).astype(float) for f in TH}            # 该燃料的供给只在 p ≥ mc 处存在
    for t in range(48):
        g = GID[k, t]
        for a in range(9):
            grp = np.where(g == g[a])[0]
            sth = sum(d[f][grp].sum() * 1000.0 * step[f] for f in TH); snu = dn[grp].sum() * 1000.0
            p0 = clear(GS[k, t, a], GB[k, t, a])
            F[i, a, t, 1] = clear(GS[k, t, a] + snu, GB[k, t, a]) - p0
            F[i, a, t, 10] = clear(GS[k, t, a] + sth, GB[k, t, a]) - p0
            p2 = clear(GS[k, t, a] + sth + snu, GB[k, t, a]); F[i, a, t, 11] = p2 - p0; F[i, a, t, 12] = float(p2 <= 0.011)
FF = np.concatenate([FN, F], -1)
np.savez_compressed("data/unit_feats.npz", F=FF, cols=np.array(CN + cols))
print("列数", FF.shape[-1])
e = np.abs(F[:, 0, 0, cols.index("tx_d_th_nat")]) >= 0.5
print("全国火电可用变化 |Δ|≥0.5 GW 的天数", int(e.sum()), "/", int(np.isfinite(F[:, 0, 0, 4]).sum()))
for c in ("tx_dpg_nuc_v", "tx_dpg_th", "tx_dpg_all"):
    x = F[..., cols.index(c)]; print(c, "均值", np.nanmean(x).round(3), "|x|>0.5 比例", np.nanmean(np.abs(x) > 0.5).round(3))
