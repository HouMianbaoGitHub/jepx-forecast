# -*- coding: utf-8 -*-
"""误差分组统计：Transformer（每月重训）在 5 个测试年上的误差按日子类型、价格水平突变、季节等分组。
每组给出：日数、MAE、平均偏差（预测−实际）、相对照搬昨天的 rMAE、占全部误差的比例。
python error_groups.py"""
import numpy as np, pandas as pd
from xpdata import Base, Fold, AREAS

B = Base(); dates = pd.DatetimeIndex(B.dates)
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
OFF = ((B.CAL[:, 5] + B.CAL[:, 6] + B.CAL[:, 7] + B.CAL[:, 8] + B.CAL[:, 9]) > 0)   # 土日・祝日・お盆・年末年始
OFF_P = np.r_[False, OFF[:-1]]; OFF_N = np.r_[OFF[1:], False]
dmean = np.nanmean(B.AP, (1, 2))                                                   # 9 区日均价

rows = []
for fe in FOLDS:
    Fd = Fold(B, fe); t = Fd.test
    P = np.mean([np.load(f"out_fc/{fe}_base_r30_s{s}.npy") for s in range(3)], 0); Y = B.AP[t]; N = B.AP[t - 1]
    for k, i in enumerate(t):
        e = np.abs(P[k] - Y[k]); en = np.abs(N[k] - Y[k])
        prev7 = dmean[i - 7:i].mean()                                              # 前 7 天均价（交易时已知到 D−1）
        rows.append(dict(fold=fe, date=dates[i], mae=e.mean(), bias=(P[k] - Y[k]).mean(), mae_naive=en.mean(), err_sum=e.sum(),
                         dow=dates[i].dayofweek, off=OFF[i], off_p=OFF_P[i], off_n=OFF_N[i],
                         hol=bool(B.CAL[i, 7]), long=bool(B.CAL[i, 8] or B.CAL[i, 9]), month=dates[i].month,
                         chg=(dmean[i] - prev7) / max(prev7, 1),                          # 事后：当天均价相对前 7 天的变化
                         shift_lag=(dmean[i - 1] - dmean[i - 8:i - 1].mean()) / max(dmean[i - 8:i - 1].mean(), 1),  # 事前可知：D−1 相对其前 7 天
                         vol=np.nanstd(Y[k], 1).mean(), floor=(Y[k] <= 0.011).mean(), level=Y[k].mean()))
D = pd.DataFrame(rows); TOT = D.err_sum.sum()


def show(title, key, order=None):
    g = D.groupby(key, observed=True)
    T = pd.DataFrame({"日数": g.size(), "MAE": g.mae.mean(), "偏差": g.bias.mean(), "rMAE": g.mae.mean() / g.mae_naive.mean(),
                      "误差占比%": g.err_sum.sum() / TOT * 100, "日数占比%": g.size() / len(D) * 100})
    if order is not None: T = T.reindex(order)
    print(f"\n== {title}"); print(T.round(3).to_string())


DOW = ["月", "火", "水", "木", "金", "土", "日"]
D["星期"] = D.dow.map(dict(enumerate(DOW)))
D["日子类型"] = np.select([D.long, D.hol & ~D.dow.isin([5, 6]), D.off & D.off_p, D.off & ~D.off_p, ~D.off & D.off_p, ~D.off & D.off_n],
                       ["长假（盂兰盆・年末年始）", "平日的祝日", "连休中（第 2 天以后）", "休日第 1 天（如周六）", "休日后第 1 个工作日（如周一）", "休日前一天（如周五）"], "普通工作日")
D["价格突变（事后）"] = pd.cut(D.chg, [-9, -0.3, -0.15, -0.05, 0.05, 0.15, 0.3, 9], labels=["跌 >30%", "跌 15–30%", "跌 5–15%", "±5%", "涨 5–15%", "涨 15–30%", "涨 >30%"])
D["前一天已出现的变化（事前可知）"] = pd.cut(D.shift_lag, [-9, -0.15, -0.05, 0.05, 0.15, 9], labels=["跌 >15%", "跌 5–15%", "±5%", "涨 5–15%", "涨 >15%"])
D["季节"] = D.month.map({12: "冬", 1: "冬", 2: "冬", 3: "春", 4: "春", 5: "春", 6: "夏", 7: "夏", 8: "夏", 9: "秋", 10: "秋", 11: "秋"})
D["日内波动（实际，円）"] = pd.qcut(D.vol, 4, labels=["最平稳 25%", "较平稳", "较剧烈", "最剧烈 25%"])
D["地板价时段比例"] = pd.cut(D.floor, [-1, 0, 0.1, 0.25, 1], labels=["0", "≤10%", "10–25%", ">25%"])

show("星期", "星期", DOW)
show("日子类型", "日子类型", ["普通工作日", "休日前一天（如周五）", "休日第 1 天（如周六）", "连休中（第 2 天以后）", "休日后第 1 个工作日（如周一）", "平日的祝日", "长假（盂兰盆・年末年始）"])
show("价格水平突变（当天均价 vs 前 7 天，事后）", "价格突变（事后）")
show("前一天已出现的变化（D−1 vs 其前 7 天，交易时已知）", "前一天已出现的变化（事前可知）")
show("季节", "季节", ["春", "夏", "秋", "冬"])
show("日内波动", "日内波动（实际，円）")
show("地板价时段比例", "地板价时段比例")
# 误差最大的 20 天
print("\n== 误差最大的 20 天")
print(D.nlargest(20, "mae")[["date", "星期", "日子类型", "mae", "bias", "mae_naive", "chg", "level"]].round(2).to_string(index=False))
# 交叉：日子类型 × 价格突变方向
D["突变方向"] = np.where(D.chg < -0.15, "跌>15%", np.where(D.chg > 0.15, "涨>15%", "平稳"))
print("\n== 日子类型 × 价格突变（MAE / 日数）")
print(D.pivot_table(index="日子类型", columns="突变方向", values="mae", aggfunc=["mean", "size"]).round(2).to_string())
D.to_csv("out_fc/error_groups_daily.csv", index=False)
