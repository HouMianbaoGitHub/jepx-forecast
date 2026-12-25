# -*- coding: utf-8 -*-
"""探索：出清价落在哪类机组的边际成本区间（事后诊断）。
燃料边际成本 = 海关进口单价（月）÷ 热值 × 3.6 ÷ 热效率（JPY/kWh），不含运维、碳税与运输。
热值：一般炭 25.97 GJ/t，LNG 54.6 GJ/t，原油 38.3 GJ/kL。热效率区间：煤 0.38–0.43；LNG 联合循环 0.50–0.60；LNG 汽轮机 0.36–0.40；石油 0.35–0.40。
曲线：data/jepx_bidcurves_grid.npz（系统卖/买累计量，60 个价格点，至 200 円）。
python marginal_explore.py"""
import numpy as np, pandas as pd
from xpdata import Base
B = Base(); dates = pd.DatetimeIndex(B.dates)
fu = pd.read_csv("data/fuel/fuel_daily.csv.gz", index_col=0, parse_dates=True).reindex(dates).ffill()
mc = lambda price, gj, eta: price / (gj * 1e3) * 3.6 / eta
coal = fu["JP_customs_steamcoal_JPY_per_t"].values; lng = fu["JP_customs_LNG_JPY_per_t"].values; oil = fu["JP_customs_crude_JPY_per_kl"].values
band = {"煤": (mc(coal, 25.97, .43), mc(coal, 25.97, .38)), "LNG联合循环": (mc(lng, 54.6, .60), mc(lng, 54.6, .50)),
        "LNG汽轮机": (mc(lng, 54.6, .40), mc(lng, 54.6, .36)), "石油": (mc(oil, 38.3, .40), mc(oil, 38.3, .35))}
D = len(dates); SP = B.SP
edges = {k: np.repeat(v[1][:, None], 48, 1) for k, v in band.items()}   # 每类上沿
cls = np.full(SP.shape, "", object)
cls[SP < 1] = "地板/余剰(<1)"
rest = SP >= 1
order = sorted(edges, key=lambda k: np.nanmedian(edges[k]))
lo = np.ones_like(SP)
for k in order:
    m = rest & (cls == "") & (SP <= edges[k]); cls[m] = "≤" + k + "上沿"
cls[(cls == "") & rest] = "高于所有燃料成本"
df = pd.DataFrame({"date": np.repeat(dates, 48), "slot": np.tile(np.arange(48), D), "sp": SP.ravel(), "cls": cls.ravel()})
df = df[df.date >= "2022-06-01"]; df["year"] = df.date.dt.year
print("各年燃料边际成本中位数（円/kWh，上沿）:")
print(pd.DataFrame({k: pd.Series(v[1], dates).groupby(dates.year).median() for k, v in band.items()}).loc[2022:].round(1))
print("\n出清价分类占比（%）:")
print((pd.crosstab(df.year, df.cls, normalize="index") * 100).round(1))
hi = df[df.sp >= 30]
print("\n系统价 ≥30 円的时段：", len(hi), "个；分类占比（%）:")
print((hi.groupby("year").cls.value_counts(normalize=True) * 100).round(1).unstack(fill_value=0))
# 曲线：出清点附近的“余量”
z = np.load("data/jepx_bidcurves_grid.npz"); g = z["grid"]; zd = pd.to_datetime(z["dates"].astype(str)); pos = {d: i for i, d in enumerate(dates)}
idx = np.array([pos.get(d, -1) for d in zd]); ok = idx >= 0
sell = z["sell"][ok]; buy = z["buy"][ok]; di = idx[ok]
oil_hi = edges["石油"][di]                      # (n,48)
def at(curve, p):                              # 在价格 p 处线性插值累计量
    return np.stack([[np.interp(p[i, j], g, curve[i, j]) for j in range(48)] for i in range(len(p))])
q_clear = at(buy, SP[di])                      # 出清量 ≈ 买曲线在出清价处
head_oil = at(sell, oil_hi) - q_clear          # 在石油成本上沿以内还没用上的卖量
head_200 = sell[:, :, -1] - q_clear
res = pd.DataFrame({"date": np.repeat(zd[ok], 48), "sp": SP[di].ravel(), "head_oil": head_oil.ravel(), "head_all": head_200.ravel(), "q": q_clear.ravel()})
res["sp_bin"] = pd.cut(res.sp, [0, 1, 10, 15, 20, 30, 50, 1e9])
print("\n按出清价分档：出清量、石油成本以内剩余卖量、全部剩余卖量（中位数，MWh/30分）")
print(res.groupby("sp_bin", observed=True)[["q", "head_oil", "head_all"]].median().round(0))
res.drop(columns="sp_bin").to_parquet("out_final/marginal_explore.parquet")
