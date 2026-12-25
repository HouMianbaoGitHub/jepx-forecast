# -*- coding: utf-8 -*-
"""入札カーブ（全国カーブ = 分断エリア連番が空）から受渡日 × 48 コマの特徴量を作る。
出典：日本卸電力取引所（JEPX）入札カーブ。曲線は「その価格以下の売り入札累積 / その価格以上の買い入札累積」(MW)。
出力 data/jepx_bidcurves_features.csv.gz：
  date, slot, p_clear, q_clear      交点（売累積 ≥ 買累積 となる最初の価格）と量
  sell_001                          0.01 円以下の売り（成行売り：FIT 送配電買取分・必須運転など）
  sell_tot, buy_tot                 全売り量・全買い量（買いは最低価格での累積 = 価格非弾力分を含む全量）
  buy_at_{20,30,50}                 各価格以上の買い累積（高価格でも買う量 ≈ 価格非弾力な需要）
  sell_at_{5,10,15,20,30,50}        各価格以下の売り累積
  slope_up                          交点から +2 円での売り増分（MW/円）：供給曲線の傾き
python bidcurve_features.py"""
import glob, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data", "jepx_bidcurves")
PX = [5, 10, 15, 20, 30, 50]
rows = []
for fn in sorted(glob.glob(os.path.join(D, "*.csv.gz"))):
    x = pd.read_csv(fn, encoding="utf-8")
    x.columns = ["date", "slot", "price", "sell", "buy", "split"]
    x = x[x.split.isna()]
    for s, g in x.groupby("slot"):
        p, se, bu = g.price.values, g.sell.values, g.buy.values
        o = np.lexsort((se, p)); p, se, bu = p[o], se[o], bu[o]
        i = int(np.argmax(se >= bu)) if (se >= bu).any() else len(p) - 1
        sell_at = lambda v: float(se[p <= v].max()) if (p <= v).any() else 0.0
        r = {"date": str(g.date.iloc[0]), "slot": int(s), "p_clear": p[i], "q_clear": float(min(se[i], bu[i])),
             "sell_001": sell_at(0.01), "sell_tot": float(se.max()), "buy_tot": float(bu.max()),
             "slope_up": (sell_at(p[i] + 2) - sell_at(p[i])) / 2}
        r.update({f"sell_at_{v}": sell_at(v) for v in PX})
        r.update({f"buy_at_{v}": float(bu[p >= v].max()) if (p >= v).any() else 0.0 for v in (20, 30, 50)})
        rows.append(r)
F = pd.DataFrame(rows); F["date"] = pd.to_datetime(F.date, format="%Y%m%d")
fo = os.path.join(HERE, "data", "jepx_bidcurves_features.csv.gz"); F.to_csv(fo, index=False, float_format="%.2f")
print(fo, F.shape, F.date.min().date(), F.date.max().date())
