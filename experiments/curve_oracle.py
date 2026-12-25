import numpy as np, pandas as pd
from xpdata import Base, Fold
B=Base(); dates=pd.DatetimeIndex(B.dates); pos={d:i for i,d in enumerate(dates)}
z=np.load("data/jepx_bidcurves_grid.npz"); g=z["grid"]; zd=pd.to_datetime(z["dates"].astype(str))
zi={d:i for i,d in enumerate(zd)}; sell=z["sell"]; buy=z["buy"]
def inv(curve,q):   # 卖曲线上累计量达到 q 的最低价格
    return np.interp(q, curve, g)
rows=[]
for fe in ["2023-12-05","2024-12-05","2025-12-05","2026-12-05"]:
    t=Fold(B,fe).test; fin=np.load(f"out_final/{fe}_yt1x5_dsens_bias_floor.npy")
    for k,di in enumerate(t):
        d=dates[di]; dp=dates[di-1]
        if d not in zi or dp not in zi: continue
        a,b=zi[d],zi[dp]
        for s in range(48):
            sp=B.SP[di,s]; q=np.interp(sp,g,buy[a,s])               # 当日出清量
            p_or=inv(np.maximum.accumulate(sell[b,s]),q)               # 用前一日卖曲线查价
            p_same=inv(np.maximum.accumulate(sell[a,s]),q)             # 当日卖曲线（检验网格精度）
            rows.append((fe,sp,p_or,p_same,fin[k,:,s].mean(),B.SP[di-1,s]))
d=pd.DataFrame(rows,columns=["fold","sp","前日曲线+真实量","当日曲线+真实量","最终流程(区域均)","前日价"])
d["档"]=pd.cut(d.sp,[-1,5,10,15,20,30,1e9],labels=["<5","5–10","10–15","15–20","20–30","≥30"])
cols=["前日曲线+真实量","当日曲线+真实量","最终流程(区域均)","前日价"]
print("系统价 MAE（按实际系统价分档）:")
print(d.groupby("档",observed=True).apply(lambda x: pd.Series({c:np.abs(x[c]-x.sp).mean() for c in cols}|{"n":len(x)})).round(2))
print("偏差 ≥30:", {c: round((d[d.sp>=30][c]-d[d.sp>=30].sp).mean(),2) for c in cols})
