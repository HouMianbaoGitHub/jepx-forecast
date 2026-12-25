import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from xpdata import Base, Fold
B=Base(); dates=pd.DatetimeIndex(B.dates)
z=np.load("data/fund_feats_exante.npz"); mg=z["margin"]; pf=z["price_fund"]
r=pd.read_parquet("out_final/marginal_explore.parquet"); r["slot"]=np.tile(np.arange(48),len(r)//48)
ho=r.pivot(index="date",columns="slot",values="head_oil"); ho.index=pd.DatetimeIndex(ho.index)
rows=[]
for fe in ["2023-12-05","2024-12-05","2025-12-05","2026-12-05"]:
    t=Fold(B,fe).test; Y=B.AP[t]; y=(Y>=30)
    fin=np.load(f"out_final/{fe}_yt1x5_dsens_bias_floor.npy"); tf=np.load(f"out_vst/{fe}_base_yt1x5_r30_s0.npy")
    hd=ho.reindex(dates[t-1]).values[:,None,:].repeat(9,1)
    sig={"最终流程预测价":fin,"TF 预测价":tf,"前一日同时段区域价":B.AP[t-1],"基本面价格":pf[t].astype(float),"基本面余量(取负)":-mg[t].astype(float),"前一日石油成本内余量(取负)":-hd}
    for k,v in sig.items():
        m=~np.isnan(v)
        if m.mean()<0.5: print(fe,k,"覆盖",round(m.mean(),2)); continue
        rows.append((fe,k,roc_auc_score(y[m],v[m]), y.mean()))
d=pd.DataFrame(rows,columns=["fold","信号","AUC","正例率"])
print(d.pivot(index="信号",columns="fold",values="AUC").round(3).assign(平均=lambda x:x.mean(1).round(3)).sort_values("平均",ascending=False).to_string())
print("≥30円 占比:", d.groupby("fold").正例率.first().round(4).to_dict())
