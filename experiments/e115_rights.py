# -*- coding: utf-8 -*-
"""E115-H：周间接送电权的价差在拍卖时点能否预测（journal.md 预登记）。只用价格。输出 runs/e115/"""
import os, numpy as np, pandas as pd
from xpdata import Base, AREAS
from dm_hac import dm_from_diff
os.makedirs("runs/e115",exist_ok=True); B=Base(); L=["# E115-H（e115_rights.py 生成）",""]
D=pd.DatetimeIndex([pd.Timestamp(x) for x in B.dates]); P=pd.DataFrame(np.nanmean(B.AP,2),index=D,columns=AREAS)
R=[("Hokkaido","Tohoku"),("Tohoku","Hokkaido"),("Tohoku","Tokyo"),("Tokyo","Chubu"),("Chubu","Tokyo"),("Chugoku","Kansai"),("Shikoku","Kansai"),("Shikoku","Chugoku"),("Kyushu","Chugoku")]
G=pd.DataFrame({f"{a}→{b}":P[b]-P[a] for a,b in R}); M=G.resample("MS").mean(); per=lambda y,m:pd.Timestamp(y+(m-1)//12,(m-1)%12+1,1)
rows=[]
for fr in pd.date_range("2022-12-09","2026-12-04",freq="W-FRI"):
    y,x=fr.year,fr.month; w=G.loc[fr-pd.Timedelta(days=6):fr]; assert len(w)==7,fr
    cut=per(y,x-2)+pd.Timedelta(days=18); st=fr-pd.Timedelta(days=6)
    for k in G:
        a1,a2,a3=M.at[per(y-1,x),k],M.at[per(y,x-3),k],M.at[per(y-1,x-3),k]; y12=G.loc[per(y-1,x-2):per(y,x-2)-pd.Timedelta(days=1),k].mean()
        if a1<=0 or a2<0 or a3<0: r=0.
        elif a2==0 or a3==0: r=a1
        else: r=a1*a2/a3
        r=max(0.,min(r,y12,2*a1)) if r>0 else 0.
        rows.append(dict(week=fr,right=k,test=fr.year+(fr.month==12 and fr.day>=6),pay=w[k].mean(),offer=max(.01,r/3),zero=0.,rule=r,lastyear=a1,recent=G.loc[cut-pd.Timedelta(days=27):cut,k].mean(),year=y12,week1=G.loc[st-pd.Timedelta(days=8):st-pd.Timedelta(days=2),k].mean()))
T=pd.DataFrame(rows); T.to_csv("runs/e115/rights_weeks.csv",index=False,encoding="utf-8-sig"); F=["zero","rule","lastyear","recent","year","week1"]
def out(t,d,n): d.to_csv(f"runs/e115/{n}.csv",encoding="utf-8-sig"); L.extend([f"## {t}","",d.round(3).to_markdown(),""]); print(t); print(d.round(3).to_string())
E=T[F].sub(T.pay,axis=0); A=E.abs(); S=E**2; T["per"]=np.where(T.test<2026,T.test.astype(str),np.where(T.week<"2026-04-04","2026a","2026b"))
Q=[]
for p,i in [*[(p,T.per==p) for p in("2023","2024","2025","2026a","2026b")],("all",T.test>0)]:
    r=dict(period=p,weeks=T[i].week.nunique(),mean_abs_pay=T.pay[i].abs().mean())
    for f in F: r["mae_"+f]=A.loc[i,f].mean(); r["rmse_"+f]=S.loc[i,f].mean()**.5
    Q.append(r)
out("合并 MAE/RMSE",pd.DataFrame(Q).set_index("period").T,"pooled")
out("各方向 MAE（全期）",pd.concat([A.groupby(T.right,sort=False).mean(),T.groupby("right",sort=False).pay.agg(["mean","std"])],axis=1),"by_right"); out("各方向 RMSE（全期）",S.groupby(T.right,sort=False).mean()**.5,"by_right_rmse")
Q=[]
for ln,X in(("MAE",A),("MSE",S)):
    W=X.groupby(T.week).mean()
    for p,i in(("all",W.index>"2000"),("to Mar 2026",W.index<"2026-04-04"),("Apr–Dec 2026",W.index>="2026-04-04")):
        for a,b in(("zero","rule"),("zero","lastyear"),("zero","recent"),("zero","year"),("zero","week1"),("rule","recent"),("rule","lastyear"),("rule","year"),("recent","week1")):
            z,pv,m=dm_from_diff((W[a]-W[b])[i],12 if i.sum()>100 else 6); Q.append(dict(loss=ln,period=p,a=a,b=b,diff=m,pct=100*m/W[a][i].mean(),dm=z,p=pv))
out("DM（正 = b 更好）",pd.DataFrame(Q).set_index(["loss","period","a","b"]),"dm")
T["gain"]=T.pay-T.offer; T["above"]=T.pay>T.offer
g=T.groupby("per").agg(pay=("pay","mean"),offer=("offer","mean"),gain=("gain","mean"),above=("above","mean")); out("支付与挂牌价，按期",g,"offer")
out("支付与挂牌价，按方向×年",T.groupby(["right","per"],sort=False).agg(pay=("pay","mean"),implied=("rule","mean"),offer=("offer","mean"),above=("above","mean")).unstack(),"offer_right")
open("runs/e115/summary.md","w",encoding="utf-8").write("\n".join(L))
