# -*- coding: utf-8 -*-
"""E109：论文主线检验（见 journal.md 预登记）。输出 runs/e109/*.csv 与 runs/e109/summary.md"""
import os; os.environ["XP_FLOORDIR"]="out_fcw"
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import spearmanr
exec(open("master_table.py",encoding="utf-8").read().split("ROWS = [")[0])
from xpdata import AREAS
os.makedirs("runs/e109",exist_ok=True); L=["# E109 结果（e109_split.py 生成）",""]
def out(t,df,fn,r=3):
    df.to_csv(f"runs/e109/{fn}.csv",encoding="utf-8-sig"); L.extend([f"## {t}","",df.round(r).to_markdown(),""])
EDGES=[(0,1),(1,2),(2,3),(3,4),(3,5),(4,5),(5,6),(5,7),(6,7),(6,8)]
EN=["Hokkaido-Tohoku","Tohoku-Tokyo","Tokyo-Chubu","Chubu-Hokuriku","Chubu-Kansai","Hokuriku-Kansai","Kansai-Chugoku","Kansai-Shikoku","Chugoku-Shikoku","Chugoku-Kyushu"]
def nz(Y):
    lab=np.tile(np.arange(9)[None,:,None],(len(Y),1,48))
    for _ in range(9):
        for a,b in EDGES:
            eq=np.abs(Y[:,a]-Y[:,b])<.005; m=np.minimum(lab[:,a],lab[:,b]); lab[:,a]=np.where(eq,m,lab[:,a]); lab[:,b]=np.where(eq,m,lab[:,b])
    s=np.sort(lab,1); return 1+(np.diff(s,axis=1)!=0).sum(1)
dates=pd.DatetimeIndex(B.dates); T=np.concatenate([span(f) for f in FOLDS]); Y=B.AP[T]; D=dates[T]; yr=np.repeat([2023,2024,2025,2026],365)
N=nz(Y); pre=D<"2026-04-01"
M={"Naive D-1":B.AP[T-1],"Naive D-7":B.AP[T-7]}
for k,f in {"LEAR":None,"LSTM":ld_bench("lstm_r30"),"GRU":ld_bench("gru_r30"),"Transformer":lambda fe:np.load(f"out_p3w/{fe}_base_yt1x5_r30_s0.npy"),"Final":ld_final_from_split("yt1x5f_dsensq_wa_p3w")}.items():
    try:
        if k=="LEAR": f=ld_lear([x for x in ["base"]][0])
        M[k]=np.concatenate([f(fe) for fe in FOLDS])
    except Exception as e: print("skip",k,repr(e))
def parts(P):
    e=P-Y; lv=e.mean(1); s=e-lv[:,None]; E_=e[:,:3].mean(1); W_=e[:,3:].mean(1)
    ew=(3*(E_-lv)**2+6*(W_-lv)**2)/9; ie=((e[:,:3]-E_[:,None])**2).sum(1)/9; iw=((e[:,3:]-W_[:,None])**2).sum(1)/9
    return e,lv,s,ew,ie,iw
# A
R=[]
for nm,P in M.items():
    e,lv,s,ew,ie,iw=parts(P); assert np.allclose((e**2).mean(1),lv**2+ew+ie+iw)
    for lab,m in [(y,yr==y) for y in (2023,2024,2025,2026)]+[("2026 pre-Apr",(yr==2026)&pre),("2026 post-Apr",(yr==2026)&~pre),("all",yr>0)]:
        mse=(e[m]**2).mean(); R.append(dict(model=nm,period=lab,MAE=np.abs(e[m]).mean(),MSE=mse,level_MAE=np.abs(lv[m]).mean(),shape_MAE=np.abs(s[m]).mean(),
          share_shape=(s[m]**2).mean()/mse,share_EW=ew[m].mean()/mse,share_inE=ie[m].mean()/mse,share_inW=iw[m].mean()/mse,ratio=np.abs(s[m]).mean()/np.abs(lv[m]).mean()))
R=pd.DataFrame(R); out("A/C 各模型分解（MSE 份额）",R.set_index(["model","period"]),"decomp")
# B
e,lv,s,*_=parts(M["Final"]); z=np.load("data/curve_feats_yt1x5f.npz"); C=list(z["cols"]); tw=(z["F"][...,C.index("tup2")]+z["F"][...,C.index("tdn2")])[T]
d=pd.DataFrame(dict(date=D,yr=yr,zones=N.mean(1),split=(N>1).mean(1),shape=np.abs(s).mean((1,2)),level=np.abs(lv).mean(1),price=Y.mean((1,2)),tw=np.nanmean(tw,(1,2)),
   disp=np.abs(Y-Y.mean(1,keepdims=True)).mean((1,2)))); d["mon"]=d.date.dt.month; d["ym"]=d.date.dt.to_period("M")
d.to_parquet("runs/e109/daily.parquet")
res=[]
for lab,x in [("pre-Apr 2026",d[d.date<"2026-04-01"]),("all",d)]:
    g=x.groupby("ym")[["zones","shape","level","price","disp"]].mean()
    for t in ("shape","level"):
        r=spearmanr(g[t],g.zones); X=pd.concat([x[["zones","price","tw"]],pd.get_dummies(x.mon,prefix="m",drop_first=True),pd.get_dummies(x.yr,prefix="y",drop_first=True)],axis=1).astype(float)
        o=sm.OLS(x[t].values,sm.add_constant(X),missing="drop").fit(cov_type="HAC",cov_kwds={"maxlags":14})
        res.append(dict(sample=lab,target=t,n_months=len(g),rho=r.statistic,p_rho=r.pvalue,b_zones=o.params["zones"],se=o.bse["zones"],p_b=o.pvalues["zones"],mean=x[t].mean()))
out("B 断点前后：形状/水平误差与价格区数",pd.DataFrame(res).set_index(["sample","target"]),"break",4)
# D
G=np.minimum(N,6); a=np.abs(s).mean(1); R=[]
tab=lambda m:(np.array([(G[m]==k).mean() for k in range(1,7)]),np.array([a[m][G[m]==k].mean() if (G[m]==k).any() else 0 for k in range(1,7)]))
for y0,y1,m1 in [(2023,2024,yr==2024),(2024,2025,yr==2025),(2023,2025,yr==2025),(2025,"2026pre",(yr==2026)&pre),(2025,2026,yr==2026)]:
    w0,v0=tab(yr==y0); w1,v1=tab(m1); R.append(dict(pair=f"{y0}->{y1}",total=w1@v1-w0@v0,composition=((w1-w0)*(v0+v1)/2).sum(),intensity=((v1-v0)*(w0+w1)/2).sum()))
out("D 构成/强度",pd.DataFrame(R).set_index("pair"),"shiftshare")
R=[]
for y in (2023,2024,2025,2026):
    m=yr==y; w,v=tab(m); dp=np.abs(Y-Y.mean(1,keepdims=True)).mean(1)
    R.append(dict(year=y,**{f"w{k+1}":w[k] for k in range(6)},**{f"s{k+1}":v[k] for k in range(6)},disp=dp[m].mean(),shape=a[m].mean(),rel=a[m].mean()/dp[m].mean(),level=np.abs(lv[m]).mean(),price=Y[m].mean(),
       move=np.abs(B.AP[T][m].mean(1)-B.AP[T-1][m].mean(1)).mean()))
out("D2 各价格区数时段占比 w、形状误差 s、实际离散",pd.DataFrame(R).set_index("year"),"zones_year")
L1=np.abs(lv); R=[dict(zones=k,share=(G==k).mean(),level=L1[G==k].mean(),shape=a[G==k].mean(),price=Y.mean(1)[G==k].mean()) for k in range(1,7)]
out("按价格区数（合并）",pd.DataFrame(R).set_index("zones"),"by_zones")
h=pd.DataFrame([dict(hour=k//2,level=L1[:,k].mean(),shape=a[:,k].mean(),zones=N[:,k].mean()) for k in range(48)]).groupby("hour").mean(); out("按小时",h,"hour")
# border splits
R=[dict(border=n,**{str(y):(np.abs(Y[yr==y][:,i]-Y[yr==y][:,j])>.01).mean() for y in (2023,2024,2025,2026)},**{f"abs{y}":np.abs(Y[yr==y][:,i]-Y[yr==y][:,j]).mean() for y in (2023,2024,2025,2026)}) for n,(i,j) in zip(EN,EDGES)]
out("逐联络线实际分断比例与平均价差",pd.DataFrame(R).set_index("border"),"border")
# E
F=pd.read_csv("../fund/out/fund_prices_exante.csv.gz"); F["date"]=pd.to_datetime(F.date); P=F.pivot_table(index=["date","slot"],columns="area",values="price_fund")[AREAS]
dd=P.index.get_level_values(0).unique(); full=P.groupby(level=0).size(); dd=[x for x in dd if full[x]==48 and x in pos and x>=pd.Timestamp("2024-04-03") and x<=pd.Timestamp("2026-12-05")]
I=np.array([pos[x] for x in dd]); Pf=P.loc[dd].values.reshape(len(dd),48,9).transpose(0,2,1); Yf=B.AP[I]; Yl=B.AP[I-1]
BC=[c for c in F.columns if c.startswith("bind_")]; BF=F[F.area=="Tokyo"].set_index(["date","slot"])[BC].loc[dd].values.reshape(len(dd),48,-1)
R=[]
def pss(p,t): return p[t].mean()-p[~t].mean(), p[t].mean(), p[~t].mean()
for k,(n,(i,j)) in enumerate(zip(EN,EDGES)):
    t=np.abs(Yf[:,i]-Yf[:,j])>.01; q=np.abs(Pf[:,i]-Pf[:,j])>.01; l=np.abs(Yl[:,i]-Yl[:,j])>.01; b=BF[...,k]!=0
    dT=Yf[:,i]-Yf[:,j]; dq=Pf[:,i]-Pf[:,j]; sgn=t&q
    R.append(dict(border=n,actual=t.mean(),LP_price=q.mean(),LP_bind=b.mean(),PSS_LPprice=pss(q,t)[0],PSS_bind=pss(b,t)[0],PSS_persist=pss(l,t)[0],sign_ok=(np.sign(dT[sgn])==np.sign(dq[sgn])).mean(),corr_spread=np.corrcoef(dT.ravel(),dq.ravel())[0,1],corr_persist=np.corrcoef(dT.ravel(),(Yl[:,i]-Yl[:,j]).ravel())[0,1],month_corr=np.corrcoef(pd.DataFrame(dict(m=pd.DatetimeIndex(dd).to_period("M"),t=t.mean(1),q=q.mean(1))).groupby("m").mean().T)[0,1]))
R=pd.DataFrame(R).set_index("border"); R.loc["median"]=R.median(); out("E LP 对实际分断",R,"lp_split")
zn=nz(Pf); zt=nz(Yf); L.append(f"价格区数：实际 {zt.mean():.2f}，LP {zn.mean():.2f}；时段相关 {np.corrcoef(zt.ravel(),zn.ravel())[0,1]:.3f}，日相关 {np.corrcoef(zt.mean(1),zn.mean(1))[0,1]:.3f}，D-1 日相关 {np.corrcoef(zt.mean(1),nz(Yl).mean(1))[0,1]:.3f}")
open("runs/e109/summary.md","w",encoding="utf-8").write("\n".join(L)); print("\n".join(L))
