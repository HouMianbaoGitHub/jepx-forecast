# -*- coding: utf-8 -*-
"""E113：审稿意见后的补充分析（见 journal.md 预登记 K–P）。输出 runs/e113/"""
src=open("e109_split.py",encoding="utf-8").read().split("# A\n")[0].replace("runs/e109","runs/e113").replace("# E109 结果（e109_split.py 生成）","# E113 结果（e113_referee.py 生成）")
exec(src)
from dm_hac import dm_from_diff,hac_var
from scipy.stats import norm
YS=(2023,2024,2025,2026); rng=np.random.default_rng(0)
# 新基准（无天气前视）：LEAR 每天重训；LSTM/GRU 2023、2024 折重跑
g=lambda fe,t:np.stack([np.load(f"out_lear113/{fe}_base_{t}{a}.npy") for a in range(9)],1)
OLD={k:M[k] for k in("LEAR","LSTM","GRU")}
M["LEAR"]=np.concatenate([g(fe,"a") for fe in FOLDS])
for k in("LSTM","GRU"): M[k]=np.concatenate([np.load(f"{'out_bench113' if fe<'2025' else 'out_bench'}/{fe}_{k.lower()}_r30.npy") for fe in FOLDS])
M["LEAR-S"]=np.concatenate([np.load(f"out_lear113/{fe}_base_nat0.npy")[:,None]+g(fe,"dev") for fe in FOLDS])
ORD=["Naive D-1","Naive D-7","LEAR","LEAR-S","LSTM","GRU","Transformer","Final"]; M={k:M[k] for k in ORD}
out("新旧基准 MAE",pd.DataFrame([dict(model=k,**{f"old{y}":np.abs(OLD[k]-Y)[yr==y].mean() for y in YS},**{f"new{y}":np.abs(M[k]-Y)[yr==y].mean() for y in YS}) for k in OLD]).set_index("model"),"bench_old_new")
PER={"2023":yr==2023,"2024":yr==2024,"2025":yr==2025,"2026a":(yr==2026)&pre,"2026b":(yr==2026)&~pre,"2026":yr==2026,"all":yr>0}
win=np.isin(D.month,[12,1,2,3]); PER["w2023"]=win&(yr==2023)&(np.asarray(D)<np.datetime64("2023-04-01"))
SQ={}; AB={}
for k in ORD:
    e,lv,s,ew,ie,iw=parts(M[k]); SQ[k]=((lv**2).mean(1),(s**2).mean((1,2))); AB[k]=(np.abs(lv).mean(1),np.abs(s).mean((1,2)),np.abs(e).mean((1,2)))
def bidx(m,B_=2000):
    i=np.where(m)[0]; n=len(i); st=rng.integers(0,n,(B_,int(np.ceil(n/14)))); return i[((st[:,:,None]+np.arange(14))%n).reshape(B_,-1)[:,:n]]
IX={p:bidx(m) for p,m in PER.items()}
ci=lambda x:np.percentile(x,[2.5,97.5])
# 精度
w7=np.array([1 if x in(0,5,6) else 0 for x in D.dayofweek]); LN=np.where(w7[:,None,None]==1,B.AP[T-7],B.AP[T-1]); ln=np.abs(LN-Y).mean(); d7=np.abs(B.AP[T-7]-Y).mean(); R=[]
for k in ORD:
    E=np.abs(M[k]-Y); r=dict(model=k,**{str(y):E[yr==y].mean() for y in YS},all=E.mean(),rmse=np.sqrt(((M[k]-Y)**2).mean()),rmae=E.mean()/ln,rmae7=E.mean()/d7)
    if k!="Final": z,p,_=dm_from_diff(AB[k][2]-AB["Final"][2]); r.update(dm=z,p=p)
    R.append(r)
out("精度",pd.DataFrame(R).set_index("model"),"accuracy",4)
# 份额与 CI
R=[]
for k in ORD:
    n,s=SQ[k]; f=lambda i:s[i].mean(-1)/(n[i].mean(-1)+s[i].mean(-1)); r=dict(model=k,**{p:f(np.where(m)[0]) for p,m in PER.items()}); bs={p:f(IX[p]) for p in PER}
    for p in("2023","2024","2025","2026a","2026b","2026"): r[p+"_lo"],r[p+"_hi"]=ci(bs[p])
    for p in("2025","2026a","2026b","2026"): r[f"d{p}_lo"],r[f"d{p}_hi"]=ci(bs[p]-bs["2023"])
    r["dw_lo"],r["dw_hi"]=ci(bs["2026a"]-bs["w2023"]); R.append(r)
out("价差份额",pd.DataFrame(R).set_index("model"),"share")
# L 分解：log odds = 价格变化构成 + 相对技能
R=[]
for k in ORD[1:]:
    n,s=SQ[k]; n0,s0=SQ["Naive D-1"]; lo=lambda i,a,b:np.log(b[i].mean(-1)/a[i].mean(-1))
    for p in("2023","2024","2025","2026a","2026b","2026"):
        i=np.where(PER[p])[0]; tot=lo(i,n,s); pr=lo(i,n0,s0); r=dict(model=k,period=p,logodds=tot,price=pr,skill=tot-pr,ratio=np.exp(tot-pr),msk_nat=1-n[i].mean()/n0[i].mean(),msk_spr=1-s[i].mean()/s0[i].mean())
        if p!="2023":
            j,j0=IX[p],IX["2023"]; i0=np.where(PER["2023"])[0]; P1=lo(j,n0,s0)-lo(j0,n0,s0); T1=lo(j,n,s)-lo(j0,n,s)
            r.update(dtot=tot-lo(i0,n,s),dprice=pr-lo(i0,n0,s0)); r["dskill"]=r["dtot"]-r["dprice"]
            for nm,x in(("dtot",T1),("dprice",P1),("dskill",T1-P1)): r[nm+"_lo"],r[nm+"_hi"]=ci(x)
            # 份额口径：只让价格构成变化、相对技能保持 2023
            q=np.exp(lo(i0,n,s)+r["dprice"]); r["share_cf"]=q/(1+q)
        R.append(r)
out("L 份额变化 = 价格构成 + 相对技能",pd.DataFrame(R).set_index(["model","period"]),"odds")
# 反事实：一部分固定在 2023
n,s=SQ["Final"]; m=lambda x,p:x[PER[p]].mean()
out("分量固定的反事实",pd.DataFrame([dict(period=p,nat=m(n,p),spr=m(s,p),share=m(s,p)/(m(s,p)+m(n,p)),nat_fixed=m(s,p)/(m(s,p)+m(n,"2023")),spr_fixed=m(s,"2023")/(m(s,"2023")+m(n,p))) for p in("2023","2024","2025","2026a","2026b","2026")]).set_index("period"),"counterfactual")
# 三分（东西差、东内、西内）
R=[]
for k in("Naive D-1","Final"):
    e,lv,s,ew,ie,iw=parts(M[k])
    for p in("2023","2024","2025","2026a","2026b"):
        i=PER[p]; t=(e[i]**2).mean(); R.append(dict(model=k,period=p,nat=(lv[i]**2).mean()/t,ew=ew[i].mean()/t,ine=ie[i].mean()/t,inw=iw[i].mean()/t))
out("四分",pd.DataFrame(R).set_index(["model","period"]),"fourway")
R=[]
for k in ORD:
    e,lv,sp_,ew,ie,iw=parts(M[k])
    for p in("2023","2024","2025","2026a","2026b","2026"):
        i=PER[p]; t=(e[i]**2).mean(); R.append(dict(model=k,period=p,MAE=np.abs(e[i]).mean(),MSE=t,nat_mse=(lv[i]**2).mean(),spr_mse=(sp_[i]**2).mean(),nat_mae=AB[k][0][i].mean(),spr_mae=AB[k][1][i].mean(),share=SQ[k][1][i].mean()/t,ew=ew[i].mean()/t,ine=ie[i].mean()/t,inw=iw[i].mean()/t))
out("分量明细",pd.DataFrame(R).set_index(["model","period"]),"decomp")
# N 7 区
R=[]
for lab,keep in(("9 areas",list(range(9))),("7 areas",[1,2,3,4,5,6,8])):
    for k in ORD:
        e=(M[k]-Y)[:,keep]; l=e.mean(1,keepdims=True); a=(l[:,0]**2).mean(1); b=((e-l)**2).mean((1,2)); f=lambda i:b[i].mean(-1)/(a[i].mean(-1)+b[i].mean(-1)); r=dict(areas=lab,model=k,**{p:f(np.where(m)[0]) for p,m in PER.items()})
        for p in("2025","2026a","2026b"): r[f"d{p}_lo"],r[f"d{p}_hi"]=ci(f(IX[p])-f(IX["2023"]))
        R.append(r)
out("N 7 区份额",pd.DataFrame(R).set_index(["areas","model"]),"seven")
# 技能（MAE 与 MSE）+ 差的 CI
R=[]
for k in ORD[1:]:
    for p in PER:
        i=np.where(PER[p])[0]; a,b=AB[k],AB["Naive D-1"]; r=dict(model=k,period=p,nat=1-a[0][i].mean()/b[0][i].mean(),spr=1-a[1][i].mean()/b[1][i].mean(),mnat=1-SQ[k][0][i].mean()/SQ["Naive D-1"][0][i].mean(),mspr=1-SQ[k][1][i].mean()/SQ["Naive D-1"][1][i].mean())
        j=IX[p]; r["gap_lo"],r["gap_hi"]=ci((1-a[0][j].mean(1)/b[0][j].mean(1))-(1-a[1][j].mean(1)/b[1][j].mean(1))); R.append(r)
out("技能",pd.DataFrame(R).set_index(["model","period"]),"skill")
# K 价差 LEAR 对价格 LEAR
R=[]
for p in("2023","2024","2025","2026","all"):
    i=PER[p]
    for t,nm in((0,"national"),(1,"spread"),(2,"area")):
        x,y=AB["LEAR"][t][i],AB["LEAR-S"][t][i]; z,pv,_=dm_from_diff(x-y); R.append(dict(period=p,target=nm,lear=x.mean(),lear_s=y.mean(),pct=100*(y.mean()/x.mean()-1),z=z,p=pv))
out("K LEAR 直接对价差训练",pd.DataFrame(R).set_index(["period","target"]),"lear_spread",4)
# 48h 天气的分量技能
R=[]
for t in("yt1x5_dsensq_wa","yt1x5_dsensq_wa_d2"):
    Q=np.concatenate([ld_final_from_split(t)(fe) for fe in FOLDS]); e,l,s,*_=parts(Q); R.append(dict(v=t,area=np.abs(e).mean(),nat=1-np.abs(l).mean()/AB["Naive D-1"][0].mean(),spr=1-np.abs(s).mean()/AB["Naive D-1"][1].mean()))
out("48h 天气下的技能",pd.DataFrame(R).set_index("v"),"lead")
# M 历史
R=[]
A=B.AP; dd=pd.DatetimeIndex(B.dates)
for y in range(2017,2027):
    i=np.where((dd>=f"{y-1}-12-06")&(dd<=f"{y}-12-05"))[0]; e=A[i-1]-A[i]; l=e.mean(1,keepdims=True); s=e-l; a=(l[:,0]**2).mean(1); b=(s**2).mean((1,2)); j=bidx(np.ones(len(i),bool)); f=b[j].mean(1)/(a[j].mean(1)+b[j].mean(1)); lo,hi=ci(f)
    z=nz(A[i]); R.append(dict(year=y,days=len(i),price=A[i].mean(),nat=a.mean(),spr=b.mean(),share=b.mean()/(a.mean()+b.mean()),lo=lo,hi=hi,zones=z.mean(),one=(z==1).mean(),dev=np.abs(A[i]-A[i].mean(1,keepdims=True)).mean()))
out("M D−1 朴素的历史",pd.DataFrame(R).set_index("year"),"history")
# 信息块：可用期
F_=lambda tag:np.concatenate([ld_final_from_split(tag,"out_fc")(fe) for fe in FOLDS]); R=[]
for nm,a,b,fr in[("Nine-area dispatch model","abl_nofund","yt1_dsens","2024-04-01"),("Market-splitting model","abl_nosplit","yt1_dsens","2024-12-06"),("Bid-curve levels","abl_nocurve","yt1_dsens","2022-12-06"),("Ex-ante curve steepness","yt1_delta","yt1_dsens","2022-12-06"),("Supply and reserve margin","abl_nosup","yt1_dsens","2022-12-06")]:
    pa,pb=parts(F_(a)),parts(F_(b)); w=D>=fr
    for t,q in(("national",1),("spread",2)):
        x=np.abs(pa[q]).reshape(len(T),-1).mean(1)[w]; y=np.abs(pb[q]).reshape(len(T),-1).mean(1)[w]; df=y-x; se=np.sqrt(hac_var(df)/len(df)); R.append(dict(block=nm,target=t,start=fr,n=w.sum(),base=x.mean(),withb=y.mean(),pct=100*df.mean()/x.mean(),lo=100*(df.mean()-1.96*se)/x.mean(),hi=100*(df.mean()+1.96*se)/x.mean(),p=2*(1-norm.cdf(abs(df.mean()/se)))))
def holm(p):
    p=np.asarray(p); o=np.argsort(p); a=np.empty(len(p)); r=0
    for q,i in enumerate(o): r=max(r,min(1,(len(p)-q)*p[i])); a[i]=r
    return a
R=pd.DataFrame(R); R["p_holm"]=holm(R.p); out("信息块（可用期）",R.set_index(["block","target"]),"blocks",4)
# 驱动
Y1=A[T-1]; x=pd.DataFrame(dict(steep=np.nanmean(np.load("data/curve_feats_yt1x5f.npz")["F"][...,[list(np.load("data/curve_feats_yt1x5f.npz")["cols"]).index(c) for c in("tup2","tdn2")]].sum(-1)[T],(1,2)),zones=nz(Y1).mean(1),disp=np.abs(Y1-Y1.mean(1,keepdims=True)).mean((1,2)),pf=M["Final"].mean((1,2)),mon=D.month,yr=yr)); R=[]
for md in("Final","Naive D-1"):
    for sm_,sel in(("all",yr>0),("pre",np.asarray(pre)),("post",~np.asarray(pre))):
        for tg,y in(("national",AB[md][0]),("spread",AB[md][1]),("log national",np.log(AB[md][0])),("log spread",np.log(AB[md][1]))):
            for spec,v in(("base",["steep","zones","pf"]),("disp",["steep","zones","disp","pf"]),("lag",["steep","zones","disp","pf","lagy"])):
                q=x.copy(); q["lagy"]=np.r_[np.nan,np.nan,y[:-2]]; q=q[sel]; yy=y[sel]; Z=(q[v]-q[v].mean())/q[v].std(); X=sm.add_constant(pd.concat([Z,pd.get_dummies(q.mon,prefix="m",drop_first=True),pd.get_dummies(q.yr,prefix="y",drop_first=True)],axis=1).astype(float)); o=sm.OLS(yy,X.values,missing="drop").fit(cov_type="HAC",cov_kwds={"maxlags":14})
                r=dict(model=md,sample=sm_,target=tg,spec=spec,n=int(o.nobs),r2=o.rsquared)
                for c,n_ in enumerate(v): r.update({f"b_{n_}":o.params[c+1],f"se_{n_}":o.bse[c+1],f"p_{n_}":o.pvalues[c+1]})
                R.append(r)
L.append("corr steep–pf %.2f; zones–disp %.2f; steep–disp %.2f"%(x.steep.corr(x.pf),x.zones.corr(x.disp),x.steep.corr(x.disp)))
out("驱动",pd.DataFrame(R).set_index(["model","sample","target","spec"]),"drivers")
# O 枢纽：日/周/月均值变化
hub=[2,2,2,5,5,5,5,5,5]; R=[]; da=pd.DataFrame(A[T].mean(2),index=D,columns=AREAS)
for fq,lab in(("D","daily"),("W-FRI","weekly"),("MS","monthly")):
    m_=da.resample(fq).mean().diff().dropna()
    for p,sel in(("2023",(m_.index<"2023-12-06")),("2024",(m_.index>="2023-12-06")&(m_.index<"2024-12-06")),("2025",(m_.index>="2024-12-06")&(m_.index<"2025-12-06")),("2026a",(m_.index>="2025-12-06")&(m_.index<"2026-04-01")),("2026b",(m_.index>="2026-04-01")),("2026",(m_.index>="2025-12-06")),("to Mar 2026",m_.index<"2026-04-01")):
        z=m_[sel].values
        for a in range(9):
            if a==hub[a] or len(z)<8: continue
            n_=len(z); r2=np.corrcoef(z[:,a],z[:,hub[a]])[0,1]**2; bl=14 if fq=="D" else 4 if fq=="W-FRI" else 2; st=rng.integers(0,n_,(1000,int(np.ceil(n_/bl)))); jj=((st[:,:,None]+np.arange(bl))%n_).reshape(1000,-1)[:,:n_]; u,v=z[jj,a],z[jj,hub[a]]; u=u-u.mean(1,keepdims=True); v=v-v.mean(1,keepdims=True); q=(u*v).sum(1)**2/((u**2).sum(1)*(v**2).sum(1)); R.append(dict(freq=lab,area=AREAS[a],period=p,n=n_,r2=r2,lo=ci(q)[0],hi=ci(q)[1],ratio=(z[:,a]-z[:,hub[a]]).std()/z[:,a].std()))
R=pd.DataFrame(R); out("O 枢纽 R²（价格变化）",R.set_index(["freq","area","period"]),"hub"); L.append(R.pivot_table(index=["freq","area"],columns="period",values="r2").round(2).to_markdown())
# P 价差
ix={a:k for k,a in enumerate(AREAS)}; PR=[("Tokyo","Kansai"),("Hokkaido","Tokyo"),("Tohoku","Tokyo"),("Chubu","Kansai"),("Hokuriku","Kansai"),("Chugoku","Kansai"),("Shikoku","Kansai"),("Kyushu","Kansai")]; R=[]; taus=np.r_[0,np.arange(.1,3.05,.1)]
for a,b in PR:
    f=lambda Q:Q[:,ix[a]]-Q[:,ix[b]]; y=f(Y); p=f(M["Final"]); n1=f(A[T-1]); ls=f(M["LEAR-S"]); th=np.full_like(p,np.nan); tt={}
    for yy in(2024,2025,2026):
        h=yr<yy; tau=taus[np.argmin([np.abs(np.where(np.abs(p[h])<t,0,p[h])-y[h]).mean() for t in taus])]; tt[yy]=tau; i=yr==yy; th[i]=np.where(np.abs(p[i])<tau,0,p[i])
    for per in("2023","2024","2025","2026","2026a","2026b"):
        i=PER[per]; L_=dict(none=-y,naive=n1-y,pipe=p-y,thr=th-y,lear_s=ls-y); r=dict(pair=f"{a}–{b}",period=per,tau=tt.get(int(per[:4]),np.nan),split=(np.abs(y[i])>.005).mean())
        for k,v in L_.items(): r[k]=np.abs(v[i]).mean(); r["rmse_"+k]=np.sqrt((v[i]**2).mean())
        for k,o in(("none","none"),("naive","naive")): z,pv,_=dm_from_diff((np.abs(L_[o])-np.abs(L_["pipe"]))[i].mean(1)); r["z_"+k],r["p_"+k]=z,pv
        if per!="2023": z,pv,_=dm_from_diff((np.abs(L_["none"])-np.abs(L_["thr"]))[i].mean(1)); r["z_thr"],r["p_thr"]=z,pv; z,pv,_=dm_from_diff((np.abs(L_["naive"])-np.abs(L_["thr"]))[i].mean(1)); r["z_thr_naive"],r["p_thr_naive"]=z,pv
        R.append(r)
R=pd.DataFrame(R); k=R.period.isin(["2023","2024","2025","2026"]); R.loc[k,"h_none"]=holm(R.p_none[k]); R.loc[k,"h_naive"]=holm(R.p_naive[k]); j=R.period.isin(["2024","2025","2026"]); R.loc[j,"h_thr"]=holm(R.p_thr[j]); R.loc[j,"h_thr_naive"]=holm(R.p_thr_naive[j]); out("P 价差预测",R.set_index(["pair","period"]),"spreads")
open("runs/e113/summary.md","w",encoding="utf-8").write("\n".join(L)); np.savez_compressed("runs/e113/daily_components.npz",dates=D.values.astype("datetime64[D]"),**{f"{k}|{c}":v for k in ORD for c,v in zip(("nat_sq","spr_sq"),SQ[k])})
