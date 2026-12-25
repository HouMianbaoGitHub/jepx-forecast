# -*- coding: utf-8 -*-
"""E110（见 journal.md 预登记）。输出 runs/e110/"""
import re
src=open("e109_split.py",encoding="utf-8").read().split("# A\n")[0].replace("runs/e109","runs/e110").replace("# E109 结果（e109_split.py 生成）","# E110 结果（e110_drivers.py 生成）")
exec(src)
from dm_hac import hac_var
from scipy.stats import norm
P=M["Final"]; e,lv,s,ew,ie,iw=parts(P); rng=np.random.default_rng(0)
# F
def share(m,nm="Final",Pw=None):
    e,lv,s,*_=parts(M[nm]); return (s[m]**2).mean()/(e[m]**2).mean()
win=np.isin(D.month,[12,1,2,3]); R=[]
for nm in M:
    e_,l_,s_,*_=parts(M[nm]); ds=(s_**2).mean((1,2)); de=(e_**2).mean((1,2))
    row=dict(model=nm,**{f"winter{y}":ds[win&(yr==y)].mean()/de[win&(yr==y)].mean() for y in (2023,2024,2025,2026)},**{f"full{y}":ds[yr==y].mean()/de[yr==y].mean() for y in (2023,2024,2025,2026)})
    def boot(m0,m1):
        o=[]
        for _ in range(2000):
            v=[]
            for m in (m0,m1):
                i=np.where(m)[0]; n=len(i); st=rng.integers(0,n,int(np.ceil(n/14))); j=i[((st[:,None]+np.arange(14))%n).ravel()[:n]]; v.append(ds[j].mean()/de[j].mean())
            o.append(v[1]-v[0])
        return np.percentile(o,[2.5,97.5])
    for lab,m1 in [("23-25",yr==2025),("23-26",yr==2026)]:
        c=boot(yr==2023,m1); row[f"d{lab}_lo"],row[f"d{lab}_hi"]=c
    c=boot(win&(yr==2023),win&(yr==2026)); row["dwin23-26_lo"],row["dwin23-26_hi"]=c; R.append(row)
out("F 形状份额、同季节、bootstrap CI",pd.DataFrame(R).set_index("model"),"share_ci")
# G
import glob
dem=np.nanmean(B.F[T][...,0] if B.F.ndim==3 else B.F[T][:,:,0],axis=0) if B.F.shape[1]==9 else None
print("F shape",B.F.shape)
try:
    Fm=B.F[T]; ax=[i for i in range(1,Fm.ndim) if Fm.shape[i]==9][0]; vx=[i for i in range(1,Fm.ndim) if Fm.shape[i]==6][0]
    dm_=np.nanmean(np.take(Fm,0,axis=vx),axis=tuple(i for i in range(Fm.ndim-1) if i!=(ax if ax<vx else ax-1))); w=dm_/dm_.sum(); L.append("需求权重 "+str(dict(zip(AREAS,w.round(3)))))
    wl=(e*w[None,:,None]).sum(1); ws=e-wl[:,None]
    out("G 需求加权",pd.DataFrame([dict(year=y,wMAE=(np.abs(e)*w[None,:,None]).sum(1)[yr==y].mean(),level=np.abs(wl)[yr==y].mean(),shape=(np.abs(ws)*w[None,:,None]).sum(1)[yr==y].mean(),share=((ws**2)*w[None,:,None]).sum(1)[yr==y].mean()/((e**2)*w[None,:,None]).sum(1)[yr==y].mean()) for y in (2023,2024,2025,2026)]).set_index("year"),"weighted")
except Exception as ex: L.append("G 失败 "+repr(ex))
# H
z=np.load("data/curve_feats_yt1x5f.npz"); C=list(z["cols"]); tw=(z["F"][...,C.index("tup2")]+z["F"][...,C.index("tdn2")])[T]
Y1=B.AP[T-1]; d=pd.DataFrame(dict(level=np.abs(lv).mean(1),shape=np.abs(s).mean((1,2)),steep=np.nanmean(tw,(1,2)),zones1=nz(Y1).mean(1),disp1=np.abs(Y1-Y1.mean(1,keepdims=True)).mean((1,2)),pf=P.mean((1,2)),mon=D.month,yr=yr,pre=pre))
R=[]
for lab,x in [("all",d),("pre-Apr 2026",d[d.pre]),("post-Apr 2026",d[~d.pre])]:
  for spec,v in [("zones",["steep","zones1","pf"]),("zones+disp",["steep","zones1","disp1","pf"])]:
    for t in ("level","shape"):
        X=(x[v]-x[v].mean())/x[v].std(); X=pd.concat([X,pd.get_dummies(x.mon,prefix="m",drop_first=True),pd.get_dummies(x.yr,prefix="y",drop_first=True)],axis=1).astype(float)
        o=sm.OLS(x[t],sm.add_constant(X)).fit(cov_type="HAC",cov_kwds={"maxlags":14})
        R.append(dict(sample=lab,spec=spec,target=t,n=int(o.nobs),mean=x[t].mean(),**{f"b_{c}":o.params[c] for c in v},**{f"se_{c}":o.bse[c] for c in v},**{f"p_{c}":o.pvalues[c] for c in v},r2=o.rsquared))
out("H 驱动（每 1 SD 的 円/kWh）",pd.DataFrame(R).set_index(["sample","spec","target"]),"drivers",4)
# 5x5 事前陡峭度 × D-1 区数（时段层）
t2=np.nanmean(tw,1); q=pd.qcut(pd.Series(t2.ravel()).rank(method="first"),5,labels=False).values.reshape(t2.shape); zc=np.minimum(nz(Y1),5)
for nm,A in [("level",np.abs(lv)),("shape",np.abs(s).mean(1))]:
    out(f"H2 {nm}：行=事前陡峭度五分位，列=D−1 区数",pd.DataFrame({k:[A[(q==i)&(zc==k)].mean() for i in range(5)] for k in range(1,6)}),f"grid_{nm}")
out("H2 n",pd.DataFrame({k:[((q==i)&(zc==k)).sum() for i in range(5)] for k in range(1,6)}),"grid_n")
# I
F_=lambda tag:np.concatenate([g_(fe) for g_ in [ld_final_from_split(tag,"out_fc")] for fe in FOLDS])
R=[]
for nm,a,b in [("Zonal fundamental model","abl_nofund","yt1_dsens"),("Market-splitting model","abl_nosplit","yt1_dsens"),("Bid-curve block","abl_nocurve","yt1_dsens"),("Ex-ante steepness","yt1_delta","yt1_dsens"),("Supply and reserve margin","abl_nosup","yt1_dsens")]:
    pa,pb=parts(F_(a)),parts(F_(b))
    for t,i in (("area",0),("level",1),("shape",2)):
        x=np.abs(pa[i]).reshape(len(T),-1).mean(1); y=np.abs(pb[i]).reshape(len(T),-1).mean(1); dd=y-x; se=np.sqrt(hac_var(dd)/len(dd)); zz=dd.mean()/se
        R.append(dict(block=nm,target=t,base=x.mean(),withb=y.mean(),pct=100*dd.mean()/x.mean(),lo=100*(dd.mean()-1.96*se)/x.mean(),hi=100*(dd.mean()+1.96*se)/x.mean(),p=2*(1-norm.cdf(abs(zz)))))
R=pd.DataFrame(R); k=R.target!="area"; ps=R.p[k].values; o=np.argsort(ps); adj=np.empty(len(ps)); run=0
for r,i in enumerate(o): run=max(run,min(1,(len(ps)-r)*ps[i])); adj[i]=run
R.loc[k,"p_holm"]=adj; out("I 信息块对水平/形状",R.set_index(["block","target"]),"blocks",4)
# J
ed=e.mean(2); hub=[2,2,2,5,5,5,5,5,5]; R=[]
for a in range(9):
    r=dict(area=AREAS[a],hub=AREAS[hub[a]])
    for lab,m in [(y,yr==y) for y in (2023,2024,2025,2026)]+[("26pre",(yr==2026)&pre)]:
        r[f"r2_{lab}"]=np.corrcoef(ed[m,a],ed[m,hub[a]])[0,1]**2; r[f"sd_{lab}"]=ed[m,a].std(); r[f"bas_{lab}"]=(ed[m,a]-ed[m,hub[a]]).std()
    R.append(r)
J=pd.DataFrame(R).set_index("area"); out("J 日均误差对枢纽",J,"hub",2)
ch=(B.AP[T].mean(2)-B.AP[T-1].mean(2)); R=[dict(area=AREAS[a],**{str(y):np.corrcoef(ch[yr==y,a],ch[yr==y,hub[a]])[0,1]**2 for y in (2023,2024,2025,2026)}) for a in range(9)]
out("J2 日均价格变化对枢纽 R²（不依赖模型）",pd.DataFrame(R).set_index("area"),"hub_raw",2)
open("runs/e110/summary.md","w",encoding="utf-8").write("\n".join(L)); print("\n".join(L))
