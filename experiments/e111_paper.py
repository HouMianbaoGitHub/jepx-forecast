# -*- coding: utf-8 -*-
"""E111：JCM 稿全部数字与图。python e111_paper.py → runs/e111/*.csv, summary.md, paper/jcm/figures"""
src=open("e110_drivers.py",encoding="utf-8").read().split("# F\n")[0]; exec(src.replace("runs/e110","runs/e111").replace("# E110 结果（e110_drivers.py 生成）","# E111")); 
src0=open("e109_split.py",encoding="utf-8").read()
YR=(2023,2024,2025,2026); B_=2000
def bidx(m,rng,L=14):
    i=np.where(m)[0]; n=len(i); st=rng.integers(0,n,int(np.ceil(n/L))); return i[((st[:,None]+np.arange(L))%n).ravel()[:n]]
def ci(f,ms,seed=0):
    r=np.random.default_rng(seed); return np.percentile([f(*[bidx(m,r) for m in ms]) for _ in range(B_)],[2.5,97.5])
per=[(str(y),yr==y) for y in YR]+[("2026a",(yr==2026)&pre),("2026b",(yr==2026)&~pre),("all",yr>0)]
# 1 精度
nv=M["Naive D-1"]; lagoday=np.isin(D.dayofweek,[0,5,6]); NL=np.where(lagoday[:,None,None],B.AP[T-7],B.AP[T-1]); R=[]
for nm,Q in M.items():
    z_,p_,_=dm(Q,P,Y) if nm!="Final" else (np.nan,)*3
    R.append(dict(model=nm,**{k:np.abs(Q-Y)[m].mean() for k,m in per},rmse=np.sqrt(((Q-Y)**2).mean()),rmae=np.abs(Q-Y).mean()/np.abs(NL-Y).mean(),dm=z_,p=p_))
out("精度",pd.DataFrame(R).set_index("model"),"accuracy",4); L.append(f"Lago naive MAE {np.abs(NL-Y).mean():.4f}")
# 2 技能
ln,sn=(lambda q:(np.abs(q[1]).mean(1),np.abs(q[2]).mean((1,2))))(parts(nv)); R=[]
for nm,Q in M.items():
    if nm=="Naive D-1": continue
    q=parts(Q); l_,s_=np.abs(q[1]).mean(1),np.abs(q[2]).mean((1,2))
    for k,m in per:
        f=lambda i:(1-l_[i].mean()/ln[i].mean())-(1-s_[i].mean()/sn[i].mean()); c=ci(f,[m]) if nm=="Final" else (np.nan,np.nan)
        R.append(dict(model=nm,period=k,skill_nat=1-l_[m].mean()/ln[m].mean(),skill_zon=1-s_[m].mean()/sn[m].mean(),gap_lo=c[0],gap_hi=c[1]))
out("技能分（对 D-1 朴素）",pd.DataFrame(R).set_index(["model","period"]),"skill")
# 3 份额：各期 CI；加权 CI
ds=(s**2).mean((1,2)); de=(e**2).mean((1,2)); w=np.array([.035,.093,.325,.152,.032,.164,.067,.030,.101])
dm_=np.nanmean(B.F[T][:,:,0],axis=(0,2)); w=dm_/dm_.sum(); wl=(e*w[None,:,None]).sum(1); dsw=((e-wl[:,None])**2*w[None,:,None]).sum(1).mean(1); dew=(e**2*w[None,:,None]).sum(1).mean(1)
R=[]
for k,m in per: c=ci(lambda i:ds[i].mean()/de[i].mean(),[m]); cw=ci(lambda i:dsw[i].mean()/dew[i].mean(),[m]); R.append(dict(period=k,n=m.sum(),mse=de[m].mean(),nat=(lv[m]**2).mean(),zon=ds[m].mean(),share=ds[m].mean()/de[m].mean(),lo=c[0],hi=c[1],wshare=dsw[m].mean()/dew[m].mean(),wlo=cw[0],whi=cw[1],lvMAE=np.abs(lv[m]).mean(),shMAE=np.abs(s[m]).mean()))
out("份额 CI",pd.DataFrame(R).set_index("period"),"share")
for a,b in ((2023,2025),(2023,2026)):
    c=ci(lambda i,j:dsw[j].mean()/dew[j].mean()-dsw[i].mean()/dew[i].mean(),[yr==a,yr==b]); L.append(f"加权份额差 {a}->{b} CI {c.round(3)}")
m1=(yr==2023); m2=(yr==2026)&pre; m1w=m1&np.isin(D.month,[12,1,2,3])
c=ci(lambda i,j:ds[j].mean()/de[j].mean()-ds[i].mean()/de[i].mean(),[m1w,m2]); L.append(f"2023 冬 -> 2026 12–3月 CI {c.round(3)}; {ds[m1w].mean()/de[m1w].mean():.3f} -> {ds[m2].mean()/de[m2].mean():.3f}")
# 4 驱动：系数差
z=np.load("data/curve_feats_yt1x5f.npz"); C=list(z["cols"]); tw=(z["F"][...,C.index("tup2")]+z["F"][...,C.index("tdn2")])[T]; Y1=B.AP[T-1]
x=pd.DataFrame(dict(level=np.abs(lv).mean(1),shape=np.abs(s).mean((1,2)),steep=np.nanmean(tw,(1,2)),zones1=nz(Y1).mean(1),pf=P.mean((1,2)),mon=D.month,yr=yr)); L.append(f"SD: steep {x.steep.std():.2f} zones1 {x.zones1.std():.2f} pf {x.pf.std():.2f}; corr steep-zones {x.steep.corr(x.zones1):.2f}")
x["gap"]=x["shape"]-x.level; x["nshape"]=sn; x["nlevel"]=ln; R=[]
for lab,q in [("all",x),("pre",x[pre]),("post",x[~pre])]:
    v=["steep","zones1","pf"]; X=(q[v]-q[v].mean())/q[v].std(); X=sm.add_constant(pd.concat([X,pd.get_dummies(q.mon,prefix="m",drop_first=True),pd.get_dummies(q.yr,prefix="y",drop_first=True)],axis=1).astype(float))
    for t in ("level","shape","gap","nlevel","nshape"):
        o=sm.OLS(q[t],X).fit(cov_type="HAC",cov_kwds={"maxlags":14}); R.append(dict(sample=lab,target=t,n=len(q),**{f"{k}_{c}":getattr(o,a)[c] for c in v for k,a in (("b","params"),("se","bse"),("p","pvalues"))},r2=o.rsquared))
out("驱动含系数差",pd.DataFrame(R).set_index(["sample","target"]),"drivers",4)
# 5 枢纽
ed=e.mean(2); hub=[2,2,2,5,5,5,5,5,5]; R=[]
for a in range(9):
    r=dict(area=AREAS[a]); f=lambda i:np.corrcoef(ed[i,a],ed[i,hub[a]])[0,1]**2
    for y in YR:
        m=yr==y; r[f"r2_{y}"]=f(np.where(m)[0]); r[f"ratio_{y}"]=(ed[m,a]-ed[m,hub[a]]).std()/ed[m,a].std()
        if a not in (2,5): r[f"lo_{y}"],r[f"hi_{y}"]=ci(f,[m])
    if a not in (2,5): r["d_lo"],r["d_hi"]=ci(lambda i,j:f(j)-f(i),[yr==2023,yr==2026])
    best=max(((np.corrcoef(ed[yr==2026,a],ed[yr==2026,h])[0,1]**2,AREAS[h]) for h in (2,3,5) if h!=a)); r["best26"]=f"{best[0]:.2f} {best[1]}"; R.append(r)
H=pd.DataFrame(R).set_index("area"); out("枢纽",H,"hub",2)
for y in YR:
    m=yr==y; L.append(f"{y} 东西两枢纽误差 R² {np.corrcoef(ed[m,2],ed[m,5])[0,1]**2:.2f}; 非枢纽 7 区平均 R² {H.drop(['Tokyo','Kansai'])[f'r2_{y}'].mean():.2f}")
open("runs/e111/summary.md","w",encoding="utf-8").write("\n".join(L)); print("\n".join(L))
