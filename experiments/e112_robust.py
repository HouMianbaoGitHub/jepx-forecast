# -*- coding: utf-8 -*-
"""E112：论文稳健性（见 journal.md）。输出 runs/e112/"""
src=open("e109_split.py",encoding="utf-8").read().split("# A\n")[0].replace("runs/e109","runs/e112").replace("# E109 结果（e109_split.py 生成）","# E112 结果（e112_robust.py 生成）")
exec(src)
from dm_hac import dm_from_diff
P=M["Final"]; YS=(2023,2024,2025,2026); R=[]; rng=np.random.default_rng(0)
def comp(e,ok=None):
    lv=e.mean(1); s=e-lv[:,None]; return (s**2).mean(1),(e**2).mean(1),np.abs(s).mean(1),np.abs(lv)
def add(nm,a,b,w=None):
    w=np.ones(a.shape) if w is None else w
    da,db=(a*w).sum(1),(b*w).sum(1); r=dict(case=nm)
    for y in YS: r[str(y)]=da[yr==y].sum()/db[yr==y].sum()
    for m1 in (2025,2026):
        o=[]
        for _ in range(2000):
            v=[]
            for q in (2023,m1):
                i=np.where(yr==q)[0]; n=len(i); st=rng.integers(0,n,int(np.ceil(n/14))); j=i[((st[:,None]+np.arange(14))%n).ravel()[:n]]; v.append(da[j].sum()/db[j].sum())
            o.append(v[1]-v[0])
        r[f"lo{m1}"],r[f"hi{m1}"]=np.percentile(o,[2.5,97.5])
    R.append(r)
e=P-Y; zs,es,za,na=comp(e); add("base",zs,es); add("MAE: zonal/(zonal+national)",za,za+na)
for i,a in enumerate(AREAS): q=comp(np.delete(e,i,1)); add("drop "+a,q[0],q[1])
q=comp(e[:,[i for i in range(9) if i not in (0,7)]]); add("drop Hokkaido+Shikoku",q[0],q[1])
d=es.mean(1); w=np.ones(len(d))
for y in YS: w[(yr==y)&(d>=np.quantile(d[yr==y],.95))]=0
add("drop 5% largest-error days",zs,es,np.repeat(w[:,None],48,1))
add("drop half-hours with any price>=30",zs,es,(Y.max(1)<30).astype(float))
for t in ("yt1x5_dsensq_wa_d2","yt1x5_dsensq_wa"):
    try:
        S=np.concatenate([ld_final_from_split(t)(fe) for fe in FOLDS]); q=comp(S-Y); add("weather "+t,q[0],q[1]); print(t,np.abs(S-Y).mean())
    except Exception as x: print("fail",t,repr(x))
out("份额稳健性",pd.DataFrame(R).set_index("case"),"share")
# 实际离散与区域误差；对零价差的优势
dev=Y-Y.mean(1,keepdims=True); R=[]
for y in list(YS)+["all"]:
    m=(yr==y) if y!="all" else yr>0; r=dict(year=y,act_dev=np.abs(dev[m]).mean(),nat_chg=np.abs(Y[m].mean(1)-B.AP[T-1][m].mean(1)).mean())
    for k in ("Naive D-1","LEAR","Final"): ee=M[k]-Y; l=ee.mean(1,keepdims=True); r["zon_"+k]=np.abs((ee-l)[m]).mean()
    r["ratio"]=r["zon_Final"]/r["act_dev"]; R.append(r)
out("区域误差与实际离散",pd.DataFrame(R).set_index("year"),"dispersion")
i={a:k for k,a in enumerate(AREAS)}; R=[]
for a,b in [("Tokyo","Kansai"),("Tokyo","Chubu"),("Chubu","Kansai"),("Hokkaido","Tokyo"),("Tohoku","Tokyo"),("Hokuriku","Kansai"),("Chugoku","Kansai"),("Shikoku","Kansai"),("Kyushu","Kansai")]:
    f=lambda Q:Q[:,i[a]]-Q[:,i[b]]; sy=f(Y); r0=np.abs(sy); r1=np.abs(f(B.AP[T-1])-sy); rf=np.abs(f(P)-sy)
    for y in list(YS)+["all"]:
        m=(yr==y) if y!="all" else yr>0; z,p,_=dm_from_diff((r1-rf)[m].mean(1)); z0,p0,_=dm_from_diff((r0-rf)[m].mean(1))
        sd=np.abs(sy[m].mean(1)).mean(); R.append(dict(pair=a+"-"+b,year=y,zero=r0[m].mean(),naive=r1[m].mean(),final=rf[m].mean(),p_vs_naive=p,z_vs_zero=z0,p_vs_zero=p0,daily_final=np.abs(f(P)[m].mean(1)-sy[m].mean(1)).mean(),daily_abs=sd))
out("价差预测",pd.DataFrame(R).set_index(["pair","year"]),"spread")
open("runs/e112/summary.md","w",encoding="utf-8").write("\n".join(L))
