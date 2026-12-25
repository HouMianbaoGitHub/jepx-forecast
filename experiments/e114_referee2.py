# -*- coding: utf-8 -*-
"""E114：第二轮审稿后的补充（journal.md 预登记 A–E、G）。输出 runs/<E114_DIR>/。E114_SRC 可指向 _t113.py（占位 LEAR）。"""
import os
SRC=os.environ.get("E114_SRC","e113_referee.py"); OD=os.environ.get("E114_DIR","e114"); os.makedirs(f"runs/{OD}",exist_ok=True)
s_=open(SRC,encoding="utf-8").read().split("# 精度\n")[0]; s_=s_.replace("runs/e113tmp","runs/"+OD).replace("runs/e113","runs/"+OD); exec(s_)
import itertools
mon=D.month; P0={"full":yr==2023,"12-3":(yr==2023)&(np.asarray(D)<np.datetime64("2023-04-01")),"4-12":(yr==2023)&(np.asarray(D)>=np.datetime64("2023-04-01"))}
PX={"2023":P0["full"],"2025":yr==2025,"2026a":PER["2026a"],"2026b":PER["2026b"],"2023w":P0["12-3"],"2023s":P0["4-12"],"2025w":(yr==2025)&(np.asarray(D)<np.datetime64("2025-04-01")),"2025s":(yr==2025)&(np.asarray(D)>=np.datetime64("2025-04-01"))}
J_=np.asarray(D); PX.update({"2024":yr==2024,"2026":yr==2026,"2024w":(yr==2024)&(J_<np.datetime64("2024-04-01")),"2024s":(yr==2024)&(J_>=np.datetime64("2024-04-01"))})
def sq(Q,keep=None):
    e=Q-Y; e=e if keep is None else e[:,keep]; l=e.mean(1,keepdims=True); return (l[:,0]**2).mean(1),((e-l)**2).mean((1,2))
BASE={"D-1":sq(A_:=B.AP[T-1]),"D-7":sq(B.AP[T-7]),"Lago":sq(np.where(np.isin(D.dayofweek,[0,5,6])[:,None,None],B.AP[T-7],B.AP[T-1]))}
def bix(m,bl=14,B_=2000,seed=1):
    g_=np.random.default_rng(seed); i=np.where(m)[0]; n=len(i); st=g_.integers(0,n,(B_,int(np.ceil(n/bl)))); return i[((st[:,:,None]+np.arange(bl))%n).reshape(B_,-1)[:,:n]]
lo=lambda X,i:np.log(X[1][i].mean(-1)/X[0][i].mean(-1)); w_=lambda p:np.where(PX[p])[0]
CMP=[("2025","2023"),("2026a","2023"),("2026b","2023"),("2026a","2023w"),("2026b","2023s"),("2025s","2023s"),("2025w","2023w"),("2026","2023")]
# A
R=[]; I={p:bix(PX[p],seed=k) for k,p in enumerate(PX)}
for k in ORD[2:]:
    for bn,b0 in BASE.items():
        for p,q in CMP:
            f=lambda i,j:(lo(SQ[k],i)-lo(SQ[k],j),lo(b0,i)-lo(b0,j)); t,pr=f(w_(p),w_(q)); T1,P1=f(I[p],I[q]); r=dict(model=k,bench=bn,period=p,base=q,dtot=t,dprice=pr,dskill=t-pr)
            for nm,x in(("dtot",T1),("dprice",P1),("dskill",T1-P1)): r[nm+"_lo"],r[nm+"_hi"]=ci(x)
            R.append(r)
out("A 三基准 × 基期",pd.DataFrame(R).set_index(["model","bench","period","base"]),"odds3")
# B 两段之差（同月份基期）
R=[]
for k in ORD[2:]:
    for bn,b0 in BASE.items():
        f=lambda g_:((lo(SQ[k],g_("2026b"))-lo(b0,g_("2026b")))-(lo(SQ[k],g_("2023s"))-lo(b0,g_("2023s"))))-((lo(SQ[k],g_("2026a"))-lo(b0,g_("2026a")))-(lo(SQ[k],g_("2023w"))-lo(b0,g_("2023w")))); x=f(lambda p:I[p]); R.append(dict(model=k,bench=bn,diff=f(w_),lo=ci(x)[0],hi=ci(x)[1]))
out("B 两段技能项之差",pd.DataFrame(R).set_index(["model","bench"]),"skilldiff")
# 份额：同月份
R=[]
for k in ORD:
    f=lambda i:SQ[k][1][i].mean(-1)/(SQ[k][0][i].mean(-1)+SQ[k][1][i].mean(-1)); r=dict(model=k,**{p:f(w_(p)) for p in PX})
    for p,q in CMP: r[f"{p}-{q}_lo"],r[f"{p}-{q}_hi"]=ci(f(I[p])-f(I[q]))
    R.append(r)
R_=R; R=[]
for k in ORD:
    for p in PX: i=PX[p]; R.append(dict(model=k,period=p,nat_mse=SQ[k][0][i].mean(),spr_mse=SQ[k][1][i].mean(),nat_mae=AB[k][0][i].mean(),spr_mae=AB[k][1][i].mean()))
out("分量（按季节）",pd.DataFrame(R).set_index(["model","period"]),"parts_season"); R=R_
out("份额（同月份）",pd.DataFrame(R).set_index("model"),"share_season")
# C
K7=[1,2,3,4,5,6,8]; R=[]
for k in ORD[2:]:
    S7=sq(M[k],K7); b0=sq(A_,K7)
    for p,q in CMP:
        f=lambda i,j:(lo(S7,i)-lo(S7,j),lo(b0,i)-lo(b0,j)); t,pr=f(w_(p),w_(q)); T1,P1=f(I[p],I[q]); r=dict(model=k,period=p,base=q,dtot=t,dprice=pr,dskill=t-pr,nat=S7[0][PX[p]].mean(),spr=S7[1][PX[p]].mean(),nat0=S7[0][PX[q]].mean(),spr0=S7[1][PX[q]].mean())
        for nm,x in(("dtot",T1),("dprice",P1),("dskill",T1-P1)): r[nm+"_lo"],r[nm+"_hi"]=ci(x)
        R.append(r)
out("C 7 区 Eq.3",pd.DataFrame(R).set_index(["model","period","base"]),"odds7")
R=[]
for c in itertools.combinations(range(9),2):
    kp=[a for a in range(9) if a not in c]; z=sq(M["Final"],kp); z0=sq(A_,kp); f=lambda X,i:X[1][i].mean(-1)/(X[0][i].mean(-1)+X[1][i].mean(-1)); r=dict(drop="+".join(AREAS[a] for a in c))
    for p in("2025","2026a","2026b"): r["d"+p]=f(z,w_(p))-f(z,w_("2023")); r[f"d{p}_lo"],r[f"d{p}_hi"]=ci(f(z,I[p])-f(z,I["2023"])); r["n"+p]=f(z0,w_(p))-f(z0,w_("2023"))
    R.append(r)
R=pd.DataFrame(R).sort_values("d2025"); out("C 36 对",R.set_index("drop"),"pairs")
# E
R=[]
for bl in(7,14,28):
    for p in("2025","2026a","2026b"):
        i,j=bix(PX[p],bl,seed=11),bix(PX["2023"],bl,seed=12); f=lambda X,i:X[1][i].mean(-1)/(X[0][i].mean(-1)+X[1][i].mean(-1)); X=SQ["Final"]; x=f(X,i)-f(X,j); k_=(lo(X,i)-lo(BASE["D-1"],i))-(lo(X,j)-lo(BASE["D-1"],j)); R.append(dict(block=bl,period=p,share_lo=ci(x)[0],share_hi=ci(x)[1],skill_lo=ci(k_)[0],skill_hi=ci(k_)[1]))
out("E block 长度",pd.DataFrame(R).set_index(["block","period"]),"blocklen")
# D 价差
ix={a:k for k,a in enumerate(AREAS)}; PR=[("Tokyo","Kansai"),("Hokkaido","Tokyo"),("Tohoku","Tokyo"),("Chubu","Kansai"),("Hokuriku","Kansai"),("Chugoku","Kansai"),("Shikoku","Kansai"),("Kyushu","Kansai")]; taus=np.r_[0,np.arange(.1,10.05,.1)]; R=[]
for a,b in PR:
    f=lambda Q:Q[:,ix[a]]-Q[:,ix[b]]; y=f(Y); p=f(M["Final"]); n1=f(A_); th=np.full_like(p,np.nan); tt={}
    for yy in(2024,2025,2026): h=yr<yy; tt[yy]=taus[np.argmin([np.abs(np.where(np.abs(p[h])<t,0,p[h])-y[h]).mean() for t in taus])]; i=yr==yy; th[i]=np.where(np.abs(p[i])<tt[yy],0,p[i])
    for yy in YS:
        i=yr==yy; L_=dict(none=-y,naive=n1-y,pipe=p-y,thr=th-y,sw=np.where(np.abs(n1)>.005,p,0)-y); r=dict(pair=f"{a}–{b}",period=str(yy),tau=tt.get(yy,np.nan),split=(np.abs(y[i])>.005).mean(),kept=np.nan if yy==2023 else (th[i]!=0).mean())
        for k,v in L_.items(): r[k]=np.abs(v[i]).mean(); r["rmse_"+k]=np.sqrt((v[i]**2).mean())
        for m_,ls in(("a",np.abs),("q",np.square)):
            for x1 in(("pipe","thr","sw") if yy>2023 else("pipe","sw")):
                for x0 in("none","naive")+(("pipe",) if x1!="pipe" else()): z,pv,_=dm_from_diff((ls(L_[x0])-ls(L_[x1]))[i].mean(1)); r[f"z_{m_}_{x1}_{x0}"],r[f"p_{m_}_{x1}_{x0}"]=z,pv
        R.append(r)
R=pd.DataFrame(R)
def holm(p):
    p=np.asarray(p); o=np.argsort(p); a=np.empty(len(p)); r=0
    for q,i in enumerate(o): r=max(r,min(1,(len(p)-q)*p[i])); a[i]=r
    return a
for c in[c for c in R.columns if c.startswith("p_")]: k=R[c].notna(); R.loc[k,"h"+c[1:]]=holm(R.loc[k,c])
out("D 价差",R.set_index(["pair","period"]),"spreads2")
# G
if os.path.exists("out_tf114"):
    R=[]; ld=lambda fs:np.concatenate([np.mean([np.load(x) for x in xs],0) for xs in fs]); has=lambda p:os.path.exists(p)
    tf0=[[(f"out_wfix/{fe}_base_yt1_r30_s{s}.npy" if fe<"2025" else f"out_vst/{fe}_base_yt1_r30_s{s}.npy") for s in range(3)] for fe in FOLDS]; tf1=[[f"out_tf114/{fe}_base_yt1_r30_s{s}.npy" for s in range(3)] for fe in FOLDS]
    for nm,q0,q1 in(("GRU",M["GRU"],ld([[f"out_bench114/{fe}_gru_r30.npy"] for fe in FOLDS])),("Transformer, base",ld(tf0),ld(tf1))):
        for p,i in{**{str(y):yr==y for y in YS},"2026a":PX["2026a"],"2026b":PX["2026b"],"all":yr>0}.items():
            r=dict(model=nm,period=p); 
            for t,q in(("act",q0),("fc",q1)): e,l,s,*_=parts(q[i] if False else q); r[t+"_mae"]=np.abs(e[i]).mean(); r[t+"_nat"]=np.abs(l[i]).mean(); r[t+"_spr"]=np.abs(s[i]).mean(); r[t+"_share"]=(s[i]**2).mean()/(e[i]**2).mean()
            z,pv,_=dm_from_diff((np.abs(q1-Y)-np.abs(q0-Y))[i].mean((1,2))); r["pct"]=100*(r["fc_mae"]/r["act_mae"]-1); r["pct_nat"]=100*(r["fc_nat"]/r["act_nat"]-1); r["pct_spr"]=100*(r["fc_spr"]/r["act_spr"]-1); r["p"]=pv; R.append(r)
    out("G D−1 天气用预报",pd.DataFrame(R).set_index(["model","period"]),"d1weather")
open(f"runs/{OD}/summary.md","w",encoding="utf-8").write("\n".join(L))
