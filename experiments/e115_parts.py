# -*- coding: utf-8 -*-
"""E115-I/J/K：LEAR 作基准的式(3)；九区固定下各区贡献；按 D−1 是否同价分组。输出 runs/<E115_DIR>/（LEAR 占位时用 e115tmp）"""
import os
SRC=os.environ.get("E114_SRC","e113_referee.py"); OD=os.environ.get("E115_DIR","e115"); os.makedirs(f"runs/{OD}",exist_ok=True)
s_=open("e114_referee2.py",encoding="utf-8").read().split("CMP=[")[0].replace("runs/{OD}","runs/_x"); os.environ["E114_DIR"]=OD; exec(s_); OD=os.environ["E115_DIR"] if "E115_DIR" in os.environ else "e115"
def save(t,d,n): d.to_csv(f"runs/{OD}/{n}.csv",encoding="utf-8-sig"); print(t); print(d.round(3).to_string())
lo=lambda q,i:np.log(q[1][i].mean()/q[0][i].mean()); rng=np.random.default_rng(115)
IB={p:bidx(m) for p,m in PX.items()}
def lob(q,p): i=IB[p]; return np.log(q[1][i].mean(1)/q[0][i].mean(1))
# I
R=[]
for k in("Transformer","GRU","LSTM","Final"):
    for a,b in(("2026a","2023w"),("2025s","2023s"),("2026b","2023s"),("2025","2023"),("2026","2023")):
        d=lambda f:(f(SQ[k],a)-f(SQ["LEAR"],a))-(f(SQ[k],b)-f(SQ["LEAR"],b)); x=d(lambda q,p:lo(q,PX[p])); y=d(lob); R.append(dict(model=k,change=f"{a}-{b}",skill=x,lo=np.percentile(y,2.5),hi=np.percentile(y,97.5)))
for a,b in(("2026a","2023w"),("2025s","2023s"),("2026b","2023s"),("2025","2023"),("2026","2023")): y=lob(SQ["LEAR"],a)-lob(SQ["LEAR"],b); R.append(dict(model="LEAR composition",change=f"{a}-{b}",skill=lo(SQ["LEAR"],PX[a])-lo(SQ["LEAR"],PX[b]),lo=np.percentile(y,2.5),hi=np.percentile(y,97.5)))
save("I LEAR 基准",pd.DataFrame(R).set_index(["model","change"]),"odds_lear")
# I2：两段（4–12 月 − 12–3 月）技能项之差，LEAR 基准（独立审查后补，2026-12-17）
D=[]
for k in("Transformer","GRU","LSTM","Final"):
    g=lambda f:((f(SQ[k],"2026b")-f(SQ["LEAR"],"2026b"))-(f(SQ[k],"2023s")-f(SQ["LEAR"],"2023s")))-((f(SQ[k],"2026a")-f(SQ["LEAR"],"2026a"))-(f(SQ[k],"2023w")-f(SQ["LEAR"],"2023w")))
    y=g(lob); D.append(dict(model=k,diff=g(lambda q,p:lo(q,PX[p])),lo=np.percentile(y,2.5),hi=np.percentile(y,97.5)))
save("I2 季节差，LEAR 基准",pd.DataFrame(D).set_index("model"),"skilldiff_lear")
# J
R=[]
for nm,Q in(("Final",M["Final"]),("Naive D-1",M["Naive D-1"])):
    e=Q-Y; s=((e-e.mean(1,keepdims=True))**2).mean(2)/9; tot={p:s[i].mean(0) for p,i in PX.items()}
    for a in range(9): R.append(dict(model=nm,area=AREAS[a],**{p:tot[p][a] for p in("2023","2025","2026","2023w","2026a","2023s","2025s","2026b")}))
J=pd.DataFrame(R).set_index(["model","area"]); save("J 各区对价差 MSE 的贡献",J,"area_parts")
H=J/J.groupby("model").transform("sum"); save("J 占比",H,"area_share")
mse={nm:{p:((M[nm]-Y)**2)[i].mean() for p,i in PX.items()} for nm in("Final","Naive D-1")}
save("J 占总 MSE 的份额（之和 = 价差份额）",pd.DataFrame({k:J[k]/[mse[m][k] for m,_ in J.index] for k in J}),"area_of_mse")
# K
REF=dict(Hokkaido="Tokyo",Tohoku="Tokyo",Chubu="Kansai",Hokuriku="Kansai",Chugoku="Kansai",Shikoku="Kansai",Kyushu="Kansai",Tokyo="Kansai"); ix=AREAS.index; R=[]
Y1=B.AP[T-1]; acc={}
for a,r in REF.items():
    i,j=ix(a),ix(r); y=Y[:,i]-Y[:,j]; y1=Y1[:,i]-Y1[:,j]; f=M["Final"][:,i]-M["Final"][:,j]; sp=np.abs(y1)>.005
    for g,m in(("equal on D-1",~sp),("split on D-1",sp)):
        for p in("2023","2024","2025","2026"):
            u=m&(yr==int(p))[:,None]; acc.setdefault((g,p),[]).append([u.sum(),np.abs(y[u]).sum(),np.abs(y1[u]-y[u]).sum(),np.abs(f[u]-y[u]).sum(),(y[u]**2).sum(),((y1[u]-y[u])**2).sum(),((f[u]-y[u])**2).sum()])
            R.append(dict(pair=f"{a}-{r}",group=g,period=p,n=u.mean(),none=np.abs(y[u]).mean(),d1=np.abs(y1[u]-y[u]).mean(),fc=np.abs(f[u]-y[u]).mean()))
pd.DataFrame(R).to_csv(f"runs/{OD}/split_groups_pair.csv",index=False,encoding="utf-8-sig"); Z=[]
for (g,p),v in acc.items(): n,a0,a1,a2,q0,q1,q2=np.sum(v,0); Z.append(dict(group=g,period=p,share=n/((yr==int(p)).sum()*48*8),none=a0/n,d1=a1/n,fc=a2/n,rnone=(q0/n)**.5,rd1=(q1/n)**.5,rfc=(q2/n)**.5))
save("K 按 D−1 是否同价（8 对合并）",pd.DataFrame(Z).set_index(["group","period"]),"split_groups")
