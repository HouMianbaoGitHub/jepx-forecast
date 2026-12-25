import numpy as np, pandas as pd, sys
sys.path.insert(0,".")
from xpdata import Base
from dm_hac import dm
B=Base(); D=pd.DatetimeIndex(B.dates); pos={d:i for i,d in enumerate(D)}
z=np.load("out_final/struct_curve_2026-12-05_2024-06-01_v2xgb.npz")
PST=np.full((B.D,48),np.nan)
for d,s,p in zip(pd.to_datetime(z["date"]),z["slot"],z["P_struct"]): PST[pos[d],s]=p
def load(fe):
    F=np.load(f"out_final/{fe}_yt1x5_dsensq_bias_floor.npy"); i1=pos[pd.Timestamp(fe)]; t=np.arange(i1-len(F)+1,i1+1); return F,t
def gap(t):   # 过去 28 天（截至 D−1）的 9 区平均 − 系统价，按时段
    return np.array([np.nanmean(B.AP[i-28:i].mean(1)-B.SP[i-28:i],0) for i in t])
res={}
for fe in ["2025-12-05","2026-12-05"]:
    F,t=load(fe); Y=B.AP[t]; S=PST[t]; ok=~np.isnan(S).any(1); F,t,Y,S=F[ok],t[ok],Y[ok],S[ok]
    Fbar=F.mean(1); G=gap(t)
    Fsys=Fbar-G                                   # 流程隐含的系统价
    dev=(S-Fsys)[:,None,:]                        # 结构系统价 − 流程隐含系统价
    floor=(F<=0.011)
    res[fe]=dict(F=F,Y=Y,dev=dev,floor=floor,S=S,Fsys=Fsys,SP=B.SP[t])
    print(fe,"days",ok.sum(),"流程隐含系统价 MAE %.3f  结构系统价 MAE %.3f"%(np.abs(Fsys-B.SP[t]).mean(),np.abs(S-B.SP[t]).mean()))
# β 在 2025 折选，2026 测试
r=res["2025-12-05"]; bs=np.linspace(0,1,21)
m25=[np.abs(np.where(r["floor"],r["F"],r["F"]+b*r["dev"])-r["Y"]).mean() for b in bs]; b=bs[int(np.argmin(m25))]
print("2025 选 β =",b, " 2025 MAE: β=0 %.4f  β* %.4f  β=1 %.4f"%(m25[0],min(m25),m25[-1]))
r=res["2026-12-05"]
for bb in (0,b,0.5,1.0):
    P=np.where(r["floor"],r["F"],r["F"]+bb*r["dev"]); z_,p_,_=dm(r["F"],P,r["Y"])
    print("2026 β=%.2f MAE %.4f  (DM z=%.2f p=%.3f)"%(bb,np.abs(P-r["Y"]).mean(),z_,p_))
P=r["F"]+(r["SP"]-r["Fsys"])[:,None,:]; print("oracle 真系统价替换水平：%.4f"%np.abs(np.where(r["floor"],r["F"],P)-r["Y"]).mean())
