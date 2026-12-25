exec(open("sys_level_swap.py",encoding="utf-8").read().split("# β 在 2025")[0])
W=0.25
def prep(r, t):
    d=(W*(r["S"]-r["Fsys"]))                           # 组合全国水平相对流程的修正量 (n,48)
    e=r["Y"]-r["F"]                                    # 区域误差 (n,9,48)
    spr1=np.abs(B.AP[t-1]-B.SP[t-1][:,None,:])         # D−1 价差绝对值
    return d,e,spr1
T={}
for fe in res:
    F,t=load(fe); ok=~np.isnan(PST[t]).any(1); T[fe]=t[ok]
r5,r6=res["2025-12-05"],res["2026-12-05"]; d5,e5,s5=prep(r5,T["2025-12-05"]); d6,e6,s6=prep(r6,T["2026-12-05"])
blk=np.arange(48)//6
def fitk(d,e,mask_fn):
    K={}
    for a in range(9):
        for b in range(8):
            for g in (0,1):
                m=(blk==b)[None,:]&(mask_fn(a)==g)&~r5["floor"][:,a,:]
                x=np.broadcast_to(d,m.shape)[m]; y=e[:,a,:][m]
                K[a,b,g]=np.clip((x*y).sum()/max((x*x).sum(),1e-9),0,4/W) if m.sum()>50 else 0
    return K
def apply(K,r,d,smask):
    P=r["F"].copy()
    for a in range(9):
        for b in range(8):
            for g in (0,1):
                m=(blk==b)[None,:]&(smask(a)==g)&~r["floor"][:,a,:]
                P[:,a,:]=np.where(m,P[:,a,:]+K[a,b,g]*d,P[:,a,:])
    return P
for nm,th in (("只按区域×时段块",None),("再按前日价差<1円分档",1.0),("前日价差<0.5円",0.5)):
    mf5=(lambda a:np.zeros_like(s5[:,a,:],int)) if th is None else (lambda a:(s5[:,a,:]<th).astype(int))
    mf6=(lambda a:np.zeros_like(s6[:,a,:],int)) if th is None else (lambda a:(s6[:,a,:]<th).astype(int))
    K=fitk(d5,e5,mf5); P=apply(K,r6,d6,mf6); z,p,_=dm(r6["F"],P,r6["Y"])
    print(nm,"2026 9区 MAE %.4f（基准 2.2402；DM z=%.2f p=%.3f）"%(np.abs(P-r6["Y"]).mean(),z,p))
    if th: print("   系数示例（区域, 块 3, 小价差/大价差）:", [ (round(K[a,3,1],2),round(K[a,3,0],2)) for a in range(9)])
