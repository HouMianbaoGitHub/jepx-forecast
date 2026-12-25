import os,sys,numpy as np,pandas as pd
sys.path.insert(0,os.getcwd()); from dm_hac import dm_from_diff
df=pd.read_csv("data/epf_bench/ES.csv",index_col=0,parse_dates=True); P=df.iloc[:,0].values.reshape(-1,24)[-728:]
L=lambda f:np.load("out_epf/"+f)[-728:]
LE=np.mean([L(f"ES_lear_w{w}_s0.npy") for w in (56,84,1092,1456)],0)
M={"lear":LE,"stackb":L("ES_stackb.npy"),"stackc":L("ES_stackc.npy")}
M["b+lear"]=(M["stackb"]+LE)/2; M["c+lear"]=(M["stackc"]+LE)/2
e={k:np.abs(P-v) for k,v in M.items()}
for k in e: print(k, round(e[k].mean(),3))
for a,b in [("stackc","stackb"),("c+lear","b+lear"),("stackc","lear")]:
    d=(e[a]-e[b]).mean(1); print(a,"vs",b, dm_from_diff(d,7))
