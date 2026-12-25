exec(open("sys_level_swap.py",encoding="utf-8").read().split("# β 在 2025")[0])
r5,r6=res["2025-12-05"],res["2026-12-05"]
print("系统价层面：权重 w·结构 + (1−w)·流程隐含")
for w in (0,0.2,0.3,0.4,0.5,1):
    print(" w=%.1f  2025 %.3f  2026 %.3f"%(w,*[np.abs(w*r["S"]+(1-w)*r["Fsys"]-r["SP"]).mean() for r in (r5,r6)]))
# 状态依赖权重：按结构斜率 / 两者分歧大小分档，在 2025 学，2026 用
import xgboost as xgb
def feats(r):
    s=np.arange(48)[None,:].repeat(len(r["S"]),0)
    return np.c_[r["S"].ravel(),r["Fsys"].ravel(),(r["S"]-r["Fsys"]).ravel(),s.ravel()]
m=xgb.XGBRegressor(n_estimators=300,max_depth=3,learning_rate=0.05,objective="reg:absoluteerror",n_jobs=4).fit(feats(r5),(r5["SP"]-r5["Fsys"]).ravel())
L=r6["Fsys"]+m.predict(feats(r6)).reshape(r6["S"].shape)
print("学习型组合（2025 训练）2026 系统价 MAE %.3f"%np.abs(L-r6["SP"]).mean())
P=np.where(r6["floor"],r6["F"],r6["F"]+(L-r6["Fsys"])[:,None,:]); z_,p_,_=dm(r6["F"],P,r6["Y"])
print("→ 9 区 2026 MAE %.4f（DM z=%.2f p=%.3f）"%(np.abs(P-r6["Y"]).mean(),z_,p_))
SA=np.load("data/struct_area_feats.npz")["F"]
for fe,r in (("2025-12-05",r5),("2026-12-05",r6)):
    F,t=load(fe); ok=~np.isnan(PST[t]).any(1); t=t[ok]; ps=SA[t,:,:,2]
    for w in (0.3,0.5):
        for th in (1.1,0.5,0.3):
            mask=(~r["floor"])&(np.nan_to_num(ps,nan=1)<th)
            P=np.where(mask,r["F"]+w*r["dev"],r["F"]); z_,p_,_=dm(r["F"],P,r["Y"])
            print(fe,"w=%.1f 仅对 P分断<%.1f 的区域平移：%.4f (DM z=%.2f p=%.3f) 覆盖 %.2f"%(w,th,np.abs(P-r["Y"]).mean(),z_,p_,mask.mean()))
