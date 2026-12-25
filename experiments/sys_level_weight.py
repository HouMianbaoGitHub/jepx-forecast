exec(open("sys_level_swap.py",encoding="utf-8").read().split("# β 在 2025")[0])
for fe in res:
    r=res[fe]; e1=(r["Fsys"]-r["SP"]).ravel(); e2=(r["S"]-r["SP"]).ravel()
    rho=np.corrcoef(e1,e2)[0,1]; s1,s2=e1.std(),e2.std()
    wst=(s1**2-rho*s1*s2)/(s1**2+s2**2-2*rho*s1*s2)
    ws=np.round(np.arange(0,1.01,0.05),2); m=[np.abs(w*e2+(1-w)*e1).mean() for w in ws]
    print(fe,"误差相关 %.3f  σ_TF %.2f σ_结构 %.2f  MSE 最优权重(理论) %.2f  MAE 最优网格 %.2f"%(rho,s1,s2,wst,ws[int(np.argmin(m))]))
    print("   ", " ".join("%.2f:%.3f"%(w,v) for w,v in zip(ws,m) if w<=0.6))
    # 方向分歧时
    dis=np.sign(e1)!=np.sign(e2); print("    误差符号相反的比例 %.2f"%dis.mean())
r=res["2026-12-05"]; e1=np.abs(r["Fsys"]-r["SP"]); 
for w in (0.2,0.3):
    e2=np.abs(w*r["S"]+(1-w)*r["Fsys"]-r["SP"]); d=(e1-e2).mean(1)
    from dm_hac import dm_from_diff; z,p,_=dm_from_diff(d); print("2026 w=%.1f 系统价 %.3f→%.3f  DM z=%.2f p=%.4f"%(w,e1.mean(),e2.mean(),z,p))
