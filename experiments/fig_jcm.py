# -*- coding: utf-8 -*-
"""JCM 稿补充图 S1（市场分裂，四年）、S2（信息块）、S3（价差变化幅度）；正文图在 fig_jcm2.py。读 runs/e109, e110, e111。→ ../../paper/jcm/figures/*.{pdf,png} + *_source.csv"""
import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
O="../../paper/jcm/figures/"; BLUE,ORG,GREY="#2b5c8a","#d9622b","#8b8c90"; INK,INK2,GRID="#191919","#555555","#e3e3e3"
plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.edgecolor":INK2,"axes.linewidth":.6,"xtick.color":INK2,"ytick.color":INK2,"pdf.fonttype":42,"axes.titlesize":9,"axes.titlelocation":"left"})
BL=LinearSegmentedColormap.from_list("b",["#f6f3ec","#f4c9a8","#e58a5a","#c24a32","#7c1d1d"]); OR=LinearSegmentedColormap.from_list("o",["#fdf4ef","#f9cdb5","#f29a6c","#e8622a","#b9460f","#7a2c06"])
def clean(a,ax="y"):
    for k in ("top","right"): a.spines[k].set_visible(False)
    a.grid(axis=ax,color=GRID,lw=.6); a.set_axisbelow(True)
def save(f,n,src):
    for x in ("pdf","png"): f.savefig(O+f"{n}.{x}",dpi=600,bbox_inches="tight",facecolor="white")
    src.to_csv(O+f"{n}_source.csv",index=False,encoding="utf-8-sig"); plt.close(f); print(n)
X="runs/"+os.environ.get("E113_DIR","e113"); X4="runs/"+os.environ.get("E114_DIR","e114")
R=lambda p:pd.read_csv(p,encoding="utf-8-sig"); Y=[2023,2024,2025,2026]
def heat(a,M,cm,vmin,vmax,fmt,thr):
    im=a.imshow(M,cmap=cm,vmin=vmin,vmax=vmax,aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): a.text(j,i,fmt.format(M[i,j]),ha="center",va="center",fontsize=8,color="white" if M[i,j]>thr else INK)
    a.set_xticks(np.arange(-.5,M.shape[1]),minor=True); a.set_yticks(np.arange(-.5,M.shape[0]),minor=True); a.grid(which="minor",color="white",lw=1.5); a.tick_params(which="both",length=0)
    for s in a.spines.values(): s.set_visible(False)
    return im
# 1
z=R("runs/e109/zones_year.csv"); b=R("runs/e109/border.csv"); f,(a1,a2)=plt.subplots(1,2,figsize=(7.1,3.5),gridspec_kw=dict(width_ratios=[1,1.1],wspace=1.0))
cols=["#f3ead7","#f5c98b","#ec8f5c","#cc4b55","#8a2a63","#3a1247"]; bt=np.zeros(4)
for k in range(6):
    v=100*z[f"w{k+1}"].values; a1.bar(range(4),v,.7,bottom=bt,color=cols[k],edgecolor="white",lw=.8)
    for i in range(4):
        if v[i]>5: a1.text(i,bt[i]+v[i]/2,f"{v[i]:.0f}",ha="center",va="center",fontsize=7.5,color="white" if k>2 else INK)
    bt+=v
a1.set_xticks(range(4),Y); a1.set_ylabel("Share of half-hours (%)"); a1.set_xlabel("Test year"); clean(a1); a1.set_ylim(0,100)
a1.legend([plt.Rectangle((0,0),1,1,color=c) for c in cols][::-1],["1","2","3","4","5","6+"][::-1],title="Price\nzones",frameon=False,loc="center left",bbox_to_anchor=(1,.5),fontsize=7.5,title_fontsize=7.5); a1.set_title("a  Price zones per half-hour")
heat(a2,100*b[[str(y) for y in Y]].values,BL,0,60,"{:.0f}",32); a2.set_xticks(range(4),Y); a2.set_yticks(range(10),b.border.str.replace("-","–")); a2.set_xlabel("Test year"); a2.set_title("b  Half-hours with different prices (%)")
save(f,"figS1_splitting",pd.concat([z.assign(panel="a"),b.assign(panel="b")]))
# 4
b=R(f"{X}/blocks.csv"); o=["Supply and reserve margin","Bid-curve levels","Market-splitting model","Ex-ante curve steepness","Nine-area dispatch model"]; lb=["Supply and reserve margin","Bid-curve levels","Market-splitting model\n(from Dec 2024)","Curve steepness","Nine-area dispatch model\n(from Apr 2024)"]
f,a=plt.subplots(figsize=(5.4,2.9))
for t,c,mk,dy in (("national",BLUE,"o",.14),("spread",ORG,"s",-.14)):
    q=b[b.target==t].set_index("block").loc[o]; y=np.arange(5)+dy; a.errorbar(-q.pct,y,xerr=[q.hi-q.pct,q.pct-q.lo],fmt=mk,color=c,ms=5.5,lw=1.4,capsize=0,label={"national":"National error","spread":"Spread error"}[t])
a.axvline(0,color=INK2,lw=.8); a.set_yticks(range(5),lb); clean(a,"x"); a.set_xlabel("Reduction in MAE when the block is added (%)"); a.set_ylim(-.5,4.6); a.legend(frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,1),fontsize=8)
save(f,"figS2_information",b)
# 5
h=R(f"{X}/hub.csv"); h.period=h.period.astype(str); w=h[h.freq=="weekly"].set_index(["area","period"]); o=["Hokkaido","Tohoku","Chubu","Hokuriku","Chugoku","Shikoku","Kyushu"]; f,a2=plt.subplots(figsize=(4.6,3.0))
lab=[f"{k} – {'Tokyo' if k in('Hokkaido','Tohoku') else 'Kansai'}" for k in o]
for p,c,mk,l_ in (("2023",GREY,"o","2023"),("2025",BLUE,"D","2025"),("2026b",ORG,"s","Apr–Dec 2026")): a2.scatter([w.loc[(k,p),"ratio"] for k in o],range(7),color=c,marker=mk,s=32,zorder=3,label=l_)
for i,k in enumerate(o): v=[w.loc[(k,p),"ratio"] for p in("2023","2025","2026b")]; a2.plot([min(v),max(v)],[i,i],color="#d0d0d0",lw=1.8,zorder=1)
a2.axvline(1,color=INK2,lw=.8,ls="--"); a2.set_ylim(6.6,-.6); a2.set_yticks(range(7),lab); a2.set_xlim(0,1.7); clean(a2,"x"); a2.legend(frameon=False,ncol=3,fontsize=7.5,loc="lower center",bbox_to_anchor=(.45,1)); a2.set_xlabel("SD of weekly change in the spread ÷\nSD of weekly change in the area price")
save(f,"figS3_spreadsize",h)
