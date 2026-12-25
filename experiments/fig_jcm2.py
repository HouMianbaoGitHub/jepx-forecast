# -*- coding: utf-8 -*-
"""JCM 稿正文图（第二版设计，2026-12-17）。地图 + 地毯图 + 实际一天 + 散点组 + 时间过程。
数据与各表同源：e114_referee2.py 的装载段（M、Y、D、N、SQ、PX…）与 runs/e113–e115 的 CSV。输出 ../../paper/jcm/figures/figN_*.{pdf,png} 与 *_source.csv
底图：Natural Earth 1:10m admin-1（公有领域）。"""
import os,sys; OD_="_figtmp"; os.environ["E114_DIR"]=OD_; os.makedirs(f"runs/{OD_}",exist_ok=True)
exec(open("e114_referee2.py",encoding="utf-8").read().split("CMP=[")[0])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as md, geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap,ListedColormap,BoundaryNorm,Normalize,TwoSlopeNorm
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
from shapely.geometry import box
O="../../paper/jcm/figures/"; CM=1/2.54
INK,INK2,MUT,GRID="#1d1d1f","#55565a","#8b8c90","#e6e6e8"
NAT,SPR="#2b5c8a","#d9622b"; NATL,SPRL="#a9c3da","#f3bf9f"
ZC=["#f3ead7","#f5c98b","#ec8f5c","#cc4b55","#8a2a63","#3a1247"]
plt.rcParams.update({"font.family":"Arial","font.size":7.5,"axes.labelsize":7.5,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,"axes.edgecolor":INK2,"axes.linewidth":.5,"xtick.color":INK2,"ytick.color":INK2,"axes.labelcolor":INK,"text.color":INK,"xtick.major.width":.5,"ytick.major.width":.5,"xtick.major.size":2.5,"ytick.major.size":2.5,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"legend.handlelength":1.4})
def tag(a,s,t="",x=0,y=1.02,**k): a.text(x,y,s,transform=a.transAxes,fontsize=9,fontweight="bold",va="bottom",**k); t and a.text(x,y,"     "+t,transform=a.transAxes,fontsize=7.8,va="bottom",**k)
def save(f,n,src=None):
    for x in("pdf","png"): f.savefig(O+f"{n}.{x}",dpi=500,facecolor="white",bbox_inches="tight",pad_inches=.03)
    if src is not None: src.to_csv(O+f"{n}_source.csv",index=False,encoding="utf-8-sig")
    plt.close(f); print(n,flush=True)
W=set(sys.argv[1:]); go=lambda k:not W or str(k) in W
DT=pd.DatetimeIndex(D); RD=lambda p:pd.read_csv(p,encoding="utf-8-sig")
# 底图
PREF=dict(Hokkaido="Hokkaidō",Tohoku="Aomori Iwate Miyagi Akita Yamagata Fukushima Niigata",Tokyo="Ibaraki Tochigi Gunma Saitama Chiba Tokyo Kanagawa Yamanashi",Chubu="Aichi Gifu Mie Nagano Shizuoka",Hokuriku="Toyama Ishikawa Fukui",Kansai="Shiga Kyōto Ōsaka Hyōgo Nara Wakayama",Chugoku="Tottori Shimane Okayama Hiroshima Yamaguchi",Shikoku="Tokushima Kagawa Ehime Kōchi",Kyushu="Fukuoka Saga Nagasaki Kumamoto Ōita Miyazaki Kagoshima")
g=gpd.read_file("F:/21_Japan_Pypsa/data/raw/era5_vre/ne_10m_admin_1/ne_10m_admin_1_states_provinces.shp"); g=g[g.admin=="Japan"]; inv={p:a for a,v in PREF.items() for p in v.split()}; g["area"]=g.name.map(inv); assert set(g[g["area"].isna()].name)=={"Okinawa"} and g["area"].notna().sum()==46
g=g[g["area"].notna()][["area","geometry"]].dissolve("area").loc[AREAS].clip(box(128.9,30.9,145.95,45.6)).to_crs("+proj=lcc +lat_1=33 +lat_2=43 +lat_0=37 +lon_0=137.5"); g["geometry"]=g.geometry.apply(lambda s:type(s)([p for p in s.geoms if p.area>1.2e8]) if s.geom_type=="MultiPolygon" else s).simplify(900)
g=g.loc[AREAS]; CEN=dict(Hokkaido=(143.0,43.4),Tohoku=(140.6,39.2),Tokyo=(139.7,36.2),Chubu=(137.75,35.45),Hokuriku=(136.75,36.75),Kansai=(135.45,34.75),Chugoku=(132.9,34.95),Shikoku=(133.5,33.75),Kyushu=(130.95,32.6))
CP=gpd.GeoSeries(gpd.points_from_xy([CEN[a][0] for a in AREAS],[CEN[a][1] for a in AREAS]),crs=4326).to_crs(g.crs); CP=np.c_[CP.x,CP.y]
def jmap(a,val,cm,nm,lw=.35): g.plot(ax=a,color=[cm(nm(v)) for v in val],edgecolor="white",linewidth=lw); a.set_axis_off(); a.set_aspect("equal")
MON=pd.date_range("2022-12-01","2026-12-01",freq="MS")
BRK=pd.Timestamp("2026-04-01")
# ---------------------------------------------------------------- 1 市场
if go(1):
    b=RD("runs/e109/border.csv"); dev=np.abs(Y-Y.mean(1,keepdims=True)).mean(2)
    f=plt.figure(figsize=(16.5*CM,17.5*CM)); gs=f.add_gridspec(3,1,height_ratios=[8.6,2.5,4.2],hspace=.16)
    gm=gs[0].subgridspec(1,2,wspace=-.02); cm=LinearSegmentedColormap.from_list("a",["#eef2f1","#c5dad8","#86b5b6","#437f8d","#1d4a63"]); nm=Normalize(0,4.5)
    src=[]; print("dev max",dev[yr==2026].mean(0).round(2))
    for k,y in enumerate((2023,2026)):
        a=f.add_subplot(gm[k]); v=dev[yr==y].mean(0); jmap(a,v,cm,nm)
        for (i,j),(_,r) in zip(EDGES,b.iterrows()):
            w=100*r[str(y)]; c=plt.cm.colors.to_hex(LinearSegmentedColormap.from_list("e",["#f4b183","#d9622b","#7c1d1d"])(min(w/55,1.)))
            a.plot(*CP[[i,j]].T,color="white",lw=1.6+w/8,solid_capstyle="round",zorder=3); a.plot(*CP[[i,j]].T,color=c,lw=.5+w/8,solid_capstyle="round",zorder=4)
            src.append(dict(panel="ab",year=y,border=r.border,split_pct=w))
        OFF={(0,1):(95e3,5e3),(1,2):(105e3,0),(2,3):(45e3,-92e3),(3,4):(22e3,78e3),(3,5):(-10e3,-72e3),(4,5):(-70e3,62e3),(5,6):(-35e3,72e3),(5,7):(62e3,-66e3),(6,7):(-62e3,-40e3),(6,8):(-62e3,62e3)}
        for (i,j),(_,r) in zip(EDGES,b.iterrows()):
            m=CP[[i,j]].mean(0)+OFF[(i,j)]; a.text(*m,f"{100*r[str(y)]:.0f}",fontsize=7.2,fontweight="bold",color="#8c2f14",ha="center",va="center",zorder=7,path_effects=[__import__("matplotlib.patheffects",fromlist=["x"]).withStroke(linewidth=2,foreground="white")])
        a.scatter(*CP.T,s=15,color="white",edgecolor=INK,lw=.7,zorder=6); x0,x1=a.get_xlim(); y0,y1=a.get_ylim()
        if k==0:
            NO=dict(Hokkaido=(-290e3,60e3),Tohoku=(-185e3,60e3),Tokyo=(205e3,30e3),Chubu=(75e3,-190e3),Hokuriku=(-40e3,150e3),Kansai=(60e3,-210e3),Chugoku=(-120e3,130e3),Shikoku=(20e3,-165e3),Kyushu=(40e3,-240e3))
            for q,n in enumerate(AREAS): a.text(*(CP[q]+NO[n]),n,fontsize=7,color=INK2,ha="center",va="center",style="italic")
        tag(a,"ab"[k],f"Test year {y}",x=.02,y=.93); src+= [dict(panel="ab",year=y,border=n,split_pct=np.nan,deviation=v[q]) for q,n in enumerate(AREAS)]
    cx=f.add_axes([.13,.725,.13,.008]); cb=f.colorbar(plt.cm.ScalarMappable(nm,cm),cax=cx,orientation="horizontal",ticks=[0,2,4]); cb.outline.set_visible(False); cx.tick_params(length=0,labelsize=6.5); cx.set_title("Mean deviation from the\nnine-area price (JPY/kWh)",fontsize=6.5,loc="left",pad=3)
    ZM=np.minimum(N,6); per=DT.to_period("M"); H=pd.DataFrame({z:pd.Series((ZM==z).mean(1),index=DT).groupby(per).mean() for z in range(1,7)}); H=H.iloc[1:-1] if False else H
    a=f.add_subplot(gs[1]); mid=H.index.to_timestamp()+pd.Timedelta(days=14); a.stackplot(mid,*[100*H[z] for z in H],colors=ZC,lw=.25,edgecolor="white"); a.set_xlim(DT[0],DT[-1]); a.set_ylim(0,100); a.set_yticks([0,50,100]); a.set_ylabel("Share of\nhalf-hours (%)"); a.tick_params(labelbottom=False); tag(a,"c","Number of price zones, by month"); 
    a2=f.add_subplot(gs[2]); a2.imshow(ZM.T,aspect="auto",cmap=ListedColormap(ZC),norm=BoundaryNorm(np.arange(.5,7),6),extent=[md.date2num(DT[0]),md.date2num(DT[-1])+1,48,0],interpolation="nearest"); a2.xaxis_date(); a2.set_yticks([0,12,24,36,48],["0:00","6:00","12:00","18:00","24:00"]); a2.set_ylabel("Time of delivery"); tag(a2,"d","Number of price zones in every half-hour")
    for x in(a,a2):
        x.set_xlim(md.date2num(DT[0]),md.date2num(DT[-1])+1); x.xaxis.set_major_locator(md.MonthLocator(bymonth=(1,7))); x.xaxis.set_major_formatter(md.DateFormatter("%b %Y")); x.axvline(md.date2num(BRK),color=INK,lw=.8,ls=(0,(3,2)))
    a2.text(md.date2num(BRK)+6,46.5,"1 April 2026",fontsize=6.5,color=INK,va="bottom",bbox=dict(fc="white",ec="none",alpha=.75,pad=1))
    a2.legend([Patch(fc=c) for c in ZC],["1 (one national price)","2","3","4","5","6 or more"],ncol=6,loc="upper center",bbox_to_anchor=(.5,-.12),columnspacing=1.4,handlelength=1.1,handleheight=1.1)
    save(f,"fig1_market",pd.concat([pd.DataFrame(src),H.reset_index(names="month").astype({"month":str}).assign(panel="c")]))
# ---------------------------------------------------------------- 2 实际的一天：误差 = 全国 + 价差
P=M["Final"]; e=P-Y; lv=e.mean(1); s=e-lv[:,None]
if go(3):
    sh=(s**2).mean((1,2))/(e**2).mean((1,2)); mae=np.abs(e).mean((1,2)); w=np.where((yr==2026)&~pre)[0]; tgt=(s[w]**2).mean()/(e[w]**2).mean(); z=np.abs(sh[w]-tgt)/sh[w].std()+np.abs(mae[w]-np.median(mae[w]))/mae[w].std()+np.abs(np.abs(lv[w]).mean(1)/np.abs(s[w]).mean((1,2))-np.median(np.abs(lv[w]).mean(1)/np.abs(s[w]).mean((1,2)))); d=w[z.argmin()]
    print("day",DT[d].date(),"share",sh[d].round(3),"MAE",mae[d].round(2),"zones",N[d].mean())
    AC=["#12324f","#2b6a9b","#63a6cf","#e2b23c","#b98a1f","#8f3b2c","#d0583a","#e8913f","#7a5c93"]; h=np.arange(48)/2+.25
    f=plt.figure(figsize=(16.5*CM,13.2*CM)); gs=f.add_gridspec(2,1,height_ratios=[1.12,1],hspace=.42); g1=gs[0].subgridspec(1,2,wspace=.14); g2=gs[1].subgridspec(1,5,width_ratios=[1,.15,.62,.15,1],wspace=.0)
    ym=max(Y[d].max(),P[d].max())*1.06; ax=[f.add_subplot(g1[0]),f.add_subplot(g1[1])]
    for a,X,t,l in zip(ax,(Y[d],P[d]),("Prices","Forecast of the full pipeline, issued the day before"),"ab"):
        for q in range(9): a.step(np.arange(49)/2,np.r_[X[q],X[q,-1]],where="post",color=AC[q],lw=1.5 if q in(0,7) else 1.05,alpha=.95)
        a.plot(np.arange(49)/2,np.r_[X.mean(0),X.mean(0)[-1]],color=INK,lw=1,ls=(0,(2,1.2)),drawstyle="steps-post"); a.set_xlim(0,24); a.set_ylim(0,ym); a.set_xticks(range(0,25,6),["0:00","6:00","12:00","18:00","24:00"]); a.grid(axis="y",color=GRID,lw=.5); a.set_axisbelow(True); tag(a,l,t)
    ax[0].set_ylabel("JPY/kWh"); ax[1].tick_params(labelleft=False)
    ax[1].legend([Line2D([],[],color=c,lw=1.8) for c in AC]+[Line2D([],[],color=INK,lw=1,ls=(0,(2,1.2)))],AREAS+["Nine-area mean"],ncol=10,loc="upper center",bbox_to_anchor=(-.05,-.1),fontsize=6.3,columnspacing=.9,handlelength=1,handletextpad=.4)
    v=np.ceil(np.percentile(np.abs(e[d]),98)); cm=LinearSegmentedColormap.from_list("dv",["#173f66","#5b90bd","#cfdfec","#fbfaf8","#f6cfb7","#df7a48","#8e2f10"]); kw=dict(cmap=cm,vmin=-v,vmax=v,aspect="auto",interpolation="nearest",extent=[0,24,9,0])
    for k,X,t,l in((0,e[d],"Error","c"),(2,lv[d][None],"National part","d"),(4,s[d],"Spread part","e")):
        a=f.add_subplot(g2[k]); 
        if k==2: X=np.repeat(X,9,0)
        im=a.imshow(X,**kw); a.set_xticks([1.4,12,22.4],["0:00","12:00","24:00"]); a.tick_params(length=0); [q.set_visible(False) for q in a.spines.values()]
        if k!=2: a.hlines(range(1,9),0,24,color="white",lw=.8)
        a.set_yticks(np.arange(9)+.5,AREAS if k==0 else [""]*9); tag(a,l,t)
    for k,t in((1,"="),(3,"+")): a=f.add_subplot(g2[k]); a.set_axis_off(); a.text(.5,.5,t,ha="center",va="center",fontsize=15,color=INK2,transform=a.transAxes)
    cx=f.add_axes([.36,.035,.3,.012]); cb=f.colorbar(im,cax=cx,orientation="horizontal",extend="both"); cb.outline.set_visible(False); cx.tick_params(length=0); cb.set_label("Forecast minus price (JPY/kWh)",fontsize=7)
    save(f,"fig3_day",pd.DataFrame([dict(date=DT[d].date(),area=AREAS[q],slot=t+1,price=Y[d,q,t],forecast=P[d,q,t],national=lv[d,t],spread=s[d,q,t]) for q in range(9) for t in range(48)]))
# ---------------------------------------------------------------- 3 周变化散点
if go(2):
    da=pd.DataFrame(Y.mean(2),index=DT,columns=AREAS); m_=da.resample("W-FRI").mean().diff().dropna(); hub=[2,2,2,5,5,5,5,5,5]; hb=RD("runs/e113/hub.csv"); hb=hb[hb.freq=="weekly"].assign(period=lambda x:x.period.astype(str)).set_index(["area","period"])
    PE=(("2023","2023",m_.index<"2023-12-06"),("2025","2025",(m_.index>="2024-12-06")&(m_.index<"2025-12-06")),("2026b","Apr–Dec 2026",m_.index>="2026-04-01")); o=[0,1,3,4,6,7,8]; L_=11.5
    cm=LinearSegmentedColormap.from_list("r",["#b3300f","#dc7427","#a08a3c","#3f8a96","#1f4e79"]); f,ax=plt.subplots(3,7,figsize=(16.5*CM,8.0*CM),sharex=True,sharey=True,gridspec_kw=dict(wspace=.07,hspace=.09)); S_=[]
    for i,(p,t,sel) in enumerate(PE):
        for j,a_ in enumerate(o):
            a=ax[i,j]; x=m_[sel].values[:,hub[a_]]; y=m_[sel].values[:,a_]; r2=np.corrcoef(x,y)[0,1]**2; assert abs(r2-hb.loc[(AREAS[a_],p),"r2"])<1e-6; c=cm(r2)
            out_=(np.abs(x)>L_)|(np.abs(y)>L_); a.plot([-L_,L_],[-L_,L_],color="#cfd0d3",lw=.7,zorder=1); k,q=np.polyfit(x,y,1); a.plot([-L_,L_],[k*-L_+q,k*L_+q],color=c,lw=1.3,zorder=2)
            a.scatter(np.clip(x,-L_,L_),np.clip(y,-L_,L_),s=8,color=c,alpha=.75,lw=0,zorder=3); a.text(.06,.93,f"{r2:.2f}",transform=a.transAxes,fontsize=8,fontweight="bold",color=c,va="top"); a.set_xlim(-L_*1.04,L_*1.04); a.set_ylim(-L_*1.04,L_*1.04); a.set_xticks([-10,0,10]); a.set_yticks([-10,0,10]); a.set_aspect("equal"); [z_.set_visible(True) for z_ in a.spines.values()]; [z_.set_color("#c9cacd") for z_ in a.spines.values()]; a.tick_params(color="#c9cacd")
            if i==0: a.set_title(f"{AREAS[a_]}\nvs {AREAS[hub[a_]]}",fontsize=7.3)
            if out_.any(): print("clipped",AREAS[a_],p,out_.sum())
            S_.append(pd.DataFrame(dict(area=AREAS[a_],period=p,week=m_[sel].index,ref=x,area_change=y)))
        ax[i,6].text(1.1,.5,t,transform=ax[i,6].transAxes,rotation=-90,va="center",fontsize=8,fontweight="bold")
    f.supxlabel("Weekly change in the reference-area price (JPY/kWh)",fontsize=7.5,y=-.01); f.supylabel("Weekly change in the area price (JPY/kWh)",fontsize=7.5,x=.06); save(f,"fig2_hub",pd.concat(S_))
# ---------------------------------------------------------------- 4 构成
if go(4):
    n,q=SQ["Final"]; n0,q0=SQ["Naive D-1"]; ser=lambda x:pd.Series(x,index=DT); w=61
    def roll(x):   # 段内（断点前后分开）居中滚动
        x=ser(x); return pd.concat([z.rolling(w,center=True,min_periods=31).mean() for z in(x[:BRK-pd.Timedelta(days=1)],x[BRK:])])
    a_,b_,c_,d_=map(roll,(n,q,n0,q0)); G=pd.DataFrame(dict(national=a_,spread=b_,share=b_/(a_+b_),share_naive=d_/(c_+d_)))
    f=plt.figure(figsize=(16.5*CM,15.6*CM)); gs=f.add_gridspec(2,1,height_ratios=[1.35,1],hspace=.3); g1=gs[0].subgridspec(2,1,hspace=.28,height_ratios=[1.25,1])
    a=f.add_subplot(g1[0]); seg=[G[:BRK-pd.Timedelta(days=1)],G[BRK:]]
    for z in seg: a.fill_between(z.index,0,z.spread,color=SPR,lw=0,alpha=.88); a.fill_between(z.index,0,-z.national,color=NAT,lw=0,alpha=.88)
    a.axhline(0,color="white",lw=1); a.set_ylim(-11.5,15.5); a.set_yticks([-10,-5,0,5,10,15],["10","5","0","5","10","15"]); a.set_ylabel("MSE, (JPY/kWh)²"); a.text(pd.Timestamp("2023-01-12"),8.2,"Spread part",color=SPR,fontweight="bold"); a.text(pd.Timestamp("2023-06-20"),-6.6,"National part",color=NAT,fontweight="bold"); tag(a,"a","Two parts of the squared error of the full pipeline, 61-day moving average"); a.tick_params(labelbottom=False)
    b=f.add_subplot(g1[1],sharex=a)
    for z in seg: b.plot(z.index,100*z.share,color=INK,lw=1.5); b.plot(z.index,100*z.share_naive,color=MUT,lw=1.1,ls=(0,(3,1.5)))
    b.set_ylim(0,100); b.set_yticks([0,25,50,75,100]); b.axhline(50,color=GRID,lw=.8,zorder=0); b.set_ylabel("Spread share (%)"); tag(b,"b","Spread share"); b.legend([Line2D([],[],color=INK,lw=1.5),Line2D([],[],color=MUT,lw=1.1,ls=(0,(3,1.5)))],["Full pipeline","Day-before naive forecast"],ncol=2,loc="lower right",bbox_to_anchor=(1,.98))
    for x in(a,b):
        for y in range(2023,2027): x.axvspan(max(pd.Timestamp(f"{y-1}-12-06"),DT[0]),pd.Timestamp(f"{y}-04-01"),color="#f1f1ef",lw=0,zorder=-5)
        x.axvline(BRK,color=INK,lw=.8,ls=(0,(3,2))); x.set_xlim(DT[0],DT[-1]); x.xaxis.set_major_locator(md.MonthLocator(bymonth=(1,7))); x.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
    od=RD("runs/e114/odds3.csv"); od=od[od.bench=="D-1"]; od["cmp"]=od.period.astype(str)+"-"+od.base.astype(str); g3=gs[1].subgridspec(1,3,wspace=.09); MD=[("Price changes",None,INK2,"s"),("Full pipeline","Final",SPR,"o"),("Transformer","Transformer","#3c7fb4","o"),("GRU","GRU","#3c7fb4","o"),("LSTM","LSTM","#3c7fb4","o"),("LEAR","LEAR","#6f7f3a","o")]
    for k,(p,t) in enumerate((("2026a-2023w","Dec–Mar, 2023 to 2026"),("2025s-2023s","Apr–Dec, 2023 to 2025"),("2026b-2023s","Apr–Dec, 2023 to 2026"))):
        c=f.add_subplot(g3[k]); z=od[od.cmp==p].set_index("model"); c.axhspan(-.5,.5,color="#ededeb",lw=0); c.axvline(0,color=INK2,lw=.7)
        for j,(l,m,co,mk) in enumerate(MD):
            v,l0,h0=(z.loc["Final",["dprice","dprice_lo","dprice_hi"]] if m is None else z.loc[m,["dskill","dskill_lo","dskill_hi"]]); sig=l0>0 or h0<0
            c.plot([l0,h0],[j,j],color=co,lw=2.6,alpha=.35,solid_capstyle="round"); c.scatter(v,j,s=34,marker=mk,color=co if sig else "white",edgecolor=co,lw=1.3,zorder=3); c.text(2.12,j,f"{v:.2f}".replace("-","−"),ha="right",va="center",fontsize=7,color=co,fontweight="bold" if sig else "normal")
        c.set_xlim(-.8,2.15); c.set_ylim(5.6,-.6); c.set_xticks([-.5,0,.5,1,1.5]); c.grid(axis="x",color=GRID,lw=.5); c.set_axisbelow(True); c.set_yticks(range(6),[x[0] for x in MD] if k==0 else [""]*6); c.tick_params(axis="y",length=0); c.spines["left"].set_visible(False); c.text(0,1.02,("c" if k==0 else ""),transform=c.transAxes,fontsize=9,fontweight="bold",va="bottom"); c.text(.09 if k==0 else 0,1.02,t,transform=c.transAxes,fontsize=7.8,va="bottom")
        if k==0: c.text(-.43,.46,"Relative skill",transform=c.transAxes,rotation=90,va="center",ha="center",fontsize=7,color=INK2)
        if k==1: c.set_xlabel("Contribution to the change in the log ratio of spread to national MSE")
    save(f,"fig4_composition",pd.concat([G.reset_index(names="date").assign(panel="ab"),od.assign(panel="c")]))
# ---------------------------------------------------------------- 5 区域
if go(5):
    J=RD("runs/e115/area_of_mse.csv"); J=J[J.model=="Final"].set_index("area").loc[AREAS]*1 if False else J[J.model=="Final"].set_index("area").loc[AREAS].drop(columns="model"); f=plt.figure(figsize=(16.5*CM,14.6*CM)); gs=f.add_gridspec(2,1,height_ratios=[1.55,1],hspace=.12); g1=gs[0].subgridspec(1,3,wspace=.0)
    cm=LinearSegmentedColormap.from_list("dv",["#2f6f8f","#a8c9d4","#f5f3ef","#f2b48d","#d9622b","#8e2f10"]); nm=TwoSlopeNorm(0,-14,20); cm=LinearSegmentedColormap.from_list("dv",[(0,"#24607f"),(.5,"#f4f2ee"),(.75,"#ee9c6c"),(1,"#9c3410")]); S_=[]
    OF=dict(Hokkaido=(0,0),Tohoku=(0,0),Tokyo=(150e3,-40e3),Chubu=(60e3,-155e3),Hokuriku=(-40e3,125e3),Kansai=(40e3,-190e3),Chugoku=(-70e3,120e3),Shikoku=(0,-150e3),Kyushu=(10e3,-10e3)); import matplotlib.patheffects as pe
    for k,(p,b_,t) in enumerate((("2026a","2023w","Dec–Mar, 2023 to 2026"),("2025","2023","Full year, 2023 to 2025"),("2026b","2023s","Apr–Dec, 2023 to 2026"))):
        a=f.add_subplot(g1[k]); v=100*(J[p]-J[b_]).values; jmap(a,v,cm,nm); tag(a,"abc"[k],t,x=.0,y=.97)
        for i,n_ in enumerate(AREAS): a.text(*(CP[i]+OF[n_]),f"{v[i]:+.0f}".replace("-","−").replace("+0","0").replace("−0","0"),fontsize=8.5,fontweight="bold",ha="center",va="center",color=INK,path_effects=[pe.withStroke(linewidth=2.2,foreground="white")])
        a.text(.03,.86,f"Sum {v.sum():+.0f} points",transform=a.transAxes,fontsize=7.5,color=INK2); S_.append(pd.DataFrame(dict(comparison=t,area=AREAS,points=v)))
    cx=f.add_axes([.44,.485,.16,.009]); cb=f.colorbar(plt.cm.ScalarMappable(nm,cm),cax=cx,orientation="horizontal",ticks=[-14,0,20]); cb.outline.set_visible(False); cx.tick_params(length=0,labelsize=6.5); cx.set_title("Contribution to the change in the spread share (points)",fontsize=6.5,loc="center",pad=3)
    P=M["Final"]; e=P-Y; s=e-e.mean(1,keepdims=True); X=pd.DataFrame((s**2).mean(2),index=DT,columns=AREAS).resample("MS").mean(); a=f.add_subplot(gs[1]); from matplotlib.colors import LogNorm
    ed=list(X.index)+[X.index[-1]+pd.offsets.MonthBegin(1)]; im=a.pcolormesh(ed,np.arange(10),X.T.values,cmap=LinearSegmentedColormap.from_list("sq",["#faf6ee","#f7d3ae","#ee9c6c","#cf5a35","#8a2a3a","#3a1247"]),norm=LogNorm(.5,50),edgecolor="white",lw=.5); a.invert_yaxis(); a.set_yticks(np.arange(9)+.5,AREAS); a.tick_params(length=0); [z.set_visible(False) for z in a.spines.values()]; a.axvline(BRK,color=INK,lw=.9,ls=(0,(3,2))); a.xaxis.set_major_locator(md.MonthLocator(bymonth=(1,7))); a.xaxis.set_major_formatter(md.DateFormatter("%b %Y")); tag(a,"d","Mean squared spread error of the full pipeline, by area and month")
    cb=f.colorbar(im,ax=a,pad=.015,fraction=.02,ticks=[.5,1,2,5,10,20,50],extend="both"); cb.ax.set_yticklabels(["0.5","1","2","5","10","20","50"]); cb.ax.minorticks_off(); cb.outline.set_visible(False); cb.set_label("(JPY/kWh)²"); print("range",X.values.min(),X.values.max()); save(f,"fig5_areas",pd.concat(S_+[X.reset_index(names="month")]))
# ---------------------------------------------------------------- 6 市场状态
if go(6):
    P=M["Final"]; e=P-Y; lv=e.mean(1); s=e-lv[:,None]; z=np.load("data/curve_feats_yt1x5f.npz"); C=list(z["cols"]); tw=np.nanmean((z["F"][...,C.index("tup2")]+z["F"][...,C.index("tdn2")])[T],1); Y1=B.AP[T-1]; zc=np.minimum(nz(Y1),5); qq=pd.qcut(pd.Series(tw.ravel()).rank(method="first"),5,labels=False).values.reshape(tw.shape); med=[np.nanmedian(tw[qq==i]) for i in range(5)]; rg=np.random.default_rng(6); nd=len(DT); st=rg.integers(0,nd,(500,int(np.ceil(nd/14)))); BI=((st[:,:,None]+np.arange(14))%nd).reshape(500,-1)[:,:nd]
    f,ax=plt.subplots(1,2,figsize=(16.5*CM,7.6*CM),sharey=True,gridspec_kw=dict(wspace=.16)); R_=[]
    for a,A,nm_,fn,l in((ax[0],np.abs(lv),"National error","level","a"),(ax[1],np.abs(s).mean(1),"Spread error","shape","b")):
        chk=RD(f"runs/e110/grid_{fn}.csv").iloc[:,1:].values
        for k in range(1,6):
            v=[]; l_=[]; h_=[]
            for i in range(5):
                m=(qq==i)&(zc==k); sm_=np.where(m,A,0).sum(1); c_=m.sum(1); v.append(sm_.sum()/c_.sum()); bt=sm_[BI].sum(1)/c_[BI].sum(1); l_.append(np.percentile(bt,2.5)); h_.append(np.percentile(bt,97.5))
            assert np.allclose(v,chk[:,k-1]); co=["#d9b36c","#ec8f5c","#cc4b55","#8a2a63","#3a1247"][k-1]; a.fill_between(range(5),l_,h_,color=co,alpha=.16,lw=0); a.plot(range(5),v,color=co,lw=1.7,marker="o",ms=4.5,mec="white",mew=.7)
            R_+= [dict(panel=nm_,zones=k,quintile=i+1,steepness_median=med[i],mae=v[i],lo=l_[i],hi=h_[i]) for i in range(5)]
            if l=="b": a.text(4.13,v[-1],str(k) if k<5 else "5 or more",color=co,fontweight="bold",va="center",fontsize=8)
        a.set_xticks(range(5),[f"{x}\n{m:.1f}" for x,m in zip(["Flattest","2nd","3rd","4th","Steepest"],med)]); a.set_xlim(-.25,4.25); a.set_ylim(0,3.1); a.grid(axis="y",color=GRID,lw=.5); a.set_axisbelow(True); tag(a,l,nm_)
    ax[0].set_ylabel("MAE (JPY/kWh)"); ax[1].text(4.13,3.08,"Price zones\non D−1",fontsize=7,color=INK2,va="bottom"); f.supxlabel("Steepness of the bid curves: quintile, and its median price response to ±2 GW (JPY/kWh)",fontsize=7.5,y=-.05); save(f,"fig6_conditions",pd.DataFrame(R_))
# ---------------------------------------------------------------- 7 送电权
if go(7):
    r=RD("runs/e115/rights_weeks.csv"); r.week=pd.to_datetime(r.week); o=list(dict.fromkeys(r.right)); f,ax=plt.subplots(3,3,figsize=(16.5*CM,11.4*CM),sharex=True,sharey=True,gridspec_kw=dict(wspace=.06,hspace=.3)); LIM=(-5,10)
    for a,k in zip(ax.ravel(),o):
        z=r[r.right==k]; x=z.week-pd.Timedelta(days=3); a.fill_between(x,0,z.pay.clip(lower=0),color=SPR,alpha=.75,lw=0,step="mid"); a.fill_between(x,0,z.pay.clip(upper=0),color=NAT,alpha=.6,lw=0,step="mid"); a.plot(x,z.rule,color=INK,lw=1.1,drawstyle="steps-mid"); a.axhline(0,color=INK2,lw=.5); a.axvline(BRK,color=INK,lw=.7,ls=(0,(3,2))); a.set_ylim(*LIM); a.set_xlim(DT[0],DT[-1]); a.set_yticks([-5,0,5,10]); a.grid(axis="y",color=GRID,lw=.5); a.set_axisbelow(True); a.set_title(k.replace("→"," → "),fontsize=7.6,fontweight="bold",loc="left",pad=3)
        u=z[z.week>="2026-04-04"]; a.text(.985,1.04,f"{u.pay.mean():.1f} vs {u['rule'].mean():.1f}".replace("-","−"),transform=a.transAxes,ha="right",va="bottom",fontsize=7,color=INK2); a.xaxis.set_major_locator(md.YearLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%Y"))
        if (z.pay>LIM[1]).any() or (z.pay<LIM[0]).any(): print("clip",k,round(z.pay.min(),1),round(z.pay.max(),1),((z.pay>LIM[1])|(z.pay<LIM[0])).sum())
    f.supylabel("JPY/kWh",fontsize=7.5,x=.065); f.legend([Patch(fc=SPR,alpha=.75),Patch(fc=NAT,alpha=.6),Line2D([],[],color=INK,lw=1.1)],["Payout of the week, positive","Payout, negative","Spread implied by the exchange's formula at the auction"],ncol=3,loc="lower center",bbox_to_anchor=(.5,-.015)); save(f,"fig7_rights",r[["week","right","pay","rule","offer"]])
