# -*- coding: utf-8 -*-
"""生成 JCM 稿正文与 SI 的全部表（直接读 runs/，不手抄）→ paper/jcm/tables/*.md。E113_DIR 可换成临时目录。"""
import pandas as pd, numpy as np, os
X=os.environ.get("E113_DIR","e113"); O="../../paper/jcm/tables"; os.makedirs(O,exist_ok=True)
Z_=os.environ.get("E114_DIR","e114")
def R(f,**k): return pd.read_csv(f"runs/{f.replace('e113/',X+'/').replace("e114/",Z_+"/").replace("e115/",os.environ.get("E115_DIR","e115")+"/")}.csv",encoding="utf-8-sig",dtype={"period":str,"year":str},**k)
for f in os.listdir(O): os.remove(f"{O}/{f}")
NM={"Naive D-1":"Naive, day before","Naive D-7":"Naive, week before","LEAR":"LEAR","LEAR-S":"LEAR, two parts","LSTM":"LSTM","GRU":"GRU","Transformer":"Transformer ensemble","Final":"Full pipeline"}
Y=["2023","2024","2025","2026"]; P5=["2023","2024","2025","2026a","2026b"]; H5=["2023","2024","2025","Dec–Mar 2026","Apr–Dec 2026"]
def md(h,rows,fn):
    open(f"{O}/{fn}.md","w",encoding="utf-8").write("| "+" | ".join(h)+" |\n|"+"|".join([":--"]+["--:"]*(len(h)-1))+"|\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in rows)+"\n")
st=lambda p:"***" if p<.001 else "**" if p<.01 else "*" if p<.05 else ""
m=lambda x,d=2:"" if pd.isna(x) else f"{x:.{d}f}".replace("-","−")
pv=lambda p:"<0.001" if p<.001 else m(p,3)
ci=lambda a,b,d=2:f"[{m(a,d)}, {m(b,d)}]"
blank=lambda t,n:[f"*{t}*"]+[""]*(n-1)
# 表 1
a=R("e113/accuracy").set_index("model"); sk=R("e113/skill"); g=sk[sk.period=="all"].set_index("model")
md(["Model","2023","2024","2025","2026","All","RMSE","rMAE","DM","National","Spread"],[[NM[k],*[m(a.loc[k,c]) for c in Y+["all","rmse","rmae"]],"" if k=="Final" else m(a.loc[k,"dm"],1),*(["",""] if k=="Naive D-1" else [m(100*g.loc[k,c],0) for c in("nat","spr")])] for k in NM],"accuracy")
# 表 2
d=R("e113/decomp").set_index(["model","period"]); s=R("e114/share_season").set_index("model"); G=R("e114/parts_season").set_index(["model","period"]); n=11
col=["2023","2024","2025","2026",None,"2023w","2026a",None,"2023s","2026b",None]
def row(t,f,c=None): return [t,*["" if x is None and c is None else c[sum(y is None for y in col[:q])] if x is None else f(x) for q,x in enumerate(col)]]
F=lambda c,d_:(lambda p:m(G.loc[("Final",p),c],d_))
rows=[blank("Full pipeline",n+1)]+[row(t,F(c,d_)) for c,t,d_ in(("nat_mae","National MAE",2),("spr_mae","Spread MAE",2),("nat_mse","National part of MSE",1),("spr_mse","Spread part of MSE",1))]+[blank("Spread share of MSE",n+1)]
for k in("Final","Transformer","GRU","LSTM","LEAR","LEAR-S","Naive D-1","Naive D-7"): rows.append(row(NM[k],lambda p:m(s.loc[k,p]),[ci(s.loc[k,q+"_lo"],s.loc[k,q+"_hi"]) for q in("2026-2023","2026a-2023w","2026b-2023s")]))
md(["","2023","2024","2025","2026","Change","Dec–Mar 2023","Dec–Mar 2026","Change","Apr–Dec 2023","Apr–Dec 2026","Change"],rows,"composition")
v7=R("e113/seven"); v7=v7[v7.areas=="7 areas"].set_index("model")
md(["Forecast"]+H5+["Change to 2025","Change to Dec–Mar 2026","Change to Apr–Dec 2026"],[[NM[k],*[m(v7.loc[k,p]) for p in P5],*[ci(v7.loc[k,f"d{p}_lo"],v7.loc[k,f"d{p}_hi"]) for p in("2025","2026a","2026b")]] for k in NM],"seven")
# 表 3
o=R("e114/odds3"); o["cmp"]=o.period+"-"+o.base.astype(str); o=o.set_index(["model","bench","cmp"]); o7=R("e114/odds7"); o7["cmp"]=o7.period+"-"+o7.base.astype(str); o7=o7.set_index(["model","cmp"])
C3=["2026a-2023w","2025s-2023s","2026b-2023s"]; c_=lambda r,x:m(r[x])+" "+ci(r[x+"_lo"],r[x+"_hi"]); MM=("Final","Transformer","GRU","LSTM","LEAR","LEAR-S")
rows=[["Price changes, all nine areas",*[c_(o.loc[("Final","D-1",p)],"dprice") for p in C3]],blank("Change in relative skill, all nine areas",4)]+[[NM[k],*[c_(o.loc[(k,"D-1",p)],"dskill") for p in C3]] for k in MM]
rows+=[blank("Relative skill of the full pipeline, other benchmarks",4)]+[[t,*[c_(o.loc[("Final",b,p)],"dskill") for p in C3]] for b,t in(("D-7","Week-before naive"),("Lago","Weekly naive of Lago et al."))]
rows+=[blank("Without Hokkaido and Shikoku",4),["Price changes",*[c_(o7.loc[("Final",p)],"dprice") for p in C3]]]+[[NM[k]+", relative skill",*[c_(o7.loc[(k,p)],"dskill") for p in C3]] for k in("Final","Transformer")]
md(["","Dec–Mar, 2023 to 2026","Apr–Dec, 2023 to 2025","Apr–Dec, 2023 to 2026"],rows,"odds")
CA=["2025-2023","2026-2023","2026a-2023w","2025s-2023s","2026b-2023s"]; rows=[]
for b,t in(("D-1","Day-before naive"),("D-7","Week-before naive"),("Lago","Weekly naive of Lago et al.")): rows+=[blank("Benchmark: "+t,6),["Price changes",*[c_(o.loc[("Final",b,p)],"dprice") for p in CA]]]+[[NM[k],*[c_(o.loc[(k,b,p)],"dskill") for p in CA]] for k in MM]
md(["","Full year, 2023 to 2025","Full year, 2023 to 2026","Dec–Mar, 2023 to 2026","Apr–Dec, 2023 to 2025","Apr–Dec, 2023 to 2026"],rows,"odds_bench")
rows=[blank("Price changes",5)]; 
rows=[["Price changes",*[c_(o7.loc[("Final",p)],"dprice") for p in C3]]]+[[NM[k],*[c_(o7.loc[(k,p)],"dskill") for p in C3]] for k in MM]; md(["","Dec–Mar, 2023 to 2026","Apr–Dec, 2023 to 2025","Apr–Dec, 2023 to 2026"],rows,"odds7")
q=R("e114/pairs"); md(["Areas left out","2023 to 2025","2023 to Dec–Mar 2026","2023 to Apr–Dec 2026"],[[r["drop"].replace("+"," and "),*[c_(r,"d"+p) for p in("2025","2026a","2026b")]] for _,r in q.iterrows()],"pairs")
# 历史
h=R("e113/history").set_index("year"); md(["Year","Mean price","National part","Spread part","Spread share","95% interval","Price zones","One price (%)","Deviation"],[[y,m(r.price,1),m(r.nat,1),m(r.spr,1),m(r.share),ci(r.lo,r.hi),m(r.zones),m(100*r.one,0),m(r.dev)] for y,r in h.iterrows()],"history")
# 明细
rows=[]
for k in NM:
    for i,p in enumerate(P5): r=d.loc[(k,p)]; rows.append([NM[k] if i==0 else "",H5[i],*[m(r[c]) for c in("MAE","MSE","nat_mae","spr_mae","share","ew","ine","inw")]])
md(["Model","Period","MAE","MSE","National MAE","Spread MAE","Spread share","East–West","Within East","Within West"],rows,"decomp")
# 驱动
D=R("e113/drivers").set_index(["model","sample","target","spec"]); V=(("steep","Curve steepness, $S_d$"),("zones","Price zones on D−1, $N_{d-1}$"),("disp","Price dispersion on D−1, $V_{d-1}$"),("pf","Forecast price, $\\hat P_d$"),("lagy","Same error on D−2"))
def dr(cols,dd=2):
    rows=[]
    for c,t in V:
        x=[D.loc[k] for k in cols]
        if all(pd.isna(r.get("b_"+c)) for r in x): continue
        rows+=[[t,*["" if pd.isna(r["b_"+c]) else m(r["b_"+c],dd)+st(r["p_"+c]) for r in x]],["",*["" if pd.isna(r["se_"+c]) else f"({m(r['se_'+c],dd)})" for r in x]]]
    return rows+[["R²",*[m(D.loc[k,"r2"]) for k in cols]],["Days",*[str(int(D.loc[k,"n"])) for k in cols]]]
md(["","National error, all days","Spread error, all days","National error, to March 2026","Spread error, to March 2026"],dr([("Final",s_,t,"disp") for s_ in("all","pre") for t in("national","spread")],3),"drivers")
md(["","National, (1)","Spread, (1)","National, (2)","Spread, (2)","Log national, (3)","Log spread, (3)"],dr([("Final","all","national","base"),("Final","all","spread","base"),("Final","all","national","lag"),("Final","all","spread","lag"),("Final","all","log national","disp"),("Final","all","log spread","disp")]),"drivers_spec")
md(["","Pipeline, national, Apr–Dec 2026","Pipeline, spread, Apr–Dec 2026","Naive, national, all","Naive, spread, all","Naive, national, to Mar 2026","Naive, spread, to Mar 2026"],dr([("Final","post","national","disp"),("Final","post","spread","disp"),("Naive D-1","all","national","disp"),("Naive D-1","all","spread","disp"),("Naive D-1","pre","national","disp"),("Naive D-1","pre","spread","disp")]),"drivers_sub")
# 信息块
b=R("e113/blocks"); md(["Block","Test days from","Error","Without","With","Change (%)","95% interval","p","p (Holm)"],[[r.block if r.target=="national" else "",{"2024-04-01":"1 Apr 2024","2024-12-06":"6 Dec 2024","2022-12-06":"6 Dec 2022"}[r.start] if r.target=="national" else "",r.target.capitalize(),m(r.base,3),m(r.withb,3),m(r.pct),ci(r.lo,r.hi),pv(r.p),pv(r.p_holm)] for r in b.itertuples()],"blocks")
# 价差
S=R("e114/spreads2").set_index(["pair","period"]); PR=list(dict.fromkeys(R("e114/spreads2").pair))
def mk(r,v,c,q): h=r[f"h_{q}_{c}_none"]; return "" if pd.isna(r[v]) else m(r[v])+("" if pd.isna(h) or h>=.05 else "*" if r[f"z_{q}_{c}_none"]>0 else "†")
A1=[("none",None),("naive",None),("pipe","pipe"),("thr","thr")]
def cells(r,q,cs): return [mk(r,("rmse_" if q=="q" else "")+v,c,q) if c else m(r[("rmse_" if q=="q" else "")+v]) for v,c in cs]
A2=A1[:3]+[("sw","sw")]
md(["Spread"]+[f"{y} {c}" for y in("2023","2026") for c in("none","D−1","pipeline","switch")],[[p,*sum([cells(S.loc[(p,y)],"a",A2) for y in("2023","2026")],[])] for p in PR],"spreads")
md(["Spread"]+[f"{y} {c}" for y in("2024","2025") for c in("split","none","D−1","pipeline","switch","threshold")],[[p,*sum([[m(100*S.loc[(p,y),"split"],0),*cells(S.loc[(p,y)],"a",A2+[A1[3]])] for y in("2024","2025")],[])] for p in PR],"spreads_a")
md(["Spread"]+[f"{y} {c}" for y in Y for c in("none","pipeline","switch")],[[p,*sum([cells(S.loc[(p,y)],"q",[A2[0],A2[2],A2[3]]) for y in Y],[])] for p in PR],"spreads_rmse")
md(["Spread"]+[f"{t} {y}" for t in("Threshold,","Kept (%),") for y in Y[1:]]+["MAE, 2026","RMSE, 2024","RMSE, 2025","RMSE, 2026"],[[p,*[m(S.loc[(p,y),"tau"],1) for y in Y[1:]],*[m(100*S.loc[(p,y),"kept"],0) for y in Y[1:]],*cells(S.loc[(p,"2026")],"a",[A1[3]]),*[cells(S.loc[(p,y)],"q",[A1[3]])[0] for y in Y[1:]]] for p in PR],"spreads_rule")
if os.path.exists(f"runs/{Z_}/d1weather.csv"):
    q=R("e114/d1weather"); L5={"2023":"2023","2024":"2024","2025":"2025","2026":"2026","all":"All"}; md(["Model","Year","MAE, actual","MAE, forecast","Change (%)","National, change (%)","Spread, change (%)","Spread share, actual","Spread share, forecast"],[[r.model if r.period=="2023" else "",L5[r.period],m(r.act_mae,3),m(r.fc_mae,3),m(r.pct,1)+st(r.p),m(r.pct_nat,1),m(r.pct_spr,1),m(r.act_share),m(r.fc_share)] for r in q.itertuples() if r.period in L5],"d1weather")
# 参照区
h=R("e113/hub"); hb=dict(Hokkaido="Tokyo",Tohoku="Tokyo"); AR=["Hokkaido","Tohoku","Chubu","Hokuriku","Chugoku","Shikoku","Kyushu"]; I=h.set_index(["freq","area","period"])
def hub(fr,ps,hs,fn): md(["Area","Reference"]+hs,[[k,hb.get(k,"Kansai"),*[m(I.loc[(fr,k,p),"r2"])+" "+ci(I.loc[(fr,k,p),"lo"],I.loc[(fr,k,p),"hi"]) for p in ps]] for k in AR],fn)
hub("weekly",["2023","2024","2025","2026b"],["2023","2024","2025","Apr–Dec 2026"],"hub_weekly"); hub("daily",P5,H5,"hub_daily")
md(["Area","Reference"]+[f"Monthly, {t}" for t in("to Mar 2026","Apr–Dec 2026")]+[f"SD ratio, weekly, {t}" for t in("2023","2025","Apr–Dec 2026")],[[k,hb.get(k,"Kansai"),m(I.loc[("monthly",k,"to Mar 2026"),"r2"]),m(I.loc[("monthly",k,"2026b"),"r2"]),*[m(I.loc[("weekly",k,p),"ratio"]) for p in("2023","2025","2026b")]] for k in AR],"hub_other")
h=R("e111/hub").set_index("area"); md(["Area","Reference"]+[f"R² {y}" for y in Y]+["Change 2023–26, 95% interval"],[[k,hb.get(k,"Kansai"),*[m(h.loc[k,"r2_"+y]) for y in Y],ci(h.loc[k,"d_lo"],h.loc[k,"d_hi"])] for k in AR],"hub_errors")
# 稳健性等
rb=R("e112/share").set_index("case"); L={"base":"Full pipeline, nine areas","MAE: zonal/(zonal+national)":"Absolute errors instead of squared","drop 5% largest-error days":"Without the 5% of days with the largest error","drop half-hours with any price>=30":"Without half-hours with a price of at least 30 JPY/kWh","weather yt1x5_dsensq_wa_d2":"Earlier pipeline, weather issued 48 h ahead","weather yt1x5_dsensq_wa":"Earlier pipeline, weather issued 24 h ahead","drop Hokkaido+Shikoku":"Without Hokkaido and Shikoku"}
w=R("e111/share").set_index("period"); rows=[[L.get(k,k.replace("drop","Without")),*[m(r[y]) for y in Y],ci(r.lo2025,r.hi2025),ci(r.lo2026,r.hi2026)] for k,r in rb.iterrows()]; rows.insert(1,["Demand-weighted",*[m(w.loc[y,"wshare"]) for y in Y],"[−0.03, 0.10]","[0.05, 0.17]"])
md(["Case"]+Y+["Change 2023–25","Change 2023–26"],rows,"robust")
v=R("e112/dispersion").set_index("year"); q=R("e109/shiftshare").set_index("pair")
md(["","2023","2024","2025","2026"],[[t,*[m(v.loc[y,c]) for y in Y]] for c,t in(("act_dev","Mean absolute deviation of area prices from the national mean"),("nat_chg","Mean absolute day-on-day change of the national mean"),("zon_Final","Spread MAE, full pipeline"),("ratio","Spread MAE / deviation of area prices"))],"dispersion")
md(["Change in spread MAE","Total","More price zones","Error at a given number of zones"],[[k.replace("->"," to ").replace("2026pre","Dec–Mar 2026"),*[m(x) for x in r]] for k,r in q.iterrows()],"shiftshare")
ls=R("e113/lear_spread"); md(["Period","National, LEAR","National, two parts","Change (%)","Spread, LEAR","Spread, two parts","Change (%)"],[["All" if p=="all" else p,*sum([[m(r.lear),m(r.lear_s),m(r.pct,1)+st(r.p)] for t in("national","spread") for r in[ls[(ls.period==p)&(ls.target==t)].iloc[0]]],[])] for p in Y+["all"]],"lear_spread")
# E115
Z5=os.environ.get("E115_DIR","e115")
w=R("e115/rights_weeks"); w["year"]=w["year"].astype(float); FN=[("zero","No spread"),("rule","Exchange formula, without the factor 1/3"),("lastyear","Same month of the previous year"),("year","Last twelve months"),("recent","Last four weeks before the auction"),("week1","Last week before delivery")]
import sys; sys.path.insert(0,"."); from dm_hac import dm_from_diff
wk=pd.to_datetime(w.week); g0=wk<"2026-04-04"; PP=[("to",g0),("post",~g0),("all",g0|~g0)]; rows=[]
def mk5(f,ls,i):
    e=ls(w[f]-w["pay"])[i]; b=ls(-w["pay"])[i]; v=e.mean(); v=v if ls is np.abs else v**.5
    if f=="zero": return m(v)
    z,pv,_=dm_from_diff((b-e).groupby(wk[i]).mean().values,12 if i.sum()>900 else 6); return m(v)+("*" if pv<.05 and z>0 else "†" if pv<.05 else "")
for f,t in FN: rows.append([t]+[mk5(f,np.abs,i) for _,i in PP]+[mk5(f,np.square,i) for _,i in PP])
md(["Predictor"]+[f"{q}, {t}" for q in("MAE","RMSE") for t in("Dec 2022–Mar 2026","Apr–Dec 2026","all weeks")],rows,"rights")
md(["Right"]+[t for _,t in FN]+["Mean payout","SD of payout"],[[k,*[m((x[f]-x["pay"]).abs().mean()) for f,_ in FN],m(x["pay"].mean()),m(x["pay"].std())] for k,x in w.groupby("right",sort=False)],"rights_dir")
w["per"]=np.where(w.test<2026,w.test.astype(str),np.where(g0,"Dec–Mar 2026","Apr–Dec 2026")); md(["Period","Mean payout","Spread implied by the formula","Offer price","Weeks with payout above offer (%)"],[[k,m(x["pay"].mean()),m(x["rule"].mean()),m(x["offer"].mean()),m(100*(x["pay"]>x["offer"]).mean(),0)] for k,x in w.groupby("per",sort=False)],"rights_offer")
q=R("e115/area_of_mse"); q5=["2023","2025","2026","2023w","2026a","2023s","2026b"]; h5=["2023","2025","2026","Dec–Mar 2023","Dec–Mar 2026","Apr–Dec 2023","Apr–Dec 2026"]
q=q[q.model=="Final"]; md(["Area"]+h5,[[r.area,*[m(100*v,1) for v in q[q.area==r.area][q5].iloc[0]]] for r in q.itertuples()]+[["All areas (spread share)",*[m(100*q[c].sum(),1) for c in q5]]],"area_parts")
q=R("e115/split_groups"); md(["On D−1","Year","Share of cases (%)","None","D−1","Pipeline","None, RMSE","D−1, RMSE","Pipeline, RMSE"],[[{"equal on D-1":"Equal prices","split on D-1":"Different prices"}[r.group] if r.period=="2023" else "",r.period,m(100*r.share,0),m(r.none),m(r.d1),m(r.fc),m(r.rnone),m(r.rd1),m(r.rfc)] for r in q.sort_values(["group","period"]).itertuples()],"split_groups")
q=R("e115/odds_lear").set_index(["model","change"]); md(["","Dec–Mar, 2023 to 2026","Apr–Dec, 2023 to 2025","Apr–Dec, 2023 to 2026"],[[t,*[m(q.loc[(k,c),"skill"])+" "+ci(q.loc[(k,c),"lo"],q.loc[(k,c),"hi"]) for c in("2026a-2023w","2025s-2023s","2026b-2023s")]] for k,t in(("LEAR composition","Composition of the errors of LEAR"),("Final","Full pipeline"),("Transformer","Transformer ensemble"),("GRU","GRU"),("LSTM","LSTM"))],"odds_lear")
if __name__=="__main__":
    for f in("accuracy","composition","odds","odds_bench","spreads","spreads_a","spreads_rule"): print(f,"\n"+open(f"{O}/{f}.md",encoding="utf-8").read())
