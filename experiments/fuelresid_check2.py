exec(open('ana.py').read().split("periods=")[0])
sub=day.index[day.v27.notna()]
for x in ['JKM_14','TTF_14','JKM_7']:
    d=day.loc[sub,['e_v27',x]].dropna()
    m=sm.OLS(d.e_v27,sm.add_constant(d[x])).fit(cov_type='HAC',cov_kwds={'maxlags':20})
    print(x,'HAC20 t=%.2f'%m.tvalues[x])
print(day.loc[sub,['JKM_14','TTF_14']].describe().round(3))
# pseudo-OOS: beta fitted on P3 residuals of all days before d-1 (expanding, from 2021-12), applied to v2.7 (shrunk x0.5 and x1)
rr=r[r.v27.notna()].copy()
for x in ['JKM_14','TTF_14']:
    bet={}
    for dd in sub:
        h=day[day.index<dd-pd.Timedelta(days=1)][['e_p3',x]].dropna()
        bet[dd]=np.polyfit(h[x],h.e_p3,1)[0]
    for sh in (0.5,1.0):
        adj=pd.Series({dd:np.exp(sh*bet[dd]*day.loc[dd,x]) for dd in sub})
        p=rr.v27*rr.d.map(adj)
        print(x,'shrink',sh,'MAE base %.4f -> %.4f'%((rr.y-rr.v27).abs().mean(),(rr.y-p).abs().mean()))
# same but beta from v2.7-year itself expanding (min 60 days)
