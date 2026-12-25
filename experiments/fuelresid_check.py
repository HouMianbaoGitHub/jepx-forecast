import json, numpy as np, pandas as pd, statsmodels.api as sm
B="f:/24_JEPX_PriceForecast/"
def load(s):
    d=json.load(open(f"{s}.json"))['chart']['result'][0]
    t=pd.to_datetime(d['timestamp'],unit='s').tz_localize('UTC').tz_convert('America/New_York').date
    return pd.Series(d['indicators']['quote'][0]['close'],index=pd.to_datetime(t)).dropna().groupby(level=0).last()
F={k:load(s) for k,s in [('JKM','JKM=F'),('TTF','TTF=F'),('HH','NG=F'),('Brent','BZ=F')]}
r=pd.read_parquet(B+"research/xp/site_models_f/rows_all_p3nsdf_site.parquet",columns=['a','slot','y','tf','d'])
A=["Hokkaido","Tohoku","Tokyo","Chubu","Hokuriku","Kansai","Chugoku","Shikoku","Kyushu"]
bd=json.load(open(B+"docs/data/backtest_daily.json",encoding='utf-8'))['days']
v27=[(pd.Timestamp(d),A.index(a),s,v) for d,x in bd.items() for a,vals in x['transformer'].items() for s,v in enumerate(vals)]
v27=pd.DataFrame(v27,columns=['d','a','slot','v27'])
r=r.merge(v27,on=['d','a','slot'],how='left')
day=r.groupby('d').agg(y=('y','mean'),tf=('tf','mean'),v27=('v27','mean'))
day['e_p3']=np.log(day.y/day.tf); day['e_v27']=np.log(day.y/day.v27)
def asof(s,dates): return s.reindex(s.index.union(dates)).ffill().reindex(dates)
for k,s in F.items():
    for lag in (1,3,7,14):
        info=day.index-pd.Timedelta(days=2)
        day[f'{k}_{lag}']=np.log(asof(s,info).values)-np.log(asof(s,info-pd.Timedelta(days=lag)).values)
def reg(e,x,sub):
    d=day.loc[sub,[e,x]].dropna()
    m=sm.OLS(d[e],sm.add_constant(d[x])).fit(cov_type='HAC',cov_kwds={'maxlags':7})
    return m.params[x],m.tvalues[x],m.rsquared,len(d)
periods={'P3 2021-12..2026-12':('e_p3',day.index),
 'P3 2022 (crisis)':('e_p3',day.index[(day.index>='2022-01-01')&(day.index<'2023-01-01')]),
 'P3 2023-2026':('e_p3',day.index[day.index>='2023-01-01']),
 'v2.7 backtest 1y':('e_v27',day.index[day.v27.notna()])}
rows=[]
for pn,(e,sub) in periods.items():
    for k in F:
        for lag in (1,3,7,14):
            b,t,r2,n=reg(e,f'{k}_{lag}',sub); rows.append((pn,k,lag,b,t,r2,n))
o=pd.DataFrame(rows,columns=['period','fuel','lag_d','beta','t_HAC','R2','n'])
pd.set_option('display.width',200); print(o.round(3).to_string(index=False))
print(day[['e_p3','e_v27']].describe().round(3))
