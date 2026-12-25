import pandas as pd, sys, os
pd.set_option('display.width',220)
D=sys.argv[1]
ev=pd.read_csv(os.path.join(D,'outage_events.csv.gz'),parse_dates=['start_dt','published_est_jst','last_updated_jst','expected_end_date','effective_end_date'])
d=pd.read_csv(os.path.join(D,'outage_daily.csv.gz'),parse_dates=['date'])
k=pd.read_csv(os.path.join(D,'outage_known_daily.csv.gz'),parse_dates=['date'])
print('events by category/class:'); print(ev.groupby(['outage_class_jp','category']).size())
print('fuel counts', ev.fuel.value_counts().to_dict())
print('flags: bad_start',ev.flag_bad_start.sum(),'open_ended',ev.open_ended.sum(),'longterm',ev.longterm.sum(),'revised',ev.revised_after_publication.mean().round(3), 'not in unit list', (~ev.unit_in_current_unit_list).sum())
print('first derate record start', ev[ev.is_derate].start_dt.min(), ' derates/yr', ev[ev.is_derate].start_dt.dt.year.value_counts().sort_index().to_dict())
for dt in ['2016-08-01','2018-01-15','2021-01-12','2022-03-22','2024-08-01','2026-12-06']:
    x=d[d.date==dt].groupby('fuel')[['planned_MW','unplanned_MW','longterm_MW']].sum().round(0)
    xk=k[k.date==dt].groupby('fuel')[['planned_MW','unplanned_MW']].sum().round(0).add_prefix('known_')
    print('\n==',dt); print(pd.concat([x,xk],axis=1).to_string())
d['tot']=d.planned_MW+d.unplanned_MW; k['tot']=k.planned_MW+k.unplanned_MW
h=d[(d.date>='2016-04-01')&(d.date<='2026-11-30')]
print('\nper-area mean daily total MW (2016-04..2026-11), by fuel'); print(h.pivot_table(index='area',columns='fuel',values='tot',aggfunc='mean').round(0).to_string())
print('\nper-area mean unplanned MW'); print(h.groupby(['area','date']).unplanned_MW.sum().groupby('area').mean().round(0).to_string())
print('\nnuclear total unavailable by year (mean GW) all vs known vs longterm')
y=d[d.fuel=='nuclear'].groupby('date')[['tot','longterm_MW']].sum(); yk=k[k.fuel=='nuclear'].groupby('date').tot.sum()
print(pd.concat([y.groupby(y.index.year).mean()/1000, (yk.groupby(yk.index.year).mean()/1000).rename('known')],axis=1).round(1).to_string())
print('\nall-fuel ratio known/all by year')
a=d.groupby('date').tot.sum(); b=k.groupby('date').tot.sum(); r=(b/a)
print(r.groupby(r.index.year).mean().round(3).to_dict())
au=d.groupby('date').unplanned_MW.sum(); bu=k.groupby('date').unplanned_MW.sum(); print('unplanned known/all', (bu.groupby(bu.index.year).sum()/au.groupby(au.index.year).sum()).round(3).to_dict())
print('revised_after_cutoff share of known MW', (k.revised_after_cutoff_MW.sum()/k.tot.sum()).round(3))
# lead times
e=ev[~ev.flag_bad_start & (ev.published_est_jst>='2016-05-01')].copy()
e['grp']=e.outage_class_jp+'/'+e.category
print('\nlead days (start - est. first publication) quantiles')
print(e.groupby('grp').lead_days_est.describe(percentiles=[.1,.25,.5,.75,.9]).round(1).to_string())
print('share published >=1 day before start (planned stops)', (e[e.outage_class_jp=='計画停止'].lead_days_est>1).mean().round(3))
# tightness of publication estimate
s=ev.sort_values('record_id'); g=s.published_est_jst.diff().dt.total_seconds()/3600
print('gap between consecutive est. publication times (h):', g.describe(percentiles=[.5,.9,.99]).round(2).to_dict())
print('share where est pub == last_updated (never revised):', (~ev.revised_after_publication).mean().round(3))
print('record_id range', ev.record_id.min(), ev.record_id.max(), 'missing ids', ev.record_id.max()-ev.record_id.min()+1-len(ev))
