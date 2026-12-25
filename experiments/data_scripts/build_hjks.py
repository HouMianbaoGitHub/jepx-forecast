"""Build HJKS outage event table and daily panels.

Inputs  (hjks/raw): outages_ajax_*.json (full dump of /hjks/outages_ajax), unit_list_ajax.json
Outputs (hjks):     outage_events.csv.gz, outage_daily.csv.gz, outage_known_daily.csv.gz
Usage: python -I build_hjks.py <hjks_dir>
"""
import sys, json, glob, os
import numpy as np
import pandas as pd

D = sys.argv[1]
RAW = os.path.join(D, 'raw')
PANEL_START = pd.Timestamp('2016-04-01')
PANEL_END = max(pd.Timestamp('2026-12-31'), pd.Timestamp.now().normalize() + pd.Timedelta(days=366))
# download time (JST): HJKS_CUTOFF='YYYY-MM-DD HH:MM', else the time the first raw file was written (our build: 2026-12-06 17:06)
DATA_CUTOFF = pd.Timestamp(os.environ['HJKS_CUTOFF']) if os.environ.get('HJKS_CUTOFF') else \
    pd.Timestamp(os.path.getmtime(os.path.join(RAW, 'outages_ajax_0.json')), unit='s').tz_localize('UTC').tz_convert('Asia/Tokyo').tz_localize(None).floor('min')

AREA = {'北海道': 'Hokkaido', '東北': 'Tohoku', '東京': 'Tokyo', '中部': 'Chubu', '北陸': 'Hokuriku',
        '関西': 'Kansai', '中国': 'Chugoku', '四国': 'Shikoku', '九州': 'Kyushu', '沖縄': 'Okinawa'}
FUEL = {'原子力': 'nuclear', '火力（石炭）': 'coal', '火力（ガス）': 'lng', '火力（石油）': 'oil',
        '水力': 'hydro'}  # 地熱/風力/太陽光/その他/blank -> other

recs = []
for f in sorted(glob.glob(os.path.join(RAW, 'outages_ajax_*.json'))):
    js = json.load(open(f, encoding='utf-8'))
    recs += js['records']
ev = pd.DataFrame(recs)
assert ev['id'].is_unique and len(ev) == js['total'], (len(ev), js['total'])

units = pd.DataFrame(json.load(open(os.path.join(RAW, 'unit_list_ajax.json'), encoding='utf-8'))['records'])
plant_fmt = units.dropna(subset=['format']).groupby('plantcd')['format'].agg(lambda s: s.mode().iat[0])

num = lambda s: pd.to_numeric(s.astype(str).str.replace(',', '').str.strip(), errors='coerce')
out = pd.DataFrame({
    'record_id': ev['id'].astype(int),
    'area_jp': ev['area'],
    'area': ev['area'].map(AREA),
    'company': ev['company'],
    'plant_code': ev['plantcd'],
    'plant_name': ev['name'],
    'unit_code': ev['unitcd'],
    'unit_name': ev['unitname'],
    'gen_type_jp': ev['format'],
    'installed_kW': num(ev['maxcapacity']),
    'outage_class_jp': ev['maintemode'],        # 停止区分: 計画停止 / 計画外停止 / 出力低下
    'outage_type_jp': ev['assortment'],         # 種別
    'reduction_kW_reported': num(ev.get('downcapacity')),
    'start_dt': pd.to_datetime(ev['startdt'], errors='coerce'),
    'start_raw': ev['startdt'],
    'restoration_outlook_jp': ev['outlook'],    # 復旧見通し あり/なし
    'expected_end_date': pd.to_datetime(ev['restartschdt'], errors='coerce'),
    'expected_end_raw': ev['restartschdt'],
    'cause_jp': ev['factor'].fillna('').str.replace('\r\n', ' / ').str.replace('\n', ' / '),
    'last_updated_jst': pd.to_datetime(ev['upddt']),
})
# fuel (fill blank 発電形式 from unit list by plant code)
gt = out['gen_type_jp'].fillna(out['plant_code'].map(plant_fmt))
out['gen_type_filled_from_unitlist'] = out['gen_type_jp'].isna() & gt.notna()
out['fuel'] = gt.map(FUEL).fillna('other')

# reduction MW: derates use 低下量; full stops use installed capacity
is_derate = out['outage_class_jp'].eq('出力低下')
red = np.where(is_derate, out['reduction_kW_reported'], out['installed_kW'])
red = pd.Series(red, index=out.index)
red = red.where(red.notna() & (red > 0), out['installed_kW'])          # derate w/o amount -> full unit
red = np.minimum(red, out['installed_kW'].where(out['installed_kW'] > 0, red))  # cap at unit size
out['reduction_MW'] = red / 1000.0
out['is_derate'] = is_derate

# planned / unplanned
unpl = out['outage_class_jp'].eq('計画外停止') | (is_derate & out['outage_type_jp'].eq('低下・設備故障'))
out['category'] = np.where(unpl, 'unplanned', 'planned')

# ---- estimated first publication time ------------------------------------
# record_id is a creation-order serial (sequential DB key, not reassigned on edits).
# Creation time of record i <= last_updated of every record created later (k >= i), so the
# running suffix-minimum of last_updated over ids is an upper bound on first publication.
o = out.sort_values('record_id')
o['published_est_jst'] = o['last_updated_jst'][::-1].cummin()[::-1]
out = o.sort_index()
out['revised_after_publication'] = out['last_updated_jst'] > out['published_est_jst']

# ---- validity / effective interval ---------------------------------------
bad_start = out['start_dt'].isna() | (out['start_dt'] > pd.Timestamp('2035-01-01'))
out['flag_bad_start'] = bad_start
eed = out['expected_end_date']
open_end = eed.isna() | (eed > pd.Timestamp('2035-01-01'))
out['open_ended'] = open_end
out['start_date'] = out['start_dt'].dt.normalize()
# effective end date (inclusive) for the panel
end = eed.where(~open_end)
end = end.where(end >= out['start_date'], out['start_date'])  # end before start -> single day
# open-ended: run until the next outage record of the same unit starts (day before), else panel end
key = out['plant_code'].astype(str) + '|' + out['unit_code'].astype(str)
out['unit_key'] = key
ok = out[~bad_start].sort_values(['unit_key', 'start_dt', 'record_id'])
nxt = ok.groupby('unit_key')['start_date'].shift(-1)
nxt = nxt.where(nxt > ok['start_date'])
open_cut = (nxt - pd.Timedelta(days=1)).reindex(out.index)
end = end.where(~open_end, open_cut.fillna(PANEL_END))
out['effective_end_date'] = end
out['duration_days'] = (out['effective_end_date'] - out['start_date']).dt.days + 1
out['longterm'] = open_end | out['outage_type_jp'].eq('停止・長期計画停止') | \
    ((eed - out['start_date']).dt.days > 365)
unit_listed = set(units['plantcd'].astype(str) + '|' + units['unitname'].astype(str))
out['unit_in_current_unit_list'] = (out['plant_code'].astype(str) + '|' + out['unit_name'].astype(str)).isin(unit_listed)
out['lead_days_est'] = (out['start_dt'] - out['published_est_jst']).dt.total_seconds() / 86400

cols = ['record_id', 'area', 'area_jp', 'company', 'plant_code', 'plant_name', 'unit_code', 'unit_name',
        'unit_key', 'gen_type_jp', 'gen_type_filled_from_unitlist', 'fuel', 'installed_kW',
        'outage_class_jp', 'outage_type_jp', 'category', 'is_derate', 'reduction_kW_reported', 'reduction_MW',
        'start_raw', 'start_dt', 'start_date', 'restoration_outlook_jp', 'expected_end_raw', 'expected_end_date',
        'open_ended', 'effective_end_date', 'duration_days', 'longterm', 'flag_bad_start',
        'unit_in_current_unit_list', 'cause_jp', 'last_updated_jst', 'published_est_jst',
        'revised_after_publication', 'lead_days_est']
out = out[cols].sort_values(['start_dt', 'record_id'])
out.to_csv(os.path.join(D, 'outage_events.csv.gz'), index=False, encoding='utf-8')

# ---- daily expansion ------------------------------------------------------
use = out[~out['flag_bad_start'] & out['area'].ne('Okinawa') & out['area'].notna()].copy()
use['s'] = use['start_date'].clip(lower=PANEL_START)
use['e'] = use['effective_end_date'].clip(upper=PANEL_END)
use = use[use['e'] >= use['s']]
n = ((use['e'] - use['s']).dt.days + 1).astype(int)
rep = use.loc[use.index.repeat(n), ['record_id', 'unit_key', 'area', 'fuel', 'category', 'reduction_MW',
                                    'published_est_jst', 'last_updated_jst', 'longterm', 's']]
rep['date'] = rep['s'] + pd.to_timedelta(rep.groupby(level=0).cumcount(), unit='D')
rep = rep.drop(columns='s').reset_index(drop=True)
rep['cutoff'] = rep['date'] - pd.Timedelta(days=1) + pd.Timedelta(hours=10)
print('unit-day rows before de-overlap:', len(rep))


def collapse(r):
    """Per unit-day keep the single largest reduction (overlapping records of one unit are not summed);
    ties -> unplanned first."""
    r = r.assign(_u=(r['category'] == 'unplanned').astype(int))
    r = r.sort_values(['unit_key', 'date', 'reduction_MW', '_u'], ascending=[True, True, False, False])
    return r.drop_duplicates(['unit_key', 'date'])


def panel(r, extra=None):
    r = collapse(r)
    r['planned_MW'] = np.where(r['category'] == 'planned', r['reduction_MW'], 0.0)
    r['unplanned_MW'] = np.where(r['category'] == 'unplanned', r['reduction_MW'], 0.0)
    r['longterm_MW'] = np.where(r['longterm'], r['reduction_MW'], 0.0)
    agg = {'planned_MW': 'sum', 'unplanned_MW': 'sum', 'longterm_MW': 'sum'}
    if extra:
        r[extra] = np.where(r['last_updated_jst'] > r['cutoff'], r['reduction_MW'], 0.0)
        agg[extra] = 'sum'
    p = r.groupby(['date', 'area', 'fuel'], as_index=False).agg(agg)
    # complete grid
    areas = ['Hokkaido', 'Tohoku', 'Tokyo', 'Chubu', 'Hokuriku', 'Kansai', 'Chugoku', 'Shikoku', 'Kyushu']
    fuels = ['nuclear', 'coal', 'lng', 'oil', 'hydro', 'other']
    grid = pd.MultiIndex.from_product([pd.date_range(PANEL_START, PANEL_END), areas, fuels],
                                      names=['date', 'area', 'fuel']).to_frame(index=False)
    p = grid.merge(p, how='left', on=['date', 'area', 'fuel']).fillna(0.0)
    for c in p.columns[3:]:
        p[c] = p[c].round(3)
    p['date'] = p['date'].dt.strftime('%Y-%m-%d')
    return p


daily = panel(rep)
daily.to_csv(os.path.join(D, 'outage_daily.csv.gz'), index=False)
known = panel(rep[rep['published_est_jst'] <= rep['cutoff']], extra='revised_after_cutoff_MW')
known.to_csv(os.path.join(D, 'outage_known_daily.csv.gz'), index=False)
print('events', len(out), 'daily', len(daily), 'known', len(known))
