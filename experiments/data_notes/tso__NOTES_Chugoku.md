# Chugoku (中国電力ネットワーク) - エリア需給実績

Output: `tso/Chugoku.csv.gz` (built by `experiments/data_scripts/csk_build_tso.py`; raw files in `tso/raw/Chugoku/`).

## Sources
- FY2016-FY2023 archive page (供給区域の需給実績（過去分）): https://www.energia.co.jp/nw/service/retailer/data/area/
  - Files: `https://www.energia.co.jp/nw/service/retailer/data/area/csv/kako-{FY}.csv`, FY = 2016..2023 (one file per fiscal year, Apr-Mar).
- From FY2024 (current page 供給区域の需給実績): https://www.energia.co.jp/nw/jukyuu/eria_jukyu.html
  - The page builds the link in JS (`js/script_eriajukyu_1.js`): `https://www.energia.co.jp/nw/jukyuu/sys/eria_jukyu_{YYYYMM}_07.csv`. Files exist from 202403 to the current month (202612).

## Format / encoding
- Archive `kako-*.csv`: CP932 (Shift_JIS), hourly, 2 title rows then header `DATE,TIME,需要,原子力,火力,水力,地熱,バイオマス,太陽光(実績),太陽光(抑制量),風力(実績),風力(抑制量),揚水,連系線潮流`. TIME 0:00..23:00 = start of hour. Missing values written as U+2212 "−" ("実績がないものは「－」").
- `eria_jukyu_YYYYMM_07.csv`: CP932, 30-min, row 1 `単位[MW平均]`, header row 2 in the OCCTO common format: エリア需要, 原子力, 火力(LNG/石炭/石油/その他), 水力, 地熱, バイオマス, 太陽光発電実績, 太陽光出力制御量, 風力発電実績, 風力出力制御量, 揚水, 蓄電池, 連系線, その他, 合計. TIME 00:00..23:30 = start of period.
  - From 202410 onward (27 of 34 files) two extra columns appear: 火力出力制御量 and バイオマス出力制御量. They are not in the target schema and were dropped (火力出力制御量 non-zero in 5,264 half-hours, max 1,166 MW; バイオマス出力制御量 non-zero in 2,617, max 117 MW). They are not part of the demand balance.

## Units and conversions
- Archive: MWh per hour -> equals average MW, no conversion.
- New files: MW average per 30 min (`単位[MW平均]`) -> used as is (NOT multiplied by 2).
- `interconnector`: import-positive in both formats (checked: demand = sum of all supply columns incl. interconnector, mean abs residual 0.5-0.7 MW, max 4 MW from rounding).
- `thermal` for 2024-03 onward = thermal_lng + thermal_coal + thermal_oil + thermal_other (derived sum of the published split; archive years give 火力 directly and leave the split empty).
- `total` (合計) only exists in the new files; empty for FY2016-Feb 2024 (the archive has no 合計 column; demand equals the sum of components there).
- Not provided in archive (empty before 2024-03): thermal split, battery, other, total.
- `solar_curtailed` / `wind_curtailed` in the archive are "−" (= no actual / no curtailment) until the first curtailment on 2022-04-17 08:00 and in hours without curtailment afterwards; these were left NaN (not set to 0). Treat NaN there as "no curtailment reported" if you need zeros.
- `geothermal` is 0 throughout (no geothermal plant in the area).

## Coverage obtained
- Hourly 2016-04-01 00:00 -> 2024-02-29 23:00 (69,384 rows, no missing hours).
- 30-min 2024-03-01 00:00 -> 2026-12-06 16:30 (48,514 rows, no missing half-hours). March 2024 exists both hourly (kako-2023) and 30-min; the 30-min file was used from 2024-03-01 for all three western areas (consistency with Shikoku, whose Excel ends 2024-02).
- Total 117,898 rows. No duplicates, no all-NaN rows.

## Publication timing
- TSO statement (current page): "一般送配電事業者として1日分の需給実績を公表します", "発電実績は速報値であり、推計実績を含んでいます。公表値は、過去にさかのぼり修正させていただく場合があります。過去の公表値を修正する場合、実績修正のお知らせや修正前の実績の提供はいたしません". No explicit lag is stated.
- Inferred: the current-month file is updated intraday. At 2026-12-06 ~17:10 JST the file (Last-Modified 17:05 JST) already contained the period starting 16:30 (ending 17:00), i.e. lag roughly 5-60 min; the page header said "12月6日 16時34分 更新". So yesterday's full-day values are available well before 10:00 JST of the next day.
- Caveat: these are preliminary (速報, include estimates) and are silently revised later (the November 2026 file was last modified 2026-12-06 03:19 JST). A backtest built from today's downloads therefore uses revised values, not the vintage that would have been visible at 10:00 JST on D+1.
