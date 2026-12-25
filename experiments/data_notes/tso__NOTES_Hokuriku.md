# Hokuriku (北陸電力送配電) – エリア需給実績

Output: `tso/Hokuriku.csv.gz` (built by `tso/scripts/build_cpk.py`), raw files in `tso/raw/Hokuriku/`.

## Sources
- From April 2024: 北陸エリア需給実績 https://www.rikuden.co.jp/nw/denki-yoho/results_jyukyu.html (current month link + "過去実績ダウンロード" selector, JS `common/js/pastCsvDLJukyu.js`, selectable range 2024/04 – 2026/11 plus current month).
- FY2016 – FY2023: https://www.rikuden.co.jp/nw_jyukyudata/area_jisseki.html (linked from the page above as 2024年3月以前).

## File URL patterns
- 2024-04 onwards, 30-min, monthly: `https://www.rikuden.co.jp/nw/denki-yoho/csv/eria_jukyu_{YYYYMM}_05.csv` (33 files 202404–202612).
- 2016-04 – 2024-03, hourly: `https://www.rikuden.co.jp/nw_jyukyudata/attach/area_jisseki_rikuden{...}.csv`; quarterly files for FY2016–FY2017 and 2018-04–09 (`{YYYYMM}_{MM}`, e.g. `201604_06`), monthly from 2018-10 (`{YYYYMM}`; one exception `201910_01`). 76 files, list in `raw/Hokuriku/_past_links.txt`.

## Format / encoding
- CSV, Shift_JIS (CP932).
- Old (hourly): 4 note lines, then names row `,,エリア需要,原子力,火力,水力,地熱,バイオマス,太陽光実績,太陽光抑制量,風力実績,風力抑制量,揚水,連系線`, then a `DATE,TIME,MWh,...` unit row. Note: 「例えば、0:00の実績値は、0時00分から1時00分までの1時間平均値を示します」.
- New (30-min): row 1 `単位[MW平均],,,供給力`, row 2 header as in other TSOs (`DATE,TIME,エリア需要,原子力,火力(LNG),火力(石炭),火力(石油),火力(その他),水力,地熱,バイオマス,太陽光発電実績,太陽光出力制御量,風力発電実績,風力出力制御量,揚水,蓄電池,連系線,その他,合計`). From January 2026 extra columns `火力出力制御量` and `バイオマス出力制御量` appear; they are not in the requested schema and were dropped (火力出力制御量 all 0; バイオマス出力制御量 small, ≤48 MW·slot per month summed).
- Current-month file contains blank placeholder rows for the rest of the month; rows with all values empty are dropped.

## Units / conversions
- Old: MWh per hour = average MW → factor 1. New: MW平均 (30-min average) → factor 1.
- `datetime` = period start, JST (+09:00).

## Column handling
- Hourly era (2016-04-01 – 2024-03-31): thermal = 火力 (undivided); thermal split, battery, other, total = NaN (not provided).
  `geothermal` is blank in the source from 2017-01-01 to 2024-03-31 (Hokuriku has no geothermal; where given it is 0) → kept NaN.
- 30-min era (2024-04-01 onwards): thermal split, battery, other, total populated; `thermal` NaN (not given; sum of four parts if needed).
- Note Hokuriku switches to 30-min one month later than Chubu/Kansai (hourly through March 2024).

## Coverage obtained
- 2016-04-01 00:00 → 2026-12-06 16:00 JST; 117,153 rows (70,128 hourly + 47,025 30-min). No missing timestamps or duplicates.

## Sanity checks
- Means: demand 3,237 MW, solar 159 MW, total 3,098 MW (total only from 2024-04).
- sum of components − demand: mean 0.2 MW, p1/p99 −1/+2 MW (rounding) hourly; −2/+2 MW 30-min. 合計 − demand: max |1| MW. 揚水/蓄電池/連系線 are net values, so supply sum ≈ demand.
- Sample days (daily mean): 2016-08-01 demand 3,709; 2024-08-01 3,630 (solar peak 1,083); 2026-11-15 2,437.

## Publication timing
- **Stated** on results_jyukyu.html: 「毎30分データは原則、実需給後1時間以内に公表いたします。」 Also 「各項目は速報値であり、推計実績を含んでいます」「公表値は、過去にさかのぼり修正させていただく場合があります」「過去の公表値を修正する場合、修正前の実績の提供はいたしません」.
- Observed: at 17:10 JST on 2026-12-06 the file contained the 16:00–16:30 slot, consistent with the statement.
- So **yesterday's full-day actuals are available before 10:00 JST**. Caveat: past files are silently revised, so the downloaded history may differ slightly from the 速報 seen in real time.
