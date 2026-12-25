# Chubu (中部電力パワーグリッド) – エリア需給実績

Output: `tso/Chubu.csv.gz` (built by `tso/scripts/build_cpk.py`), raw files in `tso/raw/Chubu/`.

## Sources
- Page "でんき予報" past data section 「エリア需給実績データ 毎月更新」: https://powergrid.chuden.co.jp/denkiyoho/#link02
- Page "エリア需給実績" (current month, 速報): https://powergrid.chuden.co.jp/denkiyoho/eriajukyu_data/
- File list is served as JSON: https://powergrid.chuden.co.jp/denkiyoho/resource/php/getFilesInfo.php (category `年別エリア需給実績`, `直近のエリア需要実績`).

## File URL patterns
- FY2016–FY2023, hourly: `https://powergrid.chuden.co.jp/denki_yoho_content_data/{FY}_areabalance_current_term.csv` (FY = 2016..2023; each covers Apr–Mar).
- From March 2024, 30-min, one ZIP per fiscal year with monthly CSVs: `.../denki_yoho_content_data/eria_jukyu_{FY}.zip` (FY=2023 holds only `eria_jukyu_202403_04.csv`; 2024, 2025 full years; 2026 = Apr–Nov 2026 as of 2026-12-02).
- Current month(s), 30-min, 速報: `.../denki_yoho_content_data/eria_jukyu_{YYYYMM}_04.csv` (currently 202611 and 202612 listed).

## Format / encoding
- CSV, Shift_JIS (CP932).
- Old (hourly) files: 4 note lines, then header `DATE,TIME,エリア需要,原子力,火力,水力,地熱,バイオマス,太陽光（実績）,太陽光（出力制御量）,風力（実績）,風力（出力制御量）,揚水,連系線`; unit row says 単位：MWh. No 合計/蓄電池/その他 and no thermal split.
- New (30-min) files: row 1 `単位[MW平均]`, row 2 header `DATE,TIME,エリア需要,原子力,火力(LNG),火力(石炭),火力(石油),火力(その他),水力,地熱,バイオマス,太陽光発電実績,太陽光出力制御量,風力発電実績,風力出力制御量,揚水,蓄電池,連系線,その他,合計`.
  From April 2026 two extra columns `火力出力制御量` and `バイオマス出力制御量` appear (after 火力(その他) and バイオマス). They are NOT in the requested schema and were dropped; they are small (monthly sums of a few hundred to ~1,900 MW·slot).

## Units / conversions
- Old: MWh per hour = average MW over the hour → factor 1.
- New: already "MW平均" (30-min average MW) → factor 1. No 万kW or MWh/30min data encountered.
- `datetime` = start of period in JST (written with +09:00 offset). Source "0:00" = 0:00–1:00 (hourly) or 0:00–0:30 (30-min).

## Column handling
- Hourly era (2016-04-01 – 2024-02-29): `thermal` = 火力 (includes everything not identifiable by type; geothermal and some biomass separately identified from 2021-09-01 per the file note). thermal_lng/coal/oil/other, battery, other, total = NaN (not provided).
- 30-min era (2024-03-01 onwards): thermal split populated; `thermal` left NaN (source gives no total thermal; sum of the four parts if needed). `total` = 合計.
- Overlap: March 2024 exists both hourly (in the FY2023 file) and 30-min (eria_jukyu_202403_04.csv); the 30-min version is kept, the hourly March 2024 rows are dropped.
- November 2026: the loose 速報 file `eria_jukyu_202611_04.csv` and the revised copy inside `eria_jukyu_2026.zip` (dated 2026-12-02) differ in 277 rows (e.g. spurious night-time solar 4–6 MW set to 0 and moved to その他). The zip (revised) version is used; the loose one is kept in `raw/Chubu/_superseded/`.

## Coverage obtained
- 2016-04-01 00:00 → 2026-12-06 15:30 JST; 117,896 rows; hourly until 2024-02-29 23:00 (69,384 rows), 30-min from 2024-03-01 (48,512 rows). No missing timestamps, no duplicates.

## Sanity checks
- Means: demand 14,965 MW, solar 1,527 MW, total 14,675 MW (total only from 2024-03).
- Balance: sum(nuclear+thermal(s)+hydro+geothermal+biomass+solar+wind+pumped+battery+interconnector+other) − demand = 0 exactly in both eras (p1/p99 = 0); 合計 = demand exactly in the 30-min era. I.e. 揚水/蓄電池/連系線 are net (generation/receipt positive), so supply sum equals area demand.
- Sample days (daily mean MW): 2016-08-01 demand 17,359; 2024-08-01 demand 18,465 (solar peak 8,310); 2026-11-15 demand 11,062.

## Publication timing
- TSO statement (eriajukyu_data page): 「速報値を基にグラフ表示、CSVデータの公表をしております。」「予告なく、事後的に記録を修正する場合があります…修正が必要なデータにつきましては、翌月中を目途に『エリア需給実績データ 毎月更新』のコンテンツにて公表いたします。公表後、本ページで公表しているCSVファイルは削除いたします。」 No explicit intraday lag is stated.
- Inferred: at 17:03 and again 17:10 JST on 2026-12-06 the current-month CSV ended at the 15:30–16:00 slot, i.e. 30-min 速報 data are appended intraday with ≈1–1.5 h lag. So **yesterday's full-day 速報 actuals are available well before 10:00 JST** (inferred, not stated).
- Revised (確報-like) monthly data appear in the fiscal-year ZIP early the following month (the FY2026 zip containing November 2026 is dated 2026-12-02).
- Caveat for back-testing: the archived history is the revised version, not the 速報 that would have been seen in real time; differences are small (see November 2026 comparison).
