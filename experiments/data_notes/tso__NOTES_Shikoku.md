# Shikoku (四国電力送配電) - エリア需給実績

Output: `tso/Shikoku.csv.gz` (built by `experiments/data_scripts/csk_build_tso.py`; raw files in `tso/raw/Shikoku/`).

## Sources
- Data download page (過去の需給実績データのダウンロード): https://www.yonden.co.jp/nw/supply_demand/data_download.html
  - Excel (FY2016-FY2023, "～2024年2月"): `https://www.yonden.co.jp/nw/supply_demand/jukyu{FY}.xlsx`, FY = 2016..2023.
  - Monthly CSV (2024-03 onward): `https://www.yonden.co.jp/nw/supply_demand/csv/eria_jukyu_{YYYYMM}_08.csv`.
- Current page (需給実績): https://www.yonden.co.jp/nw/supply_demand/index.html (links the current month CSV).
- Handling note page: https://www.yonden.co.jp/nw/supply_demand/site_info.html

## Format / encoding
- Excel `jukyu{FY}.xlsx` (read with openpyxl): one sheet, 5 note rows, unit cell "（単位：万ｋW）", header rows 7-9: DATE, TIME, エリア需要, 供給力: 原子力, 火力, 水力, 地熱, バイオマス, 太陽光(実績, 制御量), 風力(実績, 制御量), 揚水, 連系線, 合計; hourly, TIME 00:00..23:00 = start of hour; last row is an annual 合計（百万kWh） row (dropped). 地熱 is "－" throughout. jukyu2023.xlsx has empty rows for March 2024 (data for that month is in the CSV).
- CSV `eria_jukyu_YYYYMM_08.csv`: OCCTO common format, 30-min, `単位[MW平均]`, TIME 0:00..23:30 = start of period. Encoding: CP932 (Shift_JIS). 地熱 and その他 are blank; 蓄電池 blank until 2025-07-02, populated from 2025-07-03.

## Units and conversions
- Excel: 万kW (hourly average) x 10 -> MW. Note the resolution of the Excel years is therefore 10 MW (integers in 万kW).
- CSV: MW average per 30 min, used as is.
- `interconnector`: import-positive in both (net export shows as negative; Shikoku is a large net exporter). Demand = sum of components exactly (residual 0) and = 合計.
- `thermal` for 2024-03 onward = sum of the four published fuel columns (derived); Excel years give 火力 only.
- Empty columns: geothermal (always), other (always), thermal split before 2024-03, battery before 2025-07-03.

## Coverage obtained
- Hourly 2016-04-01 00:00 -> 2024-02-29 23:00 (69,384 rows, no missing hours).
- 30-min 2024-03-01 00:00 -> 2026-12-06 16:00 (48,513 rows, no missing half-hours).
- Total 117,897 rows. No gaps.

## Publication timing
- TSO statement (site_info.html): "実需給後、一定時間後に30分値を更新します。" "公開値は、過去にさかのぼり修正させていただく場合があります。過去の公開値を修正する場合、修正のお知らせや修正前の値の提供はいたしません". No exact lag is given.
- Inferred: the current-month CSV is refreshed intraday; at ~17:05 JST on 2026-12-06 it contained up to the 16:00-16:30 period (Last-Modified 17:11 JST at a later check; page "16時41分 更新"), i.e. lag under about 1 hour. Yesterday's data is therefore complete well before 10:00 JST.
- The previous month's file (202611) was last modified 2026-12-01 01:11 JST, consistent with a month-end refresh; values may be revised later without notice, so a backtest from today's download uses revised values.
