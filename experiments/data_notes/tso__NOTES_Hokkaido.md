# Hokkaido (北海道電力ネットワーク) — エリア需給実績

Output: `tso/Hokkaido.csv.gz` — 116,914 rows, 2016-04-01 00:00 to 2026-12-06 16:30 JST.
Build script: `experiments/data_scripts/build_tso_east3.py` (downloader `experiments/data_scripts/dl_tso_east3.sh`). Raw files in `tso/raw/Hokkaido/`.

## Sources
1. Main archive: https://www.hepco.co.jp/network/con_service/public_document/supply_demand_results/index.html
   - FY2016–FY2023, quarterly: `.../supply_demand_results/csv/sup_dem_results_{FY}_{1..4}q.csv`
     (exception: FY2018 Q2 (Jul–Sep 2018) is only available as Excel: `.../xls/sup_dem_results_2018_2q.xls`, read with xlrd).
   - FY2024 onward, monthly: `.../supply_demand_results/csv/eria_jukyu_{YYYYMM}_01.csv`.
     The page already lists links up to 2027-03, but 2026-12 … 2027-03 return 404 for now.
2. Provisional same-day data (でんき予報 "北海道エリアの燃料種別需給実績"): https://denkiyoho.hepco.co.jp/supply_demand_results.html
   - `https://denkiyoho.hepco.co.jp/area/data/{YYYYMMDD}_hokkaido_jukyu.csv`. Only **today and yesterday** are online
     (on 2026-12-06, 20261205 and 20261206 were 200; 20261130–20261204 were 404).
   - Not used: `area_jukyu_download.html` quarterly zips. They hold demand actuals (jisseki), forecasts and BG plans, not generation by fuel type.

## Format / encoding
- Quarterly CSV (2016–2023): CP932. First row `単位[MWh]`, then a 供給力 row, a header row
  `月日,時刻,エリア需要,原子力,火力,水力,地熱,バイオマス,太陽光実績,太陽光抑制量,風力実績,風力抑制量,揚水,連系線,供給力合計`, and a blank row.
  The date appears only on the first row of each day (forward-filled). 時刻 is `0時`…`23時`, hourly.
- Monthly CSV (FY2024–): CP932, `単位[MW平均]`, `DATE,TIME,...`, 30-min. Columns: エリア需要, 原子力, 火力(LNG/石炭/石油/その他), 水力, 地熱, バイオマス,
  太陽光発電実績, 太陽光出力制御量, 風力発電実績, 風力出力制御量, 揚水, 蓄電池, 連系線, その他, 合計.
  From 2025-04 two extra columns appear: **火力出力制御量** and **バイオマス出力制御量**. They are not in the target schema and were **dropped**
  (2025-04 to 2026-11: thermal curtailment is non-zero in 385 half-hours, max 48 MW; biomass curtailment is non-zero in 1,666 half-hours, max 90 MW).
  Blank rows for days not yet published, and trailing all-comma rows, are dropped.
- Daily でんき予報 CSV: CP932. Row 1 holds an `UPDATE` timestamp. The header uses full-width brackets, followed by a units row `−,−,MW,...`. 時刻 looks like `0:00～0:30` (the start time is used). Values are MW.

## Units and conversion
- 2016–2023: MWh per hour, which equals average MW, so no change.
- 2024–: MW average per 30 min (as stated in the header), so no change. Daily file: MW, no change.
- `datetime` is the start of the period. This is confirmed by the solar profile (peak in the 11:00 slot) and by the 2018-09-06 blackout,
  where the 03:00 hour is partial and 04:00 is zero.

## Column mapping notes
- Before FY2024 only an aggregate `火力` exists, so thermal_lng/coal/oil/other are NaN and battery and other are NaN (not published).
- From FY2024, `thermal` = 火力(LNG)+火力(石炭)+火力(石油)+火力(その他). This is a derived sum, because the source gives no single thermal total.
- `pumped`, `battery` and `interconnector` are signed: + is generation/discharge/import.
- Check: demand equals total (max |diff| 2 MW). demand equals the sum of all supply components excluding the curtailment columns (max |diff| 12 MW).
  Solar excludes self-consumption, per the TSO note. Values are 送電端 (sent-out).

## Coverage and gaps
- Continuous hourly data from 2016-04-01 to 2024-03-31, then continuous 30-min data from 2024-04-01 to 2026-11-29 23:30.
- **Gap 2026-11-30 00:00 to 2026-12-04 23:30.** The rows exist in the Nov file but are empty, and the Dec file is not yet published.
  The daily files for those dates are no longer online.
- 2026-12-05 00:00 to 2026-12-06 16:30 (82 rows) come from the provisional でんき予報 daily files. They should be replaced when the monthly file appears.
- 2018-09-06/07 blackout (ブラックアウト): near-zero values are genuine, not missing.

## Publication timing
- Stated on denkiyoho supply_demand_results.html: 「当日実績のみグラフで表示しております。過去の実績は翌月中に一か月分まとめて公表いたします。」
  It also says 「発電実績および需要実績は速報値であり、推計値を含んでいます。」
- Observed (inferred from HTTP Last-Modified):
  - The monthly archive CSVs are updated on Mondays. The 202611 file was last modified Mon 2026-11-30 13:59 JST and contains data to 11-29.
    The final versions came on Mon 2026-11-09 (Oct), Mon 2026-10-05 (Sep) and Mon 2026-05-11 (Apr).
    So the archive lags by up to about 1–2 weeks.
  - The daily でんき予報 file `{YYYYMMDD}_hokkaido_jukyu.csv` is updated every 30 min. At 17:07 JST it contained the 16:30 slot, so the lag is under about 1 h.
    Yesterday's file stays online through the following day.
- **For forecasting before 10:00 JST: yesterday's full-day fuel-mix actuals are available only from the daily でんき予報 file.**
  That file must be collected every day, because only today and yesterday are kept online. The archive CSV will not have yesterday in time.
