# Tokyo (東京電力パワーグリッド) — エリア需給実績

Output: `tso/Tokyo.csv.gz` — 118,594 rows, 2016-04-01 00:00 to 2026-12-06 16:30 JST.
Build script: `experiments/data_scripts/build_tso_east3.py`. Raw files in `tso/raw/Tokyo/`.

## Sources
- Up to 2024-01 (エリア需給実績データ 過去分のDLページ): https://www.tepco.co.jp/forecast/html/area_jukyu_p-j.html
  - One file per fiscal year: `https://www.tepco.co.jp/forecast/html/images/area-{FY}.csv` (FY2016–FY2023; FY2023 ends 2024-01-31).
- From 2024-02 (2023年度2月以降のDLページ): https://www.tepco.co.jp/forecast/html/area_jukyu-j.html
  - Monthly: `https://www.tepco.co.jp/forecast/html/images/eria_jukyu_{YYYYMM}_03.csv` (the current month is updated every 30 min).
- Same-day page: https://www.tepco.co.jp/forecast/html/area_data-j.html

## Format / encoding
- Yearly files: CP932. `単位[万kWh]`, then a 3-row header (DATE,TIME,東京エリア需要,供給力 / ,,,原子力,火力,水力,地熱,バイオマス,太陽光発電実績,太陽光出力制御量,
  風力発電実績,風力出力制御量,揚水,連系線,合計). Hourly. Some numbers have thousands separators in quotes ("2,555"), and these are parsed.
- Monthly files: `単位[MW平均]`, `DATE,TIME,...` with the full new column set (no thermal/biomass curtailment columns). 30-min.
  **Encoding is mixed:** 2024-02 to 2026-06 are UTF-8 with BOM, and 2026-07 onward are CP932. The parser tries utf-8-sig and falls back to cp932.

## Units and conversion
- Yearly files (2016-04 to 2024-01): 万kWh per hour, **×10** to MW.
- Monthly files (2024-02–): MW average per 30 min, no change.
- `datetime` is the start of the period (TEPCO: 「TIME：対象期間の開始時刻」).

## Column mapping notes
- Before 2024-02: thermal is an aggregate only. TEPCO says 火力 includes LNG/LPG, coal, oil, co-fired biomass and unknown types.
  thermal_lng/coal/oil/other, battery and other are NaN.
- From 2024-02: `thermal` = sum of the four fuel columns (derived). 「火力(その他)」 is co-fired or fuel-switchable thermal whose fuel cannot be identified.
  「その他」 is VPP and similar plants.
- pumped = generation + pumping (signed). battery = discharge + charge (signed). interconnector: + is inflow into the TEPCO area.
- Check: demand ≈ total (max |diff| 6 MW), and demand ≈ the sum of components excluding curtailment (max |diff| 6 MW).

## Coverage and gaps
- No gaps: hourly data 2016-04-01 to 2024-01-31, then 30-min data 2024-02-01 to 2026-12-06 16:30 (the current month is partial, as downloaded at about 17:10 JST).
- Values are 速報-type and may be revised retroactively without notice (TEPCO note).

## Publication timing
- Stated (area_jukyu-j.html and area_data-j.html): 「毎30分データについて、実需給後1時間以内での公表を予定しています。」 and 「※30分毎CSV更新」, 「1ヶ月1ファイルでの公開」.
- Observed: `eria_jukyu_202612_03.csv` had Last-Modified 2026-12-06 17:10 JST and contained the 16:30–17:00 slot, a lag of about 10 min.
  The Nov 2026 file was finalised at 2026-12-01 00:10 JST.
- **For forecasting before 10:00 JST: yesterday's full-day actuals are available from the current monthly CSV.** Today's slots up to about 1 h ago are also available.
