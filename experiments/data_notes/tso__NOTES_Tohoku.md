# Tohoku (東北電力ネットワーク) — エリア需給実績 (東北6県＋新潟)

Output: `tso/Tohoku.csv.gz` — 118,593 rows, 2016-04-01 00:00 to 2026-12-06 16:00 JST.
Build script: `experiments/data_scripts/build_tso_east3.py`. Raw files in `tso/raw/Tohoku/`.

## Sources
- Download page: https://setsuden.nw.tohoku-epco.co.jp/download.html (過去のエリア需給実績データ)
  - 2016-04 to 2024-01, quarterly: `https://setsuden.nw.tohoku-epco.co.jp/common/demand/juyo_{FY}_tohoku_{1..4}Q.csv`
    (FY2023 4Q covers January 2024 only).
  - 2024-02 onward, monthly: `https://setsuden.nw.tohoku-epco.co.jp/common/demand/eria_jukyu_{YYYYMM}_02.csv` (latest 202610).
  - Not used: `juyo_{YYYY}_tohoku.csv` on the same page. It holds demand only (電力使用実績), not the fuel mix.
- Real-time page: https://setsuden.nw.tohoku-epco.co.jp/realtime_jukyu.html
  - Today: `.../common/demand/realtime_jukyu/realtime_jukyu_{YYYYMMDD}_02.csv`
  - This month and last month as zips of daily CSVs: `.../get_realtime_jukyu.php?year=YYYY&month=M` (a plain GET link; no form or login).
    Used for 2026-11-01 to 2026-12-06 (1,713 provisional rows), which are not yet in a monthly file.
- Field notes PDF: `.../common/demand/area_jukyu_j.pdf` (saved in raw).

## Format / encoding
- Quarterly (2016-04 to 2024-01): CP932. Header `DATE_TIME,エリア需要〔MWh〕,水力〔MWh〕,火力〔MWh〕,原子力〔MWh〕,太陽光実績〔MWh〕,太陽光抑制量〔MWh〕,
  風力実績〔MWh〕,風力抑制量〔MWh〕,地熱〔MWh〕,バイオマス〔MWh〕,揚水〔MWh〕,連系線〔MWh〕`. Hourly, `YYYY/M/D H:MM`.
  There is **no total (合計), その他 or 蓄電池** column.
- Monthly and real-time (2024-02–): CP932, `単位[MW平均]`, `DATE,TIME`, 30-min, with the same column set as the other TSOs' new format.
  From 2026-03 (monthly) and in the real-time files, two extra columns appear: **火力出力制御量, バイオマス出力制御量**. They are dropped because they are not in the schema
  (non-zero in 1,758 and 1,240 half-hours; max 1,577 MW and 280 MW).
  The current-day file has empty rows for future slots, and these are dropped.

## Units and conversion
- 2016-04 to 2024-01: MWh per hour, which equals MW, so no change. 2024-02 onward: MW average per 30 min, no change.
- `datetime` is the start of the period. The hourly series runs 0:00–23:00, and the solar profile peaks in the 11:00 slot.

## Column mapping notes
- Before 2024-02: thermal only as an aggregate. thermal_lng/coal/oil/other, battery, other and **total are NaN** (not published).
- From 2024-02: `thermal` = sum of the four fuel columns (derived).
- TSO note on 揚水: 「揚水発電と揚水動力の合計値。ただし、2020年度第1四半期から2021年度第2四半期分までは、揚水動力の値であり、揚水発電は水力に含んでおります。」
  So for 2020-04 to 2021-09, `pumped` is pumping load only and pumped-storage generation sits inside `hydro`.
- Check: demand equals the sum of the supply components excluding curtailment columns (all periods; max |diff| 49 MW, p99 6 MW).
  Where total exists, demand ≈ total (max |diff| 49 MW). Tohoku is a large net exporter, so `interconnector` is strongly negative.
- Small negative solar values (e.g. −3 MW at night) appear in the provisional files and are kept as published.

## Coverage and gaps
- No gaps: hourly data 2016-04-01 to 2024-01-31, then 30-min data 2024-02-01 to 2026-12-06 16:00.
- 2026-11-01 onward is **provisional** (速報, daily real-time files). It should be replaced by `eria_jukyu_202611_02.csv` (expected around late December) and the December file.

## Publication timing
- Stated (realtime_jukyu.html): 「先月分実績については、毎月25日頃に1ヶ月分を1つのCSVファイルとして（download.html）に掲載いたします。」
  and on download.html: 「今月分実績・先月分実績について、1ヶ月分を1つのCSVファイルとするまでは（realtime_jukyu.html）に掲載いたします。」
  Also: 「エリア需給実績は速報値であり、推計実績を含んでいます。」
- The real-time file has no stated lag. Inferred: the 16:00–16:30 slot was present at about 17:05 JST, and Last-Modified was 17:13 JST, so the lag is about 30–60 min and the file updates roughly every 30 min.
- Observed monthly posting (Last-Modified): Sep 2026 file on 2026-10-30, Oct 2026 file on 2026-12-02. That is about one month after month end, a bit later than the stated 25th.
- **For forecasting before 10:00 JST: yesterday's full-day actuals are available from the real-time daily CSV or the month zip on realtime_jukyu.html.**
  The month zip covers the current and previous month, so a daily collector is not strictly required.
