# Kyushu (九州電力送配電) - エリア需給実績

Output: `tso/Kyushu.csv.gz` (built by `experiments/data_scripts/csk_build_tso.py`; raw files in `tso/raw/Kyushu/`).

## Sources
- Page (エリア需給実績データ): https://www.kyuden.co.jp/td_area_jukyu/jukyu.html
  - FY2016-FY2023 quarterly CSVs (電源別発電実績, hourly): `https://www.kyuden.co.jp/td_area_jukyu/csv_area_jyukyu_jisseki/area_jyukyu_jisseki_{Y}_{Q}Q.csv`, Y = H28, H29, H30, 2019..2023; Q = 1..4 (fiscal quarters: 1Q = Apr-Jun ... 4Q = Jan-Mar).
  - From 2024-03 (燃料種別発電実績, "2023年度3月実績分より移行"): monthly `https://www.kyuden.co.jp/td_area_jukyu/csv/eria_jukyu_{YYYYMM}_09.csv`; the list of available files is `https://www.kyuden.co.jp/td_area_jukyu/csv/eria_jukyu_nendo_list.csv` (the page renders it with `js/jukyu.js`).
  - Today's graph file (not used for the output, same values): `csv/eria_kyokyujisseki_{YYYYMMDD}.csv` (万kW).

## Format / encoding
- Quarterly CSVs: CP932, hourly, 2 header rows; `DATE_TIME` like `2016/4/1 0:00` = start of hour; columns エリア需要, 原子力, 火力 (labelled 火力等 in H30 3Q-4Q and 2019 1Q), 水力, 地熱, バイオマス, 太陽光 実績/抑制量, 風力 実績/抑制量, 揚水 (labelled 揚水等 from 2019 1Q/3Q onward; probably includes storage), 連系線 (連系線潮流 in H30 3Q-4Q). All in 〔MWh〕.
- Monthly CSVs: OCCTO common format, `単位[MW平均]`, 30-min. DATE `YYYYMMDD`, TIME is END of period: `0:30` ... `24:00` (one file uses `24:00:00`). Converted to period start (minus 30 min). Header row says `供給力(確報)` for confirmed months; the two newest files (202611, 202612) have a quoted header without 確報 = provisional. From 202604 onward two extra columns 火力出力制御量 / バイオマス出力制御量 appear; dropped (non-zero in 601 / 1,332 half-hours, max 53 / 208 MW).

## Units and conversions
- Quarterly: MWh per hour = average MW, no conversion.
- Monthly: MW average per 30 min, used as is.
- **Interconnector sign**: the quarterly files are import-positive (demand = sum incl. 連系線). The monthly files publish 連系線 export-positive (the page: "CSVデータ項目の「連系線」については九州からの送電方向を正としているため、符号を反転頂くことで同データ項目の「合計値」と一致いたします"; verified for all 34 files). **The sign of the monthly-file values was flipped**, so `interconnector` is import-positive throughout (Kyushu is a net exporter -> mostly negative).
- `thermal` for 2024-03 onward = sum of the four fuel columns (derived); quarterly years give 火力 only.
- `total` only in the monthly files (empty before 2024-03; demand equals the component sum exactly there).
- Empty before 2024-03: thermal split, battery, other, total.
- Check: hourly demand - sum(components) = 0 exactly; 30-min mean abs 0.2 MW (p99 8, max 40 MW in provisional data).

## Coverage obtained
- Hourly 2016-04-01 00:00 -> 2024-02-29 23:00 (69,384 rows, no missing hours). The quarterly 2023_4Q file also holds March 2024 hourly; the 30-min monthly file is used from 2024-03-01.
- 30-min 2024-03-01 00:00 -> 2026-12-06 16:00 (48,513 rows, no missing half-hours).
- Total 117,897 rows.

## Publication timing
- TSO statements (jukyu.html): "実需給後、1時間以内を目処に30分値を更新いたします。" and "当月分は推計実績を含む速報値であり、需要と供給力が一致しない場合があります。なお、実需給の翌月末を目処に、実績値への上書き更新を行います。"
- Observed: at ~17:10 JST on 2026-12-06 the monthly file (Last-Modified 17:12 JST) contained up to the 16:00-16:30 period. So yesterday's (preliminary) data is available before 10:00 JST; the confirmed (確報) values replace them by about the end of the following month. A backtest from today's download uses confirmed values for months up to 2026-10 and provisional for 2026-11/12.
- Older quarterly archive: "2018年10月度実績より毎月更新に見直しております" (historically updated monthly, not daily).
