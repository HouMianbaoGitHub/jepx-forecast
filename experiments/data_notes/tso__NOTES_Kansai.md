# Kansai (関西電力送配電) – エリア需給実績

Output: `tso/Kansai.csv.gz` (built by `tso/scripts/build_cpk.py`), raw files in `tso/raw/Kansai/`.

## Sources
- 関西エリアの需給実績の公表: https://www.kansai-td.co.jp/denkiyoho/area-performance/index.html
- 過去の需給実績ダウンロード: https://www.kansai-td.co.jp/denkiyoho/area-performance/past.html
- File list JSON (pages are Vue-rendered): https://www.kansai-td.co.jp/interchange/denkiyoho/area-performance/filelist.json

## File URL patterns
- FY2016–FY2023, hourly, one file per FY: `https://www.kansai-td.co.jp/denkiyoho/area-performance/csv/area_jyukyu_jisseki_{FY}.csv` (FY2023 file covers 2023-04 – 2024-02 only, labelled 「2023年度（4月～2月）」).
- From 2024-03, 30-min, monthly: `https://www.kansai-td.co.jp/interchange/denkiyoho/area-performance/eria_jukyu_{YYYYMM}_06.csv` (202403 – 202612).

## Format / encoding
- CSV, Shift_JIS (CP932).
- Old: two header rows; row 2 `DATE_TIME,エリア需要〔MWh〕,原子力〔MWh〕,火力〔MWh〕,水力〔MWh〕,地熱〔MWh〕,バイオマス〔MWh〕,実績〔MWh〕,抑制量〔MWh〕,実績〔MWh〕,抑制量〔MWh〕,揚水〔MWh〕,連系線〔MWh〕` with row 1 giving 太陽光/風力 group labels; single DATE_TIME column (`2016/4/1 0:00`).
- New: row 1 `単位[MW平均]`, row 2 `DATE,TIME,エリア需要,原子力,火力（LNG）,火力（石炭）,火力（石油）,火力（その他）,水力,地熱,バイオマス,太陽光発電実績,太陽光出力制御量,風力発電実績,風力出力制御量,揚水,蓄電池,連系線,その他,合計`. (No 火力/バイオマス出力制御量 columns as of Dec 2026.)

## Units / conversions
- Old: MWh per hour = average MW → factor 1. Page: 「実績9:00とは、9時～10時までの1時間平均の電力」.
- New: MW平均; 「実績9:00とは、9時～9時30分までの30分平均の電力」 → factor 1.
- `datetime` = period start, JST (+09:00).

## Column handling / definitions (from past.html 取り扱い)
- Hourly era (2016-04 – 2024-02): 火力 includes LNG/LPG, coal, oil, co-fired biomass and unknown types → `thermal`; split, battery, other, total = NaN (not provided).
- 30-min era (2024-03 onwards): split populated, 火力（その他） includes co-fired biomass and unknown fuel; `thermal` NaN (not given). 蓄電池 = discharge(+) + charge(−); その他 = VPP etc.; 揚水 = generation(+) + pumping(−); 水力 excludes pumped storage; solar and demand exclude self-consumed solar.

## Coverage obtained
- 2016-04-01 00:00 → 2026-12-06 16:00 JST; 117,897 rows (69,384 hourly + 48,513 30-min). No missing timestamps or duplicates.

## Sanity checks
- Means: demand 16,156 MW, solar 918 MW, total 15,874 MW (total only from 2024-03).
- sum of components − demand: hourly mean 0.0, p1/p99 −2/+1 MW (rounding); 30-min exactly 0. 合計 = demand exactly. (Page note: 供給力合計とエリア需要との差分は連系線送電・揚水動力・蓄電池充電・その他送電 — i.e. with net signs the sum equals demand.)
- Sample days (daily mean): 2016-08-01 demand 19,910; 2024-08-01 20,922 (solar peak 5,122); 2026-11-15 12,690.

## Publication timing
- No explicit lag statement found on the pages (only that values are 速報, may include estimates, and may be revised retroactively without notice: 「公表値は、過去にさかのぼり修正させていただく場合があります」「…実績修正のお知らせや修正前の実績の提供はいたしません」).
- **Inferred**: filelist.json was stamped 2026-12-06 16:59:05 and the current-month CSV fetched at ~17:03–17:10 JST already contained the 16:00–16:30 slot → intraday update with ≈1 h lag. So **yesterday's full-day actuals are available well before 10:00 JST**.
- Caveat: retroactive revisions mean the archive may differ slightly from real-time 速報.
