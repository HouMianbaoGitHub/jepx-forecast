# JEPX price forecasting: research code, open data and predictions

This folder holds the research code behind the JEPX day-ahead price forecast published on this site and in the
accompanying paper. It contains the rolling backtests, the benchmark models, the evaluation and statistical tests,
and the data-collection scripts. Data that may be redistributed is published as GitHub Release assets. Data that may
not be redistributed is listed below with its download URL and the script that builds it.

日本語の要約は末尾にあります。

## Contents

| Path | What it is |
|---|---|
| `xpdata.py` | Data layer. `Base()` loads every input once; `Fold(B, "2026-12-05")` defines one backtest year (test = the 365 days up to and including that date, validation = the 120 days before, training = everything earlier). |
| `run_xp_tf.py` | Transformer rolling backtest (the main model; GPU or CPU). |
| `run_xp_lear.py` | LEAR (lasso-estimated autoregressive model; Lago et al. 2021), refitted every day. |
| `bench/` | Benchmark models: trees (`run_trees.py`: XGBoost, LightGBM, random forest), classical and statistical models, RNN/LSTM/GRU, deep and foundation time-series models. |
| `struct/` | Bid-curve (supply and demand curve) models and the correction layer. |
| `dm_hac.py` | Diebold–Mariano test with a HAC (Newey–West) variance. |
| `e*_*.py` | Individual experiments; the number matches the experiment log. |
| `jcm_tables.py`, `fig_jcm*.py` | Tables and figures of the paper. |
| `results/` | Result tables (CSV) written by the experiments. |
| `data_scripts/` | Scripts that downloaded and standardised the raw data (TSO actuals, HJKS, OCCTO). |
| `data_notes/` | Provenance notes for every data set: source URLs, file formats, encodings, units, revisions and known pitfalls. Read these before rebuilding any data. |
| `get_open_data.py` | Downloads and unpacks the published data and predictions. |

Code comments and docstrings are mostly in Chinese; identifiers and file formats are in English.

## Quick start

```bash
pip install numpy pandas scipy scikit-learn xgboost lightgbm torch
cd experiments
python get_open_data.py          # core data + predictions (~200 MB); add --all for the raw bid curves (~460 MB)
```

This creates `data/` (inputs) and `out_fc/`, `out_p3w/`, `out_lear113/`, `out_bench/parts/` (our predictions).
Settings used in the paper (environment variables):

```bash
export XP_WHIST=era5_weighted XP_WTGT=fc_day1_weighted   # history = ERA5, target day = day-ahead weather forecast
```

Without the restricted data (below), `xpdata.Base()` prints a warning and leaves the TSO features as NaN and the HJKS
features as 0. Models that use only prices, calendar and weather (the "base" settings, LEAR, the tree benchmarks)
run as published; models that use supply-demand fundamentals need the restricted data.

## Published data (GitHub Release `open-data-2026-12-25`)

| Asset | Contents | Size |
|---|---|---|
| `jepx_open_data_core.zip` | JEPX spot results 2016–2026 (area and system prices, volumes), JEPX intraday, national holidays, OCCTO wide-area reserve margin and interconnector data, area-weighted weather (ERA5 history and day-ahead forecast), fuel prices and FX, bid-curve features and grids | 139 MB |
| `jepx_open_data_bidcurves.zip` | Raw JEPX daily bid-curve files and market-splitting files, 2022-06 onward | 457 MB |
| `jepx_predictions.zip` | Our test-period predictions (4 backtest years): Transformer (3 seeds), the six-structure Transformer ensemble P3 (3 seeds), daily-refit LEAR, and about 25 benchmark models | 54 MB |

Prediction arrays are `float32` NumPy files: `out_fc/{fold}_base_r30_s{seed}.npy` and
`out_p3w/{fold}_base_yt1x5_r30_s{seed}.npy` are 365 days × 9 areas × 48 slots; `out_lear113/{fold}_base_a{area}.npy`
and `out_bench/parts/{fold}_{model}[_r30]_a{area}.npy` are 365 days × 48 slots for one area
(area order: Hokkaido, Tohoku, Tokyo, Chubu, Hokuriku, Kansai, Chugoku, Shikoku, Kyushu; JPY/kWh).

### Sources and required attribution

The data are redistributed under each source's terms. Processed values are marked as processed. When you reuse them,
keep these credits.

| Data | Source and terms | Credit |
|---|---|---|
| Spot prices, volumes, bid curves, market splitting, intraday | Japan Electric Power Exchange (JEPX), https://www.jepx.jp/ ; terms: https://www.jepx.jp/disclaimer/ (use with source credit) | 出典：一般社団法人日本卸電力取引所（JEPX）（加工して作成） |
| Wide-area reserve margin, interconnectors | OCCTO, https://web-kohyo.occto.or.jp/kks-web-public/ and https://occtonet3.occto.or.jp/ ; terms: https://www.occto.or.jp/chosakuken.html | 出典：電力広域的運営推進機関 広域予備率Web公表システム／系統情報サービス（加工して作成） |
| Weather (forecast and ERA5 history) | Open-Meteo, https://open-meteo.com/ (CC BY 4.0); ERA5 from the Copernicus Climate Change Service | Weather data by Open-Meteo.com (CC BY 4.0), modified. Contains modified Copernicus Climate Change Service information 2026; neither the European Commission nor ECMWF is responsible for any use of this information. |
| Commodity prices (LNG Asia, coal Australia, gas EU) | IMF Primary Commodity Prices, https://www.imf.org/en/Research/commodity-prices | Source: International Monetary Fund, Primary Commodity Prices |
| Brent, Henry Hub, WTI spot | U.S. Energy Information Administration (public domain), retrieved via FRED | Source: U.S. EIA |
| JPY/USD | Board of Governors of the Federal Reserve System, H.10 (public domain), retrieved via FRED | Source: Federal Reserve Board, H.10 |
| Import unit values (LNG, coal, crude) | 財務省貿易統計 (Ministry of Finance, Trade Statistics) | 出典：財務省貿易統計（加工して作成） |
| National holidays; economy watchers survey | 内閣府 (Cabinet Office), PDL1.0 | 出典：内閣府ホームページ（加工して作成） |
| JGB yields | 財務省 (Ministry of Finance) | 出典：財務省ホームページ（加工して作成） |
| Population, FIT/FIP capacity (weather weights) | 総務省統計局; 資源エネルギー庁 | 出典：総務省統計局、資源エネルギー庁（加工して作成） |

## Data you have to fetch yourself

These sources do not allow redistribution (or their terms could not be confirmed), so the files are not published.
The scripts in `data_scripts/` and the notes in `data_notes/` give the exact URLs, formats and the processing we used.

| Data | Where `xpdata.py` expects it | Download page | Build |
|---|---|---|---|
| Area supply-demand actuals (エリア需給実績), 9 transmission operators | `data/tso/{Area}.csv.gz` | Hokkaido https://denkiyoho.hepco.co.jp/area_jukyu_download.html · Tohoku https://setsuden.nw.tohoku-epco.co.jp/download.html · Tokyo https://www.tepco.co.jp/forecast/html/area_jukyu-j.html · Chubu https://powergrid.chuden.co.jp/denkiyoho/ · Hokuriku https://www.rikuden.co.jp/nw/denki-yoho/results_jyukyu.html · Kansai https://www.kansai-td.co.jp/denkiyoho/area-performance/index.html · Chugoku https://www.energia.co.jp/nw/jukyuu/eria_jukyu.html · Shikoku https://www.yonden.co.jp/nw/supply_demand/data_download.html · Kyushu https://www.kyuden.co.jp/td_area_jukyu/jukyu.html | `dl_tso_east3.sh` + `build_tso_east3.py` (Hokkaido, Tohoku, Tokyo), `build_cpk.py` (Chubu, Hokuriku, Kansai), `csk_build_tso.py` (Chugoku, Shikoku, Kyushu); see `data_notes/tso__NOTES_*.md` for each operator's file layout, units and encoding changes |
| Power plant outages (HJKS) | `data/hjks/outage_daily.csv.gz`, `outage_known_daily.csv.gz` | https://hjks.jepx.or.jp/hjks/ (outage list) | `build_hjks.py` (input: the JSON returned by the site's outage list, saved as `raw/outages_ajax_*.json`, and `raw/unit_list_ajax.json`) |
| Imbalance prices | `data/imbalance_raw/` | https://www.imbalanceprices-cs.jp/ | used only in side experiments |
| JKM / TTF futures (Yahoo Finance, CME) | `data/fuel_yahoo/` | not redistributable; used only in experiment E105 (`XP_FUELSRC=yahoo`) | — |
| European benchmark markets (epftoolbox) | `data/epf_bench_raw/` | https://github.com/jeslago/epftoolbox (downloads the data itself) | — |

Feature files derived from these restricted sources (for example the fundamental-model and unit-level features) are
not published either; the `mk_*.py` scripts rebuild them once the inputs are in place.

## Reproducibility notes

- Folds: `2023-12-05`, `2024-12-05`, `2025-12-05`, `2026-12-05` (each = the 365 days ending on that date).
- Weather: history uses ERA5; the target day uses the forecast issued the day before. Before 2025-11 some day-ahead
  forecast values are missing; the paper's runs fill them with a climatology (`XP_WFILL=clim`, `XP_WFILL_FROM` =
  fold start), never with the realised weather.
- Numbers can differ slightly between machines. LEAR's variable selection is sensitive to floating-point details: the
  same script on two machines (different NumPy versions) gave MAEs 1.1% apart for one area-year. Tree models differ
  by XGBoost version (see `x320_eval.py`). Compare against the published predictions first.
- JEPX occasionally revises past data, and TSOs revise actuals; rebuilt data may not match ours to the last digit.

## Licence

Code: MIT (see `../LICENSE`). Our predictions and result tables: CC BY 4.0. Third-party data: the terms and credits
listed above; they are not covered by our licences.

---

## 日本語の要約

このフォルダは、本サイトの JEPX スポット価格予測と論文の研究コード（ローリング・バックテスト、ベンチマーク
モデル、評価・DM 検定、データ収集スクリプト）です。再配布できるデータ（JEPX 価格・入札カーブ・時間前、
OCCTO、気象、燃料価格・為替、祝日など）と私たちの予測値は GitHub Release `open-data-2026-12-25` で公開し、
`python get_open_data.py` で取得できます。各データの出典表示は上の表のとおりです。

一般送配電事業者 9 社のエリア需給実績、HJKS の停止情報、インバランス料金、JKM などは利用規約上再配布できない
（または確認できない）ため含めていません。取得先 URL と加工手順は上の表、`data_scripts/`、`data_notes/` に
あります。これらが無くても、価格・暦・気象だけを使うモデル（base 設定、LEAR、決定木系ベンチマーク）は
そのまま実行できます。
