# JEPX スポット価格 翌日予測 / JEPX Day-ahead Price Forecast / JEPX 日前电价预测

[日本語](#日本語) · [English](#english) · [中文](#中文)

## 日本語

JEPX スポット市場 9 エリアのエリアプライス（30 分 × 48 コマ）を、毎朝・入札締切（10:00 JST）前に予測して公開し、約定後に自動で採点する研究プロジェクトです。現在のモデルは v2.7（2026-12-16 受渡分から）です。

Web: [日本語](https://houmianbaogithub.github.io/jepx-forecast/)

サイトのページは `site/index.template.html` から `python scripts/build_pages.py` で言語別に生成します（`docs/index.html`, `docs/en/`, `docs/zh/`, `docs/sitemap.xml`）。`docs/` の HTML は直接編集しないでください。

### 仕組み

| ワークフロー | 実行時刻（JST） | 内容 |
|---|---|---|
| `daily-forecast` | 毎日 06:07〜09:37（15 分おきに試行） | 翌日の予測を `docs/data/forecasts/YYYY-MM-DD.{json,csv}` に発行（通常 06:15 頃）。発行済みなら何もしない。09:55 以降・約定済みの場合は発行しない |
| `daily-score` | 毎日 10:17〜17:47（30 分おき） | 約定結果と比較し `docs/data/track_record.json` に追記 |
| `weekly-retrain` | 毎週日曜 03:00 | Transformer アンサンブル（6 構造）と LEAR を最新データで再学習し `models/` を更新 |
| `monthly-retrain-correction` | 毎月 2 日 04:00 | 修正層（XGBoost）を再学習（`models/corr`, `models/corr_f`） |
| `watchdog` | 毎日 09:50 | 翌日の予測が締切前に発行されていなければ通知 |

すべて GitHub Actions 上で動き、サイトは GitHub Pages（`docs/`）で配信します。公開した予測は修正しません（git の履歴で検証可能）。

### モデル（v2.7）

1. **Transformer アンサンブル（Transformer ×6、旧称 P3）**：1 日 = 1 トークン、過去の日トークン列＋対象日に self-attention をかけ、48 コマを同時に出力。構造の異なる 6 本（基本形、隣接エリア入り、前日同コマへの補正出力、過去 14 日参照の 3 本）の等重み平均。9 エリア共通モデル。
2. **修正層（XGBoost）**：Transformer アンサンブルの誤差を予測して足す。説明変数は前日の入札カーブの傾き、OCCTO 広域予備率（翌々日断面）、HJKS の公表済み停止、気象の変化、直近の価格、カレンダー、下の需給モデルの出力など。全期間と直近 180・365・730 日の 4 モデルの平均。
3. **需給モデル**：9 エリア・10 連系線・火力約 320 基のメリットオーダー線形計画（PyPSA＋HiGHS，1 日 × 48 コマ）を毎朝解き、エリアの限界費用・供給余力などを修正層に渡す。失敗した日は v2.6 の修正層（需給モデルなし）で予測。
4. **バイアス補正**：直近 7 日の誤差の中央値（エリア × 3 時間帯）の半分を足す。
5. **下限判定**：約定価格が 0.01 円/kWh になる確率が 50% 以上のコマは 0.01 円とする。

比較用に **LEAR**（asinh 変換＋Lasso，Lago et al., 2021, *Applied Energy* 293:116983）と **Naive**（月・土・日は前週同日、それ以外は前日の同時刻）も毎日発行します。

入力：前日までのエリアプライス・システムプライス・約定量、カレンダー、各エリアの気温・日射量・風速（過去は再解析値、対象日は最新予報）、JEPX 入札カーブ、OCCTO 広域予備率、HJKS 停止情報、一般送配電事業者 9 社のエリア需給実績、月次の燃料価格と為替。

### バックテスト（2025-12-06〜2026-12-05，365 日，30 日ごとに再学習）

| モデル | MAE（円/kWh） | rMAE |
|---|---|---|
| Naive | 3.76 | 1.000 |
| LEAR | 2.83 | 0.753 |
| 旧 Transformer（1 構造 × 3 seeds） | 2.54 | 0.676 |
| Transformer ×6 | 2.43 | 0.648 |
| Transformer ×6＋バイアス補正（v2.5） | 2.37 | 0.632 |
| Transformer ×6＋修正層＋バイアス補正＋下限判定（v2.6） | 2.23 | 0.593 |
| **v2.6＋需給モデル（v2.7，本サイトの予測）** | **2.21** | **0.589** |

v2.7 と v2.6 の差は Diebold–Mariano 検定で有意（t = −3.8，p < 0.001）。ただし修正層の変数と需給モデルの設定は同じ期間を見ながら選んだため、実運用の改善幅はこれより小さくなる可能性があります。詳細はサイトの「手法」ページと `docs/data/backtest_p3.json`。

### ローカル実行

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts/train_p3.py                  # Transformer アンサンブルの学習（--members で構造を指定）
python scripts/train.py --only-lear         # LEAR の学習
python scripts/train_corr.py --data <dir>   # 修正層の学習（非公開データリポジトリが必要）
python scripts/forecast.py                  # 翌日予測（締切前のみ発行。--target/--force で検証用バックフィル）
python scripts/score.py                     # 採点
python scripts/build_static.py              # backtest.json / method.json の再生成
python scripts/build_pages.py               # 3 言語のページを生成
```

需給モデルの静的パラメータ（発電効率など）と修正層の再学習用の特徴量履歴は非公開のデータリポジトリにあり、環境変数 `JEPX_DATA_DIR` で場所を指定します。無い環境では需給モデルを使わず v2.6 の修正層で予測します（修正層の月次再学習もできません）。

### データ出典・ライセンス

- 価格：日本卸電力取引所（JEPX）https://www.jepx.jp/ 。予測システムは実行時に JEPX から取得します。研究用に、JEPX の価格・入札カーブ・時間前のデータ（加工済み、出典：日本卸電力取引所）を OCCTO・気象・燃料価格などと一緒に GitHub Release `open-data-2026-12-25` で公開しています（研究コードと取得方法は [experiments/](experiments/README.md)）。
- 入札カーブ：JEPX。広域予備率：電力広域的運営推進機関（OCCTO）広域予備率Web公表システム。発電所停止情報：JEPX 発電情報公開システム（HJKS）。いずれも修正層（v2.6）で使い、生データは本リポジトリに含めず実行時に取得します。
- エリア需給実績：一般送配電事業者 9 社。燃料価格（IMF 一次産品価格）・為替（米連邦準備制度理事会）：FRED（セントルイス連邦準備銀行）。いずれも需給モデル（v2.7）で使い、生データは本リポジトリに含めず実行時に取得します。需給モデルの静的パラメータ（発電効率など）は非公開のデータリポジトリにあり、無い環境では v2.6 の修正層で予測します。
- 気象：Open-Meteo（CC BY 4.0）。祝日：内閣府。
- 本サイト・本リポジトリの予測データは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)、プログラムは [MIT](LICENSE) で公開します。実績価格の著作権は JEPX、気象データは Open-Meteo に帰属し、これらのライセンスの対象外です。
- 本リポジトリの予測は研究目的であり、投資・取引の助言ではありません。

---

## English

A research project that forecasts JEPX spot (day-ahead) area prices for all 9 areas (48 half-hour slots), publishes the forecast every morning before gate closure (10:00 JST), and scores it automatically once the market has cleared. The current model is v2.7 (from delivery date 2026-12-16).

Web: [English](https://houmianbaogithub.github.io/jepx-forecast/en/)

### How it runs

| Workflow | Time (JST) | What it does |
|---|---|---|
| `daily-forecast` | daily 06:07–09:37 (tries every 15 min) | Issues the next day's forecast to `docs/data/forecasts/YYYY-MM-DD.{json,csv}` (usually around 06:15). Does nothing if already issued; never issues after 09:55 or once the market has cleared |
| `daily-score` | daily 10:17–17:47 (every 30 min) | Compares with cleared prices and appends to `docs/data/track_record.json` |
| `weekly-retrain` | Sundays 03:00 | Retrains the Transformer ensemble (6 variants) and LEAR on the latest data and updates `models/` |
| `monthly-retrain-correction` | 2nd of each month 04:00 | Retrains the XGBoost correction layer (`models/corr`, `models/corr_f`) |
| `watchdog` | daily 09:50 | Alerts if the next day's forecast has not been issued before the deadline |

Everything runs on GitHub Actions and the site is served by GitHub Pages (`docs/`). Published forecasts are never revised (verifiable in the git history).

### Model (v2.7)

1. **Transformer ensemble (Transformer ×6, formerly called P3)**: one day = one token; self-attention over past day tokens plus the target day, outputting all 48 slots at once. Equal-weight average of 6 variants (base, with neighbouring areas, a residual on the previous day's same slot, and three that look back 14 days). One model shared by all 9 areas.
2. **Correction layer (XGBoost)**: predicts the ensemble's error and adds it. Features include the slope of the previous day's bid curves, OCCTO reserve margins (for two days ahead), outages announced on HJKS, weather changes, recent prices, calendar, and outputs of the fundamental model below. Average of 4 models trained on all data and on the last 180, 365 and 730 days.
3. **Fundamental model**: a merit-order linear program for 9 areas, 10 interconnectors and about 320 thermal units (PyPSA + HiGHS, one day × 48 slots), solved every morning; area marginal costs, spare capacity etc. are passed to the correction layer. On days it fails, the v2.6 correction layer (without the fundamental model) is used.
4. **Bias correction**: adds half the median error of the last 7 days (per area × 3-hour block).
5. **Floor check**: slots with a ≥ 50% probability of clearing at 0.01 yen/kWh are set to 0.01 yen.

For comparison, **LEAR** (asinh transform + Lasso; Lago et al., 2021, *Applied Energy* 293:116983) and **Naive** (same day last week on Mon/Sat/Sun, otherwise the previous day's same slot) are also published daily.

Inputs: area prices, system price and volumes up to the previous day; calendar; temperature, irradiance and wind speed for each area (reanalysis for the past, latest forecast for the target day); JEPX bid curves; OCCTO reserve margins; HJKS outage notices; area demand/supply actuals from the 9 transmission system operators; monthly fuel prices and exchange rates.

### Backtest (2025-12-06 to 2026-12-05, 365 days, refitted every 30 days)

| Model | MAE (yen/kWh) | rMAE |
|---|---|---|
| Naive | 3.76 | 1.000 |
| LEAR | 2.83 | 0.753 |
| Old Transformer (1 variant × 3 seeds) | 2.54 | 0.676 |
| Transformer ×6 | 2.43 | 0.648 |
| Transformer ×6 + bias correction (v2.5) | 2.37 | 0.632 |
| Transformer ×6 + correction layer + bias correction + floor check (v2.6) | 2.23 | 0.593 |
| **v2.6 + fundamental model (v2.7, the forecasts on this site)** | **2.21** | **0.589** |

The difference between v2.7 and v2.6 is significant in a Diebold–Mariano test (t = −3.8, p < 0.001). However, the correction-layer features and the fundamental-model settings were chosen while looking at this same period, so the improvement in live operation may be smaller. See the site's Method page and `docs/data/backtest_p3.json` for details.

### Running locally

Same commands as in the Japanese section above. The fundamental model's static parameters (plant efficiencies etc.) and the feature history used to retrain the correction layer live in a private data repository, located via the `JEPX_DATA_DIR` environment variable. Without it, forecasts use the v2.6 correction layer without the fundamental model (and the monthly correction-layer retrain is not possible).

### Data sources and licence

- Prices: Japan Electric Power Exchange (JEPX) https://www.jepx.jp/ . The forecasting system fetches them at run time. For research, processed JEPX prices, bid curves and intraday data (source: JEPX), together with OCCTO, weather and fuel-price data, are published as the GitHub Release `open-data-2026-12-25`; research code and fetch instructions are in [experiments/](experiments/README.md).
- Bid curves: JEPX. Reserve margins: OCCTO (Organization for Cross-regional Coordination of Transmission Operators). Plant outage notices: JEPX HJKS. All are used in the correction layer; raw data is not included and is fetched at run time.
- Area demand/supply actuals: the 9 general transmission and distribution operators. Fuel prices (IMF primary commodity prices) and exchange rates (Federal Reserve Board): via FRED (Federal Reserve Bank of St. Louis). Used in the fundamental model; raw data is not included and is fetched at run time.
- Weather: Open-Meteo (CC BY 4.0). Holidays: Cabinet Office, Japan.
- Forecast data on this site and in this repository are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code under [MIT](LICENSE). Copyright in actual prices belongs to JEPX and weather data to Open-Meteo; these are not covered by those licences.
- Forecasts in this repository are for research only and are not investment or trading advice.

---

## 中文

本研究项目预测 JEPX 日前现货市场 9 个供电区的分区电价（每天 48 个 30 分钟时段），每天早上在申报截止（日本时间 10:00）前发布，出清后自动评分。当前模型为 v2.7（自运行日 2026-12-16 起）。

Web: [中文](https://houmianbaogithub.github.io/jepx-forecast/zh/)

### 运行方式

| 工作流 | 运行时间（日本时间） | 内容 |
|---|---|---|
| `daily-forecast` | 每天 06:07–09:37（每 15 分钟尝试一次） | 把次日预测发布到 `docs/data/forecasts/YYYY-MM-DD.{json,csv}`（通常在 06:15 左右）。已发布则跳过；09:55 以后或已出清时不再发布 |
| `daily-score` | 每天 10:17–17:47（每 30 分钟） | 与出清价格比较，追加到 `docs/data/track_record.json` |
| `weekly-retrain` | 每周日 03:00 | 用最新数据重新训练 Transformer 集成（6 种结构）和 LEAR，更新 `models/` |
| `monthly-retrain-correction` | 每月 2 日 04:00 | 重新训练 XGBoost 修正层（`models/corr`、`models/corr_f`） |
| `watchdog` | 每天 09:50 | 若次日预测在截止前仍未发布则发出通知 |

全部在 GitHub Actions 上运行，网站由 GitHub Pages（`docs/`）提供。已发布的预测不再修改（可在 git 历史中核对）。

### 模型（v2.7）

1. **Transformer 集成（Transformer ×6，旧称 P3）**：一天为一个 token，对过去各天的 token 和目标日做 self-attention，一次输出 48 个时段。6 种结构（基本型、加入相邻供电区、在前一天同时段基础上输出修正量、回看 14 天的 3 种）等权平均。9 个供电区共用一个模型。
2. **修正层（XGBoost）**：预测 Transformer 集成的误差并加上。特征包括前一天申报曲线的斜率、OCCTO 广域备用率（后天断面）、HJKS 已公布的停机、天气变化、近期电价、日历，以及下面基本面模型的输出。用全部数据和最近 180、365、730 天各训练一个模型，取 4 个模型的平均。
3. **基本面模型**：每天早上求解一个覆盖 9 个供电区、10 条联络线、约 320 台火电机组的优先顺序（merit order）线性规划（PyPSA + HiGHS，1 天 × 48 时段），把各供电区的边际成本、备用容量等交给修正层。求解失败的日子改用 v2.6 的修正层（不含基本面模型）。
4. **偏差修正**：加上最近 7 天误差中位数（按供电区 × 3 小时时段）的一半。
5. **下限判定**：成交价为 0.01 日元/kWh 的概率不低于 50% 的时段，预测设为 0.01 日元。

作为对照，每天还发布 **LEAR**（asinh 变换 + Lasso；Lago et al., 2021, *Applied Energy* 293:116983）和 **Naive**（周一、周六、周日用上周同一天，其余用前一天同一时段）。

输入：截至前一天的分区电价、系统电价和成交量；日历；各供电区的气温、日照和风速（过去用再分析数据，目标日用最新预报）；JEPX 申报曲线；OCCTO 广域备用率；HJKS 停机信息；9 家一般输配电企业的区域供需实绩；月度燃料价格和汇率。

### 回测（2025-12-06 至 2026-12-05，365 天，每 30 天重新训练）

| 模型 | MAE（日元/kWh） | rMAE |
|---|---|---|
| Naive | 3.76 | 1.000 |
| LEAR | 2.83 | 0.753 |
| 旧 Transformer（1 种结构 × 3 个随机种子） | 2.54 | 0.676 |
| Transformer ×6 | 2.43 | 0.648 |
| Transformer ×6 + 偏差修正（v2.5） | 2.37 | 0.632 |
| Transformer ×6 + 修正层 + 偏差修正 + 下限判定（v2.6） | 2.23 | 0.593 |
| **v2.6 + 基本面模型（v2.7，本网站的预测）** | **2.21** | **0.589** |

v2.7 与 v2.6 的差异在 Diebold–Mariano 检验中显著（t = −3.8，p < 0.001）。但修正层的特征和基本面模型的设定是在观察同一期间的结果时选定的，实际运行中的改进幅度可能更小。详见网站的“方法”页面和 `docs/data/backtest_p3.json`。

### 本地运行

命令与上面日语部分相同。基本面模型的静态参数（发电效率等）和修正层再训练所需的特征历史放在非公开的数据仓库中，用环境变量 `JEPX_DATA_DIR` 指定位置。没有该仓库时，不使用基本面模型，改用 v2.6 的修正层预测（也无法进行修正层的月度再训练）。

### 数据来源与许可

- 电价：日本电力交易所（JEPX）https://www.jepx.jp/ 。本仓库不包含 JEPX 原始数据（CSV），运行时从 JEPX 获取。
- 申报曲线：JEPX。广域备用率：电力广域运营推进机构（OCCTO）。发电厂停机信息：JEPX 发电信息公开系统（HJKS）。均用于修正层；原始数据不包含在本仓库中，运行时获取。
- 区域供需实绩：9 家一般输配电企业。燃料价格（IMF 初级商品价格）和汇率（美联储理事会）：经由 FRED（圣路易斯联邦储备银行）获取。用于基本面模型；原始数据不包含在本仓库中，运行时获取。
- 气象：Open-Meteo（CC BY 4.0）。节假日：日本内阁府。
- 本网站和本仓库的预测数据以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布，程序以 [MIT](LICENSE) 发布。实际电价的著作权归 JEPX，气象数据归 Open-Meteo，不在上述许可范围内。
- 本仓库的预测仅供研究，不构成投资或交易建议。
