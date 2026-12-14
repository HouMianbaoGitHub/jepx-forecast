# JEPX スポット価格 翌日予測 / JEPX Day-ahead Price Forecast

JEPX スポット市場 9 エリアのエリアプライス（30 分 × 48 コマ）を、毎朝・入札締切（10:00 JST）前に予測して公開し、約定後に自動で採点する研究プロジェクトです。

Web: [日本語](https://houmianbaogithub.github.io/jepx-forecast/) · [English](https://houmianbaogithub.github.io/jepx-forecast/en/) · [中文](https://houmianbaogithub.github.io/jepx-forecast/zh/)

サイトのページは `site/index.template.html` から `python scripts/build_pages.py` で言語別に生成します（`docs/index.html`, `docs/en/`, `docs/zh/`, `docs/sitemap.xml`）。`docs/` の HTML は直接編集しないでください。

## 仕組み

| ワークフロー | 実行時刻（JST） | 内容 |
|---|---|---|
| `daily-forecast` | 毎日 08:30（予備 09:10） | 翌日の予測を `docs/data/forecasts/YYYY-MM-DD.{json,csv}` に発行。09:55 以降・約定済みの場合は発行しない |
| `daily-score` | 毎日 10:15〜11:45、13:30 | 約定結果と比較し `docs/data/track_record.json` に追記 |
| `weekly-retrain` | 毎週日曜 03:00 | 最新データで Transformer（3 seeds）と LEAR を再学習し `models/` を更新 |

すべて GitHub Actions 上で動き、サイトは GitHub Pages（`docs/`）で配信します。公開した予測は修正しません（git の履歴で検証可能）。

## モデル

- **Transformer**（本サイトの予測）：1 日 = 1 トークン、過去 28 日＋対象日に self-attention。9 エリア共通モデル、約 9 万パラメータ、3 seeds 平均。
- **LEAR**：asinh 変換＋Lasso（Lago et al., 2021, *Applied Energy* 293:116983）。比較用。
- **Naive**：月・土・日は前週同日、それ以外は前日の同時刻。

入力：前日までのエリアプライス・システムプライス・約定量、カレンダー（祝日・お盆・年末年始）、各エリア代表都市の気温・日射量・風速（過去は ERA5 再解析、対象日は最新予報）。

## バックテスト（2025-12-06〜2026-12-05，365 日，再学習なし）

| モデル | MAE（円/kWh） | rMAE |
|---|---|---|
| Naive | 3.76 | 1.000 |
| LEAR＋気象予報 | 2.90 | 0.772 |
| XGBoost＋気象予報 | 2.94 | 0.782 |
| **Transformer＋気象予報** | **2.70** | **0.719** |

対象日の気象は「前日に発表された予報」（Open-Meteo Previous Runs API）を使用。詳細は `research/`（`results/metrics.csv`，`results/dm_pvalues.csv`）。

## ローカル実行

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts/train.py            # 学習（数十分）
python scripts/forecast.py         # 翌日予測（締切前のみ発行。--target/--force で検証用バックフィル）
python scripts/score.py            # 採点
python scripts/build_static.py     # backtest.json / method.json の再生成
```

## データ出典・ライセンス

- 価格：日本卸電力取引所（JEPX）https://www.jepx.jp/ 。JEPX の生データ（CSV）は本リポジトリに含めず、実行時に JEPX から取得します。
- 入札カーブ：JEPX。広域予備率：電力広域的運営推進機関（OCCTO）広域予備率Web公表システム。発電所停止情報：JEPX 発電情報公開システム（HJKS）。いずれも修正層（v2.6）で使い、生データは本リポジトリに含めず実行時に取得します。
- エリア需給実績：一般送配電事業者 9 社。燃料価格（IMF 一次産品価格）・為替（米連邦準備制度理事会）：FRED（セントルイス連邦準備銀行）。いずれも需給モデル（v2.7）で使い、生データは本リポジトリに含めず実行時に取得します。需給モデルの静的パラメータ（発電効率など）は非公開のデータリポジトリにあり、無い環境では v2.6 の修正層で予測します。
- 気象：Open-Meteo（CC BY 4.0）。祝日：内閣府。
- 本サイト・本リポジトリの予測データは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)、プログラムは [MIT](LICENSE) で公開します。実績価格の著作権は JEPX、気象データは Open-Meteo に帰属し、これらのライセンスの対象外です。
- 本リポジトリの予測は研究目的であり、投資・取引の助言ではありません。
