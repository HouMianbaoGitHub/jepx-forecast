# バックテスト（研究用コード）

サイトの「バックテスト」タブと README の数値を作ったスクリプトです（2026-12-06 実行）。

- `fetch_weather.py`：Open-Meteo から ERA5 実況（2016-03〜）と前日発表予報（Previous Runs API, 2025-11〜）を `weather/` に保存
- `common.py`：データ読み込み・分割（学習 2016-04-29〜2025-08-07，検証 2025-08-08〜12-05，テスト 2025-12-06〜2026-12-05）
- `run_classic.py price|weather`：Naive / LEAR / XGBoost
- `run_tf.py price|weather SEED THREADS`：Transformer（seed 0,1,2）
- `evaluate.py`：MAE・RMSE・rMAE と Diebold–Mariano 検定 → `results/`
- `launch_rest.sh`：並列実行の例

実行時のフォルダ構成：このフォルダの下に `jepx/`（JEPX の `spot_summary_YYYY.csv` と内閣府の祝日 CSV を UTF-8 で `holidays.csv` として保存）と `weather/` を置き、
`python fetch_weather.py` → `run_classic.py` / `run_tf.py` → `evaluate.py` の順に実行します。
