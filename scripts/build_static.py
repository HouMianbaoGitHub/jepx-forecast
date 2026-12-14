# -*- coding: utf-8 -*-
"""バックテスト結果と手法説明を docs/data/backtest.json, method.json に書き出す（研究結果が変わった時だけ実行）。"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from jepxfc import data as dt

R = dt.ROOT; DOCS = os.path.join(R, "docs", "data")
m = pd.read_csv(os.path.join(R, "research", "results", "metrics.csv"), index_col=0, encoding="utf-8-sig")
ROWS = [("Naive", "Naive（前週/前日の同時刻）", "Naive (same slot, previous week/day)", "--naive", True),
        ("LEAR_price", "LEAR（価格のみ）", "LEAR (prices only)", None, False),
        ("XGBoost_price", "XGBoost（価格のみ）", "XGBoost (prices only)", None, False),
        ("Transformer_price", "Transformer（価格のみ）", "Transformer (prices only)", None, False),
        ("LEAR_weather_fc", "LEAR＋気象予報", "LEAR + weather forecast", "--lear", True),
        ("XGBoost_weather_fc", "XGBoost＋気象予報", "XGBoost + weather forecast", "--xgb", True),
        ("Transformer_weather_fc", "Transformer＋気象予報（旧版：2026-12-11 までのサイト予測）", "Transformer + weather forecast (previous site model, until 2026-12-11)", "--tf", True)]
ZH_LABEL = {'Naive': '朴素预测（上周或前一天同一时段）', 'LEAR_price': 'LEAR（仅电价）', 'XGBoost_price': 'XGBoost（仅电价）', 'Transformer_price': 'Transformer（仅电价）', 'LEAR_weather_fc': 'LEAR + 天气预报', 'XGBoost_weather_fc': 'XGBoost + 天气预报', 'Transformer_weather_fc': 'Transformer + 天气预报（旧版：2026-12-11 之前的本站预测）'}
# nMAE 用：テスト期間の平均約定価格（9 エリア・全コマ）
dates, AP, _, _ = dt.load_prices()
tm = (dates >= "2025-12-06") & (dates <= "2026-12-05"); PM = float(AP[tm].mean())
rows = []
for key, ja, en, color, chart in ROWS:
    r = {c: round(float(m.loc[key, c]), 4) for c in dt.AREAS + ["MAE", "RMSE", "rMAE"]}
    r["nMAE"] = round(100 * r["MAE"] / PM, 2)
    r.update(key=key, label={"ja": ja, "en": en, "zh": ZH_LABEL[key]}, chart=chart, color=color or "--ref"); rows.append(r)
json.dump({"test_start": "2025-12-06", "test_end": "2026-12-05", "mean_price": round(PM, 3), "rows": rows}, open(os.path.join(DOCS, "backtest.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

METHOD = {
"ja": """
<h2>何を予測しているか</h2>
<p>JEPX スポット市場（一日前市場）の 9 エリアのエリアプライス（30 分 × 48 コマ）を、受渡日の前日朝（JST 8:30 頃、入札締切 10:00 より前）に予測して公開します。約定結果の公表後、自動で採点し「予測実績」に追加します。公開後の予測は修正しません。</p>
<h2>使っている情報</h2>
<ul>
<li>前日までのエリアプライス・システムプライス・約定量（JEPX）</li>
<li>カレンダー（曜日、祝日、お盆、年末年始、季節）</li>
<li>修正層で使う公開データ（2026-12-16 受渡分から）：JEPX の入札カーブ（前日受渡分）、OCCTO 広域予備率の翌々日断面（エリアの供給力・需要の見通しを含む）、HJKS（発電情報公開システム）の発電所停止情報のうち入札締切までに公表されたもの。</li>
<li>各エリアの気温・日射量・風速（Open-Meteo）：過去は再解析値、対象日は最新の予報。Transformer では複数地点を人口（気温）・太陽光設備容量（日射量）・風力設備容量（風速）で加重平均した値、LEAR では代表都市の値を使います。</li>
</ul>
<h2>モデル</h2>
<p><b>Transformer ×6（P3）</b>：1 日を 1 トークンとし、過去の日トークン列＋対象日のトークンに自己注意（self-attention）をかけ、対象日の 48 コマを同時に出力します。構造の異なる 6 本（基本形、隣接エリアの価格・気象を加えたもの、前日同コマ価格への補正として出力するもの、ハイパーパラメータ探索で選んだ過去 14 日参照の 3 本）を個別に学習し、等重み平均を予測値とします。いずれも 9 エリア共通のモデル（エリア埋め込み付き）で、学習時も対象日の気象には前日発表の予報を使います（運用と同じ条件）。毎週、直近までのデータで再学習します。2026-12-12 受渡分から使用しており、それ以前は 1 構造（乱数シード 3 つの平均）の Transformer でした。構造の詳細は「モデル構造」ページにあります。</p>
<p><b>修正層</b>（2026-12-16 受渡分から）：P3 の誤差（約定価格 − P3）を XGBoost で予測し、P3 に足します。説明変数は、前日の入札カーブ上で P3 の予測価格の位置から ±1・2 GW 動いたときの価格変化（供給曲線の傾き）、OCCTO の広域予備率とエリアの供給力・需要の見通しとその前日からの変化、HJKS で公表済みの停止容量（燃料別・新規分）、気象の前日からの変化や日射のランプ、直近の価格と高値の頻度、カレンダーです。全期間のモデルと直近 180・365・730 日だけで学習したモデルの 4 本の平均を使います。</p>
<p><b>バイアス補正</b>（2026-12-16 受渡分から）：直近 7 日の「約定価格 − 修正層の後の予測」の中央値をエリア × 3 時間帯ごとに求め、その半分を足します。直近 7 日の約定価格は予測時点で公表済みの情報です。</p>
<p><b>下限判定</b>（2026-12-16 受渡分から）：約定価格が下限の 0.01 円/kWh になる確率を XGBoost の分類モデルで求め、50% 以上のコマは予測を 0.01 円にします。</p>
<p><b>比較用</b>：LEAR（asinh 変換＋Lasso，Lago ほか 2021）と Naive（月・土・日は前週同日、それ以外は前日の同時刻）。</p>
<h2>バックテストの要点</h2>
<p>2025-12-06〜2026-12-05 の 365 日（本番と同じく 30 日ごとに再学習、LEAR は毎日再学習）で、P3 の MAE は 2.43 円/kWh（Naive 比 0.65）、旧 Transformer は 2.54、LEAR は 2.83 円/kWh でした。P3 と LEAR、P3 と旧 Transformer の差はいずれも Diebold–Mariano 検定で有意（p&lt;0.001）です。改善は主に日中（8〜17 時）で、日射量と価格の非線形な関係を捉えているためと考えられます。Transformer は過去の複数日を参照し 9 エリアのデータを共有している点も比較モデルと異なり、改善がアーキテクチャ自体によるものかは切り分けていません。バイアス補正後の MAE は 2.37 円/kWh（Naive 比 0.63）で、補正前より 2.4% 小さく、差は有意です（Diebold–Mariano 検定 t = −5.9，p&lt;0.001）。2022〜2026 年の 5 つのテスト年のいずれでも補正後の方が小さくなりました。修正層・バイアス補正・下限判定をすべて入れた本サイトの予測（2026-12-16 受渡分から）は MAE 2.23 円/kWh（Naive 比 0.59）で、バイアス補正だけの場合より 6.2% 小さく（Diebold–Mariano 検定 t = −11.9，p&lt;0.001）、9 エリアすべてと、修正層を評価できる 4 つのテスト年（2023〜2026 年）のすべてで改善しました。この期間には修正層の学習に使った期間は含まれません（30 日ごとに、その時点までのデータだけで再学習）。ただし、修正層に入れる変数は同じ期間のバックテストを見ながら選んだため、実運用の改善幅はこれより小さくなる可能性があります。</p>
<h2>高価格アラート</h2>
<p>各エリア・各コマについて、P3 の予測値そのものが 30 円/kWh 以上なら「警告」、27.5 円以上なら「注意」として表示します（予測の色が濃いほど予測価格が高い）。2026-12-11 までは XGBoost の分類モデルで 30 円以上になる確率を出していましたが、同じアウトオブサンプルの予測（2025-12-06〜2026-12-05，30 円以上のコマは全体の 8.2%）で比べると、予測値の閾値の方が的中率が高く（警告の的中率 86%・捕捉率 57%；確率モデルは 50% 以上で 82%・59%）、45 円以上の高騰の識別では明らかに優れていた（PR 曲線下面積 0.45 対 0.31）ため切り替えました。「注意」まで含めると的中率 73%・捕捉率 73% です。高価格がまれな時期（2025 年は 0.6%）にはどちらの方法でも捕捉率が大きく下がります。価格がどこまで上がるかではなく「高くなる可能性」を示す参考情報です。2026-12-16 受渡分からは、修正層・バイアス補正・下限判定の後の予測値で判定します（同じ期間で警告の的中率 83%・捕捉率 66%，注意まで含めると 69%・80%）。</p>
<h2>限界</h2>
<ul><li>燃料価格・連系線の空容量・発電計画の詳細は使っていません（需給の見通しは OCCTO の広域予備率、停止は HJKS の公表分だけ）。HJKS の停止情報は公表後に修正されることがあり、学習データには修正後の内容が入っています。</li>
<li>市場環境が大きく変わる時期（燃料価格の急変、需給ひっ迫）には誤差が大きくなります。</li></ul>
<h2>免責事項</h2>
<p>本サイトの予測は研究目的で公開しているものであり、投資・取引その他の判断の助言ではありません。正確性・完全性は保証せず、本サイトの情報に基づく一切の損害について責任を負いません。</p>
<h2>データ出典</h2>
<p>価格・入札カーブ：日本卸電力取引所（JEPX）<a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>。広域予備率：電力広域的運営推進機関（OCCTO）<a href="https://web-kohyo.occto.or.jp/kks-web-public/" target="_blank" rel="noopener">広域予備率Web公表システム</a>。発電所の停止情報：JEPX 発電情報公開システム（HJKS）<a href="https://hjks.jepx.or.jp/hjks/" target="_blank" rel="noopener">https://hjks.jepx.or.jp/hjks/</a>。気象：Open-Meteo（CC BY 4.0）。祝日：内閣府。入札カーブ・予備率・停止情報の生データはリポジトリに保存せず、予測のたびに取得します。</p>
<h2>ライセンス</h2>
<ul><li>本サイトの予測データ（予測値・誤差・確率）：<a href="https://creativecommons.org/licenses/by/4.0/deed.ja" target="_blank" rel="noopener">CC BY 4.0</a>。出典（本サイト名と URL）を明示すれば、商用を含め自由に利用・改変・再配布できます。</li>
<li>プログラム（<a href="https://github.com/HouMianbaoGitHub/jepx-forecast" target="_blank" rel="noopener">GitHub</a>）：<a href="https://github.com/HouMianbaoGitHub/jepx-forecast/blob/main/LICENSE" target="_blank" rel="noopener">MIT</a>。</li>
<li>約定価格の著作権は JEPX に、気象データは Open-Meteo に帰属し、上記ライセンスの対象外です。約定価格を利用する場合は、JEPX の定めに従い出所を明示してください。</li></ul>
<h2>データの利用</h2>
<p>画面のデータはすべて静的ファイルとして取得できます（登録不要）。</p>
<ul><li><code>data/forecast_latest.json</code>：最新の予測（発行時刻、全エリア × 48 コマ）</li>
<li><code>data/forecasts/YYYY-MM-DD.csv</code>（および <code>.json</code>）：各受渡日の予測。列：date, slot（1〜48）, time（コマ開始時刻 JST）, area, transformer, lear, naive（円/kWh）</li>
<li><code>data/history/YYYY-MM.json</code>：月ごとの約定価格・予測・誤差（「履歴」タブの CSV / JSON ボタンからも取得できます）</li></ul>
<p>公開済みの予測は後から修正しません。ファイル形式は予告なく変わることがあります。</p>
<h2>引用</h2>
<p>研究等で利用する場合は、次のように記載してください：<br><code>JEPX エリアプライス予測（研究用）, https://houmianbaogithub.github.io/jepx-forecast/（閲覧日 YYYY-MM-DD）</code><br>リポジトリには引用情報（<code>CITATION.cff</code>）があります。</p>
<h2>プライバシー</h2>
<p>本サイトは Cookie を使わず、個人情報を収集しません。累計アクセス数の集計には <a href="https://www.goatcounter.com/" target="_blank" rel="noopener">GoatCounter</a>（Cookie を使わず、IP アドレスなど個人を識別できる情報を保存しないアクセス解析）を使い、ページ下部に表示しています。また、表示のために Google Fonts（フォント）と jsDelivr（グラフ描画ライブラリ）から読み込んでおり、ホスティングは GitHub Pages です。これらの事業者には、通常の通信として IP アドレス等が送信されます。</p>
<h2>お問い合わせ</h2>
<p>不具合の報告や質問は <a href="https://github.com/HouMianbaoGitHub/jepx-forecast/issues" target="_blank" rel="noopener">GitHub Issues</a>、またはメール（<a href="mailto:zhangtuo217@gmail.com">zhangtuo217@gmail.com</a>）にお寄せください。</p>
""",
"en": """
<h2>What is forecast</h2>
<p>The 9 JEPX spot (day-ahead) area prices, 48 half-hour slots, published on the morning before delivery (around 08:30 JST, before the 10:00 gate closure). After JEPX publishes the results, forecasts are scored automatically and added to the track record. Published forecasts are never revised.</p>
<h2>Inputs</h2>
<ul><li>Area prices, system price and cleared volume up to the previous day (JEPX)</li>
<li>Calendar (weekday, national holidays, Obon, New Year, season)</li>
<li>Public data used by the correction layer (from delivery day 2026-12-16): JEPX bid curves (previous delivery day), the OCCTO wide-area reserve margin published two days ahead (including area supply and demand outlooks), and power-plant outages from HJKS (the JEPX power-plant information platform) published before the bidding deadline.</li>
<li>Temperature, solar irradiance and wind speed (Open-Meteo): reanalysis for the past, latest forecast for the delivery day. The Transformer uses several points per area weighted by population (temperature), solar capacity (irradiance) and wind capacity (wind speed); LEAR uses one city per area.</li></ul>
<h2>Model</h2>
<p><b>Transformer ×6 (P3)</b>: each day is one token; self-attention over past day tokens plus the delivery-day token outputs all 48 slots at once. Six structurally different models (the base model, one that adds neighbouring areas' prices and weather, one that outputs a correction to the previous day's price for the same slot, and three structures from a hyperparameter search that look back 14 days) are trained separately and averaged with equal weights. Each is one model shared by all 9 areas (area embedding), and training uses the day-ahead weather forecast for the target day, as in operation. Retrained weekly on the latest data. Used from delivery day 2026-12-12; before that the site used a single-structure Transformer (mean of 3 random seeds). See the “Model architecture” page for details.</p>
<p><b>Correction layer</b> (from delivery day 2026-12-16): an XGBoost model predicts the P3 error (cleared price − P3), which is added to P3. Its inputs are the price change for a ±1 or 2 GW shift on the previous day’s bid curve around the P3 forecast price (the local slope of the supply curve), the OCCTO reserve margin and area supply/demand outlooks and their change from the previous day, outage capacity already published on HJKS (by fuel, and newly announced), day-to-day changes in the weather and solar ramps, recent prices and the frequency of high prices, and the calendar. The forecast is the mean of four models: one trained on all data and three trained on the last 180, 365 and 730 days.</p>
<p><b>Bias correction</b> (from delivery day 2026-12-16): for each area and 3-hour block, the median of “cleared price − forecast after the correction layer” over the last 7 days is computed and half of it is added. The cleared prices of those 7 days are already published when the forecast is made.</p>
<p><b>Floor check</b> (from delivery day 2026-12-16): an XGBoost classifier estimates the probability that the price clears at the 0.01 JPY/kWh floor; slots at 50% or more are set to 0.01 JPY.</p>
<p><b>Benchmarks</b>: LEAR (asinh-transformed Lasso, Lago et al. 2021) and naive (same slot a week earlier on Mon/Sat/Sun, otherwise a day earlier).</p>
<h2>Backtest highlights</h2>
<p>Over 365 days (2025-12-06 to 2026-12-05; refit every 30 days as in production, LEAR recalibrated daily) P3 reached an MAE of 2.43 JPY/kWh (0.65 of naive), versus 2.54 for the previous Transformer and 2.83 for LEAR. Both differences (P3 vs LEAR, P3 vs the previous Transformer) are significant in Diebold–Mariano tests (p&lt;0.001). The gain is concentrated in daytime (08–17h), consistent with a non-linear irradiance–price relation. The Transformer also sees several past days and pools all areas, so the gain is not attributed to the architecture alone. With the bias correction the MAE is 2.37 JPY/kWh (0.63 of naive), 2.4% lower than without it, a significant difference (Diebold–Mariano t = −5.9, p&lt;0.001); the corrected forecast was better in each of the five test years 2022–2026. The full forecast of this site (from delivery day 2026-12-16), with the correction layer, the bias correction and the floor check, reached an MAE of 2.23 JPY/kWh (0.59 of naive), 6.2% lower than with the bias correction alone (Diebold–Mariano t = −11.9, p&lt;0.001), and was better in all 9 areas and in each of the four test years in which the correction layer can be evaluated (2023–2026). These results are out of sample: the correction layer was refit every 30 days on data up to that point only. Its inputs, however, were chosen while looking at backtests over the same period, so the gain in live use may be smaller.</p>
<h2>High-price alert</h2>
<p>For each area and slot, the alert is based on the P3 forecast itself: ≥ 30 JPY/kWh is shown as an alert and ≥ 27.5 as a watch (darker cells mean a higher forecast price). Until 2026-12-11 an XGBoost classifier estimated the probability of ≥ 30 JPY. On the same out-of-sample forecasts (2025-12-06 to 2026-12-05; 8.2% of slots were ≥ 30 JPY) the forecast threshold was more precise (86% of alerts correct, 57% of high-price slots caught; the probability model at ≥ 50%: 82% and 59%) and clearly better at picking out spikes ≥ 45 JPY (area under the precision–recall curve 0.45 vs 0.31), so the alert was switched. Including watches, 73% are correct and 73% are caught. When high prices are rare (0.6% of slots in 2025) both methods catch far fewer of them. The alert indicates the chance of a high price, not how high it will go. From delivery day 2026-12-16 the alert uses the forecast after the correction layer, the bias correction and the floor check (same period: 83% of alerts correct, 66% caught; 69% and 80% including watches).</p>
<h2>Limitations</h2>
<ul><li>No fuel prices, interconnector capacity or detailed generation plans (supply/demand outlooks come only from the OCCTO reserve margin, outages only from what HJKS has published). HJKS outage records can be revised after publication, and the training data contain the revised versions.</li>
<li>Errors grow when market conditions shift abruptly (fuel price shocks, supply tightness).</li></ul>
<h2>Disclaimer</h2>
<p>Forecasts are published for research purposes only and are not investment or trading advice. No warranty is given and no liability is accepted for any loss arising from their use.</p>
<h2>Data sources</h2>
<p>Prices and bid curves: Japan Electric Power Exchange (JEPX) <a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>. Reserve margin: Organization for Cross-regional Coordination of Transmission Operators (OCCTO), <a href="https://web-kohyo.occto.or.jp/kks-web-public/" target="_blank" rel="noopener">wide-area reserve margin publication system</a>. Power-plant outages: JEPX power-plant information platform (HJKS) <a href="https://hjks.jepx.or.jp/hjks/" target="_blank" rel="noopener">https://hjks.jepx.or.jp/hjks/</a>. Weather: Open-Meteo (CC BY 4.0). Holidays: Cabinet Office of Japan. Raw bid-curve, reserve-margin and outage data are not stored in the repository; they are fetched at each forecast run.</p>
<h2>Licence</h2>
<ul><li>Forecast data on this site (forecasts, errors, probabilities): <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>. You may use, adapt and redistribute them for any purpose, including commercial use, provided you credit this site (name and URL).</li>
<li>Code (<a href="https://github.com/HouMianbaoGitHub/jepx-forecast" target="_blank" rel="noopener">GitHub</a>): <a href="https://github.com/HouMianbaoGitHub/jepx-forecast/blob/main/LICENSE" target="_blank" rel="noopener">MIT</a>.</li>
<li>Cleared prices are © JEPX and weather data come from Open-Meteo; neither is covered by these licences. If you use the cleared prices, state JEPX as the source as JEPX requires.</li></ul>
<h2>Using the data</h2>
<p>Everything shown here is available as static files, with no registration.</p>
<ul><li><code>data/forecast_latest.json</code>: the latest forecast (issue time, all areas × 48 slots)</li>
<li><code>data/forecasts/YYYY-MM-DD.csv</code> (and <code>.json</code>): the forecast for each delivery day. Columns: date, slot (1–48), time (slot start, JST), area, transformer, lear, naive (JPY/kWh)</li>
<li><code>data/history/YYYY-MM.json</code>: cleared prices, forecasts and errors by month (also via the CSV / JSON buttons on the History tab)</li></ul>
<p>Published forecasts are never revised. File formats may change without notice.</p>
<h2>How to cite</h2>
<p>Please cite as:<br><code>JEPX area price forecast (research), https://houmianbaogithub.github.io/jepx-forecast/ (accessed YYYY-MM-DD)</code><br>The repository includes citation metadata (<code>CITATION.cff</code>).</p>
<h2>Privacy</h2>
<p>This site sets no cookies and collects no personal data. Visits are counted with <a href="https://www.goatcounter.com/" target="_blank" rel="noopener">GoatCounter</a>, which uses no cookies and stores no IP addresses or other identifying data; the total is shown at the bottom of each page. The site also loads fonts from Google Fonts and the charting library from jsDelivr, and is hosted on GitHub Pages; as with any web request, these providers receive your IP address and similar connection data.</p>
<h2>Contact</h2>
<p>Please report problems or ask questions via <a href="https://github.com/HouMianbaoGitHub/jepx-forecast/issues" target="_blank" rel="noopener">GitHub Issues</a> or by e-mail (<a href="mailto:zhangtuo217@gmail.com">zhangtuo217@gmail.com</a>).</p>
""",
"zh": """
<h2>预测对象</h2>
<p>JEPX 日前现货市场中 9 个供电区的分区电价（每天 48 个 30 分钟时段）。每天在运行日前一天早上（日本时间 8:30 左右，早于 10:00 的申报截止）发布预测。JEPX 公布出清结果后自动评分，并计入预测成绩。预测一经公开，不再修改。</p>
<h2>输入信息</h2>
<ul>
<li>截至前一天的分区电价、系统电价和出清电量（JEPX）</li>
<li>日历：星期、法定节假日、盂兰盆节、年末年初假期、季节</li>
<li>修正层使用的公开数据（从 2026-12-16 运行日起）：JEPX 入札曲线（前一交割日）、OCCTO 广域备用率的“翌々日”断面（含各供电区供给力和需求的预估），以及 HJKS（发电信息公开系统）中在报价截止前已公布的电厂停机信息。</li>
<li>各供电区的气温、太阳辐照度和风速（Open-Meteo）：历史时段用再分析数据，运行日用最新的天气预报。Transformer 使用区内多个地点的加权平均（气温按人口、辐照度按光伏装机容量、风速按风电装机容量加权），LEAR 使用代表城市的数据。</li>
</ul>
<h2>模型</h2>
<p><b>Transformer ×6（P3）</b>：每天作为一个词元（token），对过去若干天加运行日的词元序列做自注意力（self-attention），一次输出运行日全部 48 个时段的电价。6 种结构各自训练，取等权平均作为预测值：基本结构；加入相邻供电区电价和天气的结构；以前一天同一时段电价为基准、只输出修正量的结构；以及超参数搜索得到的 3 种只参考过去 14 天的结构。每种结构都是 9 个供电区共用一个模型（带供电区嵌入）；训练时运行日的天气也使用前一天发布的预报，与实际运行条件一致。每周用最新数据重新训练一次。从 2026-12-12 运行日起使用；此前本站使用的是单一结构的 Transformer（3 个随机种子的平均）。结构细节见“模型结构”页。</p>
<p><b>修正层</b>（从 2026-12-16 运行日起）：用 XGBoost 预测 P3 的误差（成交价 − P3），再加到 P3 上。输入变量包括：在前一天的入札曲线上，从 P3 预测价的位置移动 ±1、2 GW 时的价格变化（供给曲线的局部斜率）；OCCTO 广域备用率、各供电区供给力和需求的预估及其相对前一天的变化；HJKS 已公布的停机容量（按燃料，以及新公布的部分）；天气相对前一天的变化和日照爬坡；近期电价和高价出现的频率；日历。预测取 4 个模型的平均：一个用全部数据训练，另外三个只用最近 180、365、730 天的数据训练。</p>
<p><b>偏差修正</b>（从 2026-12-16 运行日起）：按供电区 × 3 小时时段，取最近 7 天“成交价 − 修正层之后的预测”的中位数，把其中的一半加上去。这 7 天的成交价在预测时都已公布。</p>
<p><b>下限判断</b>（从 2026-12-16 运行日起）：用 XGBoost 分类模型估计成交价落在下限 0.01 日元/kWh 的概率，概率 ≥ 50% 的时段把预测设为 0.01 日元。</p>
<p><b>对照模型</b>：LEAR（asinh 变换 + Lasso 回归，Lago 等，2021）和朴素预测（周一、周六、周日取上周同一天，其他日子取前一天，均为同一时段的电价）。</p>
<h2>回测结果要点</h2>
<p>在 2025-12-06 至 2026-12-05 的 365 天中（与线上一致，每 30 天重训一次；LEAR 每天重训），P3 的 MAE 为 2.43 日元/kWh（相对朴素预测为 0.65），旧版 Transformer 为 2.54，LEAR 为 2.83 日元/kWh。P3 与 LEAR、P3 与旧版 Transformer 之差经 Diebold–Mariano 检验均显著（p&lt;0.001）。改进主要出现在白天（8–17 时），可能是因为模型捕捉到了太阳辐照度与电价之间的非线性关系。不过，Transformer 还参考了过去多天的数据，并在 9 个供电区之间共享信息，这两点也与对照模型不同；因此尚未区分改进有多少来自模型结构本身。加上偏差修正后，MAE 为 2.37 日元/kWh（相对朴素预测为 0.63），比修正前低 2.4%，差异显著（Diebold–Mariano 检验 t = −5.9，p&lt;0.001）；在 2022–2026 年 5 个测试年中，修正后每年都更好。加入修正层、偏差修正和下限判断后的本站预测（从 2026-12-16 运行日起）MAE 为 2.23 日元/kWh（相对朴素预测为 0.59），比只做偏差修正低 6.2%（Diebold–Mariano 检验 t = −11.9，p&lt;0.001）；9 个供电区全部改善，能评价修正层的 4 个测试年（2023–2026 年）也每年都改善。这些都是样本外结果：修正层每 30 天只用当时已有的数据重新训练。不过，修正层的输入变量是参考同一期间的回测选出来的，实际运行中的改进幅度可能会小一些。</p>
<h2>高价预警</h2>
<p>对每个供电区的每个时段，直接看 P3 的预测值：≥ 30 日元/kWh 显示为「预警」，≥ 27.5 显示为「关注」（颜色越深表示预测电价越高）。2026-12-11 之前用的是 XGBoost 分类模型估计电价 ≥ 30 日元的概率。在同一批样本外预测上比较（2025-12-06 至 2026-12-05，≥ 30 日元的时段占 8.2%），预测值门槛的精确率更高（预警精确率 86%、召回率 57%；概率模型在 ≥ 50% 时为 82% 和 59%），对 ≥ 45 日元尖峰的识别也明显更好（PR 曲线下面积 0.45 对 0.31），因此改用本规则。含「关注」时精确率和召回率均为 73%。高价时段很少的时期（例如 2025 年仅 0.6%），两种方法的召回率都会大幅下降。该预警表示出现高价的可能性，不代表电价会涨到多高。从 2026-12-16 运行日起，改用经过修正层、偏差修正和下限判断后的预测值判断（同一期间预警精确率 83%、召回率 66%；含「关注」时为 69% 和 80%）。</p>
<h2>局限</h2>
<ul><li>未使用燃料价格、跨区联络线空余容量和详细的发电计划（供需预估只来自 OCCTO 广域备用率，停机只来自 HJKS 已公布的信息）。HJKS 的停机信息公布后可能被修改，训练数据中是修改后的内容。</li>
<li>市场环境剧烈变化时（如燃料价格急变、供需紧张），误差会变大。</li></ul>
<h2>免责声明</h2>
<p>本站预测仅为研究目的而公开，不构成投资、交易或其他决策的建议。本站不保证预测的准确性和完整性，对因使用本站信息而造成的任何损失概不负责。</p>
<h2>数据来源</h2>
<p>电价和入札曲线：日本卸電力取引所（JEPX）<a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>。广域备用率：电力广域的运营推进机关（OCCTO）<a href="https://web-kohyo.occto.or.jp/kks-web-public/" target="_blank" rel="noopener">广域备用率网上公布系统</a>。电厂停机信息：JEPX 发电信息公开系统（HJKS）<a href="https://hjks.jepx.or.jp/hjks/" target="_blank" rel="noopener">https://hjks.jepx.or.jp/hjks/</a>。气象：Open-Meteo（CC BY 4.0）。节假日：日本内阁府。入札曲线、备用率和停机信息的原始数据不保存在仓库中，每次预测时重新获取。</p>
<h2>许可协议</h2>
<ul><li>本站预测数据（预测值、误差、概率）：<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>。只要注明出处（本站名称和网址），即可自由使用、修改和再发布，包括商业用途。</li>
<li>程序代码（<a href="https://github.com/HouMianbaoGitHub/jepx-forecast" target="_blank" rel="noopener">GitHub</a>）：<a href="https://github.com/HouMianbaoGitHub/jepx-forecast/blob/main/LICENSE" target="_blank" rel="noopener">MIT</a>。</li>
<li>成交价的著作权归 JEPX，气象数据来自 Open-Meteo，均不适用上述许可。使用成交价时，请按 JEPX 的要求注明出处。</li></ul>
<h2>数据获取</h2>
<p>页面上的数据都以静态文件公开，无需注册即可下载。</p>
<ul><li><code>data/forecast_latest.json</code>：最新预测（发布时间、全部供电区 × 48 时段）</li>
<li><code>data/forecasts/YYYY-MM-DD.csv</code>（以及 <code>.json</code>）：各运行日的预测。列：date、slot（1–48）、time（时段开始时间，日本时间）、area、transformer、lear、naive（日元/kWh）</li>
<li><code>data/history/YYYY-MM.json</code>：按月汇总的成交价、预测和误差（也可在“历史数据”页用 CSV / JSON 按钮下载）</li></ul>
<p>已发布的预测不会事后修改。文件格式可能不经通知而变更。</p>
<h2>引用方式</h2>
<p>在研究等场合使用时，请按如下方式引用：<br><code>JEPX area price forecast (research), https://houmianbaogithub.github.io/jepx-forecast/（访问日期 YYYY-MM-DD）</code><br>仓库中附有引用信息文件（<code>CITATION.cff</code>）。</p>
<h2>隐私</h2>
<p>本站不使用 Cookie，也不收集个人信息。累计访问量用 <a href="https://www.goatcounter.com/" target="_blank" rel="noopener">GoatCounter</a> 统计（不使用 Cookie，不保存 IP 地址等可识别个人的信息），显示在页面底部。此外，页面会从 Google Fonts 加载字体、从 jsDelivr 加载图表库，并托管在 GitHub Pages 上；与任何网页访问一样，这些服务商会收到您的 IP 地址等连接信息。</p>
<h2>联系方式</h2>
<p>问题反馈或咨询请通过 <a href="https://github.com/HouMianbaoGitHub/jepx-forecast/issues" target="_blank" rel="noopener">GitHub Issues</a> 提交，或发送邮件至 <a href="mailto:zhangtuo217@gmail.com">zhangtuo217@gmail.com</a>。</p>
"""}
json.dump(METHOD, open(os.path.join(DOCS, "method.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("backtest.json / method.json を出力しました")
