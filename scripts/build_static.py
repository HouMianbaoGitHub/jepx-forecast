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
# nMAE 用：テスト期間の平均実績価格（9 エリア・全コマ）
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
<li>各エリアの気温・日射量・風速（Open-Meteo）：過去は再解析値、対象日は最新の予報。Transformer では複数地点を人口（気温）・太陽光設備容量（日射量）・風力設備容量（風速）で加重平均した値、LEAR では代表都市の値を使います。</li>
</ul>
<h2>モデル</h2>
<p><b>Transformer ×6（P3）</b>：1 日を 1 トークンとし、過去の日トークン列＋対象日のトークンに自己注意（self-attention）をかけ、対象日の 48 コマを同時に出力します。構造の異なる 6 本（基本形、隣接エリアの価格・気象を加えたもの、前日同コマ価格への補正として出力するもの、ハイパーパラメータ探索で選んだ過去 14 日参照の 3 本）を個別に学習し、等重み平均を予測値とします。いずれも 9 エリア共通のモデル（エリア埋め込み付き）で、学習時も対象日の気象には前日発表の予報を使います（運用と同じ条件）。毎週、直近までのデータで再学習します。2026-12-12 受渡分から使用しており、それ以前は 1 構造（乱数シード 3 つの平均）の Transformer でした。構造の詳細は「モデル構造」ページにあります。</p>
<p><b>比較用</b>：LEAR（asinh 変換＋Lasso，Lago ほか 2021）と Naive（月・土・日は前週同日、それ以外は前日の同時刻）。</p>
<h2>バックテストの要点</h2>
<p>2025-12-06〜2026-12-05 の 365 日（本番と同じく 30 日ごとに再学習、LEAR は毎日再学習）で、P3 の MAE は 2.43 円/kWh（Naive 比 0.65）、旧 Transformer は 2.54、LEAR は 2.83 円/kWh でした。P3 と LEAR、P3 と旧 Transformer の差はいずれも Diebold–Mariano 検定で有意（p&lt;0.001）です。改善は主に日中（8〜17 時）で、日射量と価格の非線形な関係を捉えているためと考えられます。Transformer は過去の複数日を参照し 9 エリアのデータを共有している点も比較モデルと異なり、改善がアーキテクチャ自体によるものかは切り分けていません。</p>
<h2>高価格アラート</h2>
<p>各エリア・各コマについて、スポット価格が 30 円/kWh 以上になる確率を XGBoost の分類モデルで推定し、50% 以上を「高い」、20〜50% を「注意」として表示します。入力は毎朝の予測時点で必ず得られる情報だけです：P3 の予測値（当該コマ、当日のエリア平均・最大、全国）、前日・前週同時刻の価格、直近 7 日・28 日の平均価格、直近 7 日に 30 円以上となった頻度、カレンダー。学習には 2021-12〜2026-12 の P3 のアウトオブサンプル予測（30 日ごとに再学習）を使いました。1 年間のバックテスト（2025-12-06〜2026-12-05，30 円以上のコマは全体の 8.2%）では AUC 0.97、確率 50% 以上で警告した場合の的中率 82%、高価格コマの捕捉率 59% で、確率はおおむね実際の頻度と一致しました。高価格がまれな時期（2025 年は 0.6%）には捕捉率が下がります。価格がどこまで上がるかではなく「高くなる可能性」を示す参考情報です。</p>
<h2>限界</h2>
<ul><li>需給実績・発電計画・燃料価格・連系線の情報は使っていません。</li>
<li>市場環境が大きく変わる時期（燃料価格の急変、需給ひっ迫）には誤差が大きくなります。</li></ul>
<h2>免責事項</h2>
<p>本サイトの予測は研究目的で公開しているものであり、投資・取引その他の判断の助言ではありません。正確性・完全性は保証せず、本サイトの情報に基づく一切の損害について責任を負いません。</p>
<h2>データ出典</h2>
<p>価格：日本卸電力取引所（JEPX）<a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>。気象：Open-Meteo（CC BY 4.0）。祝日：内閣府。コードは GitHub で公開しています。</p>
""",
"en": """
<h2>What is forecast</h2>
<p>The 9 JEPX spot (day-ahead) area prices, 48 half-hour slots, published on the morning before delivery (around 08:30 JST, before the 10:00 gate closure). After JEPX publishes the results, forecasts are scored automatically and added to the track record. Published forecasts are never revised.</p>
<h2>Inputs</h2>
<ul><li>Area prices, system price and cleared volume up to the previous day (JEPX)</li>
<li>Calendar (weekday, national holidays, Obon, New Year, season)</li>
<li>Temperature, solar irradiance and wind speed (Open-Meteo): reanalysis for the past, latest forecast for the delivery day. The Transformer uses several points per area weighted by population (temperature), solar capacity (irradiance) and wind capacity (wind speed); LEAR uses one city per area.</li></ul>
<h2>Model</h2>
<p><b>Transformer ×6 (P3)</b>: each day is one token; self-attention over past day tokens plus the delivery-day token outputs all 48 slots at once. Six structurally different models (the base model, one that adds neighbouring areas' prices and weather, one that outputs a correction to the previous day's price for the same slot, and three structures from a hyperparameter search that look back 14 days) are trained separately and averaged with equal weights. Each is one model shared by all 9 areas (area embedding), and training uses the day-ahead weather forecast for the target day, as in operation. Retrained weekly on the latest data. Used from delivery day 2026-12-12; before that the site used a single-structure Transformer (mean of 3 random seeds). See the “Model architecture” page for details.</p>
<p><b>Benchmarks</b>: LEAR (asinh-transformed Lasso, Lago et al. 2021) and naive (same slot a week earlier on Mon/Sat/Sun, otherwise a day earlier).</p>
<h2>Backtest highlights</h2>
<p>Over 365 days (2025-12-06 to 2026-12-05; refit every 30 days as in production, LEAR recalibrated daily) P3 reached an MAE of 2.43 JPY/kWh (0.65 of naive), versus 2.54 for the previous Transformer and 2.83 for LEAR. Both differences (P3 vs LEAR, P3 vs the previous Transformer) are significant in Diebold–Mariano tests (p&lt;0.001). The gain is concentrated in daytime (08–17h), consistent with a non-linear irradiance–price relation. The Transformer also sees several past days and pools all areas, so the gain is not attributed to the architecture alone.</p>
<h2>High-price alert</h2>
<p>For each area and slot, an XGBoost classifier estimates the probability that the spot price reaches 30 JPY/kWh or more; ≥ 50% is shown as “high” and 20–50% as “watch”. It only uses information available every morning at forecast time: the P3 forecast (the slot, the area’s daily mean and maximum, the national level), prices for the same slot one day and one week earlier, 7- and 28-day mean prices, the share of slots at or above 30 JPY over the last 7 days, and the calendar. It was trained on out-of-sample P3 forecasts (refit every 30 days) from 2021-12 to 2026-12. In a one-year backtest (2025-12-06 to 2026-12-05; 8.2% of slots were at or above 30 JPY) the AUC was 0.97; alerting at ≥ 50% probability, 82% of alerts were correct and 59% of high-price slots were caught, and the probabilities matched observed frequencies well. When high prices are rare (0.6% of slots in 2025) fewer of them are caught. The alert indicates the chance of a high price, not how high it will go.</p>
<h2>Limitations</h2>
<ul><li>No information on demand/supply plans, outages, fuel prices or interconnector constraints.</li>
<li>Errors grow when market conditions shift abruptly (fuel price shocks, supply tightness).</li></ul>
<h2>Disclaimer</h2>
<p>Forecasts are published for research purposes only and are not investment or trading advice. No warranty is given and no liability is accepted for any loss arising from their use.</p>
<h2>Data sources</h2>
<p>Prices: Japan Electric Power Exchange (JEPX) <a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>. Weather: Open-Meteo (CC BY 4.0). Holidays: Cabinet Office of Japan. Code is open on GitHub.</p>
""",
"zh": """
<h2>预测对象</h2>
<p>JEPX 日前现货市场中 9 个供电区的分区电价（每天 48 个 30 分钟时段）。每天在运行日前一天早上（日本时间 8:30 左右，早于 10:00 的申报截止）发布预测。JEPX 公布出清结果后自动评分，并计入预测成绩。预测一经公开，不再修改。</p>
<h2>输入信息</h2>
<ul>
<li>截至前一天的分区电价、系统电价和出清电量（JEPX）</li>
<li>日历：星期、法定节假日、盂兰盆节、年末年初假期、季节</li>
<li>各供电区的气温、太阳辐照度和风速（Open-Meteo）：历史时段用再分析数据，运行日用最新的天气预报。Transformer 使用区内多个地点的加权平均（气温按人口、辐照度按光伏装机容量、风速按风电装机容量加权），LEAR 使用代表城市的数据。</li>
</ul>
<h2>模型</h2>
<p><b>Transformer ×6（P3）</b>：每天作为一个词元（token），对过去若干天加运行日的词元序列做自注意力（self-attention），一次输出运行日全部 48 个时段的电价。6 种结构各自训练，取等权平均作为预测值：基本结构；加入相邻供电区电价和天气的结构；以前一天同一时段电价为基准、只输出修正量的结构；以及超参数搜索得到的 3 种只参考过去 14 天的结构。每种结构都是 9 个供电区共用一个模型（带供电区嵌入）；训练时运行日的天气也使用前一天发布的预报，与实际运行条件一致。每周用最新数据重新训练一次。从 2026-12-12 运行日起使用；此前本站使用的是单一结构的 Transformer（3 个随机种子的平均）。结构细节见“模型结构”页。</p>
<p><b>对照模型</b>：LEAR（asinh 变换 + Lasso 回归，Lago 等，2021）和朴素预测（周一、周六、周日取上周同一天，其他日子取前一天，均为同一时段的电价）。</p>
<h2>回测结果要点</h2>
<p>在 2025-12-06 至 2026-12-05 的 365 天中（与线上一致，每 30 天重训一次；LEAR 每天重训），P3 的 MAE 为 2.43 日元/kWh（相对朴素预测为 0.65），旧版 Transformer 为 2.54，LEAR 为 2.83 日元/kWh。P3 与 LEAR、P3 与旧版 Transformer 之差经 Diebold–Mariano 检验均显著（p&lt;0.001）。改进主要出现在白天（8–17 时），可能是因为模型捕捉到了太阳辐照度与电价之间的非线性关系。不过，Transformer 还参考了过去多天的数据，并在 9 个供电区之间共享信息，这两点也与对照模型不同；因此尚未区分改进有多少来自模型结构本身。</p>
<h2>高价预警</h2>
<p>对每个供电区的每个时段，用 XGBoost 分类模型估计现货电价达到 30 日元/kWh 以上的概率。颜色越深表示概率越高，右栏列出概率 ≥ 50% 的时段。输入只使用每天早上预测时一定能获得的信息：P3 的预测值（该时段，以及当天的供电区平均值、最大值和全国值）、前一天和上周同一时段的电价、最近 7 天和 28 天的平均电价、最近 7 天电价 ≥ 30 日元的频率，以及日历。训练数据为 2021-12 至 2026-12 的 P3 样本外预测（每 30 天重训）。在一年的回测中（2025-12-06 至 2026-12-05，电价 ≥ 30 日元的时段占 8.2%），AUC 为 0.97；若在概率 ≥ 50% 时发出预警，精确率为 82%，召回率为 59%，预测概率与实际发生频率大体一致。高价时段很少的时期（例如 2025 年仅 0.6%），召回率会下降。该预警表示出现高价的可能性，不代表电价会涨到多高。</p>
<h2>局限</h2>
<ul><li>未使用供需实绩、发电计划、燃料价格和跨区联络线的信息。</li>
<li>市场环境剧烈变化时（如燃料价格急变、供需紧张），误差会变大。</li></ul>
<h2>免责声明</h2>
<p>本站预测仅为研究目的而公开，不构成投资、交易或其他决策的建议。本站不保证预测的准确性和完整性，对因使用本站信息而造成的任何损失概不负责。</p>
<h2>数据来源</h2>
<p>电价：日本卸電力取引所（JEPX）<a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>。气象：Open-Meteo（CC BY 4.0）。节假日：日本内阁府。代码在 GitHub 上公开。</p>
"""}
json.dump(METHOD, open(os.path.join(DOCS, "method.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("backtest.json / method.json を出力しました")
