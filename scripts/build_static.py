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
        ("Transformer_weather_fc", "Transformer＋気象予報（本サイトの予測）", "Transformer + weather forecast (this site)", "--tf", True)]
ZH_LABEL = {'Naive': 'Naive（上周/前一天同一时段）', 'LEAR_price': 'LEAR（仅价格）', 'XGBoost_price': 'XGBoost（仅价格）', 'Transformer_price': 'Transformer（仅价格）', 'LEAR_weather_fc': 'LEAR＋天气预报', 'XGBoost_weather_fc': 'XGBoost＋天气预报', 'Transformer_weather_fc': 'Transformer＋天气预报（本站预测）'}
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
<li>各エリア代表都市の気温・日射量・風速（Open-Meteo）：過去は再解析値、対象日は最新の予報</li>
</ul>
<h2>モデル</h2>
<p><b>Transformer</b>：1 日を 1 トークンとし、過去 28 日＋対象日のトークン列に自己注意（self-attention）をかけ、対象日の 48 コマを同時に出力します。9 エリア共通の 1 モデル（エリア埋め込み付き、約 9 万パラメータ）で、乱数シード 3 つの平均を予測値とします。毎週、直近までのデータで再学習します。</p>
<p><b>比較用</b>：LEAR（asinh 変換＋Lasso，Lago ほか 2021）と Naive（月・土・日は前週同日、それ以外は前日の同時刻）。</p>
<h2>バックテストの要点</h2>
<p>2025-12-06〜2026-12-05 の 365 日で、Transformer＋気象予報の MAE は 2.70 円/kWh（Naive 比 0.72）、LEAR＋気象予報は 2.90 円/kWh。差は Diebold–Mariano 検定で有意（p&lt;0.001）でした。改善は主に日中（8〜17 時）で、日射量と価格の非線形な関係を捉えているためと考えられます。Transformer は過去 28 日を参照し 9 エリアのデータを共有している点も比較モデルと異なり、改善がアーキテクチャ自体によるものかは切り分けていません。</p>
<h2>高価格アラート</h2>
<p>各エリア・各コマについて、スポット価格が 30 円/kWh 以上になる確率を XGBoost の分類モデルで推定し、50% 以上を「高い」、20〜50% を「注意」として表示します。入力は毎朝の予測時点で必ず得られる情報だけです：Transformer の予測値（当該コマ、当日のエリア平均・最大、全国）、前日・前週同時刻の価格、直近 7 日・28 日の平均価格、直近 7 日に 30 円以上となった頻度、カレンダー。学習には 2021-12〜2026-12 の Transformer のアウトオブサンプル予測を使いました。1 年間のバックテスト（2025-12-06〜2026-12-05，30 円以上のコマは全体の 8.2%）では AUC 0.97、確率 50% 以上で警告した場合の的中率 80%、高価格コマの捕捉率 61% で、確率はおおむね実際の頻度と一致しました。高価格がまれな時期（2025 年は 0.6%）には捕捉率が下がります。価格がどこまで上がるかではなく「高くなる可能性」を示す参考情報です。</p>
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
<li>Temperature, solar irradiance and wind speed at one city per area (Open-Meteo): reanalysis for the past, latest forecast for the delivery day</li></ul>
<h2>Model</h2>
<p><b>Transformer</b>: each day is one token; self-attention over the past 28 days plus the delivery-day token outputs all 48 slots at once. One model shared by all 9 areas (area embedding, ~90k parameters); the forecast is the mean of 3 random seeds. Retrained weekly on the latest data.</p>
<p><b>Benchmarks</b>: LEAR (asinh-transformed Lasso, Lago et al. 2021) and naive (same slot a week earlier on Mon/Sat/Sun, otherwise a day earlier).</p>
<h2>Backtest highlights</h2>
<p>Over 365 days (2025-12-06 to 2026-12-05) the Transformer with weather forecasts reached an MAE of 2.70 JPY/kWh (0.72 of naive), versus 2.90 for LEAR with weather. The difference is significant in a Diebold–Mariano test (p&lt;0.001). The gain is concentrated in daytime (08–17h), consistent with a non-linear irradiance–price relation. The Transformer also sees 28 days of history and pools all areas, so the gain is not attributed to the architecture alone.</p>
<h2>High-price alert</h2>
<p>For each area and slot, an XGBoost classifier estimates the probability that the spot price reaches 30 JPY/kWh or more; ≥ 50% is shown as “high” and 20–50% as “watch”. It only uses information available every morning at forecast time: the Transformer forecast (the slot, the area’s daily mean and maximum, the national level), prices for the same slot one day and one week earlier, 7- and 28-day mean prices, the share of slots at or above 30 JPY over the last 7 days, and the calendar. It was trained on out-of-sample Transformer forecasts from 2021-12 to 2026-12. In a one-year backtest (2025-12-06 to 2026-12-05; 8.2% of slots were at or above 30 JPY) the AUC was 0.97; alerting at ≥ 50% probability, 80% of alerts were correct and 61% of high-price slots were caught, and the probabilities matched observed frequencies well. When high prices are rare (0.6% of slots in 2025) fewer of them are caught. The alert indicates the chance of a high price, not how high it will go.</p>
<h2>Limitations</h2>
<ul><li>No information on demand/supply plans, outages, fuel prices or interconnector constraints.</li>
<li>Errors grow when market conditions shift abruptly (fuel price shocks, supply tightness).</li></ul>
<h2>Disclaimer</h2>
<p>Forecasts are published for research purposes only and are not investment or trading advice. No warranty is given and no liability is accepted for any loss arising from their use.</p>
<h2>Data sources</h2>
<p>Prices: Japan Electric Power Exchange (JEPX) <a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>. Weather: Open-Meteo (CC BY 4.0). Holidays: Cabinet Office of Japan. Code is open on GitHub.</p>
""",
"zh": """
<h2>预测什么</h2>
<p>JEPX 现货市场（日前市场）9 个区域的区域电价（每天 48 个 30 分钟时段）。在交割日前一天早上（日本时间 8:30 左右，早于 10:00 的投标截止）发布预测；JEPX 公布出清结果后自动评分，并加入预测实绩。预测发布后不做任何修改。</p>
<h2>使用的信息</h2>
<ul>
<li>截至前一天的区域电价、系统电价和成交量（JEPX）</li>
<li>日历（星期、法定节假日、盂兰盆节、年末年初、季节）</li>
<li>各区域代表城市的气温、日照辐射和风速（Open-Meteo）：过去用再分析值，交割日用最新预报</li>
</ul>
<h2>模型</h2>
<p><b>Transformer</b>：把每一天当作一个 token，对过去 28 天加交割日的 token 序列做自注意力（self-attention），一次输出交割日的 48 个时段。9 个区域共用一个模型（带区域嵌入，约 9 万个参数），取 3 个随机种子的平均作为预测值。每周用最新数据重新训练。</p>
<p><b>对照模型</b>：LEAR（asinh 变换＋Lasso，Lago 等 2021）和 Naive（周一、周六、周日用上周同一天，其他日子用前一天的同一时段）。</p>
<h2>回测要点</h2>
<p>在 2025-12-06 至 2026-12-05 的 365 天里，Transformer＋天气预报的 MAE 为 2.70 日元/kWh（相对 Naive 为 0.72），LEAR＋天气预报为 2.90 日元/kWh，差异在 Diebold–Mariano 检验中显著（p&lt;0.001）。改进主要出现在白天（8–17 时），可能是因为模型捕捉到了日照与电价之间的非线性关系。Transformer 还参考过去 28 天、并在 9 个区域之间共享数据，这一点也与对照模型不同，因此没有区分改进是否来自模型结构本身。</p>
<h2>高价预警</h2>
<p>对每个区域、每个时段，用 XGBoost 分类模型估计现货电价达到 30 日元/kWh 以上的概率，颜色越深概率越高；右栏列出概率 50% 以上的时段。输入只用每天早上预测时一定能拿到的信息：Transformer 的预测值（该时段、当天区域平均与最大值、全国）、前一天和上周同一时段的价格、最近 7 天与 28 天的平均价格、最近 7 天出现 30 日元以上的频率、日历。训练使用 2021-12 至 2026-12 的 Transformer 样本外预测。在一年的回测中（2025-12-06 至 2026-12-05，30 日元以上的时段占全部的 8.2%），AUC 为 0.97；以概率 50% 以上发出预警时，命中率 80%，高价时段的捕捉率 61%，预测概率与实际频率大致一致。高价很少出现的时期（2025 年为 0.6%）捕捉率会下降。它表示"变高的可能性"，不表示价格会涨到多高。</p>
<h2>局限</h2>
<ul><li>没有使用供需实绩、发电计划、燃料价格和联络线的信息。</li>
<li>市场环境剧烈变化时（燃料价格急变、供需紧张），误差会变大。</li></ul>
<h2>免责声明</h2>
<p>本站预测仅为研究目的公开，不构成投资、交易或其他决策的建议。不保证准确性和完整性，对基于本站信息造成的任何损失不承担责任。</p>
<h2>数据来源</h2>
<p>价格：日本卸電力取引所（JEPX）<a href="https://www.jepx.jp/" target="_blank" rel="noopener">https://www.jepx.jp/</a>。气象：Open-Meteo（CC BY 4.0）。节假日：日本内阁府。代码在 GitHub 公开。</p>
"""}
json.dump(METHOD, open(os.path.join(DOCS, "method.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("backtest.json / method.json を出力しました")
