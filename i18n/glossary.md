# 用語対照表 / Terminology / 术语对照表（JA · EN · ZH）

サイト（docs/index.html の辞書 T、scripts/build_static.py の METHOD・行ラベル）の三言語表記はこの表に従う。
新しい用語を使うときは先にここへ追記する。ZH は中国大陆电力市场的通用说法（简体）。

## 市場・制度 / Market / 市场

| 日本語 | English | 中文 | 備考 / note |
|---|---|---|---|
| 日本卸電力取引所（JEPX） | Japan Electric Power Exchange (JEPX) | 日本电力批发交易所（JEPX） | 出典表記は原文「日本卸電力取引所（JEPX）」を残す |
| スポット市場（一日前市場） | spot (day-ahead) market | 日前现货市场 | 简称"日前市场" |
| エリアプライス | area price | 分区电价 | JEPX 按 9 个供电区出清的价格；不用"区域电价" |
| システムプライス | system price | 系统电价 | 不考虑联络线约束时的全国统一价 |
| エリア | area | 供电区 | 9 个一般输配电区域；短标签可只写"区" |
| 約定 | clearing | 出清 | 約定価格 = 出清价格 |
| 約定量 | cleared volume | 出清电量 | |
| 約定結果の公表 | publication of clearing results | 出清结果公布 | |
| 受渡日 | delivery date | 运行日 | 中国电力市场的标准说法；首次出现可注"（交割日）" |
| 入札締切（前日 10:00） | gate closure (10:00 JST, D−1) | 申报截止（运行日前一天 10:00） | 不用"投标截止" |
| コマ（30 分） | (half-hour) slot | 时段 | 1 天 = 48 个时段 |
| 連系線 | interconnector | 跨区联络线 | |
| 需給ひっ迫 | supply tightness | 供需紧张 | |
| 需給実績 | actual supply and demand | 供需实绩 | |
| 発電計画 | generation schedules | 发电计划 | |
| 燃料価格 | fuel prices | 燃料价格 | |
| 需給モデル | fundamental model | 基本面模型 | v2.7：9 エリアのメリットオーダー LP。JA は「基本面」を使わない |
| 限界費用 | marginal cost | 边际成本 | |
| 一般送配電事業者 | (general) transmission and distribution operators | 一般输配电企业 | |
| エリア需給実績 | actual area supply and demand | 供电区供需实绩 | |
| 出力抑制 | curtailment | 弃电（弃风弃光） | |
| 円/kWh | JPY/kWh | 日元/kWh | 数值与单位之间留空格 |

## 地名 / Areas / 地区（9 エリア）

| 日本語 | English | 中文 | 備考 |
|---|---|---|---|
| 北海道 | Hokkaido | 北海道 | |
| 東北 | Tohoku | 东北 | |
| 東京 | Tokyo | 东京 | |
| 中部 | Chubu | 中部 | |
| 北陸 | Hokuriku | 北陆 | |
| 関西 | Kansai | 关西 | |
| 中国 | Chugoku | 中国地区 | 必须加"地区"，否则会读成"中国" |
| 四国 | Shikoku | 四国 | |
| 九州 | Kyushu | 九州 | |

## 予測・評価 / Forecasting & evaluation / 预测与评价

| 日本語 | English | 中文 | 備考 |
|---|---|---|---|
| 翌日予測 | day-ahead forecast | 日前预测 | 网站标题用"次日电价预测"也可 |
| 事前予測 | ex-ante forecast | 事前预测 | 申报截止前发布、不再修改 |
| 事後計算（検証用） | ex-post (test) forecast | 事后预测（仅供检验） | 出清后才做，不计入成绩 |
| 予測実績 | track record | 预测成绩 | 仅统计事前预测；不用"预测实绩" |
| 採点・検証 | scoring | 评分 | |
| バックテスト | backtest | 回测 | 用历史数据做的样本外检验 |
| アウトオブサンプル | out-of-sample | 样本外 | |
| 実績（価格） | actual (price) | 实际电价 | |
| 誤差 | error | 误差 | 预测 − 实际 |
| 平均誤差（バイアス） | mean error (bias) | 平均误差（偏差） | |
| MAE | MAE | 平均绝对误差（MAE） | 首次出现写全称，之后写 MAE |
| RMSE | RMSE | 均方根误差（RMSE） | |
| rMAE（Naive 比） | rMAE (relative to naive) | 相对 MAE（rMAE，与朴素预测之比） | |
| nMAE（MAE ÷ 平均価格） | nMAE (MAE / mean price) | 归一化 MAE（nMAE，MAE ÷ 平均电价） | |
| MAPE | MAPE | 平均绝对百分比误差（MAPE） | |
| Naive（前週・前日の同時刻） | naive (same slot a week / a day earlier) | 朴素预测（取上周或前一天同一时段） | |
| Diebold–Mariano 検定 | Diebold–Mariano test | Diebold–Mariano 检验 | |
| 有意 | significant | 显著 | |
| 的中率 | precision | 精确率 | 预警中真正出现高价的比例 |
| 捕捉率 | recall | 召回率 | 高价时段中被预警到的比例 |
| AUC | AUC | AUC | |
| 確率 | probability | 概率 | |
| 高価格アラート | high-price alert | 高价预警 | |
| 「高い」/「注意」 | high / watch | 高 / 关注 | |

## モデル / Models / 模型

| 日本語 | English | 中文 | 備考 |
|---|---|---|---|
| Transformer | Transformer | Transformer | 不译 |
| トークン（1 日 = 1 トークン） | token (one day = one token) | 词元（token，每天一个） | |
| 自己注意 | self-attention | 自注意力 | |
| エリア埋め込み | area embedding | 供电区嵌入 | |
| パラメータ | parameter | 参数 | |
| 乱数シード | random seed | 随机种子 | |
| 再学習 | retraining | 重新训练 | |
| LEAR（asinh 変換＋Lasso） | LEAR (asinh transform + Lasso) | LEAR（asinh 变换 + Lasso 回归） | |
| XGBoost 分類モデル | XGBoost classifier | XGBoost 分类模型 | |
| 構造別アンサンブル | ensemble of different architectures | 多结构集成 | P3：6 种结构等权平均 |

## 気象・カレンダー / Weather & calendar / 气象与日历

| 日本語 | English | 中文 | 備考 |
|---|---|---|---|
| 気温 | temperature | 气温 | |
| 日射量 | solar irradiance | 太阳辐照度 | 不用"日照辐射" |
| 風速 | wind speed | 风速 | |
| 再解析値 | reanalysis | 再分析数据 | |
| 気象予報 | weather forecast | 天气预报 | |
| 前日発表の予報 | forecast issued the day before | 前一天发布的预报 | |
| 祝日 | national holiday | 法定节假日 | |
| お盆 | Obon | 盂兰盆节（8 月中旬） | |
| 年末年始 | New Year holidays | 年末年初假期 | |

## サイトの UI / Site UI / 网站界面

| 日本語 | English | 中文 |
|---|---|---|
| 翌日の予測 | Tomorrow | 明日预测 |
| 直近 1 週間 | Past week | 最近 7 天 |
| 予測実績 | Track record | 预测成绩 |
| 履歴 | History | 历史数据 |
| 手法・免責事項 | Method & disclaimer | 方法与免责声明 |
| 予測発行時刻 | issued at | 发布时间 |
| 日平均 | daily average | 日均 |
| 参考：前日の実績 | reference: actual on the previous day | 参考：前一天的实际电价 |
| モデル比較 | Model comparison | 模型对比 |
| モデル構造 | Model architecture | 模型结构 |

## モデル構造ページの用語

| 日本語 | English | 简体中文 | 備考 |
|---|---|---|---|
| 入札カーブ | bid curve | 申报曲线（买入/卖出报价曲线） | 不用"投标曲线"，与"申报截止"一致 |
| 補正層 | correction layer | 修正层 | XGBoost が Transformer の誤差を学習 |
| 日トークン | day token | 日 token | token 不译 |
| 埋め込み | embedding | 嵌入 | |
| 自己注意 | self-attention | 自注意力 | |
| 早期終了 | early stopping | 提前停止 | |
| 乱数シード | random seed | 随机种子 | |
| 広域予備率 | wide-area reserve margin | 广域备用率 | OCCTO |
| 飛び石 | bridge day | 飞石连休 | 休日に挟まれた平日 |
| 等重み平均 | equal-weight average | 等权平均 | |
