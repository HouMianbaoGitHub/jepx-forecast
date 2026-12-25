# JEPX 時間前市場 取引結果（全国，30 分）
- 2026-12-09 03:18 JST 下载：POST https://www.jepx.jp/_download.php（dir=intraday, file=intraday_YYYY.csv），FY2016–FY2026，CP932。
- 出典：日本卸電力取引所（JEPX）。规约（/disclaimer/）：著作权属 JEPX，使用时须注明出处；原始文件不再分发。
- CSV 随成交更新（各时段闸门 = 交割前 1 小时）；2026-10-01 起新系统，量的统计可能有结构变化。
- 特征由 ../../mk_intraday_feats.py 生成 → ../intraday_feats.npz。
