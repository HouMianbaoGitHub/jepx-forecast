# occto/ — OCCTO wide-area reserve margin (広域予備率) and interconnector (連系線) data

Collected 2026-12-06 (JST) from public, no-login OCCTO pages. Scripts are in `../scripts/`:
`occto_kks_download.py`, `occtonet_dl.py`, `occtonet_area_dl.py`, `parse_reserve.py`, `parse_interconnector.py`,
`parse_area_peak.py`.
All times are JST. In every OCCTO file, `時刻` = **end** of the 30-min slot (00:30 … 24:00). Outputs use the
**slot start** (00:00 … 23:30).

---------------------------------------------------------------------------------------------------------
## A. 広域予備率 (wide-area reserve margin)

### Source
広域予備率Web公表システム, 情報ダウンロード page `https://web-kohyo.occto.or.jp/kks-web-public/download`.
The CSV endpoint is a plain GET:
`https://web-kohyo.occto.or.jp/kks-web-public/download/downloadCsv?jhSybt=<type>&tgtYmdFrom=YYYY/MM/DD&tgtYmdTo=YYYY/MM/DD`
(UTF-8 with BOM; first line `"YYYY/MM/DD hh:mm UPDATE"` = latest update time of the data in the file).
Types used: `05` 広域予備率ブロック情報(翌々日), `02` 広域予備率ブロック情報(翌日・当日). Also saved raw: `06`/`04` 連系線情報
(翌々日 / 翌日・当日), the same interconnector fields as the reserve-margin calculation uses.

### History limit (important)
The server rejects older dates with 「期間は前年度4月以降を指定してください。」, and the manual states
「前年度 4 月以降検索可能」 (操作マニュアル 一般利用者用, `https://web-kohyo.occto.or.jp/kks-web-public/notice/downLoadPdf/2203220001`).
**So only FY2025 onward (2025-04-01 …) is downloadable now, and FY2025 drops out of the window on 2027-04-01.**
The 翌々日 section itself started on 2024-03-11 (2 points per day; 48 points per day from FY2025), per
`https://www.occto.or.jp/assets/occtosystem2/oshirase/2023/files/20240308_kohyogamenkaishu.pdf`:
「2024年3月11日から広域予備率の翌々日断面とそれに関連する情報（②）の公表を実施いたします。なお…対象年月日2024年3月31日分までは参考値といたします。」
The same history limit applies on 系統情報サービス (広域予備率 data types there also start 2025/04/01).

### Output `reserve_margin.csv.gz` (590,400 rows)
Columns: `datetime` (slot start), `area` (10 areas incl. Okinawa), `reserve_margin_pct`, `vintage`, `supply_MW`,
`demand_forecast_MW`, plus `area_reserve_MW`, `area_reserve_margin_pct_calc`, `block_no`, `block_demand_MW`,
`block_supply_MW`, `block_reserve_MW`, `block_usage_rate_pct`, `file_update_jst`.

- `reserve_margin_pct` = OCCTO's **広域予備率** (%) of the *wide-area block* the area belongs to in that slot. Areas that are not
  separated by congested interconnectors are merged into one block and share one value (`block_no` identifies the block).
  This is the official published number (also used for imbalance pricing and capacity-market assessment).
- `supply_MW` / `demand_forecast_MW` = エリア供給力 / エリア需要 (area supply capacity and area demand used in the calculation;
  for future slots this is a forecast). `area_reserve_margin_pct_calc` = (supply−demand)/demand, computed by us (not published).
- `vintage`:
  - **`D-2 (翌々日)`**: the 翌々日 section for day D. It is **the last version published on D−2**. For all 616 target days
    2025-04-01 … 2026-12-07 the `UPDATE` stamp falls on D−2, between 17:xx (537 days), 18:xx (76) and at the latest
    23:38 (2025-06-19). It is therefore public at least 10.4 h (typically about 16 h) **before D−1 10:00 → usable ex-ante.**
    (Downloaded per target day so that each day has its own stamp: `raw/kks_05_update_times.csv`.)
  - **`D final (翌日・当日, last update)`**: the 翌日・当日 section as finally stored, last updated about 22:58 on day D
    (e.g. `"2026/12/01 22:58 UPDATE"` for D = 12/01). It includes intraday (当日) updates up to gate closure, so it is
    **ex-post** for a D−1 10:00 forecast. Use it only as a lagged feature (e.g. value for D−2 or earlier) or as a target/diagnostic.
    Rows for 2026-12-06 onward were dropped because they were not final at download time.
- 2025-04-01 … 2026-12-07 (D-2) and … 2026-12-05 (D final); 48 slots × 10 areas per day, no missing values.

### Publication time of the **翌日 (D−1) version**: not determinable historically
The download keeps **only the latest version** of each section (one `UPDATE` stamp per file, which is the final
update). Intermediate versions, e.g. the D−1 morning state of the 翌日 section, are **not archived**. Per OCCTO
committee material, the reserve margin is recalculated automatically twice an hour (「毎時25、55分に自動演算」,
調整力及び需給バランス評価等に関する委員会 materials; see search hit `https://www.occto.or.jp/assets/iinkai/chousei_jukyu/113/chousei_113_01.pdf`
— **not verified verbatim**). The 翌日 section is built from next-day plans submitted after the JEPX spot auction, so its
"official" D−1 version is post-spot (inferred). The interconnector 翌日 策定 stamps (~16:50 on D−1, see B) point the same way.
**Conclusion: for D−1 10:00 forecasts use the D−2 (翌々日) vintage.**
**Going forward:** to capture a "D−1 09:30" vintage, request
`downloadCsv?jhSybt=02&tgtYmdFrom=<D>&tgtYmdTo=<D>` (and `jhSybt=04` for interconnectors) every day at e.g. 09:30 JST
and keep the file with its `UPDATE` line. One request per day is enough.

### Extra ex-ante file `area_peak_forecast_D-2.csv.gz` (12,000 rows, 2024-03-13 … 2026-12-07)
系統情報サービス 情報ダウンロード, data type 「電力需要予想・ピーク時供給力 – 翌々日」 (all periods in one download):
per area and day, `formulation_date` (= D−2 for every row), min/peak demand forecast and their times,
`peak_supply_forecast_MW`, `usage_rate_pct` (予想使用率), `reserve_margin_pct` (予想予備率, **area-only, before
inter-area support**, so it can be negative). Daily resolution only, but it reaches **a year further back** than the
30-min reserve margin. Publication clock time is not in the file. It is formulated on D−2 (inferred available by D−2 evening,
with the 翌々日 section; not verified). 2024-03-13 … 2024-03-31 are 「参考値」.

---------------------------------------------------------------------------------------------------------
## B. Interconnectors (連系線)

### Source
OCCTO 系統情報サービス (`https://occtonet3.occto.or.jp/public/dfw/RP11/OCCTO/SD/LOGIN_login` → 公表 → ダウンロード情報 →
CSVダウンロード, program `CF01S010C`). The download is a two-step form POST (`fwExtention.actionSubType=ok`, which returns
`requestToken`/`downloadKey`, then `=download`), with no login. Our `occtonet_dl.py` reproduces it. Requests were spaced
at least 2 s apart; each 30-day file takes about 10 s to generate server-side. CSVs are CP932.

Available periods shown by the page (2026-12-06): 空容量 翌々日 **2016/06/04〜**, 翌日 **2016/06/02〜**, 週間 2016/06/04〜,
当日 (today only), 月間/年間/長期 (current plans only), **連系線潮流実績 2025/04/01〜** (rolling window, same "previous FY"
rule), 作業停止計画・実績 2016/03/19〜, 故障情報 2016/07/29〜.

Raw (gzip): `raw/occtonet/rkl/rkl_<kind>_<upd>_<from>_<to>.csv.gz`
- kind 05 = 空容量 **翌々日**, upd 1 = 策定 (initial), 2 = 更新後 (latest update)
- kind 06 = 空容量 **翌日**, upd 1 = 策定
- kind 11 = **連系線潮流実績** (5-min actual flows)

### Output `interconnector.csv.gz` (13,135,812 rows, 84 MB gz)
Columns: `datetime` (slot start), `line`, `direction`, `capacity_MW` (運用容量), `free_capacity_MW` (空容量), `flow_MW`,
`margin_MW` (マージン), `wide_area_adjust_MW` (広域調整枠), `capacity_determinant` (運用容量決定要因: 熱容量/周波数/安定度/電圧;
the suffix "（作業）" means capacity is reduced by maintenance work, which is a direct outage/constraint flag), `vintage`,
`formulation_date` (策定日), `update_time_jst` (OCCTO 最新更新年月日時刻 of the row), **`public_before_Dm1_10JST`** (True if
`update_time_jst` < 10:00 on D−1, where D = the date of `datetime`), and for actuals `planned_flow_MW`, `n_5min`.
`line` codes: Hokkaido-Honshu (北海道・本州間電力連系設備), Tohoku-Tokyo (相馬双葉幹線), Tokyo-Chubu_FC (周波数変換設備),
Chubu-Kansai (三重東近江線), Chubu-Hokuriku (南福光連系所・南福光変電所の連系設備), Hokuriku-Kansai (越前嶺南線), Kansai-Chugoku
(西播東岡山線・山崎智頭線; plus Kansai-Chugoku_East/_West = 関西-中国（東）/（西）, 翌日 data only, from 2022-02-24),
Kansai-Shikoku (阿南紀北直流幹線), Chugoku-Shikoku (本四連系線), Chugoku-Kyushu (関門連系線), Hokuriku_fence / Chubu_fence /
Kansai_fence (北陸/中部/関西フェンス).

Sign/direction: one row per direction. `direction` is `forward(...)`/`reverse(...)` (OCCTO 順方向/逆方向); the bracket gives the
forward sense. `capacity_MW`, `free_capacity_MW` and `margin_MW` are magnitudes in that direction (OCCTO stores reverse values as
negatives). `flow_MW` is the **net** flow, **positive = forward**, identical on both direction rows.
Forward senses, **inferred** from the sign of typical flows (OCCTO's convention follows area order 北海道→…→九州):
Hokkaido→Tohoku, Tohoku→Tokyo, Tokyo→Chubu (FC), Chubu→Kansai, Chubu→Hokuriku, Hokuriku→Kansai, Kansai→Chugoku,
Kansai→Shikoku, Chugoku→Shikoku, Chugoku→Kyushu. Example check, 2018 Q1–Q2 mean planned flow: 相馬双葉 +2,588 (Tohoku→Tokyo),
関門 −2,084 (= Kyushu→Chugoku), 西播東岡山・山崎智頭 −1,249 (= Chugoku→Kansai), 阿南紀北 −779 (= Shikoku→Kansai). The direction of the fences is left as
`OCCTO_forward` (not determined).

Lines: 北海道・本州間 (Hokkaido-Honshu), 相馬双葉幹線 (Tohoku-Tokyo), 周波数変換設備 (Tokyo-Chubu FC), 三重東近江線
(Chubu-Kansai), 南福光 (Chubu-Hokuriku), 越前嶺南線 (Hokuriku-Kansai), 西播東岡山線・山崎智頭線 (Kansai-Chugoku), 阿南紀北直流幹線
(Kansai-Shikoku), 本四連系線 (Chugoku-Shikoku), 関門連系線 (Chugoku-Kyushu), plus 北陸フェンス (all years) and, after the
**中地域交流ループ** change in March 2026, 中部フェンス / 関西フェンス (and 関西-中国 東/西 in some vintages). From the release
「2026年3月11日(水)~3月13日(金)」 the individual lines 三重東近江線, 南福光, 越前嶺南線 are **no longer published** in the
plan data and are replaced by the fences
(`https://www.occto.or.jp/assets/institution/webkouhyou/202602_YobiritsuWeb_Info_Nakachiiki.pdf`: 「CSVファイルに「三重東近江線」・
「南福光連系所・南福光変電所の連系設備」・「越前嶺南線」…の情報を出力しなくなります。」). Actual flows (kind 11) still list the individual lines.
Any model using Chubu–Kansai/Hokuriku capacities needs a mapping across this break.

### Vintages and ex-ante usability (D−1 10:00 cut-off)
| `vintage` | what it is | published (evidence from `update_time_jst`) | usable before D−1 10:00? |
|---|---|---|---|
| `D-2_initial` (翌々日 策定) | 翌々日 operational capacity, margin, **expected flow (予想潮流, labelled 計画潮流 before Mar 2026)**, free capacity | **≈15:00 on D−2** on all 3,840 days (e.g. D=2026-11-01: "2026/10/30 15:00:04"). Minimum lead to the cut-off is 18.9 h. | **YES (all rows)** |
| `D-2_latest` (翌々日 更新後) | same, last revision of the 翌々日 section | last update on D−2 for 1,961 days and on **D−1 morning** for 1,876 days (mostly 07:00–09:59, typically 08:xx, i.e. just before the spot auction); after 10:00 on 29 days (2018–2025) | **YES if `public_before_Dm1_10JST`** (99.2% of rows). Otherwise fall back to D-2_initial. This is the freshest ex-ante interconnector information and very likely what the spot auction used. |
| `D-1_postspot` (翌日 策定) | 翌日 capacity/free capacity and **planned flow after the JEPX spot auction** (spot results are in the planned flow) | **≈16:50 on D−1** (median 16.83 h after D−1 00:00 in every year 2017–2026) | **NO**. Use as a lagged feature (days ≤ D−1) or as a congestion/market-split target. |
| `actual` (連系線潮流実績) | 5-min measured flow averaged to 30-min, plus the capacity/free capacity/planned flow at that time | ex-post | NO (lagged only) |

Note: in early years (2016–2017) `update_time_jst` sometimes shows later data-correction stamps (e.g. "2017/06/21 15:16:31" for
2016-06 rows). The 策定 version was still formulated on `formulation_date` (策定日 = D−2 for 翌々日, D−1 for 翌日).

### Coverage
| vintage | period | rows/day/line |
|---|---|---|
| D-2_initial, D-2_latest | 2016-06-04 … 2026-12-08 (3,840 days, complete: 368,640 rows per main line = 96 per day) | 96 (48 slots × 2 directions) |
| D-1_postspot | 2016-06-02 … 2026-12-07 (3,842 days) | 96 |
| actual | 2025-04-01 … 2026-12-06 17:30/23:30 (today partial) | 96 |

Individual Chubu–Kansai / Chubu–Hokuriku / Hokuriku–Kansai lines end on 2026-03-31 (D-2 vintages) / 2026-03-13 (D-1_postspot).
Chubu_fence and Kansai_fence start on 2026-03-13/14. Hokuriku_fence covers all years. Per-day stamps are in `raw/occtonet_05_1_update_times.csv`
and `raw/occtonet_05_2_update_times.csv`. Per-line coverage is in `raw/interconnector_coverage.csv`.
Also saved but not merged into the output: `raw/kks/kks_06_*` / `kks_04_*` (広域予備率連系線情報 翌々日 / 翌日・当日 from the
reserve-margin system, FY2025+), which add 移動供給力 and 分断情報 (block-split flags) to the same capacity/flow fields.

### What is not available
- Historical **当日** (intraday) free capacity: today only.
- Actual flows before 2025-04-01: not downloadable now (rolling "previous FY" window). Older actual flows would have to come from TSO
  area data (other agents' scope) or from earlier archives.
- **Outage plans:** 作業停止計画・実績 (2016/03/19〜) is downloadable from the same page (area tab, data type 18) but was not collected
  (it overlaps HJKS/TSO scope). The `capacity_determinant` "（作業）" flag in the 翌々日 data already marks capacity reduced by work outages.

---------------------------------------------------------------------------------------------------------
## Terms of use
OCCTO 「リンク・著作権等」 (`https://www.occto.or.jp/chosakuken.html`):
「本機関ウェブサイトで公開している情報（以下「コンテンツ」といいます。）は、自由に利用できますが、その際は、出典を記載してください。
また、コンテンツを編集・加工等して利用する場合は、出典とは別に、編集・加工等を行ったことを記載してください。」
and 「当機関は、利用者がコンテンツを用いて行う一切の行為…について何ら責任を負うものではありません。」
→ Cite "電力広域的運営推進機関（OCCTO）広域予備率Web公表システム／系統情報サービス" and state that the data were processed
(time shifted to slot start, merged, aggregated). The kks system has its own 免責事項/著作権 link (added in 2024 per the 改修 notice).
It was not read separately. No statement on automated access was found. Request rate was kept at about 1 request per 1.5–2 s.

## Known issues
- 2026-05-20 16:00 slot: OCCTO published an erroneous Hokkaido 広域予備率 of 0.26% and corrected it on 5/26 (OCCTO report, found
  via search; not verified verbatim). Our download is post-correction.
- Okinawa is included in the reserve file (not part of JEPX). Filter it if not needed.
