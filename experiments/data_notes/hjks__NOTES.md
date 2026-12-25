# HJKS (発電情報公開システム) outage data — notes

Downloaded 2026-12-06 ~17:05 JST. Build script: `experiments/data_scripts/build_hjks.py` (download: `fetch_restricted.py --hjks`)
(checks: `data_scripts/check_hjks.py`).

## Source / how obtained
- The URL in the task (`hjks.jepx.go.jp`) does not resolve (NXDOMAIN). The real site is **https://hjks.jepx.or.jp/hjks/**
  (linked from https://www.jepx.jp/system/documents/). Public pages: `/hjks/top` (latest updates), `/hjks/outages`
  (停止情報一覧), `/hjks/unit_status` (unit status by period), `/hjks/unit` (registered units). No login is needed.
- `/hjks/outages` has a **「CSVダウンロード」** button (POST form `outages` with `csv=csv` + `_csrf` token from the page).
  With empty filters it returns **every record in the database** (60,605 rows, CP932, file
  `raw/outages_full_20261206.csv`). Embedded newlines occur inside quoted 停止原因 fields; rows end with a trailing comma.
- The page grid uses a JSON endpoint **`POST /hjks/outages_ajax`** (w2ui: `cmd=get-records&limit=..&offset=..&_csrf=..`,
  needs the session cookie). Same 60,605 records, plus hidden fields `id` (DB record key), `unitcd` (unit code), `no`, `no2`.
  Fetched in 7 pages of 10,000 (2 s apart): `raw/outages_ajax_*.json`. **The build uses these JSON files** (CSV kept for reference;
  contents are identical apart from the extra keys).
- Unit register: `POST /hjks/unit_list_ajax` → `raw/unit_list_ajax.json` (523 units; area, plant code, type, capacity,
  start/end dates). Used only to fill blank 発電形式 and to flag units no longer registered.
- Operating manual: `raw/hjks_manual_2020_09.pdf` (https://hjks.jepx.or.jp/hjks/pdf/hjks_manual_2020_09.pdf). It states HJKS
  went live on 2016-04-11 ("HJKSは，平成28年4月11日より稼働します") and that from **2020-10-01** output reductions (出力低下) of
  ≥100 MW expected to last ≥24 h must also be published. It also says no API is planned for registrants
  ("API（アプリケーションプログラムインタフェース）の用意は，予定していません。").
- Total traffic: ~20 requests, ≥1.5 s apart, no login.

## Fields (raw → events table)
エリア→`area` (English; Okinawa kept in events, excluded from panels), 発電事業者→`company`, 発電所コード→`plant_code`,
発電所名→`plant_name`, unitcd→`unit_code`, ユニット名→`unit_name`, 発電形式→`gen_type_jp`/`fuel`, 認可出力(kW)→`installed_kW`,
停止区分→`outage_class_jp` (計画停止 / 計画外停止 / 出力低下), 種別→`outage_type_jp` (停止・定期検査等, 停止・設備故障, 停止・送電線等制約,
停止・長期計画停止, 停止・燃料制約, 停止・その他, 低下・設備故障, 低下・送電線等制約, 低下・燃料制約, 低下・その他; blank for many older
records), 低下量(kW)→`reduction_kW_reported` (only for 出力低下), 停止日時→`start_dt` (minute resolution), 復旧見通し→
`restoration_outlook_jp` (あり/なし), 復旧予定日→`expected_end_date` (**date only**, no time), 停止原因→`cause_jp` (free text),
最終更新日時→`last_updated_jst`, id→`record_id`.

Derived: `reduction_MW` (= 低下量 for derates, installed capacity for full stops, capped at installed); `category`
(planned = 計画停止, and 出力低下 except 低下・設備故障; unplanned = 計画外停止 and 低下・設備故障 derates);
`fuel` (原子力→nuclear, 火力（石炭）→coal, 火力（ガス）→lng, 火力（石油）→oil, 水力→hydro incl. pumped storage, rest→other; 405 blank
types filled from unit list by plant code where possible); `open_ended` (no/placeholder expected end); `effective_end_date`;
`longterm` (open-ended, 長期計画停止, or expected duration >365 d); `published_est_jst`, `revised_after_publication`, `lead_days_est`;
`flag_bad_start` (358 records with blank or placeholder start such as 9998/12/25, 2999/12/31 — excluded from panels);
`unit_in_current_unit_list`.

## Publication timestamp — what exists
- HJKS shows only **最終更新日時 (last update time)** of the **latest version** of each record. There is no 登録日時 (first
  publication time) column and **no revision history**; deleted records disappear (record ids span 10007–81861 → ~11,250 ids
  missing — presumably deleted/cancelled records or test entries; not recoverable).
- 36% of records were edited after first publication (typical edits: extending 復旧予定日, setting 復旧見通し, fixing times).
- **Estimated first publication (`published_est_jst`)**: the hidden `id` is a creation-order serial (bucketed minimum update time
  rises monotonically with id; old records updated in 2026 keep their 2016 ids). Since every later-created record's last update
  is ≥ its own creation time ≥ creation time of earlier ids, `published_est = min(last_updated of all records with id ≥ this id)`
  is a valid **upper bound** on first-publication time. It is tight: median gap between consecutive estimates 0 h, 90th pct 3.4 h,
  99th pct 25 h. Consistency check: unplanned stops get median lead −0.1 d (published ~2–3 h after the trip), as expected.
- `outage_known_daily` keeps a record for date D iff `published_est_jst ≤ D−1 10:00 JST`. Because the estimate is an upper
  bound, inclusion is conservative (no look-ahead on *existence* of a record).
- **Limitation (look-ahead in content):** the record's contents are the *latest* version. Expected end dates, MW and even
  start dates may have been revised after the cutoff; records that were cancelled (deleted) before today are missing even though
  a forecaster would have seen them. Column `revised_after_cutoff_MW` in the known panel gives the MW in each cell coming from
  records last edited after that day's cutoff (≈41% of known MW overall, mostly long-term records re-saved later); only the
  remaining part is guaranteed to show exactly what was on screen at the time. Typical bias: outages that were extended appear
  "known" for their full final length; extensions were actually learned later.

## Outputs
- `outage_events.csv.gz` — 60,605 rows (one per HJKS record, UTF-8), all areas incl. Okinawa.
- `outage_daily.csv.gz` — 212,058 rows = 3,927 days (2016-04-01 … 2026-12-31) × 9 areas × 6 fuels. Columns:
  `date, area, fuel, planned_MW, unplanned_MW, longterm_MW`. An outage counts in full on every calendar date from the date of
  `start_dt` to `expected_end_date` inclusive (partial days count fully). Overlapping records of the same unit are **not
  summed**: per unit-day the largest reduction is kept (ties → unplanned). `longterm_MW` (extra column) is the part of
  planned+unplanned coming from `longterm` records — subtract it to get a "transient outage" signal.
- `outage_known_daily.csv.gz` — same grid and columns plus `revised_after_cutoff_MW`; restricted as described above.
- Dates after 2026-12-06 contain only already-announced (mostly planned) outages.
- Open-ended records (no 復旧予定日, or 9999/2099 placeholders) run until the day before the next record of the same unit starts,
  otherwise to the panel end.

## Coverage and gaps
- First records published 2016-04-12; outages start 2016-04 onward (older start dates belong to units already offline at launch).
  Units ≥100 MW only (law/guideline threshold); wind/solar essentially absent. April 2016 is incomplete (bulk registration
  2016-04-12…28, so "known" coverage is low in April 2016).
- **Derates (出力低下) exist only from 2020-09-25** (obligation from 2020-10-01). Before that only full stops are in the data →
  structural break in planned/unplanned MW for coal/LNG in Oct 2020.
- Some operators registered late: e.g. Japan Atomic Power's 東海第二 and 敦賀2 records were created 2023-01-12 (start 2011);
  they appear in `outage_daily` from 2016 but in `outage_known_daily` only from 2023.
- 種別 is blank for ~21.6k (mostly pre-2022) records; the planned/unplanned split relies on 停止区分.
- Start time has minutes, expected end is a date only; actual end times are not published separately — when an outage ends
  the operator updates 復旧予定日 (so the latest version's end date ≈ actual return date for past events).
- A few odd records (placeholder 9998/9999 years, end before start) are flagged or truncated as described.

## Long-term shutdowns / nuclear
HJKS represents units that have been offline for years (post-2011 nuclear, mothballed oil/LNG units) as a single **open-ended
stop record** (復旧見通し=なし, no 復旧予定日), usually 計画停止 (Fukushima Daini 1–4 and Kashiwazaki-Kariwa 2 are filed as 計画外停止
since 2011-03-11 / 2007-07). These are never closed when a unit is decommissioned: Fukushima Daini 1–4, Genkai 2, Ikata 2,
Onagawa 1 have open records although decommissioned (2018–2019) and no longer in the unit register. Hence a large constant
nuclear "outage" baseline: mean unavailable nuclear 36.9 GW (2016) → 28.4 GW (2026), almost all `longterm`; the
5.5 GW constant nuclear "unplanned" in Tokyo = Fukushima Daini (4.4 GW) + KK2 (1.1 GW). Restarted units (Takahama, Ohi, Genkai,
Sendai, Ikata 3, Mihama 3, Onagawa 2, Shimane 2, KK6) show the old long record closing at restart, then periodic 定検 stops and
post-inspection 出力低下 (調整運転) records. Several units are not in HJKS at all (e.g. Fukushima Daiichi, Mihama 1–2, Genkai 1, Tsuruga 1, Shimane 1, Ikata 1, and
Ohi 1–2, which were offline in 2016 and later decommissioned) — so the nuclear baseline is not the full fleet. Recommendation: use `longterm_MW` to separate the baseline, or use changes in outage MW.

## How far ahead outages are announced (estimated first publication vs start, 2016-05 onward)
- 計画停止 (planned stops, n=44,163): median lead 18 d; 65% ≥7 d ahead, 84% ≥1 d ahead; 84% were public before 10:00 on the day
  before they started. Long inspections (nuclear 定検) are often registered months to years ahead.
- 計画外停止 (unplanned, n=2,835): 91% published after the start (median ~2–3 h after); only 13% of unplanned events (incl.
  failure derates) were public before D−1 10:00 of their start day — so unplanned outages mostly enter the known panel from the
  second day of the outage onward.
- 出力低下 (derates, n=12,664): median lead 1.6 d; 71% ≥1 d ahead.
- Overall, 94.6% of planned and 94.5% of unplanned MW-days in `outage_daily` are in `outage_known_daily` (unplanned ones are
  mostly multi-day, so they become known after the first day).

## Terms of use
HJKS has no separate terms page; its footer link "免責事項・著作権" points to http://www.jepx.org/disclaim/index.html, which now
redirects to the JEPX site; the current JEPX terms are at **https://www.jepx.jp/disclaimer/** (ご利用条件 / 免責事項 / 著作権):
- 「当ウェブサイトをご利用される前に以下のご利用条件をお読みいただき、これらの条件に同意された場合にのみご利用ください。」
- 免責: 「本所は、当ウェブサイトの情報が完全であり、または正確であるとの表示または保証は一切行いません。また、本所は皆様がこれらの情報を使用されたこと、もしくは、ご使用になれなかったこと、また、当ウェブサイトをご利用になったことにより生じるいかなる損害についても責任を負うものではありません。」
- 著作権: 「当ウェブサイトに掲載されている内容に関する著作権は本所にあります。利用する場合は、出所を明示した上でご利用下さい。また、当ウェブサイトのご利用条件および公開されている情報の変更・削除は原則として予告なしに行いますのであらかじめご了承ください。」
- HJKS purpose statement (top page): 「本サイトは、上記に基づき、発電事業者が、インサイダー情報を適時に公表するための情報公表サイトとして設けられたものである。」
Interpretation: use (including research modelling) is permitted subject to **source attribution** (出所明示); copyright stays with
JEPX; no warranty. There is no explicit licence for redistribution and no explicit prohibition — redistributing derived
aggregates with attribution ("出所: 日本卸電力取引所 発電情報公開システム(HJKS)") seems consistent with the wording; republishing the
full raw dump is not explicitly authorised, so ask JEPX (hjks@jepx.org) if that is intended. Data may be changed/deleted
without notice (relevant for reproducibility: keep `raw/`).
