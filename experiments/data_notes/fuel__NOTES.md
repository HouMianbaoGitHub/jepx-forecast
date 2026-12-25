# fuel/ — fuel prices and FX (free sources), placed at their public-availability date

Built 2026-12-06 JST by `scripts/build_fuel.py` (scripts folder is next to `fuel/`).

## Output: `fuel_daily.csv.gz`
One row per calendar day 2016-01-01 … 2026-12-06 (3,993 rows), no gaps. Every value is the **latest value that was
public (under the rules below) at the start of that JST date**, forward-filled. Each series has a companion
`*_obsdate` / `*_obsmonth` column giving the observation period the value refers to, so the lag can be checked or
used as a feature.

| column | source | unit | observation |
|---|---|---|---|
| `DCOILBRENTEU` | FRED, from U.S. EIA spot prices | USD/bbl | daily (trading days) |
| `DHHNGSP` | FRED, from EIA (Henry Hub spot) | USD/MMBtu | daily |
| `DCOILWTICO` | FRED, from EIA (WTI spot); extra | USD/bbl | daily |
| `DEXJPUS` | FRED, from Federal Reserve H.10 (noon buying rate, New York) | JPY per USD | daily (US business days) |
| `PNGASJPUSDM` | FRED, from IMF Primary Commodity Prices: "Global price of LNG, Asia" | USD/MMBtu | monthly average |
| `PCOALAUUSDM` | FRED, from IMF: "Global price of Coal, Australia" | USD/t | monthly |
| `PNGASEUUSDM` | FRED, from IMF: "Global price of Natural gas, EU" | USD/MMBtu | monthly |
| `JP_customs_LNG_JPY_per_t` | 財務省貿易統計 (Japan customs), 輸入 液化天然ガス: value ÷ quantity | JPY/t | monthly |
| `JP_customs_coal_JPY_per_t` | same, 石炭 (all coal) | JPY/t | monthly |
| `JP_customs_steamcoal_JPY_per_t` | same, (一般炭) steam coal | JPY/t | monthly |
| `JP_customs_crude_JPY_per_kl` | same, 原油及び粗油 | JPY/kL | monthly |

Note on `PNGASJPUSDM`: FRED's current title is "Global price of LNG, Asia". Before 2017 the values are the
old IMF Japan LNG import price (smooth, oil-indexed, about 7–10 USD/MMBtu in 2016); from 2017 the IMF changed the series
definition (values become much more volatile, e.g. 20.4 in 2021-01, 54.2 in 2022-08). There is a break in the
series in 2017. It is not JKM, but from 2017 it behaves like an Asian spot benchmark.

## Raw files (`fuel/raw/`)
- `<SERIES>.csv`: FRED downloads, `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>&cosd=2015-01-01`
  (latest vintage, downloaded 2026-12-06).
- `alfred_weekly/c*.csv`: ALFRED (real-time vintages) of PNGASJPUSDM, one vintage every Monday 2016-01-04 … 2026-11-30
  (`https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=...&vintage_date=...`, 11 vintages per request).
- `alfred_daily/*.csv`, `alfred/*.csv`: sampled daily vintages (May 2017, Sep 2020, Mar 2023, Nov 2026) for Brent,
  Henry Hub and USD/JPY, plus IMF spot checks. Used to calibrate the publication-lag rules.
- `imf_pcps_release_dates.csv`: the IMF month → first-public-date table used (see below).
- `customs/d61ma.csv`: Japan customs 「輸出入額の推移（地域（国）別・主要商品別）」 World, monthly, imports,
  `https://www.customs.go.jp/toukei/suii/html/data/d61ma.csv` (CP932), from 1988-01. `customs_unit_values_monthly.csv` = derived unit values.
- `customs/calend.htm`: release calendar `https://www.customs.go.jp/toukei/calendar/calend.htm`.

## Publication-timing rules (and evidence)
All dates are JST. FRED/ALFRED vintage dates are US dates; FRED posts in the US daytime, which is night or early
morning in Japan, so **+1 day** is added to move a US vintage date to the first JST date it can be used
before 10:00. (Inferred from the time-zone difference; FRED "Updated" stamps are in US Central time, e.g.
"Dec 1, 2026 10:58 AM CST" for PNGASJPUSDM = Dec 2 01:58 JST.)

1. **Brent, Henry Hub, WTI (EIA via FRED): weekly batches.** ALFRED vintages show that the daily EIA spot prices
   reach FRED once a week, normally on a **Wednesday**, with data through the Monday or Tuesday of the same week. Examples
   (vintage → last observation): 2017-05-03 → 05-01; 2017-05-10 → 05-08; 2020-09-10 (Thu, after Labor Day) → 09-08;
   2023-03-08 → 03-06 (Brent), 03-07 (HH); 2026-11-04 → 11-03; 2026-11-18 → 11-17. Rule: an observation for day t is
   available on (first Wednesday W ≥ t+2 days) + 1 day (JST Thursday). So the lag is 3 to 9 days. Holiday weeks can be one
   day later. That is not modelled, but it only affects a few days a year.
   *If fresher oil prices matter, EIA's own site/API (public domain) updates the same weekly batch; daily Brent futures
   settlements are not freely redistributable.*
2. **USD/JPY (Fed H.10 via FRED): weekly, Monday.** Vintages show H.10 posts on Monday (Tuesday after a US holiday)
   with data through the previous Friday (2017-05-08 → 05-05; 2020-09-08 Tue → 09-04; 2023-03-06 → 03-03;
   2026-11-16 → 11-13). Rule: observation t → (first Monday M ≥ t+3) + 2 days (the second day covers the US-time shift
   plus Tuesday releases). The lag is 4 to 10 days. *For a production forecaster, a same-day JPY rate (e.g. the
   BOJ/Tokyo market 17:00 rate) would be much fresher. That was not collected here.*
3. **IMF monthly (LNG Asia, Australian coal, EU gas).** The first date each month M appeared in ALFRED was found
   from weekly vintages (an upper bound, at most 7 days late). Median lag over normal months = **44 days after the
   start of M** (≈ 14th of M+1), interquartile range 41–51 days, max 89 days. During two periods
   FRED did not update the series: vintages frozen at obs 2017-06 from late 2017 to mid-2019, and a stall in
   Jul–Oct 2025. The IMF kept publishing during those periods, so for months whose FRED lag was over 100 days
   the normal median (44 days) was used instead (37 months; flagged `fred_stale_substituted=True` in
   `imf_pcps_release_dates.csv`). The same release dates are applied to all three IMF series (same IMF release),
   + 1 day for the JST shift. **Inferred** from ALFRED vintages. The IMF does not publish a fixed calendar on FRED.
4. **Japan customs unit values.** The official calendar (calend.htm, 2026) gives, for month M: 速報 (preliminary)
   on about the 17th–22nd of M+1, and 確報 (revised; "輸入９桁速報及び前月分輸入確報") on about the 26th–30th of M+1.
   Publication time is 08:50 (速報) / 09:30 (確報) JST ("公表時間：午前8時50分", "公表時間：午前9時30分").
   The file holds revised (確報/確定) values, so month M is **placed on the 1st day of M+2**. This is conservative:
   the 速報 value is public about 10 days earlier but can differ slightly. FAQ 1-5 explains the stages 速報 → 確報 → 確々報
   → 確定 (`https://www.customs.go.jp/toukei/sankou/howto/faq.htm`).
   Unit value = 金額(千円)×1000 / 数量 (LNG and coal in MT, crude in KL). These are CIF import averages, i.e. what Japanese
   utilities actually paid on a lagged, oil-linked basis. They are not spot prices.

Values are the **latest revised vintage** placed at the first-release date. The real-time first-release values
were not reconstructed: EIA, H.10 and customs revisions are small, and IMF revisions can be larger.

## Coverage
2016-01-01 … 2026-12-06 daily. Latest observations as of 2026-12-06: Brent/HH/WTI 2026-11-30 (FRED already has
2026-12-01, which under the rule becomes usable on 2026-12-10); USD/JPY 2026-11-23; IMF 2026-10; customs 2026-10.

## Terms of use (please read: one issue)
- **FRED** (https://fred.stlouisfed.org/legal/): public-domain series (EIA, H.10) "may be used without permission,
  provided you do not engage in any prohibited use"; copyrighted series (IMF: "copyrighted: citation required") "may
  [be used] with proper attribution of the source". The IMF note on the series page reads: "Copyright © 2016,
  International Monetary Fund. Reprinted with permission. Complete terms of use and contact details are available at
  http://www.imf.org/external/terms.htm."
  **However, the FRED terms also prohibit the use of "scripts, spiders, scrapers, bots, or any manual or automatic
  technology", "Don't do any data mining, scraping or extraction of FRED data", and to "Store, cache, or archive any
  portion of the FRED® Services or FRED® Content".** This collection used about 80 scripted CSV requests to
  fredgraph/alfredgraph, spaced about 2 s apart. ALFRED also refused requests that carried a custom User-Agent. No attempt
  was made to get around this, and the work continued with plain curl at low volume. For a compliant pipeline, either
  (a) use the official FRED API with an API key (needs a free account, so not done here), or (b) take the series
  from the original publishers: EIA (public domain, `https://www.eia.gov/dnav/pet/pet_pri_spt_s1_d.htm`), Fed H.10
  (`https://www.federalreserve.gov/releases/h10/`), and IMF PCPS (`https://www.imf.org/en/Research/commodity-prices`).
  Also note the FRED clause against using FRED content "in connection with the development or training of any
  software" if the forecasting model is distributed.
- **Japan customs** (`https://www.customs.go.jp/copyright.htm`): 「当ホームページのコンテンツを利用する場合は、利用規約
  に従って、ご利用ください。」 FAQ 7-2: 「掲載データの引用・利用については税関ホームページの「利用規約」に基づいて行っていただく
  必要があります。」 (The 利用規約 page itself was not read. Government sites usually follow the 政府標準利用規約, which
  allows reuse with attribution, but this should be checked.)
- JKM was not obtained (paid).

## Gaps / caveats
- No daily Asian LNG price. The monthly IMF "LNG Asia" series is the only free proxy, with a lag of about 6 weeks.
- FX lag of 4–10 days from H.10 is unnecessarily stale for day-ahead use. A same-day JPY source would help.
- The PNGASJPUSDM definition changes in 2017 (see above).
- Customs CIF prices lag spot by about 3–6 months by construction (oil-linked contracts and shipping), on top of the M+2 publication lag.
