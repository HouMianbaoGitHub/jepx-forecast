# Area-weighted weather (era5_weighted.csv, fc_day1_weighted.csv)

Built by `research/xp/build_weighted_weather.py` (fetch → weights → aggregate → validate).
Retrieval date of all sources: 2026-12-06.

## Files

| file | content |
|---|---|
| `era5_weighted.csv` | Open-Meteo archive (ERA5 best-match), hourly, JST, 2016-01-01 → latest. Columns `var|Area` like `era5.csv` |
| `fc_day1_weighted.csv` | Open-Meteo previous-runs API, `*_previous_day1` (forecast issued the day before), same layout |
| `weights.csv` | long table: snapshot, var (pop/pv/wind), area, prefecture, point, value (raw), weight (sums to 1 per snapshot/var/area), unit |
| `validation_era5.csv`, `validation_fc_day1.csv` | R² single-city vs weighted (see below) |
| `raw_points/` | cached raw Open-Meteo JSON, one file per kind/year/batch of 20 points (reruns skip existing files) |
| `sources/` | downloaded source spreadsheets (population, FIT/FIP tables) |

Variables (per area):
- `temperature_2m` — population-weighted (°C)
- `shortwave_radiation` — PV-capacity-weighted (W/m²)
- `wind_speed_100m` — wind-capacity-weighted (km/h, Open-Meteo default unit, same as era5.csv)
- `wind_cubed_100m` — wind-capacity-weighted mean of wind_speed_100m³ ((km/h)³); weighting is done on the cube, not the cube of the weighted mean

Weights are time-varying for PV and wind: normalised area weights are linearly interpolated by day between
FIT/FIP snapshots (2017-06-30, then every 31 March 2018–2026, and 2026-06-30), held constant before the first
and after the last snapshot. Population weights are static (2024-10-01).
A point whose value is missing is dropped and the remaining weights are renormalised (area value is NaN if <50 % of weight is available).

## Points (58)

- 46 prefectural capitals (prefectural-office coordinates, Okinawa excluded).
- 2 split points: Numazu (35.096, 138.864) for east Shizuoka (Tokyo area); Obama (35.495, 135.746) for Fukui Reinan (Kansai area).
- 10 wind-farm points (used for wind only, replacing/sharing the capital in that prefecture):
  Hokkaido: Soya coast (45.30, 141.80) 1/3, Tomamae coast (44.30, 141.66) 1/3, Sapporo/Ishikari (capital) 1/3;
  Aomori: Rokkasho (40.98, 141.37) 1/2, Tsugaru west coast (40.95, 140.32) 1/2;
  Akita: Noshiro coast (40.20, 140.02) 1/2, Akita city (capital, coastal) 1/2;
  Iwate: Kuzumaki (40.04, 141.45); Fukushima: Abukuma highlands (37.40, 140.70); Mie: Aoyama highlands (34.70, 136.25);
  Shizuoka (Chubu part): Enshu-nada coast (34.66, 137.85); Kagoshima: Nagashima (32.18, 130.17).
  The within-prefecture fractions are judgement, not data.

## Prefecture → area mapping and splits

Home areas: Hokkaido; Tohoku = Aomori, Iwate, Miyagi, Akita, Yamagata, Fukushima, Niigata; Tokyo = Ibaraki, Tochigi,
Gunma, Saitama, Chiba, Tokyo, Kanagawa, Yamanashi (+ east Shizuoka); Chubu = Nagano, Gifu, Shizuoka (west), Aichi, Mie;
Hokuriku = Toyama, Ishikawa, Fukui (Reihoku incl. Tsuruga); Kansai = Shiga, Kyoto, Osaka, Hyogo, Nara, Wakayama (+ Fukui Reinan, south Mie);
Chugoku = Tottori, Shimane, Okayama, Hiroshima, Yamaguchi; Shikoku = 4 prefs; Kyushu = 7 prefs. Okinawa excluded.

Fractional splits (the part served by the other TSO). PV and wind shares are computed from the municipal FIT/FIP
table (表B, 2026-06) and applied to all snapshots; population shares are approximate (municipal 2020 census populations):

| prefecture | other area | municipalities assigned to other area | pop share | PV share | wind share | point used |
|---|---|---|---|---|---|---|
| Shizuoka | Tokyo | Numazu, Atami, Mishima, Fujinomiya, Ito, Fuji, Gotemba, Shimoda, Susono, Izu, Izunokuni, Higashi-Izu, Kawazu, Minami-Izu, Matsuzaki, Nishi-Izu, Kannami, Shimizu, Nagaizumi, Oyama | 0.32 | 0.249 | 0.484 | Numazu |
| Fukui | Kansai | Obama, Mihama, Takahama, Ohi, Wakasa | 0.09 | 0.061 | 0 | Obama |
| Mie | Kansai | Kumano, Mihama, Kiho | 0.02 | 0.013 | 0 | Tsu (capital) |
| Gifu | Hokuriku | Hida, Shirakawa-mura | 0.012 | 0.003 | 0 | Gifu (capital) |

Simplifications: the Fuji river boundary cuts through Fuji and Fujinomiya cities (both assigned wholly to Tokyo);
Hida city is only partly Hokuriku-served; tiny boundary areas elsewhere (e.g. Ako/Hyogo, Niigata–Tohoku is a full mapping) ignored.

## Sources and terms

1. Population: Statistics Bureau of Japan, 人口推計（2024年10月1日現在）第2表 都道府県、男女別人口.
   https://www.stat.go.jp/data/jinsui/2024np/zuhyou/05k2024-2.xlsx (page https://www.stat.go.jp/data/jinsui/2024np/index.html).
   No 2025-10-01 estimate is published (2025 census year). Terms: Statistics Bureau site terms
   (https://www.stat.go.jp/info/riyou.html), PDL1.0 / CC BY 4.0 compatible: cite source + URL, state that data were processed.
   Credit: 「出典：総務省統計局『人口推計（2024年10月1日現在）』を加工して作成」.
2. PV and wind capacity: 資源エネルギー庁 再生可能エネルギー 固定価格買取制度 情報公表用ウェブサイト, 公表情報
   https://www.fit-portal.go.jp/PublicInfoSummary — 表A 都道府県別認定・導入量 (snapshots listed in `build_weighted_weather.py`, FIT_A, file IDs
   `https://www.fit-portal.go.jp/servlet/servlet.FileDownload?file=<id>`), 表B 市町村別 2026-06 (file 015hA000001K8Ib).
   Used: 導入容量 (installed capacity) = 新規認定分 (表A②-1) + 移行認定分 (表A②-2); PV = 10kW未満 + 10kW以上; wind = 20kW未満 + 20kW以上 (incl. offshore).
   Covers FIT/FIP (and RPS-migrated) plants only: non-FIT plants (pre-2012 projects not migrated, non-FIT self-consumption / corporate PPA PV) are missing.
   Terms: the fit-portal site's own terms page was not found; METI/ANRE sites use 政府標準利用規約 (第2.0版), CC BY 4.0 compatible
   (https://www.enecho.meti.go.jp/about/linksto_thissite/). Credit: 「出典：資源エネルギー庁 固定価格買取制度 情報公表用ウェブサイトのデータを加工して作成」.
3. Weather: Open-Meteo (https://open-meteo.com/), Historical Weather API (ERA5 / ERA5-Land, Copernicus) and Previous Runs API.
   Licence CC BY 4.0 — attribution "Weather data by Open-Meteo.com"; ERA5 contains modified Copernicus Climate Change Service information.
   Free API is for non-commercial use; rate limits 600/min, 5,000/h, 10,000/day (weighted calls).

## Forecast archive coverage (Open-Meteo previous-runs, `*_previous_day1`, best-match model)

- temperature_2m: from 2021-03-24 (small gaps Dec 2023 – Jan 2024)
- shortwave_radiation: from 2022-07-02, but the three Hokkaido points (Sapporo, Soya, Tomamae) are missing until 2024-01-19 → Hokkaido radiation NaN before that; all points from 2024-01-19
- wind_speed_100m: from 2024-02-16
- The underlying model mix changes over time (best_match), so forecast skill is not stationary across 2021–2024.

## Validation (R², daily, 2025-01-01..2026-11-30; `validation_era5.csv`)

Same tests as the single-city baseline (solar: month-normalised daily solar_pot vs month-normalised daily radiation;
wind: daily wind_pot vs daily Σ ws³ (`wind_weighted_cubed` = daily Σ of weighted ws³); demand: daily mean vs T + T² + weekday).
Single-city numbers reproduce the baseline exactly. See the script output / csv for the fc_day1 version (2025-11-01..2026-11-30).
