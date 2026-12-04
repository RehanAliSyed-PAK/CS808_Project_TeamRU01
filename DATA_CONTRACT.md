# Data Contract — Beijing Next-Day PM2.5 Advisory

## 1. Provenance and licence
- **Source:** *Beijing Multi-Site Air-Quality Data*, UCI Machine Learning Repository, dataset 501 —
  Chen, S. (2017), doi:10.24432/C5RK5G. Air pollutants from the Beijing Municipal Environmental
  Monitoring Center; meteorology from the nearest China Meteorological Administration station.
- **Licence:** CC BY 4.0 (attribution: Song Chen; Zhang et al., 2017, *Proc. R. Soc. A* 473:20170457).
- **Coverage:** 12 national monitoring stations, hourly, 2013-03-01 00:00 to 2017-02-28 23:00 (local time).
- **Files (immutable, committed in `data/raw/`, 31 MB total):**
  - `PRSA_Data_<Station>_20130301-20170228.csv` — 12 hourly fact tables, 35,064 rows each (420,768 total).
    Obtained from a public GitHub mirror of the UCI release (`github.com/alenas2/AirQuality_Project`,
    files renamed back to the UCI names). Row counts (35,064 per station) and per-column missing
    counts match the UCI release. A hash of the 12 files is logged in
    `outputs/prep_reconciliation.json` (`raw_sha256_12`), so any change to the raw data is detectable.
  - `stations.csv` — station dimension table written by the team: `station` (key), `district`,
    `site_type`. Team-defined classification: `suburban` = the 4 stations in outer districts
    (Changping, Dingling, Huairou, Shunyi); `urban` = the 8 stations in the central districts.

## 2. Grain, keys and joins

| Table | Grain (one row =) | Primary key | Produced by |
|---|---|---|---|
| raw station files | one station × one hour | (`station`, `year`, `month`, `day`, `hour`) | UCI |
| `stations` | one monitoring station | `station` | team |
| `daily` | one station × one calendar day | (`station`, `date`) | `src/prepare.py` |
| `features` | one station × one day **with a valid next-day label** | (`station`, `date`) | `src/prepare.py` |
| `missingness_monthly` | one station × one month | (`station`, `month`) | `src/prepare.py` |

- **Join:** hourly facts `INNER JOIN stations ON station`, preceded by an **anti-join audit**: zero
  orphan readings, zero stations without readings, zero duplicate station-hours. Any non-zero
  count raises `DataContractError` and stops the pipeline.
- **Time joins are calendar joins, not row offsets:** `pm25_lag1` joins `date - 1 day`; the label
  joins `date + 1 day`. A missing day therefore yields NULL, never the value from two days ago.
  Rolling means are SQL `RANGE` windows over the Julian day number.

## 3. Schema, ranges and missing-value policy (model table `features`)

| Column | Dtype | Role | Valid range / values | Missing policy |
|---|---|---|---|---|
| `station` | string | key + categorical | 12 known stations | never null |
| `date` | datetime64 | key (observation day) | 2013-03-01 … 2017-02-27 | never null |
| `target_date` | datetime64 | label day | `date + 1 day` exactly | never null |
| `district`, `site_type` | string | dimension attrs | `site_type` ∈ {urban, suburban} | never null (join is complete) |
| `pm25_hours` | int | coverage | 0–24 | never null |
| `pm25_mean`, `pm25_max` | float | features | 0–1000 µg/m³ | NULL if < 18 valid hours that day |
| `pm10_mean`, `o3_mean` | float | features | 0–1000 µg/m³ | NULL if < 18 valid hours |
| `so2_mean`, `no2_mean` | float | features | 0–500 µg/m³ | NULL if < 18 valid hours |
| `co_mean` | float | feature | 0–15000 µg/m³ | NULL if < 18 valid hours |
| `temp_mean` / `dewp_mean` | float | features | −30–45 °C / −45–35 °C | NULL if < 18 valid hours |
| `pres_mean` | float | feature | 950–1060 hPa | NULL if < 18 valid hours |
| `rain_sum` | float | feature | 0–300 mm | NULL if < 18 valid hours |
| `wspm_mean` | float | feature | 0–20 m/s | NULL if < 18 valid hours |
| `wd_mode` | string | categorical | 16 compass points | NULL if no valid hour |
| `pm25_lag1`, `pm25_delta1` | float | features | 0–1000 / ±1000 | NULL if yesterday invalid |
| `pm25_roll3` / `pm25_roll7` | float | features | 0–1000 | NULL unless ≥ 2 of 3 / ≥ 5 of 7 days valid |
| `city_pm25_mean` | float | feature | 0–1000 | NULL unless ≥ 6 of 12 stations valid that day |
| `month_sin`, `month_cos`, `season` | float / string | calendar | [−1, 1] / 4 seasons | never null |
| `target_exceed_next_day` | int64 | **binary target** | {0, 1}: next-day mean ≥ 75 µg/m³ | rows without a valid next-day mean are **excluded and logged** (380 rows) |

**Policy summary.** Raw `NA` stays NULL. Hourly readings outside the physical bounds in
`src/config.py:RAW_BOUNDS` are set to NULL and counted (16 O₃ readings > 1000 µg/m³). No column is
ever zero-filled. The only imputation is the median/most-frequent step **inside** the scikit-learn
`Pipeline`, fitted on the training split, with explicit missing-indicator columns.

## 4. Row reconciliation (from `outputs/prep_reconciliation.json`)
420,768 raw hourly rows → 420,768 after the station join → 17,532 station-days (= 12 × 1,461 days,
complete grid) → 17,164 days with a valid daily PM2.5 mean (368 low-coverage days kept as NULL)
→ **17,152 modelling rows** after dropping 380 rows whose next-day label is missing.

## 5. Known data-quality issues
1. CO (4.9 %), O₃ (3.2 %) and NO₂ (2.9 %) have the most missing hours; gaps cluster in multi-day
   instrument outages (visible in Dashboard View 1, station × month heatmap).
2. CO reaches 10,000 µg/m³ during severe haze episodes; these values are within bounds and kept.
3. Weather comes from the nearest CMA station, so neighbouring air-quality sites share near-identical weather.
4. Raw timestamps are local time with no timezone field; days are calendar days in Beijing time.

Enforced by: `tests/test_data_contract.py` (schema, keys, join, bounds, no zero-fill, independent
recomputation of daily means, lags and labels from the raw CSV) and View 1 of the dashboard.
