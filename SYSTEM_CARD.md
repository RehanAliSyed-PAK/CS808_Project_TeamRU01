# System / Model Card — Beijing Next-Day PM2.5 Advisory

## 1. Intended use and users
- **Decision supported:** whether to issue a next-day "unhealthy air" advisory for a monitoring
  station's area, i.e. predict if tomorrow's 24-hour mean PM2.5 will be ≥ 75 µg/m³ (China GB 3095-2012 Grade II limit).
- **Users:** municipal environmental / public-health analysts reviewing station-level risk each evening.
- **Output:** probability + advisory flag at threshold t* = 0.37 (chosen on validation).
- **Out of scope — refused use:** this system **must not be used to make decisions about individual
  people** (medical triage, insurance pricing, school or work attendance rules), **nor for any city
  other than Beijing or any period after February 2017** without retraining and revalidation. The
  dashboard warns on unseen stations and out-of-range inputs, but cannot detect a different city.

## 2. Data coverage and known biases
- 12 stations, 2013-03-01 to 2017-02-28; 8 urban and 4 suburban sites, so suburban conditions are under-represented.
- Pollution fell over the period: the next-day exceedance rate is 44.2 % in train, 34.4 % in validation
  and 38.5 % in test, so the base rate shifts between splits.
- 368 station-days lack a valid daily mean (under 18 hourly readings); outages cluster in time.

## 3. Validation protocol and results
- **Split:** chronological. Train 2013-03-01 → 2015-02-27 (8,544 rows); validation 2015-03-01 → 2016-02-28
  (4,317); test 2016-03-01 → 2017-02-27 (4,267). Validation and test each span one full year with a winter.
  One boundary day per split is embargoed (24 rows), so no label comes from the next split.
- **Leakage controls:** features use only today and the past. Imputer, scaler and one-hot encoder
  sit inside a scikit-learn `Pipeline` fitted on train only (tested). Model choice uses validation
  PR-AUC; t* maximises validation F1; the test year was scored once.

| Held-out test (n = 4,267, 38.5 % positive) | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Majority class | 0.385 | 0.500 | — | 0.000 | 0.000 |
| Persistence ("tomorrow = today") | 0.516 | 0.675 | 0.599 | 0.596 | 0.598 |
| Logistic regression (C = 0.1, t = 0.48) | **0.672** | **0.794** | 0.628 | 0.678 | 0.652 |
| **Gradient boosting (selected, t* = 0.37)** | 0.654 | 0.792 | 0.602 | **0.714** | **0.653** |

Both learned models beat persistence by about 0.14–0.16 PR-AUC. Gradient boosting won on validation (0.722 vs 0.682)
but is level with logistic regression on test: the extra complexity bought little. We report
this as found and did not re-select on test.

## 4. Subgroup errors and failure modes (test split, t* = 0.37)
- **Sudden haze onset — the main weakness.** When today's mean is below 75, the model misses **49.6 %**
  of next-day exceedances (641 events). It sees no weather forecast, so a stagnant-air front arriving
  overnight is invisible to it. Example: Dongsi, 2016-12-15, scored 16 % and the next day reached 140 µg/m³.
- **Winter false alarms:** false-alarm rate 42.5 % in winter vs 16.7 % in autumn. High winter
  levels make the model over-predict persistence of haze.
- **Suburban sites:** miss rate 32.6 % vs 26.9 % urban; Huairou is worst (37 %).
- **Input edge cases (View 4):** physically impossible values → treated as missing, with an error message;
  values outside the training 1–99 % range → warning; unseen station/category → ignored by the
  encoder, with a warning; mostly-empty rows → warning that the score relies on imputation.

## 5. Drift monitoring and maintenance
- **Before every retrain:** `pytest` must pass (schema, join, no zero-fill, leakage, artifact smoke tests).
- **Weekly triggers to review or retrain:** (1) rolling 30-day PR-AUC drops below the persistence
  baseline on the same days; (2) the advisory rate moves more than 10 points away from the observed exceedance rate;
  (3) any feature's missing rate exceeds 2× its training rate (stored in the artifact's `train_ranges`);
  (4) the monthly mean of `pm25_mean` leaves the training 1–99 % band; (5) schema change or a new station.
- **Known future shift:** emission controls keep lowering base rates, so recalibrate t* on recent data yearly.

## 6. Ethical and privacy considerations
- No personal data: the inputs are station-level environmental measurements.
- **Unequal error costs:** a missed exceedance exposes vulnerable people (asthma, elderly, children);
  a false alarm costs credibility and outdoor activity. The dashboard's cost sliders make this
  trade-off explicit; we chose a recall-leaning threshold (recall 0.71).
- Higher suburban miss rates could under-protect outer districts, so they should be monitored per district.
- The tool supports an analyst; it does not replace official forecasts that use meteorological models.
