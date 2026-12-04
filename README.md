# Beijing Next-Day PM2.5 Advisory — CS-808 Semester Project (Team XX)

End-to-end, locally reproducible data product: **will a Beijing monitoring station's daily mean
PM2.5 exceed the 75 µg/m³ standard tomorrow?** Built from 12 hourly station tables (2013–2017),
prepared with SQLite SQL, modelled with a leakage-safe scikit-learn pipeline, verified with
pytest, and served in a 4-view Streamlit dashboard.

## Quickstart (3 commands, run from the repository root)

```bash
pip install -r requirements.txt
python src/prepare.py && python src/train.py && pytest
streamlit run app.py
```

*Windows PowerShell 5 does not support `&&`; run `python src/prepare.py`, `python src/train.py`
and `pytest` one after another.* Python 3.10+ is recommended. Use a fresh virtual environment
(`python -m venv .venv` and activate it) for a clean-room check. Everything runs offline:
the raw data is committed in `data/raw/`, and all paths are relative to the repository root
(`src/config.py`). Runtime: prepare about 6 s, train about 10 s, tests about 3 s.

## What each stage does

| Stage | Command | Output |
|---|---|---|
| 1. Prepare | `python src/prepare.py` | `outputs/warehouse.sqlite` (tables `stations`, `daily`, `features`, `missingness_monthly`) and `outputs/prep_reconciliation.json` |
| 2. Train | `python src/train.py` | `outputs/model_bundle.joblib`, `outputs/experiment_log.json`, `outputs/experiment_history.csv`, `outputs/val_predictions.csv`, `outputs/test_predictions.csv` |
| 3. Verify | `pytest` | 14 tests: contract, keys, join, lag correctness, leakage, artifact smoke, metric reproducibility, charts |
| 4. Dashboard | `streamlit run app.py` | 4 views (below), reading `outputs/` only and never retraining |

**Prepare (SQL).** Loads 12 × 35,064 hourly rows and audits the join to `stations.csv` (orphans,
duplicates). Sets out-of-range readings to NULL, then aggregates to station-days. A daily mean
counts only with at least 18 of 24 hourly readings. Lags join on the calendar day before, and
rolling means use `RANGE` windows, so gaps stay NULL and are never zero-filled. The next-day label
joins on `date + 1 day`. Row counts are reconciled at every stage.

**Train.** Chronological split: train Mar 2013–Feb 2015, validation Mar 2015–Feb 2016, test
Mar 2016–Feb 2017, with a 1-day label embargo at each boundary. The same `ColumnTransformer`
(median imputation with missing indicators, scaling, one-hot encoding with `handle_unknown="ignore"`)
is fitted on train only. Two baselines (majority class and a persistence rule) are compared with
logistic regression and gradient boosting. The model is selected on validation PR-AUC and the
threshold on validation F1; the test year is scored once.

| Test split (n = 4,267) | PR-AUC | F1 | Recall |
|---|---|---|---|
| Persistence baseline | 0.516 | 0.598 | 0.596 |
| Logistic regression | 0.672 | 0.652 | 0.678 |
| **Gradient boosting (selected)** | 0.654 | 0.653 | 0.714 |

## Dashboard views
1. **Data health and provenance:** source and grain, the row-reconciliation table, 10 live
   data-contract checks (pass/fail), missingness by column, and a station × month missingness heatmap.
2. **Explore:** filters for date range, station, site type and season; KPIs with explicit
   denominators; monthly exceedance rate; per-station distribution; next-day exceedance by wind speed.
3. **Model and decision lab:** baseline vs model metrics on validation and test, a threshold
   slider with live precision/recall/F1/cost, confusion matrix, PR curves, a cost curve with
   adjustable miss/false-alarm costs, and a subgroup error audit (station, site type, season,
   today's level).
4. **Live scoring:** loads `model_bundle.joblib`. Score one station-day from a form (prefill from
   a real day, see what actually happened, or load an invalid example), or upload a CSV for batch
   scoring. Invalid, out-of-range and unseen inputs are handled with clear messages. System Card
   caveats are shown.

## Repository structure

```text
├── README.md / DATA_CONTRACT.md / SYSTEM_CARD.md
├── requirements.txt, pytest.ini
├── data/raw/                 # 12 immutable UCI station CSVs + stations.csv (team-built dimension)
├── src/
│   ├── config.py             # paths, seeds, schema, split dates, validity bounds
│   ├── prepare.py            # SQLite SQL preparation -> outputs/warehouse.sqlite + reconciliation log
│   ├── modeling.py           # split, pipeline, persistence baseline, metrics, threshold & subgroup tools
│   ├── train.py              # model selection on validation, single test evaluation, artifact + logs
│   ├── scoring.py            # artifact loading, input validation, scoring (used by app and tests)
│   ├── charts.py             # matplotlib chart builders (used by app and tests)
│   └── data_io.py            # read prepared tables
├── tests/                    # pytest suite (conftest.py + 3 test modules)
├── outputs/                  # generated artifacts (git-ignored, rebuilt by the commands above)
└── app.py                    # 4-view Streamlit dashboard
```

## Team member contributions (fill in before submission)

| Member | Roll / ID | Primary ownership |
|---|---|---|
| *Name 1* | *ID* | *e.g. `src/prepare.py` SQL, `DATA_CONTRACT.md`, View 1* |
| *Name 2* | *ID* | *e.g. `src/train.py`, `src/modeling.py`, `tests/`, View 3* |
| *Name 3* | *ID* | *e.g. `app.py` Views 2 and 4, `src/scoring.py`, `SYSTEM_CARD.md`* |

## AI assistance disclosure
*(Edit to reflect what your team actually did.)* We used Claude (Anthropic) to generate the
initial repository: SQL preparation, training pipeline, tests, dashboard and draft documentation.
The team reviewed, ran and modified every file. Every member can explain the SQL transforms,
leakage defences, tests, dashboard logic and limitations in the viva.

## Data licence
Beijing Multi-Site Air-Quality Data, UCI ML Repository (Chen, 2017, doi:10.24432/C5RK5G), CC BY 4.0.

## Key dates
Final repository and frozen ZIP (`CS808_Project_TeamXX.zip`) due **Friday 11 December 2026, 23:59 PKT**.
Peer reproduction audit, live demo and viva in the Week 15 class.
