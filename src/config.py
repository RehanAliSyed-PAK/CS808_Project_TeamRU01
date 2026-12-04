"""Shared configuration: relative paths, seeds, schema, split dates and validity bounds.

Every path is derived from the repository root, so the project runs from any clone location.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- paths
RAW_DIR = ROOT / "data" / "raw"
RAW_GLOB = "PRSA_Data_*_20130301-20170228.csv"
STATIONS_FILE = RAW_DIR / "stations.csv"

OUT_DIR = ROOT / "outputs"
DB_PATH = OUT_DIR / "warehouse.sqlite"          # prepared tables (features, stations, missingness)
RECON_PATH = OUT_DIR / "prep_reconciliation.json"
BUNDLE_PATH = OUT_DIR / "model_bundle.joblib"
LOG_PATH = OUT_DIR / "experiment_log.json"      # latest run (full detail)
HISTORY_PATH = OUT_DIR / "experiment_history.csv"  # one appended row per run
VAL_PREDS_PATH = OUT_DIR / "val_predictions.csv"
TEST_PREDS_PATH = OUT_DIR / "test_predictions.csv"

SEED = 42

# ---------------------------------------------------------------- raw schema
RAW_COLUMNS = [
    "No", "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM", "station",
]
RAW_ROWS_PER_STATION = 35064          # 1461 days x 24 hours (2013-03-01 .. 2017-02-28)
N_STATIONS = 12
WIND_DIRECTIONS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]

# ---------------------------------------------------------------- problem definition
PM25_STANDARD = 75.0     # China GB 3095-2012 Grade II 24-hour mean limit for PM2.5 (ug/m3)
MIN_HOURS_PER_DAY = 18   # a daily mean is only valid with >= 18 of 24 hourly readings

DATE_COL = "date"
STATION_COL = "station"
KEY_COLS = [STATION_COL, DATE_COL]
TARGET_COL = "target_exceed_next_day"

NUM_FEATURES = [
    "pm25_mean", "pm25_max", "pm10_mean", "so2_mean", "no2_mean", "co_mean", "o3_mean",
    "temp_mean", "pres_mean", "dewp_mean", "rain_sum", "wspm_mean",
    "pm25_lag1", "pm25_roll3", "pm25_roll7", "pm25_delta1",
    "city_pm25_mean", "pm25_hours", "month_sin", "month_cos",
]
CAT_FEATURES = ["station", "site_type", "wd_mode", "season"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES

# ---------------------------------------------------------------- chronological split
# Each of validation and test covers one full seasonal cycle (winter haze included).
TRAIN_START = "2013-03-01"
VAL_START = "2015-03-01"
TEST_START = "2016-03-01"
DATA_END = "2017-02-28"
# A row dated d carries the label of day d+1, so the last day before each boundary is
# embargoed (dropped): otherwise its label would be the first day of the next split.
EMBARGO_DAYS = 1

# ---------------------------------------------------------------- physical validity bounds
# Used by prepare.py (out-of-bound readings -> NULL), tests, and the live-scoring form.
VALID_BOUNDS = {
    "pm25_mean": (0.0, 1000.0), "pm25_max": (0.0, 1000.0), "pm10_mean": (0.0, 1000.0),
    "so2_mean": (0.0, 500.0), "no2_mean": (0.0, 500.0), "co_mean": (0.0, 15000.0),
    "o3_mean": (0.0, 1000.0), "temp_mean": (-30.0, 45.0), "pres_mean": (950.0, 1060.0),
    "dewp_mean": (-45.0, 35.0), "rain_sum": (0.0, 300.0), "wspm_mean": (0.0, 20.0),
    "pm25_lag1": (0.0, 1000.0), "pm25_roll3": (0.0, 1000.0), "pm25_roll7": (0.0, 1000.0),
    "pm25_delta1": (-1000.0, 1000.0), "city_pm25_mean": (0.0, 1000.0),
    "pm25_hours": (0.0, 24.0), "month_sin": (-1.0, 1.0), "month_cos": (-1.0, 1.0),
}
# Hourly raw bounds applied in SQL before aggregation (values outside -> NULL, logged).
RAW_BOUNDS = {
    "PM2.5": (0, 1000), "PM10": (0, 1000), "SO2": (0, 500), "NO2": (0, 500),
    "CO": (0, 15000), "O3": (0, 1000), "TEMP": (-30, 45), "PRES": (950, 1060),
    "DEWP": (-45, 35), "RAIN": (0, 100), "WSPM": (0, 20),
}

SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
