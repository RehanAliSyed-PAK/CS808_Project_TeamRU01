"""Schema, key, join and missing-value contract tests (DATA_CONTRACT.md sections 2-3)."""
import numpy as np
import pandas as pd
import pytest

from src.config import (
    ALL_FEATURES, KEY_COLS, MIN_HOURS_PER_DAY, N_STATIONS, NUM_FEATURES, PM25_STANDARD, RAW_COLUMNS,
    RAW_DIR, RAW_GLOB, RAW_ROWS_PER_STATION, STATIONS_FILE, TARGET_COL, VALID_BOUNDS,
)


def test_raw_files_match_contract():
    """12 immutable station tables, exact columns, one complete hourly grid each."""
    files = sorted(RAW_DIR.glob(RAW_GLOB))
    assert len(files) == N_STATIONS
    for f in files:
        df = pd.read_csv(f, usecols=["year", "month", "day", "hour", "station"])
        assert list(pd.read_csv(f, nrows=0).columns) == RAW_COLUMNS, f.name
        assert len(df) == RAW_ROWS_PER_STATION, f.name
        assert not df.duplicated(["year", "month", "day", "hour"]).any(), f"{f.name}: duplicate hours"
        assert df["hour"].between(0, 23).all()
        ts = pd.to_datetime(df[["year", "month", "day", "hour"]])
        assert (ts.diff().dropna() == pd.Timedelta(hours=1)).all(), f"{f.name}: hourly grid has gaps"


def test_feature_table_schema_keys_and_bounds(features):
    required = KEY_COLS + ALL_FEATURES + [TARGET_COL, "target_date"]
    missing = [c for c in required if c not in features.columns]
    assert not missing, f"missing columns: {missing}"
    assert pd.api.types.is_datetime64_any_dtype(features["date"])
    for c in NUM_FEATURES:
        assert pd.api.types.is_float_dtype(features[c]) or pd.api.types.is_integer_dtype(features[c]), c
    assert not features.duplicated(KEY_COLS).any(), "primary key (station, date) not unique"
    assert features[KEY_COLS].notna().all().all()
    assert set(features[TARGET_COL].unique()) == {0, 1}
    for c, (lo, hi) in VALID_BOUNDS.items():
        vals = features[c].dropna()
        assert vals.between(lo, hi).all(), f"{c} outside [{lo}, {hi}]"
    assert (features["target_date"] - features["date"] == pd.Timedelta(days=1)).all()


def test_station_join_and_row_reconciliation(features, daily, recon):
    stations = pd.read_csv(STATIONS_FILE)
    assert set(daily["station"]) == set(stations["station"]), "orphan or unused station keys"
    assert daily["site_type"].notna().all() and daily["district"].notna().all()
    assert recon["join_orphan_rows"] == 0 and recon["duplicate_station_hours"] == 0
    assert recon["rows_after_station_join"] == recon["raw_rows"] == N_STATIONS * RAW_ROWS_PER_STATION
    assert len(daily) == recon["daily_station_rows"] == N_STATIONS * daily["date"].nunique()
    assert len(features) == recon["feature_rows_final"]
    assert len(features) + recon["rows_dropped_target_missing"] == len(daily)
    assert daily[TARGET_COL].isna().sum() == recon["rows_dropped_target_missing"]


def test_missing_values_are_never_zero_filled(daily):
    """Low-coverage days must stay NaN; coverage rule is exact."""
    low = daily["pm25_hours"] < MIN_HOURS_PER_DAY
    assert low.sum() > 0, "dataset is known to contain low-coverage days"
    assert daily.loc[low, "pm25_mean"].isna().all()
    assert daily.loc[~low, "pm25_mean"].notna().all()
    # real raw data has gaps, so lag features must contain NaN rather than sentinel zeros
    assert daily["pm25_lag1"].isna().sum() > 0
    assert (daily["pm25_mean"] == 0).sum() == 0


def test_lags_and_target_are_calendar_correct_against_raw():
    """Independently recompute daily mean, lag and label from the raw CSV with pandas."""
    from src.data_io import read_table
    station = "Dongsi"
    raw = pd.read_csv(RAW_DIR / f"PRSA_Data_{station}_20130301-20170228.csv")
    raw["date"] = pd.to_datetime(raw[["year", "month", "day"]])
    g = raw.groupby("date")["PM2.5"]
    expect = g.mean().where(g.count() >= MIN_HOURS_PER_DAY)
    got = read_table("daily").query("station == @station").set_index("date")
    pd.testing.assert_series_equal(got["pm25_mean"], expect, check_names=False, rtol=1e-9)
    lag_expect = expect.reindex(expect.index - pd.Timedelta(days=1)).to_numpy()
    np.testing.assert_allclose(got["pm25_lag1"].to_numpy(), lag_expect, equal_nan=True)
    nxt = expect.reindex(expect.index + pd.Timedelta(days=1)).to_numpy()
    label = np.where(np.isnan(nxt), np.nan, (nxt >= PM25_STANDARD).astype(float))
    np.testing.assert_array_equal(got[TARGET_COL].to_numpy(dtype=float), label)
