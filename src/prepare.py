"""Stage 1 - reproducible data preparation (pandas load + SQLite SQL transforms).

Run from the repository root:
    python src/prepare.py

Input : data/raw/PRSA_Data_<Station>_20130301-20170228.csv (12 hourly station tables)
        data/raw/stations.csv                                 (station dimension table)
Output: outputs/warehouse.sqlite  tables  stations, daily, features, missingness_monthly
        outputs/prep_reconciliation.json  (row counts at every stage, nothing vanishes silently)

Grain of `features`: one row = one monitoring station x one calendar day, with a label
saying whether the NEXT calendar day's mean PM2.5 at that station exceeds 75 ug/m3.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import (
    DB_PATH, MIN_HOURS_PER_DAY, N_STATIONS, OUT_DIR, PM25_STANDARD, RAW_BOUNDS, RAW_COLUMNS,
    RAW_DIR, RAW_GLOB, RAW_ROWS_PER_STATION, RECON_PATH, SEASONS, STATIONS_FILE, TARGET_COL,
    WIND_DIRECTIONS,
)

# Raw column -> SQL-safe column name
SQL_NAMES = {"PM2.5": "pm25", "PM10": "pm10", "SO2": "so2", "NO2": "no2", "CO": "co",
             "O3": "o3", "TEMP": "temp", "PRES": "pres", "DEWP": "dewp", "RAIN": "rain",
             "WSPM": "wspm"}


class DataContractError(RuntimeError):
    """Raised when raw data violates the data contract; preparation stops loudly."""


# ------------------------------------------------------------------ load + raw checks
def load_raw() -> tuple[pd.DataFrame, dict]:
    files = sorted(RAW_DIR.glob(RAW_GLOB))
    if len(files) != N_STATIONS:
        raise DataContractError(f"Expected {N_STATIONS} station files in {RAW_DIR}, found {len(files)}")
    frames, per_file, hasher = [], {}, hashlib.sha256()
    for f in files:
        hasher.update(f.read_bytes())
        df = pd.read_csv(f, na_values=["NA"], keep_default_na=True)
        if list(df.columns) != RAW_COLUMNS:
            raise DataContractError(f"{f.name}: unexpected columns {list(df.columns)}")
        if len(df) != RAW_ROWS_PER_STATION:
            raise DataContractError(f"{f.name}: {len(df)} rows, expected {RAW_ROWS_PER_STATION}")
        if df["station"].nunique() != 1:
            raise DataContractError(f"{f.name}: more than one station in file")
        per_file[f.name] = int(len(df))
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.drop(columns=["No"]).rename(columns=SQL_NAMES)
    meta = {"raw_files": per_file, "raw_sha256_12": hasher.hexdigest()[:12]}
    return raw, meta


def load_stations() -> pd.DataFrame:
    st = pd.read_csv(STATIONS_FILE)
    if st["station"].duplicated().any():
        raise DataContractError("stations.csv: duplicate station keys")
    if not set(st["site_type"]).issubset({"urban", "suburban"}):
        raise DataContractError("stations.csv: site_type must be urban/suburban")
    return st


# ------------------------------------------------------------------ SQL
def _bounded(col: str, lo: float, hi: float) -> str:
    """SQL expression: keep the value only if it lies within physical bounds, else NULL."""
    return f"CASE WHEN {col} BETWEEN {lo} AND {hi} THEN {col} END AS {col}"


def _daily_agg(col: str, fn: str = "AVG", alias: str | None = None) -> str:
    """Coverage-aware daily aggregate: NULL unless >= MIN_HOURS_PER_DAY hourly values exist."""
    alias = alias or f"{col}_{'mean' if fn == 'AVG' else fn.lower()}"
    return (f"CASE WHEN COUNT({col}) >= {MIN_HOURS_PER_DAY} "
            f"THEN {fn}({col}) END AS {alias}")


def build_sql() -> dict[str, str]:
    bounded = ",\n               ".join(
        _bounded(SQL_NAMES[c], lo, hi) for c, (lo, hi) in RAW_BOUNDS.items())
    hourly = f"""
        CREATE TABLE hourly AS
        SELECT r.station,
               printf('%04d-%02d-%02d', r.year, r.month, r.day) AS date,
               r.hour,
               {bounded},
               CASE WHEN r.wd IN ({",".join(repr(w) for w in WIND_DIRECTIONS)})
                    THEN r.wd END AS wd
        FROM raw_hourly AS r
        INNER JOIN stations AS s ON s.station = r.station
    """
    daily = f"""
        CREATE TABLE daily_base AS
        WITH agg AS (
            SELECT station, date,
                   COUNT(pm25) AS pm25_hours,
                   {_daily_agg('pm25')},
                   {_daily_agg('pm25', 'MAX')},
                   {_daily_agg('pm10')}, {_daily_agg('so2')}, {_daily_agg('no2')},
                   {_daily_agg('co')},   {_daily_agg('o3')},  {_daily_agg('temp')},
                   {_daily_agg('pres')}, {_daily_agg('dewp')},
                   {_daily_agg('rain', 'SUM')}, {_daily_agg('wspm')}
            FROM hourly
            GROUP BY station, date
        ),
        wd_counts AS (
            SELECT station, date, wd, COUNT(*) AS n,
                   ROW_NUMBER() OVER (PARTITION BY station, date
                                      ORDER BY COUNT(*) DESC, wd ASC) AS rk
            FROM hourly WHERE wd IS NOT NULL
            GROUP BY station, date, wd
        )
        SELECT a.*, w.wd AS wd_mode
        FROM agg AS a
        LEFT JOIN wd_counts AS w
               ON w.station = a.station AND w.date = a.date AND w.rk = 1
    """
    # Gap-aware features: the lag joins on the *calendar* day before (not "previous row"),
    # rolling windows are RANGE windows over julian day numbers, and every window demands a
    # minimum number of valid days. Missing days therefore propagate as NULL, never as 0.
    features = f"""
        CREATE TABLE daily AS
        WITH city AS (
            SELECT date,
                   CASE WHEN COUNT(pm25_mean) >= 6 THEN AVG(pm25_mean) END AS city_pm25_mean
            FROM daily_base GROUP BY date
        ),
        win AS (
            SELECT d.*,
                   CASE WHEN COUNT(pm25_mean) OVER w3 >= 2 THEN AVG(pm25_mean) OVER w3 END
                        AS pm25_roll3,
                   CASE WHEN COUNT(pm25_mean) OVER w7 >= 5 THEN AVG(pm25_mean) OVER w7 END
                        AS pm25_roll7
            FROM (SELECT *, julianday(date) AS jd FROM daily_base) AS d
            WINDOW w3 AS (PARTITION BY station ORDER BY jd RANGE BETWEEN 2 PRECEDING AND CURRENT ROW),
                   w7 AS (PARTITION BY station ORDER BY jd RANGE BETWEEN 6 PRECEDING AND CURRENT ROW)
        )
        SELECT w.station, w.date,
               s.district, s.site_type,
               w.pm25_hours, w.pm25_mean, w.pm25_max, w.pm10_mean, w.so2_mean, w.no2_mean,
               w.co_mean, w.o3_mean, w.temp_mean, w.pres_mean, w.dewp_mean, w.rain_sum,
               w.wspm_mean, w.wd_mode,
               prev.pm25_mean                  AS pm25_lag1,
               w.pm25_roll3, w.pm25_roll7,
               w.pm25_mean - prev.pm25_mean    AS pm25_delta1,
               c.city_pm25_mean,
               nxt.date                        AS target_date,
               nxt.pm25_mean                   AS next_day_pm25_mean,
               CASE WHEN nxt.pm25_mean IS NULL THEN NULL
                    WHEN nxt.pm25_mean >= {PM25_STANDARD} THEN 1 ELSE 0 END
                                               AS {TARGET_COL}
        FROM win AS w
        INNER JOIN stations AS s ON s.station = w.station
        LEFT JOIN city AS c ON c.date = w.date
        LEFT JOIN daily_base AS prev
               ON prev.station = w.station AND prev.date = date(w.date, '-1 day')
        LEFT JOIN daily_base AS nxt
               ON nxt.station = w.station AND nxt.date = date(w.date, '+1 day')
        ORDER BY w.station, w.date
    """
    missingness = """
        CREATE TABLE missingness_monthly AS
        SELECT station, substr(date, 1, 7) AS month, COUNT(*) AS n_hours,
               SUM(pm25 IS NULL) AS pm25, SUM(pm10 IS NULL) AS pm10, SUM(so2 IS NULL) AS so2,
               SUM(no2 IS NULL) AS no2, SUM(co IS NULL) AS co, SUM(o3 IS NULL) AS o3,
               SUM(temp IS NULL) AS temp, SUM(pres IS NULL) AS pres, SUM(dewp IS NULL) AS dewp,
               SUM(rain IS NULL) AS rain, SUM(wspm IS NULL) AS wspm, SUM(wd IS NULL) AS wd
        FROM hourly GROUP BY station, month ORDER BY station, month
    """
    return {"hourly": hourly, "daily_base": daily, "daily": features, "missingness": missingness}


def _scalar(con: sqlite3.Connection, sql: str) -> int:
    return int(con.execute(sql).fetchone()[0])


# ------------------------------------------------------------------ main
def run_prepare() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw, meta = load_raw()
    stations = load_stations()

    if DB_PATH.exists():
        DB_PATH.unlink()                       # always rebuild from scratch: no stale state
    con = sqlite3.connect(DB_PATH)
    raw.to_sql("raw_hourly", con, index=False)
    stations.to_sql("stations", con, index=False)

    recon: dict = {"generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   **meta, "raw_rows": int(len(raw))}

    # --- validated join: every reading must map to exactly one station (anti-join audit)
    orphans = _scalar(con, """SELECT COUNT(*) FROM raw_hourly r
                              LEFT JOIN stations s ON s.station = r.station
                              WHERE s.station IS NULL""")
    unused = _scalar(con, """SELECT COUNT(*) FROM stations s
                             WHERE s.station NOT IN (SELECT DISTINCT station FROM raw_hourly)""")
    dupes = _scalar(con, """SELECT COUNT(*) FROM (SELECT station, year, month, day, hour
                            FROM raw_hourly GROUP BY 1,2,3,4,5 HAVING COUNT(*) > 1)""")
    if orphans or unused or dupes:
        raise DataContractError(f"join audit failed: orphans={orphans}, unused={unused}, dupes={dupes}")
    recon.update({"join_orphan_rows": orphans, "stations_without_readings": unused,
                  "duplicate_station_hours": dupes})

    # --- raw missingness and out-of-bound readings (both become NULL, counted separately)
    raw_na = {c: _scalar(con, f'SELECT COUNT(*) FROM raw_hourly WHERE {SQL_NAMES[c]} IS NULL')
              for c in RAW_BOUNDS}
    raw_na["wd"] = _scalar(con, "SELECT COUNT(*) FROM raw_hourly WHERE wd IS NULL")

    sql = build_sql()
    con.execute(sql["hourly"])
    recon["rows_after_station_join"] = _scalar(con, "SELECT COUNT(*) FROM hourly")
    out_of_bounds = {}
    for c in RAW_BOUNDS:
        nulls_after = _scalar(con, f"SELECT COUNT(*) FROM hourly WHERE {SQL_NAMES[c]} IS NULL")
        out_of_bounds[c] = nulls_after - raw_na[c]
    recon["raw_missing_by_column"] = raw_na
    recon["out_of_bounds_set_to_null"] = out_of_bounds

    con.execute(sql["daily_base"])
    con.execute(sql["daily"])
    con.execute(sql["missingness"])

    daily = pd.read_sql("SELECT * FROM daily", con)
    daily["date"] = pd.to_datetime(daily["date"])
    daily["target_date"] = pd.to_datetime(daily["target_date"])
    month = daily["date"].dt.month
    daily["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12).round(6)
    daily["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12).round(6)
    daily["season"] = month.map(SEASONS)

    features = daily[daily[TARGET_COL].notna()].copy()
    features[TARGET_COL] = features[TARGET_COL].astype("int64")

    # write analysis-ready tables (dates stored as ISO text, the SQLite convention)
    for name, frame in {"daily": daily, "features": features}.items():
        out = frame.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        out["target_date"] = out["target_date"].dt.strftime("%Y-%m-%d")
        out.to_sql(name, con, index=False, if_exists="replace")
    con.execute("CREATE UNIQUE INDEX ux_features_key ON features(station, date)")
    con.execute("CREATE UNIQUE INDEX ux_daily_key ON daily(station, date)")
    for staging in ("raw_hourly", "hourly", "daily_base"):
        con.execute(f"DROP TABLE {staging}")
    con.commit()
    con.execute("VACUUM")
    con.close()

    n_days = daily["date"].nunique()
    recon.update({
        "daily_station_rows": int(len(daily)),
        "expected_daily_rows": int(n_days * N_STATIONS),
        "days_with_valid_pm25_mean": int(daily["pm25_mean"].notna().sum()),
        "days_pm25_invalid_low_coverage": int(daily["pm25_mean"].isna().sum()),
        "rows_dropped_target_missing": int(daily[TARGET_COL].isna().sum()),
        "feature_rows_final": int(len(features)),
        "positive_rate_final": round(float(features[TARGET_COL].mean()), 4),
        "date_min": daily["date"].min().strftime("%Y-%m-%d"),
        "date_max": daily["date"].max().strftime("%Y-%m-%d"),
        "min_hours_per_day_rule": MIN_HOURS_PER_DAY,
    })
    assert recon["daily_station_rows"] == recon["expected_daily_rows"], "daily grid incomplete"
    assert (recon["feature_rows_final"] + recon["rows_dropped_target_missing"]
            == recon["daily_station_rows"]), "row reconciliation does not add up"
    RECON_PATH.write_text(json.dumps(recon, indent=2), encoding="utf-8")

    print(f"raw hourly rows          : {recon['raw_rows']:,}")
    print(f"after station join       : {recon['rows_after_station_join']:,}")
    print(f"daily station rows       : {recon['daily_station_rows']:,}")
    print(f"dropped (no next-day lbl): {recon['rows_dropped_target_missing']:,}")
    print(f"final feature rows       : {recon['feature_rows_final']:,} "
          f"(positive rate {recon['positive_rate_final']:.1%}) -> {DB_PATH.relative_to(DB_PATH.parents[1])}")
    return features


if __name__ == "__main__":
    run_prepare()
