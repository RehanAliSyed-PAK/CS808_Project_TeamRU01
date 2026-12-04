"""Read-only helpers for loading prepared tables (shared by train.py, tests and app.py)."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import pandas as pd

from src.config import DB_PATH


def read_table(name: str) -> pd.DataFrame:
    """Load a prepared table from outputs/warehouse.sqlite with proper date dtypes."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"{DB_PATH} not found - run `python src/prepare.py` first.")
    with closing(sqlite3.connect(DB_PATH)) as con:
        df = pd.read_sql(f"SELECT * FROM {name}", con)
    for col in ("date", "target_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


def read_sql(query: str) -> pd.DataFrame:
    with closing(sqlite3.connect(DB_PATH)) as con:
        return pd.read_sql(query, con)
