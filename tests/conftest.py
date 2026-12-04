"""Shared fixtures. The suite checks the artifacts produced by prepare.py and train.py,
so run `python src/prepare.py && python src/train.py` before `pytest`."""
import json

import pandas as pd
import pytest

from src.config import BUNDLE_PATH, DB_PATH, LOG_PATH, RECON_PATH, TEST_PREDS_PATH
from src.data_io import read_table


def _require(path):
    if not path.exists():
        pytest.fail(f"{path.name} missing - run `python src/prepare.py && python src/train.py` first",
                    pytrace=False)


@pytest.fixture(scope="session")
def features() -> pd.DataFrame:
    _require(DB_PATH)
    return read_table("features")


@pytest.fixture(scope="session")
def daily() -> pd.DataFrame:
    _require(DB_PATH)
    return read_table("daily")


@pytest.fixture(scope="session")
def recon() -> dict:
    _require(RECON_PATH)
    return json.loads(RECON_PATH.read_text())


@pytest.fixture(scope="session")
def bundle() -> dict:
    _require(BUNDLE_PATH)
    from src.scoring import load_bundle
    return load_bundle()


@pytest.fixture(scope="session")
def exp_log() -> dict:
    _require(LOG_PATH)
    return json.loads(LOG_PATH.read_text())


@pytest.fixture(scope="session")
def test_preds() -> pd.DataFrame:
    _require(TEST_PREDS_PATH)
    return pd.read_csv(TEST_PREDS_PATH, parse_dates=["date"])
