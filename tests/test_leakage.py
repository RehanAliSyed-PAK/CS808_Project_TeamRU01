"""Split and leakage tests: no time overlap, no label crossing a boundary, train-only fitting."""
import numpy as np

from src.config import KEY_COLS, NUM_FEATURES, TARGET_COL
from src.modeling import chronological_split


def test_chronological_split_has_zero_overlap(features):
    train, val, test = chronological_split(features)
    assert len(train) and len(val) and len(test)
    # feature dates strictly ordered
    assert train["date"].max() < val["date"].min() < test["date"].min()
    # labels never come from a later split (1-day embargo)
    assert train["target_date"].max() < val["date"].min()
    assert val["target_date"].max() < test["date"].min()
    keys = [set(map(tuple, s[KEY_COLS].astype(str).to_numpy())) for s in (train, val, test)]
    assert not (keys[0] & keys[1]) and not (keys[1] & keys[2]) and not (keys[0] & keys[2])
    assert len(train) + len(val) + len(test) <= len(features)


def test_preprocessing_fitted_on_train_only(features, bundle):
    """The imputer medians stored in the artifact equal TRAIN medians, not full-data medians."""
    train, _, _ = chronological_split(features)
    imputer = bundle["pipeline"].named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    np.testing.assert_allclose(imputer.statistics_, train[NUM_FEATURES].median().to_numpy(), rtol=1e-9)
    full = features[NUM_FEATURES].median().to_numpy()
    assert not np.allclose(imputer.statistics_, full), "statistics look fitted on all data"
    assert bundle["split"]["train"]["rows"] == len(train)


def test_experiment_log_split_matches_bundle(exp_log, bundle):
    assert exp_log["split"] == bundle["split"]
    assert exp_log["selected_model"] == bundle["model_name"]
    s = exp_log["split"]
    assert s["train"]["to"] < s["val"]["from"] <= s["val"]["to"] < s["test"]["from"]
