"""Saved-artifact smoke tests, input validation, and honesty of reported metrics."""
import numpy as np
import pandas as pd
import pytest

from src.config import ALL_FEATURES, NUM_FEATURES, TARGET_COL
from src.modeling import classification_metrics
from src.scoring import score, validate_inputs


def test_saved_model_scores_valid_rows(features, bundle):
    sample = features[ALL_FEATURES].tail(25)
    report = validate_inputs(sample, bundle)
    assert not report.errors
    out = score(report.clean, bundle)
    assert out.shape == (25, 2)
    assert out["probability"].between(0, 1).all()
    assert set(out["advisory"]) <= {"ISSUE ADVISORY", "no advisory"}


def test_saved_model_handles_missing_and_unseen_values(bundle):
    rows = pd.DataFrame([
        {c: np.nan for c in ALL_FEATURES},                                  # everything missing
        {"station": "Lahore_Mall_Road", "site_type": "industrial",           # unseen categories
         "wd_mode": "XYZ", "season": "monsoon", "pm25_mean": 150.0},
        {"station": "Dongsi", "pm25_mean": -5, "temp_mean": "hot",            # impossible values
         "wspm_mean": 999},
    ])
    report = validate_inputs(rows, bundle)
    assert any("never seen in training" in w for w in report.warnings)
    assert any("pm25_mean" in e and "physical range" in e for e in report.errors)
    assert any("temp_mean" in e and "not a number" in e for e in report.errors)
    assert any("wspm_mean" in e for e in report.errors)
    assert np.isnan(report.clean.loc[2, "pm25_mean"])          # impossible value -> NaN, not kept
    out = score(report.clean, bundle)
    assert out.shape == (3, 2)
    assert out["probability"].notna().all() and out["probability"].between(0, 1).all()


def test_reported_test_metrics_reproduce_from_saved_predictions(exp_log, test_preds):
    """Guards against fake metrics: every logged test number is recomputable from row-level output."""
    for family, res in exp_log["results"].items():
        recomputed = classification_metrics(test_preds[TARGET_COL], test_preds[f"prob_{family}"],
                                            res["threshold"])
        for k in ("pr_auc", "roc_auc", "f1", "precision", "recall", "tp", "fp", "fn", "tn"):
            assert recomputed[k] == pytest.approx(res["test"][k], abs=1e-4), (family, k)


def test_selected_model_beats_naive_baselines_on_validation(exp_log):
    r = exp_log["results"]
    sel = r[exp_log["selected_model"]]["val"]
    for b in ("majority_class", "persistence_rule"):
        assert sel["pr_auc"] > r[b]["val"]["pr_auc"], f"model does not beat {b}"
    # threshold was chosen from the validation grid, not left at an arbitrary value
    assert 0.05 <= r[exp_log["selected_model"]]["threshold"] <= 0.95


def test_bundle_scoring_is_deterministic(features, bundle):
    x = validate_inputs(features[ALL_FEATURES].head(50), bundle).clean
    np.testing.assert_array_equal(score(x, bundle)["probability"], score(x, bundle)["probability"])
