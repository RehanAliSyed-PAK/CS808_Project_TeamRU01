"""Inference helpers: load the saved artifact, validate raw inputs, score.

Shared by the dashboard (View 4) and the tests, so the validation logic that protects the
live UI is itself under test. Nothing here ever fits or retrains a model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, BUNDLE_PATH, CAT_FEATURES, NUM_FEATURES, VALID_BOUNDS


def load_bundle(path=BUNDLE_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python src/train.py` first.")
    return joblib.load(path)


@dataclass
class ValidationReport:
    clean: pd.DataFrame
    errors: list[str] = field(default_factory=list)     # value replaced by NaN (impossible)
    warnings: list[str] = field(default_factory=list)   # scored, but outside training experience


def validate_inputs(raw: pd.DataFrame, bundle: dict) -> ValidationReport:
    """Coerce and check user inputs before scoring.

    * Missing columns are added as NaN (the pipeline imputes with TRAIN medians/modes).
    * Non-numeric or physically impossible numeric values -> NaN + error message.
    * Values inside physical bounds but outside the training 1st-99th percentile -> warning.
    * Categories never seen in training -> warning (one-hot encoder ignores them).
    """
    df = raw.copy()
    errors, warnings = [], []
    for col in ALL_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
            warnings.append(f"`{col}` not provided - will be imputed from training data.")
    for col in NUM_FEATURES:
        original = df[col]
        num = pd.to_numeric(original, errors="coerce")
        bad_type = num.isna() & original.notna() & (original.astype(str).str.strip() != "")
        for i in df.index[bad_type]:
            errors.append(f"Row {i}: `{col}`={original[i]!r} is not a number - treated as missing.")
        lo, hi = VALID_BOUNDS[col]
        impossible = num.notna() & ((num < lo) | (num > hi))
        for i in df.index[impossible]:
            errors.append(f"Row {i}: `{col}`={num[i]:g} outside physical range [{lo:g}, {hi:g}] "
                          f"- treated as missing.")
        num = num.mask(impossible)
        p_lo, p_hi = bundle["train_ranges"][col]["p01"], bundle["train_ranges"][col]["p99"]
        unusual = num.notna() & ((num < p_lo) | (num > p_hi))
        for i in df.index[unusual]:
            warnings.append(f"Row {i}: `{col}`={num[i]:g} is outside the training 1-99% range "
                            f"[{p_lo:g}, {p_hi:g}] - prediction is an extrapolation.")
        df[col] = num.astype(float)
    for col in CAT_FEATURES:
        known = set(bundle["known_categories"][col])
        vals = df[col].where(df[col].notna(), None)
        vals = vals.map(lambda v: None if v is None or str(v).strip() == "" else str(v).strip())
        for i in df.index[vals.notna() & ~vals.isin(known)]:
            warnings.append(f"Row {i}: `{col}`='{vals[i]}' was never seen in training - "
                            f"its effect is ignored.")
        df[col] = vals.astype(object).where(vals.notna(), np.nan)
    n_missing = df[NUM_FEATURES].isna().sum(axis=1)
    for i in df.index[n_missing > len(NUM_FEATURES) // 2]:
        warnings.append(f"Row {i}: {int(n_missing[i])} of {len(NUM_FEATURES)} numeric inputs "
                        f"missing - prediction relies mostly on imputed values.")
    return ValidationReport(clean=df[ALL_FEATURES], errors=errors, warnings=warnings)


def score(clean: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    probs = bundle["pipeline"].predict_proba(clean[ALL_FEATURES])[:, 1]
    out = pd.DataFrame({"probability": probs}, index=clean.index)
    out["advisory"] = np.where(probs >= bundle["threshold"], "ISSUE ADVISORY", "no advisory")
    return out
