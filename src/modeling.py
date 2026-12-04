"""Modeling building blocks: chronological split, pipelines, baselines, metrics, threshold tuning."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CAT_FEATURES, DATE_COL, NUM_FEATURES, PM25_STANDARD, TARGET_COL, TEST_START, VAL_START,
)


# ------------------------------------------------------------------ split
def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by calendar date with a 1-day embargo at each boundary.

    A row dated d is labelled with day d+1. A row belongs to a split only if BOTH its feature
    date and its label date fall inside that split, so no label crosses a boundary:
        train: target_date <  VAL_START
        val  : date >= VAL_START  and target_date < TEST_START
        test : date >= TEST_START
    """
    val_start, test_start = pd.Timestamp(VAL_START), pd.Timestamp(TEST_START)
    df = df.sort_values([DATE_COL, "station"]).reset_index(drop=True)
    train = df[df["target_date"] < val_start]
    val = df[(df[DATE_COL] >= val_start) & (df["target_date"] < test_start)]
    test = df[df[DATE_COL] >= test_start]
    return train.copy(), val.copy(), test.copy()


# ------------------------------------------------------------------ pipelines
def build_preprocessor() -> ColumnTransformer:
    """Identical preprocessing for every candidate; fitted on the training split only."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_FEATURES),
        ("cat", categorical, CAT_FEATURES),
    ], sparse_threshold=0.0)


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("clf", estimator)])


class PersistenceBaseline(BaseEstimator, ClassifierMixin):
    """Naive 'tomorrow looks like today' rule.

    Today's mean PM2.5 >= 75 -> predict exceedance tomorrow. To produce a probability (so it
    can share the threshold/PR machinery), it outputs the empirical next-day exceedance rate
    observed in TRAINING data for each of three states: today above, below, or missing.
    """

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        state = self._state(X)
        prior = float(y.mean())
        self.rates_ = {s: float(y[state == s].mean()) if (state == s).any() else prior
                       for s in ("above", "below", "missing")}
        self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def _state(X: pd.DataFrame) -> np.ndarray:
        pm = pd.to_numeric(X["pm25_mean"], errors="coerce").to_numpy(dtype=float)
        return np.where(np.isnan(pm), "missing", np.where(pm >= PM25_STANDARD, "above", "below"))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.vectorize(self.rates_.get)(self._state(X)).astype(float)
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ------------------------------------------------------------------ metrics
def classification_metrics(y_true, probs, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y_true)) > 1
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "base_rate": round(float(y_true.mean()), 4),
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if two_classes else None,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if two_classes else None,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def tune_threshold(y_val, probs_val) -> float:
    """Pick the decision threshold that maximises F1 on the VALIDATION split only."""
    y_val = np.asarray(y_val).astype(int)
    scores = [f1_score(y_val, (probs_val >= t).astype(int), zero_division=0) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def threshold_table(y_true, probs, fn_cost: float = 1.0, fp_cost: float = 1.0) -> pd.DataFrame:
    """Precision / recall / F1 / cost at every grid threshold (used by the dashboard)."""
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    rows = []
    for t in THRESHOLD_GRID:
        pred = probs >= t
        tp = int((pred & (y_true == 1)).sum()); fp = int((pred & (y_true == 0)).sum())
        fn = int((~pred & (y_true == 1)).sum()); tn = int((~pred & (y_true == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * prec * rec / (prec + rec) if (tp and not np.isnan(prec + rec)) else 0.0
        rows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": prec, "recall": rec, "f1": f1,
                     "cost": fn_cost * fn + fp_cost * fp})
    return pd.DataFrame(rows)


def subgroup_audit(df: pd.DataFrame, prob_col: str, threshold: float, by: str) -> pd.DataFrame:
    """Error rates per subgroup at a fixed threshold, with explicit denominators."""
    rows = []
    for key, g in df.groupby(by, sort=True):
        y = g[TARGET_COL].to_numpy().astype(int)
        p = (g[prob_col].to_numpy() >= threshold).astype(int)
        pos, neg = int(y.sum()), int((1 - y).sum())
        fn = int(((p == 0) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
        rows.append({
            by: key, "n": int(len(g)), "positives": pos, "negatives": neg,
            "false_negatives": fn, "false_positives": fp,
            "miss_rate_FNR": fn / pos if pos else np.nan,
            "false_alarm_rate_FPR": fp / neg if neg else np.nan,
            "accuracy": float((p == y).mean()),
        })
    return pd.DataFrame(rows)
