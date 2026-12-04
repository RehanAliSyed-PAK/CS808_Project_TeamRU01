"""Stage 2 - leakage-safe training, validation-only selection/tuning, single test evaluation.

Run from the repository root (after prepare.py):
    python src/train.py

Outputs:
    outputs/model_bundle.joblib     fitted Pipeline + threshold + metadata used by the dashboard
    outputs/experiment_log.json     full record of this run (params, splits, val/test metrics)
    outputs/experiment_history.csv  one appended row per run
    outputs/val_predictions.csv, outputs/test_predictions.csv   per-row probabilities
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.config import (
    ALL_FEATURES, BUNDLE_PATH, CAT_FEATURES, DATE_COL, DB_PATH, HISTORY_PATH, LOG_PATH,
    NUM_FEATURES, SEED, TARGET_COL, TEST_PREDS_PATH, TEST_START, VAL_PREDS_PATH, VAL_START,
)
from src.data_io import read_table
from src.modeling import (
    PersistenceBaseline, build_pipeline, chronological_split, classification_metrics,
    tune_threshold,
)

# Candidate grid. Baselines are not tuned; learned models get a small grid scored on VAL only.
CANDIDATES = {
    "majority_class": [({}, lambda p: build_pipeline(DummyClassifier(strategy="most_frequent")))],
    "persistence_rule": [({}, lambda p: PersistenceBaseline())],
    "logistic_regression": [
        ({"C": c}, lambda p: build_pipeline(
            LogisticRegression(C=p["C"], max_iter=2000, random_state=SEED)))
        for c in (0.1, 1.0)
    ],
    "hist_gradient_boosting": [
        ({"learning_rate": lr, "max_leaf_nodes": leaves}, lambda p: build_pipeline(
            HistGradientBoostingClassifier(
                learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                max_iter=300, l2_regularization=1.0, random_state=SEED)))
        for lr in (0.05, 0.1) for leaves in (15, 31)
    ],
}
BASELINES = ("majority_class", "persistence_rule")


def run_train() -> dict:
    df = read_table("features")
    data_hash = hashlib.sha256(DB_PATH.read_bytes()).hexdigest()[:12]
    train, val, test = chronological_split(df)
    X_tr, y_tr = train[ALL_FEATURES], train[TARGET_COL].to_numpy()
    X_va, y_va = val[ALL_FEATURES], val[TARGET_COL].to_numpy()
    X_te, y_te = test[ALL_FEATURES], test[TARGET_COL].to_numpy()

    tried, best_per_family = [], {}
    for family, configs in CANDIDATES.items():
        for params, make in configs:
            model = make(params).fit(X_tr, y_tr)                       # fit on TRAIN only
            p_va = model.predict_proba(X_va)[:, 1]
            t = 0.5 if family in BASELINES else tune_threshold(y_va, p_va)  # tuned on VAL only
            val_m = classification_metrics(y_va, p_va, t)
            tried.append({"family": family, "params": params, "val": val_m})
            cur = best_per_family.get(family)
            if cur is None or (val_m["pr_auc"] or 0) > (cur["val"]["pr_auc"] or 0):
                best_per_family[family] = {"params": params, "model": model, "threshold": t,
                                           "val": val_m, "val_probs": p_va}

    learned = [f for f in best_per_family if f not in BASELINES]
    selected = max(learned, key=lambda f: best_per_family[f]["val"]["pr_auc"])

    # Frozen models are evaluated ONCE on the held-out test split.
    results, val_out, test_out = {}, val[["station", DATE_COL, "site_type", "season",
                                          "pm25_mean", TARGET_COL]].copy(), \
        test[["station", DATE_COL, "site_type", "season", "pm25_mean", TARGET_COL]].copy()
    for family, b in best_per_family.items():
        p_te = b["model"].predict_proba(X_te)[:, 1]
        results[family] = {"params": b["params"], "threshold": b["threshold"],
                           "val": b["val"], "test": classification_metrics(y_te, p_te, b["threshold"])}
        val_out[f"prob_{family}"] = b["val_probs"]
        test_out[f"prob_{family}"] = p_te
    val_out.to_csv(VAL_PREDS_PATH, index=False, float_format="%.6f")
    test_out.to_csv(TEST_PREDS_PATH, index=False, float_format="%.6f")

    best = best_per_family[selected]
    train_ranges = {
        c: {"min": float(X_tr[c].min()), "p01": float(X_tr[c].quantile(0.01)),
            "median": float(X_tr[c].median()), "p99": float(X_tr[c].quantile(0.99)),
            "max": float(X_tr[c].max()), "mean": float(X_tr[c].mean()),
            "std": float(X_tr[c].std()), "missing_rate": float(X_tr[c].isna().mean())}
        for c in NUM_FEATURES
    }
    known_categories = {c: sorted(X_tr[c].dropna().astype(str).unique().tolist()) for c in CAT_FEATURES}
    split_info = {
        "method": "chronological by calendar date, 1-day label embargo at each boundary",
        "train": {"from": str(train[DATE_COL].min().date()), "to": str(train[DATE_COL].max().date()),
                  "rows": int(len(train)), "positive_rate": round(float(y_tr.mean()), 4)},
        "val": {"from": str(val[DATE_COL].min().date()), "to": str(val[DATE_COL].max().date()),
                "rows": int(len(val)), "positive_rate": round(float(y_va.mean()), 4)},
        "test": {"from": str(test[DATE_COL].min().date()), "to": str(test[DATE_COL].max().date()),
                 "rows": int(len(test)), "positive_rate": round(float(y_te.mean()), 4)},
        "val_start": VAL_START, "test_start": TEST_START,
        "embargoed_rows": int(len(df) - len(train) - len(val) - len(test)),
    }
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bundle = {
        "pipeline": best["model"], "model_name": selected, "params": best["params"],
        "threshold": best["threshold"], "num_features": NUM_FEATURES, "cat_features": CAT_FEATURES,
        "train_ranges": train_ranges, "known_categories": known_categories, "split": split_info,
        "metrics": results[selected], "baseline_metrics": {b: results[b] for b in BASELINES},
        "created_at_utc": created, "data_hash": data_hash, "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, BUNDLE_PATH)

    log = {
        "timestamp_utc": created, "data_hash": data_hash, "seed": SEED,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "target": "next calendar day station mean PM2.5 >= 75 ug/m3",
        "selection_rule": "highest validation PR-AUC among learned models; threshold maximises "
                          "validation F1; test evaluated once after freezing",
        "selected_model": selected, "split": split_info,
        "features": {"numeric": NUM_FEATURES, "categorical": CAT_FEATURES},
        "results": results, "all_configs_tried": tried,
    }
    LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")

    hist_row = {"timestamp_utc": created, "data_hash": data_hash, "selected_model": selected,
                "params": json.dumps(best["params"]), "threshold": best["threshold"]}
    for fam, r in results.items():
        for split in ("val", "test"):
            for m in ("pr_auc", "roc_auc", "f1", "recall", "precision"):
                hist_row[f"{fam}__{split}_{m}"] = r[split][m]
    pd.DataFrame([hist_row]).to_csv(HISTORY_PATH, mode="a", index=False,
                                    header=not HISTORY_PATH.exists())

    print(f"split  train {split_info['train']['rows']:,} | val {split_info['val']['rows']:,} | "
          f"test {split_info['test']['rows']:,} rows (embargoed {split_info['embargoed_rows']})")
    print(f"{'model':<24}{'val PR-AUC':>11}{'val F1':>8}{'test PR-AUC':>12}{'test F1':>9}"
          f"{'test recall':>12}{'thr':>6}")
    for fam, r in results.items():
        mark = "  <- selected" if fam == selected else ""
        print(f"{fam:<24}{r['val']['pr_auc']:>11.3f}{r['val']['f1']:>8.3f}{r['test']['pr_auc']:>12.3f}"
              f"{r['test']['f1']:>9.3f}{r['test']['recall']:>12.3f}{r['threshold']:>6.2f}{mark}")
    return log


if __name__ == "__main__":
    run_train()
