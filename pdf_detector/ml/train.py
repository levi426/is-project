"""pdf_detector/ml/train.py  (Abdullah - task A3)

Trains Random Forest (primary) and XGBoost (comparison) and saves two bundles.
Run from the folder that contains pdf_detector/:
  python -m pdf_detector.ml.train --clean pdf_detector/data/clean.csv \
      --malicious pdf_detector/data/malware.csv --out pdf_detector/artifacts/
Add --quick for a tiny grid that only tests the pipeline (saves to <out>/quick/).
"""
import argparse
import datetime
import time
from pathlib import Path

import joblib
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

from pdf_detector.ml.loader import load_dataset, split
from pdf_detector.shared.contract import DEFAULT_THRESHOLD


def score(model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= DEFAULT_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run_grid(name, estimator, grid, cv, X_train, y_train):
    print(f"\n=== {name}: grid search ({cv}-fold) ===")
    start = time.time()
    search = GridSearchCV(estimator, grid, cv=cv, scoring="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"{name} done in {time.time() - start:.0f}s")
    print(f"{name} best params: {search.best_params_}")
    print(f"{name} best CV f1: {search.best_score_:.4f}")
    return search.best_estimator_


def save_bundle(model, model_name, feature_names, metrics, path):
    bundle = {
        "model": model,
        "model_name": model_name,
        "feature_names": list(feature_names),
        "threshold": DEFAULT_THRESHOLD,
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "trained_on": datetime.date.today().isoformat(),
        "metrics": metrics,
    }
    joblib.dump(bundle, path, compress=3)
    size_mb = Path(path).stat().st_size / (1024 * 1024)
    print(f"saved {path}  ({size_mb:.1f} MB)")
    if size_mb > 25:
        print("  -> over 25 MB: share through Google Drive, not an attachment")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", required=True)
    parser.add_argument("--malicious", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--quick", action="store_true",
                        help="small grid to test the pipeline")
    args = parser.parse_args()

    out = Path(args.out)
    if args.quick:
        out = out / "quick"
        print("QUICK MODE: small grid, results go to", out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, feature_names, _ = load_dataset(args.clean, args.malicious)
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"train={len(X_train)} test={len(X_test)} features={len(feature_names)}")

    if args.quick:
        cv = 3
        rf_grid = {"n_estimators": [100], "max_depth": [None],
                   "min_samples_leaf": [1], "class_weight": [None]}
        xgb_grid = {"max_depth": [4], "learning_rate": [0.1],
                    "n_estimators": [100], "subsample": [0.8]}
    else:
        cv = 5
        rf_grid = {"n_estimators": [200, 400], "max_depth": [None, 20],
                   "min_samples_leaf": [1, 2], "class_weight": [None, "balanced"]}
        xgb_grid = {"max_depth": [4, 6], "learning_rate": [0.05, 0.1],
                    "n_estimators": [300], "subsample": [0.8]}

    rf = run_grid("RandomForest", RandomForestClassifier(random_state=42),
                  rf_grid, cv, X_train, y_train)
    xgb = run_grid("XGBoost",
                   XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
                   xgb_grid, cv, X_train, y_train)

    rf_metrics = score(rf, X_test, y_test)
    xgb_metrics = score(xgb, X_test, y_test)
    print("\n=== Test-set scores ===")
    for name, m in [("RandomForest", rf_metrics), ("XGBoost", xgb_metrics)]:
        print(name)
        for k, v in m.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    save_bundle(rf, "RandomForest", feature_names, rf_metrics, out / "model.pkl")
    save_bundle(xgb, "XGBoost", feature_names, xgb_metrics, out / "model_xgb.pkl")
    print("\nTRAIN OK")


if __name__ == "__main__":
    main()
