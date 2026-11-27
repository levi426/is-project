"""pdf_detector/ml/selftest.py  (Abdullah - task A6)

Run: python -m pdf_detector.ml.selftest   (from the folder containing pdf_detector/)
"""
from pathlib import Path

import joblib
import pandas as pd

from pdf_detector.ml.explainer import explain
from pdf_detector.ml.loader import load_dataset
from pdf_detector.shared.contract import FEATURES, to_vector

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ["model", "model_name", "feature_names", "threshold",
            "sklearn_version", "xgboost_version", "trained_on", "metrics"]


def main():
    bundle = joblib.load(ROOT / "artifacts" / "model.pkl")
    missing = [k for k in REQUIRED if k not in bundle]
    assert not missing, f"bundle is missing keys: {missing}"
    assert hasattr(bundle["model"], "predict_proba"), "model has no predict_proba"
    assert set(bundle["feature_names"]) <= set(FEATURES), "unknown feature names"
    print("bundle keys OK:", bundle["model_name"], "| trained", bundle["trained_on"],
          "| features", len(bundle["feature_names"]), "| threshold", bundle["threshold"])

    X, y, names, files = load_dataset(str(ROOT / "data" / "clean.csv"),
                                      str(ROOT / "data" / "malware.csv"))
    picks = list(y[y == 1].index[:3]) + list(y[y == 0].index[:3])
    for i in picks:
        feats = X.loc[i].to_dict()
        row = pd.DataFrame([to_vector(feats, bundle["feature_names"])],
                           columns=bundle["feature_names"])
        p = float(bundle["model"].predict_proba(row)[0][1])
        verdict = "Malicious" if p >= bundle["threshold"] else "Benign"
        print(f"\n{files[i]}  actual={'Malicious' if y[i] == 1 else 'Benign'}"
              f"  predicted={verdict}  p_malicious={p:.3f}")
        for r in explain(feats, bundle, top_k=3):
            print("   -", r)

    print("\nSELFTEST OK")


if __name__ == "__main__":
    main()
