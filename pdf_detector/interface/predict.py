"""pdf_detector/interface/predict.py  (joint file)

The only place that connects the extractor (Ahmed) and the model (Abdullah).
"""
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from pdf_detector.extraction.extractor import extract_features
from pdf_detector.ml.explainer import explain
from pdf_detector.shared.contract import to_vector

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts" / "model.pkl"
_bundles = {}


@dataclass
class Result:
    verdict: str                  # "Malicious" or "Benign"
    confidence: float             # 0-1, confidence in the verdict shown
    probability_malicious: float  # 0-1
    reasons: list                 # from explain()
    warnings: list                # from extract_features()
    features: dict                # all 28 features


def load_bundle(model_path=DEFAULT_MODEL):
    key = str(model_path)
    if key not in _bundles:
        _bundles[key] = joblib.load(model_path)
    return _bundles[key]


def predict(pdf_path: str, model_path=DEFAULT_MODEL) -> Result:
    bundle = load_bundle(model_path)
    features, warnings = extract_features(pdf_path)
    names = bundle["feature_names"]
    row = pd.DataFrame([to_vector(features, names)], columns=names)
    p = float(bundle["model"].predict_proba(row)[0][1])
    malicious = p >= bundle["threshold"]
    return Result(
        verdict="Malicious" if malicious else "Benign",
        confidence=p if malicious else 1 - p,
        probability_malicious=p,
        reasons=explain(features, bundle),
        warnings=warnings,
        features=features,
    )
