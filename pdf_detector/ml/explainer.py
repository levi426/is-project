"""pdf_detector/ml/explainer.py  (Abdullah - task A5)

explain(features, bundle, top_k=5) -> list of plain-language reasons.
Uses SHAP; falls back to feature_importances_ if SHAP fails. Never raises.
"""
import numpy as np

from pdf_detector.shared.contract import to_vector

REASONS = {
    "/JS": "contains /JS: embedded JavaScript",
    "/JavaScript": "contains /JavaScript: script code inside the file",
    "/OpenAction": "has /OpenAction: runs something automatically when opened",
    "/XFA": "has /XFA: XML form that can carry scripts",
    "Malicecontent": "both /JS and /JavaScript present: classic malicious combination",
    "small_content": "very few objects (under 15): unusually tiny structure",
    "obj": "number of objects in the file",
    "endobj": "number of object endings",
    "stream": "number of data streams",
    "xref": "number of cross-reference tables",
    "startxref": "number of startxref markers",
    "%EOF": "number of end-of-file markers (extra ones can hide appended data)",
    "Filesize_kb": "file size in KB",
    "Pages": "page count",
    "Optimized": "linearized (fast web view) flag",
    "/Size": "count of /Size entries",
    "/Producer": "has /Producer: tool that created the PDF",
    "/ProcSet": "has /ProcSet: legacy resource list",
    "/ID": "has a document /ID",
    "/S": "count of /S entries (action types)",
    "/CreationDate": "has a creation date",
    "/Info": "has an /Info metadata block",
    "/Font": "count of fonts used",
    "/XML": "has /XML metadata",
    "/Rect": "count of rectangles (links and form fields)",
    "Referencing": "number of indirect object definitions",
    "Headerlength": "length of the file's first line",
}

_explainers = {}


def _shap_values(row, bundle):
    import shap
    key = id(bundle["model"])
    if key not in _explainers:
        _explainers[key] = shap.TreeExplainer(bundle["model"])
    values = _explainers[key].shap_values(row)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values[0]


def _fallback_values(row_values, bundle):
    imp = np.asarray(bundle["model"].feature_importances_, dtype=float)
    nonzero = (np.asarray(row_values) != 0).astype(float)
    return imp * nonzero


def explain(features: dict, bundle: dict, top_k: int = 5) -> list:
    try:
        names = bundle["feature_names"]
        row_values = to_vector(features, names)
        try:
            import pandas as pd
            row = pd.DataFrame([row_values], columns=names)
            contrib = _shap_values(row, bundle)
        except Exception:
            contrib = _fallback_values(row_values, bundle)
        order = np.argsort(-np.abs(contrib))[:top_k]
        reasons = []
        for i in order:
            if contrib[i] == 0:
                continue
            name = names[i]
            value = row_values[i]
            shown = int(value) if float(value).is_integer() else round(value, 2)
            desc = REASONS.get(name, name)
            side = "Malicious" if contrib[i] > 0 else "Benign"
            reasons.append(f"{desc} ({name}={shown}) -> pushes toward {side}")
        return reasons
    except Exception as error:
        return [f"explanation unavailable ({type(error).__name__})"]
