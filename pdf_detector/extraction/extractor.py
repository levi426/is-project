"""pdf_detector/extraction/extractor.py  (Ahmed - task B4)

THE contract function: extract_features(pdf_path) -> (features, warnings)
  features = dict with every name in contract.FEATURES, each a float
  warnings = list of strings
Never raises for a strange or broken PDF; raises FileNotFoundError only
when the path does not exist.
"""
import json
import os
import sys

from pdf_detector.extraction.general_features import general_features
from pdf_detector.extraction.pdfid_features import pdfid_counts
from pdf_detector.shared.contract import FEATURES, MISSING, normalize_value


def _apply_rules(f: dict) -> None:
    """The two fixed rules found in both CSVs (doc Section 3.1)."""
    obj, js, javascript = f.get("obj", MISSING), f.get("/JS", MISSING), f.get("/JavaScript", MISSING)
    f["small_content"] = MISSING if obj == MISSING else float(obj < 15)
    if MISSING in (js, javascript):
        f["Malicecontent"] = MISSING
    else:
        f["Malicecontent"] = float(js > 0 and javascript > 0)


def extract_features(pdf_path: str) -> tuple[dict[str, float], list[str]]:
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(pdf_path)

    features, warnings = {}, []
    for part in (pdfid_counts, general_features):
        try:
            values, part_warnings = part(pdf_path)
            features.update(values)
            warnings.extend(part_warnings)
        except Exception as error:          # a part must never stop the scan
            warnings.append(f"{part.__name__} crashed: {error}")

    _apply_rules(features)

    result = {}
    for name in FEATURES:                   # exactly the contract's names, in order
        result[name] = normalize_value(name, features.get(name, MISSING))
        if name not in features and name not in ("small_content", "Malicecontent"):
            warnings.append(f"{name} could not be extracted")
    return result, warnings


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m pdf_detector.extraction.extractor <file.pdf>")
        sys.exit(2)
    feats, warns = extract_features(sys.argv[1])
    print(json.dumps({"features": feats, "warnings": warns}, indent=2))