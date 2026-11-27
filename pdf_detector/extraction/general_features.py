"""pdf_detector/extraction/general_features.py  (Ahmed - task B3)

File-level features: Filesize_kb, Pages, Optimized, MetadataStream,
Headerlength, Referencing, %EOF.
Returns (values for these 7 features, warnings).

Filesize_kb, Headerlength, Referencing and %EOF come from the raw bytes, so they
work even for broken files. Pages and Optimized need a PDF library:
PyMuPDF first, pikepdf as a fallback.
"""
import json
import os
import re
import sys

from pdf_detector.shared.contract import MISSING, normalize_value

GENERAL_FEATURES = ["Filesize_kb", "Pages", "Optimized", "MetadataStream",
                    "Headerlength", "Referencing", "%EOF"]

# An indirect object definition, e.g. "12 0 obj"
_OBJ_DEF = re.compile(rb"\d+\s+\d+\s+obj\b")


def _pages_and_optimized_pymupdf(pdf_path):
    try:
         import pymupdf                  # PyMuPDF, new import name
    except ImportError:
        import fitz as pymupdf          # PyMuPDF, old import name
    with pymupdf.open(pdf_path) as doc:
        pages = doc.page_count
        optimized = int(bool(getattr(doc, "is_fast_webaccess", False)))
    return pages, optimized


def _pages_and_optimized_pikepdf(pdf_path):
    import pikepdf
    with pikepdf.open(pdf_path) as pdf:
        return len(pdf.pages), int(bool(pdf.is_linearized))


def general_features(pdf_path: str) -> tuple[dict[str, float], list[str]]:
    warnings = []
    values = {f: MISSING for f in GENERAL_FEATURES}
    values["MetadataStream"] = 0          # 0 for every row in clean.csv

    # --- raw-byte features (always available) ---
    try:
        values["Filesize_kb"] = os.path.getsize(pdf_path) / 1024
        with open(pdf_path, "rb") as f:
            values["Headerlength"] = len(f.readline())
            f.seek(0)
            data = f.read()
        values["Referencing"] = len(_OBJ_DEF.findall(data))
        values["%EOF"] = data.count(b"%EOF")      # end-of-file markers
    except OSError as error:
        warnings.append(f"could not read file bytes: {error}")
        return {f: normalize_value(f, v) for f, v in values.items()}, warnings

    # --- library features: PyMuPDF, then pikepdf ---
    try:
        pages, optimized = _pages_and_optimized_pymupdf(pdf_path)
    except Exception as mupdf_error:
        try:
            pages, optimized = _pages_and_optimized_pikepdf(pdf_path)
            warnings.append(f"PyMuPDF failed ({mupdf_error}); used pikepdf")
        except Exception as pike_error:
            warnings.append(f"could not open PDF structure "
                            f"(PyMuPDF: {mupdf_error}; pikepdf: {pike_error})")
            pages = None
            # A linearized file says so near the start, even if it is broken.
            optimized = int(b"/Linearized" in data[:2048])
    values["Pages"] = MISSING if pages is None else pages
    values["Optimized"] = optimized

    return {f: normalize_value(f, v) for f, v in values.items()}, warnings


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m pdf_detector.extraction.general_features <file.pdf>")
        sys.exit(2)
    features, warns = general_features(sys.argv[1])
    print(json.dumps({"features": features, "warnings": warns}, indent=2))