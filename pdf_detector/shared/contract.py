"""pdf_detector/shared/contract.py - FROZEN (version 2, 2026-11-27).

Both members copy this file exactly. Change only if both agree by email.

Version 2 replaces the CIC-format feature list with the columns of our real
Kaggle CSVs (clean.csv = benign, the malicious CSV = malicious).
Feature names are the CSV column names, spelled exactly as in the CSV.
"""
import math
import re

# The 28 features, in official order (= CSV column order).
FEATURES = [
    "/JS",            # count of /JS names
    "/JavaScript",    # count of /JavaScript names
    "startxref",      # count of the startxref keyword
    "xref",           # count of the xref keyword
    "obj",            # count of the obj keyword
    "endobj",         # count of the endobj keyword
    "stream",         # count of the stream keyword
    "/OpenAction",    # count of /OpenAction names
    "/XFA",           # count of /XFA names
    "Filesize_kb",    # file size in bytes / 1024
    "MetadataStream", # always 0 in clean.csv
    "Optimized",      # 1 if the PDF is linearized ("fast web view"), else 0
    "Pages",          # number of pages
    "/Size",          # count of /Size names
    "%EOF",           # count of %%EOF markers (equals startxref in clean.csv)
    "/Producer",      # count of /Producer names
    "/ProcSet",       # count of /ProcSet names
    "/ID",            # count of /ID names
    "/S",             # count of /S names (exact name, not /Subtype etc.)
    "/CreationDate",  # count of /CreationDate names
    "/Info",          # count of /Info names
    "/Font",          # count of /Font names
    "/XML",           # count of /XML names
    "/Rect",          # count of /Rect names
    "Referencing",    # count of indirect object definitions ("12 0 obj")
    "Headerlength",   # length in bytes of the file's first line
    "small_content",  # 1 if obj < 15, else 0
    "Malicecontent",  # 1 if /JS > 0 and /JavaScript > 0, else 0
]

FILENAME_COLUMN = "filename"
# There is no label column: the label comes from WHICH CSV a row is in.
LABEL_COLUMN = "label"          # the loader adds this column itself
BENIGN = 0                      # rows from clean.csv
MALICIOUS = 1                   # rows from the malicious CSV
MISSING = -1.0                  # value for anything that cannot be read
DEFAULT_THRESHOLD = 0.5         # probability at or above this = Malicious

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_value(feature: str, raw) -> float:
    """Turn any raw value (from the CSV or from the extractor) into one float.
    Both members MUST use this so training and scanning see identical numbers.
    """
    if raw is None:
        return MISSING
    if isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, (int, float)):
        return MISSING if math.isnan(float(raw)) else float(raw)
    match = _NUMBER.search(str(raw))   # e.g. "1(1)" -> 1
    return float(match.group()) if match else MISSING


def to_vector(features: dict, feature_names: list) -> list:
    """Order a feature dict into a list for the model. Raises KeyError if a name is missing."""
    return [float(features[name]) for name in feature_names]