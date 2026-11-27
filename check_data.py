"""check_data.py - one-off check of both CSVs against contract version 2.
Put it in your project folder (next to pdf_detector/) and run:
    python check_data.py
"""
import sys

import pandas as pd

from pdf_detector.shared.contract import FEATURES, FILENAME_COLUMN

CLEAN = "pdf_detector/data/clean.csv"
MALWARE = "pdf_detector/data/malware.csv"

for label, path in [("CLEAN", CLEAN), ("MALWARE", MALWARE)]:
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    except FileNotFoundError:
        sys.exit(f"Not found: {path} - check the file name and folder")
    df.columns = [c.strip() for c in df.columns]

    print(f"\n===== {label}: {path} =====")
    print("rows, columns:", df.shape)
    missing = [f for f in FEATURES if f not in df.columns]
    extra = [c for c in df.columns if c not in FEATURES and c != FILENAME_COLUMN]
    print("same column order as contract:", list(df.columns[:len(FEATURES)]) == FEATURES)
    print("missing contract columns:", missing or "none")
    print("extra columns:", extra or "none")
    if missing:
        continue

    non_numeric = [f for f in FEATURES if not pd.api.types.is_numeric_dtype(df[f])]
    print("non-numeric feature columns:", non_numeric or "none")
    if non_numeric:
        continue

    rule_small = ((df["obj"] < 15).astype(int) == df["small_content"]).mean()
    rule_malice = (((df["/JS"] > 0) & (df["/JavaScript"] > 0)).astype(int)
                   == df["Malicecontent"]).mean()
    rule_eof = (df["%EOF"] == df["startxref"]).mean()
    print(f"rule small_content = (obj < 15) holds for {rule_small:.2%} of rows")
    print(f"rule Malicecontent = (/JS>0 and /JavaScript>0) holds for {rule_malice:.2%}")
    print(f"rule %EOF = startxref holds for {rule_eof:.2%}")
    print("MetadataStream values:", df["MetadataStream"].value_counts().to_dict())
    print("rows with /JS > 0:", int((df["/JS"] > 0).sum()),
          "| rows with /OpenAction > 0:", int((df["/OpenAction"] > 0).sum()))