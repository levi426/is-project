"""pdf_detector/ml/loader.py  (Abdullah - task A2)

Loads clean.csv and the malicious CSV, cleans them, and gives one fixed split.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from pdf_detector.shared.contract import (
    BENIGN, FEATURES, FILENAME_COLUMN, LABEL_COLUMN, MALICIOUS, normalize_value,
)


# Features the extractor cannot reproduce (parity check, Nov 28): dropped.
PARITY_DROP = ["Headerlength", "/S", "/Font"]


def _read(path):
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def load_dataset(clean_csv, malicious_csv):
    """Returns (X, y, feature_names, file_names)."""
    clean = _read(clean_csv)
    mal = _read(malicious_csv)
    clean[LABEL_COLUMN] = BENIGN
    mal[LABEL_COLUMN] = MALICIOUS
    df = pd.concat([clean, mal], ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    print(f"rows loaded: clean={len(clean)}, malicious={len(mal)}, total={len(df)}")

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise SystemExit(f"Missing feature columns: {missing}")

    for f in FEATURES:
        df[f] = df[f].map(lambda v, f=f: normalize_value(f, v))

    feature_names = [f for f in FEATURES
                     if df[f].nunique() > 1 and f not in PARITY_DROP]
    dropped = [f for f in FEATURES if f not in feature_names]
    print("dropped constant columns:", dropped or "none")

    if FILENAME_COLUMN not in df.columns:
        df[FILENAME_COLUMN] = ""

    n0 = len(df)
    df = df.drop_duplicates(subset=feature_names + [LABEL_COLUMN])
    print(f"exact duplicates removed: {n0 - len(df)}")

    n1 = len(df)
    labels_per_row = df.groupby(feature_names)[LABEL_COLUMN].transform("nunique")
    df = df[labels_per_row == 1]
    print(f"conflicting-label rows removed: {n1 - len(df)}")
    print(f"final rows: {len(df)} "
          f"(benign={int((df[LABEL_COLUMN] == BENIGN).sum())}, "
          f"malicious={int((df[LABEL_COLUMN] == MALICIOUS).sum())})")

    df = df.reset_index(drop=True)
    X = df[feature_names]
    y = df[LABEL_COLUMN]
    file_names = df[FILENAME_COLUMN]
    return X, y, feature_names, file_names


def split(X, y):
    """Same split everywhere: 80/20, stratified, random_state=42."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
