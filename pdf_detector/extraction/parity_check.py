"""pdf_detector/extraction/parity_check.py  (written by Ahmed - task B5)

Checks that extract_features() gives the same numbers as the dataset CSVs
for the same PDF files. RUN BY ABDULLAH INSIDE HIS VM, because it reads the
real (malicious) PDFs. It only reads file bytes; it never opens a file in a
viewer or runs anything inside it.

Run (from the folder that contains pdf_detector/):
  python3 -m pdf_detector.extraction.parity_check \
      --clean pdf_detector/data/clean.csv \
      --malicious pdf_detector/data/malware.csv \
      --pdf-dir pdf_detector/data/raw --n 50

Outputs:
  printed table: per feature, share of exact matches and mean difference
  docs/figures/parity_report.csv   one row per file x feature
  docs/figures/parity_summary.csv  one row per feature
"""
import argparse
import os
from pathlib import Path

import pandas as pd

from pdf_detector.extraction.extractor import extract_features
from pdf_detector.shared.contract import FEATURES, FILENAME_COLUMN, normalize_value

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"
TOLERANCE = {"Filesize_kb": 0.01}      # everything else must match exactly


def _read(path):
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    return df


def _index_pdfs(pdf_dir):
    """filename -> full path, searching all subfolders."""
    index = {}
    for root, _dirs, files in os.walk(pdf_dir):
        for name in files:
            index.setdefault(name, os.path.join(root, name))
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean", required=True)
    parser.add_argument("--malicious", required=True)
    parser.add_argument("--pdf-dir", required=True)
    parser.add_argument("--n", type=int, default=50, help="files in total (half per class)")
    args = parser.parse_args()

    index = _index_pdfs(args.pdf_dir)
    print(f"found {len(index)} files under {args.pdf_dir}")

    picked = []
    for label, path in [("benign", args.clean), ("malicious", args.malicious)]:
        df = _read(path)
        df = df[df[FILENAME_COLUMN].isin(index)]
        print(f"{label}: {len(df)} CSV rows have their PDF in --pdf-dir")
        sample = df.sample(n=min(args.n // 2, len(df)), random_state=42)
        picked += [(label, row) for _, row in sample.iterrows()]
    if not picked:
        raise SystemExit("No CSV file names were found in --pdf-dir. Check the folder.")

    records = []
    for i, (label, row) in enumerate(picked, 1):
        name = row[FILENAME_COLUMN]
        try:
            extracted, warnings = extract_features(index[name])
        except Exception as error:
            print(f"[{i}/{len(picked)}] {name}: extractor error {error}")
            continue
        print(f"[{i}/{len(picked)}] {name} ({label})" + (f"  warnings: {warnings}" if warnings else ""))
        for feature in FEATURES:
            csv_value = normalize_value(feature, row[feature])
            ours = extracted[feature]
            diff = abs(ours - csv_value)
            records.append({"filename": name, "label": label, "feature": feature,
                            "csv_value": csv_value, "extracted": ours, "abs_diff": diff,
                            "match": diff <= TOLERANCE.get(feature, 1e-9)})

    report = pd.DataFrame(records)
    summary = (report.groupby("feature", sort=False)
               .agg(match_rate=("match", "mean"), mean_abs_diff=("abs_diff", "mean"))
               .reindex(FEATURES))
    FIGURES.mkdir(parents=True, exist_ok=True)
    report.to_csv(FIGURES / "parity_report.csv", index=False)
    summary.to_csv(FIGURES / "parity_summary.csv")

    pd.set_option("display.width", 120)
    print("\nPer-feature parity (1.00 = every file matched):")
    print(summary.round(3).to_string())
    print(f"\nOverall match rate: {report['match'].mean():.1%}")
    print(f"Saved {FIGURES / 'parity_report.csv'} and parity_summary.csv")


if __name__ == "__main__":
    main()