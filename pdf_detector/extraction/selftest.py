"""pdf_detector/extraction/selftest.py  (Ahmed - task B7)

Proves the extraction hand-off works: runs extract_features() on every PDF in
pdf_detector/test_pdfs/ and checks the contract (28 keys, all floats, right order).

Run:  python3 -m pdf_detector.extraction.selftest
"""
import sys
from pathlib import Path

from pdf_detector.extraction.extractor import extract_features
from pdf_detector.shared.contract import FEATURES

TEST_DIR = Path(__file__).resolve().parents[1] / "test_pdfs"
SHOW = ["/JS", "/JavaScript", "/OpenAction", "obj", "Pages", "Malicecontent"]


def main():
    pdfs = sorted(TEST_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs in {TEST_DIR}. Run: python3 -m pdf_detector.extraction.make_test_pdfs")

    problems = []
    print(f"{'file':<24}" + "".join(f"{c:>14}" for c in SHOW) + "  warnings")
    for pdf in pdfs:
        features, warnings = extract_features(str(pdf))
        if list(features) != FEATURES:
            problems.append(f"{pdf.name}: keys differ from contract.FEATURES")
        bad = [k for k, v in features.items() if not isinstance(v, float)]
        if bad:
            problems.append(f"{pdf.name}: non-float values for {bad}")
        print(f"{pdf.name:<24}" + "".join(f"{features[c]:>14g}" for c in SHOW)
              + f"  {len(warnings)}")

    try:
        extract_features(str(TEST_DIR / "does_not_exist.pdf"))
        problems.append("missing file did not raise FileNotFoundError")
    except FileNotFoundError:
        pass

    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"\nChecked {len(pdfs)} files, {len(FEATURES)} features each.")
    print("EXTRACTION SELFTEST OK")


if __name__ == "__main__":
    main()