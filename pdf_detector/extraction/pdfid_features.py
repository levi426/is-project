"""pdf_detector/extraction/pdfid_features.py  (Ahmed - task B2, version 2)

Counts PDF keywords and names, the way pdfid does.
Returns (counts for the 19 count features, warnings).

Main method: the pdfid library with allNames=True (it then reports every
/Name in the file, not only its default list).
Fallback: our own byte scanner that follows the same rules, used only if
pdfid is missing or fails.
"""
import json
import re
import sys

from pdf_detector.shared.contract import MISSING, normalize_value

# Keywords (plain words in the file) and /Names we need to count.
KEYWORDS = ["startxref", "xref", "obj", "endobj", "stream"]
NAMES = ["/JS", "/JavaScript", "/OpenAction", "/XFA", "/Size", "/Producer",
         "/ProcSet", "/ID", "/S", "/CreationDate", "/Info", "/Font", "/XML",
         "/Rect"]
COUNT_FEATURES = KEYWORDS + NAMES     # 19 features; names = contract names


# ---------- main method: pdfid library ----------

def _from_pdfid(pdf_path):
    """Returns {name: (count, hexcount)} for every keyword/name pdfid reports."""
    from pdfid import pdfid
    xml_doc = pdfid.PDFiD(pdf_path, allNames=True, extraData=False,
                          disarm=False, force=True)
    rows = {}
    for kw in xml_doc.getElementsByTagName("Keyword"):
        rows[kw.getAttribute("Name")] = (kw.getAttribute("Count"),
                                         kw.getAttribute("HexcodeCount"))
    if not rows:
        raise RuntimeError("pdfid returned no keywords")
    return rows


# ---------- fallback: own byte scanner ----------

# A PDF name: "/" followed by regular characters (PDF spec, section 7.3.5).
_NAME = re.compile(rb"/([^\x00\t\n\x0c\r /<>\[\]()%{}]*)")
# A keyword as a whole word (so "obj" inside "endobj" is not counted).
_WORD = re.compile(rb"(?<![A-Za-z0-9])(startxref|xref|endobj|obj|stream)(?![A-Za-z0-9])")
_HEX = re.compile(rb"#([0-9A-Fa-f]{2})")


def _from_bytes(pdf_path):
    with open(pdf_path, "rb") as f:
        data = f.read()
    rows = {}
    for match in _WORD.finditer(data):
        word = match.group(1).decode()
        count, hexcount = rows.get(word, (0, 0))
        rows[word] = (count + 1, hexcount)
    for match in _NAME.finditer(data):
        raw = match.group(1)
        decoded = _HEX.sub(lambda m: bytes([int(m.group(1), 16)]), raw)
        name = "/" + decoded.decode("latin-1")
        count, hexcount = rows.get(name, (0, 0))
        rows[name] = (count + 1, hexcount + (1 if decoded != raw else 0))
    return rows


# ---------- public function ----------

def pdfid_counts(pdf_path: str) -> tuple[dict[str, float], list[str]]:
    warnings = []
    try:
        rows = _from_pdfid(pdf_path)
    except Exception as pdfid_error:
        try:
            rows = _from_bytes(pdf_path)
            warnings.append(f"pdfid unavailable ({pdfid_error}); used byte scanner")
        except Exception as scan_error:
            warnings.append(f"keyword counting failed: {scan_error}")
            return {f: MISSING for f in COUNT_FEATURES}, warnings

    counts = {}
    for feature in COUNT_FEATURES:
        count, hexcount = rows.get(feature, (0, 0))   # not reported = 0
        counts[feature] = normalize_value(feature, count)
        if hexcount and normalize_value(feature, hexcount) > 0:
            warnings.append(f"{feature} written with hex escapes (obfuscation)")
    return counts, warnings


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m pdf_detector.extraction.pdfid_features <file.pdf>")
        sys.exit(2)
    features, warns = pdfid_counts(sys.argv[1])
    print(json.dumps({"features": features, "warnings": warns}, indent=2))