from pathlib import Path

root = Path("pdf_detector")
folders = ["shared", "extraction", "interface/web/templates",
           "docs/figures", "test_pdfs", "data", "artifacts"]
for f in folders:
    (root / f).mkdir(parents=True, exist_ok=True)

for f in ["", "shared", "extraction", "interface", "interface/web"]:
    (root / f / "__init__.py").touch()

(root / "requirements.txt").write_text(
    "pandas\nnumpy\nscikit-learn\nxgboost\nshap\njoblib\n"
    "matplotlib\nPyMuPDF\npikepdf\npdfid\nflask\n"
)
print("Structure created")