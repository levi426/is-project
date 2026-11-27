"""pdf_detector/extraction/make_test_pdfs.py  (Ahmed - task B6)

Creates six HARMLESS test PDFs in pdf_detector/test_pdfs/ for the demo and
the security analysis. The only script in any of them is:
    app.alert("PDFDET test - harmless");
No exploit code, nothing that touches the system.

Run:  python3 -m pdf_detector.extraction.make_test_pdfs
"""
import re
from pathlib import Path

import pikepdf
from pikepdf import Array, Dictionary, Name, String

OUT = Path(__file__).resolve().parents[1] / "test_pdfs"
ALERT = 'app.alert("PDFDET test - harmless");'


def _page_with_text(pdf: pikepdf.Pdf, text: str) -> None:
    """Add one A4 page that shows a line of text in Helvetica."""
    font = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1,
                                        BaseFont=Name.Helvetica))
    content = pdf.make_stream(f"BT /F1 18 Tf 72 760 Td ({text}) Tj ET".encode())
    page = Dictionary(Type=Name.Page, MediaBox=Array([0, 0, 595, 842]),
                      Resources=Dictionary(Font=Dictionary(F1=font)),
                      Contents=content)
    pdf.pages.append(pikepdf.Page(page))


def _js_openaction_pdf() -> pikepdf.Pdf:
    pdf = pikepdf.new()
    _page_with_text(pdf, "PDFDET test file: harmless JavaScript alert on open")
    action = pdf.make_indirect(Dictionary(Type=Name.Action, S=Name.JavaScript,
                                          JS=String(ALERT)))
    pdf.Root.OpenAction = action
    return pdf


def make_clean(path):
    pdf = pikepdf.new()
    _page_with_text(pdf, "PDFDET test file: plain text, nothing active")
    pdf.save(path)


def make_js_openaction(path):
    _js_openaction_pdf().save(path)


def make_js_hex_obfuscated(path):
    """Same as js_openaction, but /JavaScript and /JS are written with #xx hex
    escapes. Byte replacement makes the xref offsets slightly wrong; that is
    fine because the file is only scanned, never opened in a viewer."""
    tmp = path.with_suffix(".tmp")
    _js_openaction_pdf().save(tmp)
    data = tmp.read_bytes()
    tmp.unlink()
    data = data.replace(b"/JavaScript", b"/J#61vaScript")
    data = re.sub(rb"/JS(?=[\s(<\[/])", b"/J#53", data)
    path.write_bytes(data)


def make_form_with_js(path):
    """A form with one date field whose keystroke script formats the date.
    A legitimate use of JavaScript: a likely false positive."""
    pdf = pikepdf.new()
    _page_with_text(pdf, "PDFDET test file: form with a date field")
    page = pdf.pages[0]
    script = Dictionary(S=Name.JavaScript, JS=String('AFDate_KeystrokeEx("dd/mm/yyyy");'))
    field = pdf.make_indirect(Dictionary(
        Type=Name.Annot, Subtype=Name.Widget, FT=Name.Tx, T=String("date"),
        Rect=Array([72, 700, 272, 724]), P=page.obj, F=4,
        AA=Dictionary(K=script)))
    page.obj.Annots = Array([field])
    pdf.Root.AcroForm = Dictionary(Fields=Array([field]))
    pdf.save(path)


def make_encrypted(path):
    """js_openaction, encrypted (opens without a password). Strings and
    streams are encrypted, so the script text is hidden; names stay readable."""
    _js_openaction_pdf().save(path, encryption=pikepdf.Encryption(owner="x", user=""))


def make_objstm_hidden(path):
    """js_openaction with objects packed into compressed object streams, so
    /JavaScript and /OpenAction are not visible in the raw bytes."""
    _js_openaction_pdf().save(path, object_stream_mode=pikepdf.ObjectStreamMode.generate)


BUILDERS = {
    "clean.pdf": make_clean,
    "js_openaction.pdf": make_js_openaction,
    "js_hex_obfuscated.pdf": make_js_hex_obfuscated,
    "form_with_js.pdf": make_form_with_js,
    "encrypted.pdf": make_encrypted,
    "objstm_hidden.pdf": make_objstm_hidden,
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in BUILDERS.items():
        build(OUT / name)
        print(f"created {OUT / name}")