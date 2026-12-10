# SPDX-License-Identifier: AGPL-3.0-or-later
"""A PDF page with no text layer but an image (a scanned page) is read through
the image describer when one is given; without one, a wholly scanned PDF is
skipped with its own reason and a partly scanned PDF names the pages it left
out."""

import io

import pytest

from localm.rag import extract

pytest.importorskip("pypdf")
PIL = pytest.importorskip("PIL.Image")


def _text_pdf(text: str = "alpha turbine notes") -> bytes:
    content = b"BT /F1 18 Tf 20 100 Td (" + text.encode("latin-1") + b") Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(pdf))
        pdf += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    startxref = len(pdf)
    pdf += b"xref\n0 " + str(len(objs) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        pdf += ("%010d 00000 n \n" % off).encode()
    pdf += (b"trailer\n<< /Root 1 0 R /Size " + str(len(objs) + 1).encode()
            + b" >>\nstartxref\n" + str(startxref).encode() + b"\n%%EOF\n")
    return pdf


def _scanned_pdf(pages: int = 1) -> bytes:
    pics = [PIL.new("RGB", (240, 120), (255, 255 - 40 * i, 255)) for i in range(pages)]
    buf = io.BytesIO()
    pics[0].save(buf, "PDF", save_all=True, append_images=pics[1:])
    return buf.getvalue()


def _joined(*parts: bytes) -> bytes:
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    for part in parts:
        writer.append(PdfReader(io.BytesIO(part)))
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_a_scanned_pdf_without_a_describer_is_skipped_as_scanned():
    with pytest.raises(extract.NoTextToIndex) as info:
        extract.extract_bytes(_scanned_pdf(2), "manual.pdf")
    assert info.value.reason == extract.SCANNED_PDF_REASON
    assert "scanned PDF" in str(info.value)


def test_a_scanned_pdf_is_read_through_the_describer():
    calls = []

    def describe(data, mime):
        calls.append(mime)
        PIL.open(io.BytesIO(data)).verify()
        return f"page picture {len(calls)}"

    text = extract.extract_bytes(_scanned_pdf(2), "manual.pdf", describe)
    assert len(calls) == 2
    assert all(m in ("image/png", "image/jpeg") for m in calls)
    assert "[page 1]\npage picture 1" in text
    assert "[page 2]\npage picture 2" in text


def test_a_partly_scanned_pdf_keeps_its_text_and_names_the_unread_page():
    text = extract.extract_bytes(_joined(_text_pdf(), _scanned_pdf()), "mixed.pdf")
    assert "alpha turbine notes" in text
    assert "1 scanned page(s) without a text layer were not read: 2" in text


def test_a_failed_description_keeps_the_text_pages_and_says_why():
    calls = []

    def describe(data, mime):
        calls.append(mime)
        raise RuntimeError("no installed model can read images")

    pdf = _joined(_text_pdf(), _scanned_pdf(2))
    text = extract.extract_bytes(pdf, "mixed.pdf", describe)
    assert len(calls) == 1
    assert "alpha turbine notes" in text
    assert "were not read: 2, 3; reading them failed: no installed model can read images" in text


def test_a_scanned_pdf_whose_description_fails_is_a_failure():
    def describe(data, mime):
        raise RuntimeError("no installed model can read images")

    with pytest.raises(extract.ExtractError) as info:
        extract.extract_bytes(_scanned_pdf(), "manual.pdf", describe)
    assert not isinstance(info.value, extract.NoTextToIndex)
    assert "no installed model can read images" in str(info.value)


def test_described_pages_stop_at_the_cap(monkeypatch):
    monkeypatch.setattr(extract, "MAX_PDF_DESCRIBED_PAGES", 1)
    text = extract.extract_bytes(_scanned_pdf(3), "manual.pdf", lambda d, m: "seen")
    assert text.count("seen") == 1
    assert "2 scanned page(s) without a text layer were not read: 2, 3" in text


def test_time_spent_describing_does_not_cut_the_pdf_short(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(extract, "_monotonic", lambda: clock[0])

    def slow_describe(data, mime):
        clock[0] += extract.MAX_PDF_EXTRACT_SECONDS
        return "seen"

    text = extract.extract_bytes(_scanned_pdf(3), "manual.pdf", slow_describe)
    assert text.count("seen") == 3
    assert "truncated" not in text


def test_a_folder_add_reports_a_scanned_pdf_by_its_own_reason(tmp_path):
    import os

    from localm.rag.store import Collection
    d = tmp_path / "docs"
    d.mkdir()
    (d / "notes.md").write_text("# Notes\n\nalpha turbine", encoding="utf-8")
    (d / "manual.pdf").write_bytes(_scanned_pdf())
    res = Collection("kb", base=tmp_path / "rag").create().add_paths([d])
    assert res["added"] == 1
    assert res["failed"] == []
    assert {os.path.basename(f["path"]): f["reason"] for f in res["not_indexed"]} == {
        "manual.pdf": extract.SCANNED_PDF_REASON}
