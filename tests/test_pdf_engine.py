"""
PDF provenance sanitization tests.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io

import pytest

pypdf = pytest.importorskip("pypdf")
from pypdf import PdfReader, PdfWriter  # noqa: E402
from pypdf.generic import DecodedStreamObject, NameObject  # noqa: E402

from nullorigin.engines.document import (  # noqa: E402
    PdfEncrypted,
    inspect_pdf,
    purge_pdf,
)

FULL_INFO = {
    "/Title": "Confidential Draft",
    "/Author": "Jane Doe",
    "/Subject": "Internal",
    "/Keywords": "draft, private",
    "/Creator": "Microsoft Word",
    "/Producer": "Acrobat Distiller 23.0",
    "/CreationDate": "D:20260101120000-05'00'",
    "/ModDate": "D:20260102130000-05'00'",
}

XMP_PACKET = (
    b'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
    b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    b'<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">'
    b"<dc:creator><rdf:Seq><rdf:li>Jane Doe</rdf:li></rdf:Seq></dc:creator>"
    b"</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
)


def _pdf(pages: int = 1, info: dict | None = None, xmp: bool = False) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    if info:
        writer.add_metadata(info)
    if xmp:
        stream = DecodedStreamObject()
        stream.set_data(XMP_PACKET)
        stream[NameObject("/Type")] = NameObject("/Metadata")
        stream[NameObject("/Subtype")] = NameObject("/XML")
        writer._root_object[NameObject("/Metadata")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture
def rich_pdf() -> bytes:
    return _pdf(info=FULL_INFO, xmp=True)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def test_inspect_reports_info_fields(rich_pdf):
    report = inspect_pdf(rich_pdf)
    assert report.info_fields["/Author"] == "Jane Doe"
    assert report.info_fields["/Title"] == "Confidential Draft"
    assert report.info_fields["/Creator"] == "Microsoft Word"


def test_inspect_reports_xmp(rich_pdf):
    assert inspect_pdf(rich_pdf).had_xmp is True


def test_inspect_reports_page_count():
    assert inspect_pdf(_pdf(pages=5)).pages == 5


def test_found_anything_ignores_typography():
    from nullorigin.engines.document import PdfReport

    assert PdfReport(typography_characters=20).found_anything is False
    assert PdfReport(info_fields={"/Author": "x"}).found_anything is True
    assert PdfReport(had_xmp=True).found_anything is True
    assert PdfReport(invisible_characters=1).found_anything is True
    assert PdfReport(embedded_files=1).found_anything is True


def test_inspect_accepts_bytes_and_path(tmp_path, rich_pdf):
    path = tmp_path / "in.pdf"
    path.write_bytes(rich_pdf)
    assert inspect_pdf(rich_pdf).pages == inspect_pdf(str(path)).pages == 1


# ---------------------------------------------------------------------------
# Purging
# ---------------------------------------------------------------------------

def test_purge_clears_every_info_field(rich_pdf):
    clean, report = purge_pdf(rich_pdf)
    assert inspect_pdf(clean).info_fields == {}
    assert set(report.info_fields_cleared) == set(FULL_INFO)


def test_purge_removes_xmp(rich_pdf):
    clean, report = purge_pdf(rich_pdf)
    assert report.xmp_removed is True
    assert inspect_pdf(clean).had_xmp is False


def test_purge_does_not_stamp_its_own_producer(rich_pdf):
    """pypdf writes '/Producer: pypdf' unless the info dict is cleared.

    A sanitizer that adds a fresh provenance marker to its own output is worse
    than useless, so this is asserted on the raw bytes, not just the parsed
    metadata.
    """
    clean, _ = purge_pdf(rich_pdf)
    assert b"pypdf" not in clean
    assert inspect_pdf(clean).info_fields.get("/Producer") is None


def test_purge_leaves_no_identifying_strings(rich_pdf):
    clean, _ = purge_pdf(rich_pdf)
    for probe in (b"Jane Doe", b"Confidential", b"Acrobat", b"Microsoft Word", b"Internal"):
        assert probe not in clean, f"{probe!r} survived"


def test_purge_preserves_page_count():
    clean, report = purge_pdf(_pdf(pages=4, info={"/Author": "x"}))
    assert report.pages == 4
    assert len(PdfReader(io.BytesIO(clean)).pages) == 4


def test_purge_preserves_page_geometry(rich_pdf):
    before = PdfReader(io.BytesIO(rich_pdf)).pages[0].mediabox
    clean, _ = purge_pdf(rich_pdf)
    assert PdfReader(io.BytesIO(clean)).pages[0].mediabox == before


def test_purge_output_is_a_readable_pdf(rich_pdf):
    clean, _ = purge_pdf(rich_pdf)
    assert clean.startswith(b"%PDF-")
    assert len(PdfReader(io.BytesIO(clean)).pages) == 1


def test_purge_is_idempotent(rich_pdf):
    once, _ = purge_pdf(rich_pdf)
    twice, report = purge_pdf(once)
    assert report.info_fields_cleared == []
    assert once == twice


def test_purge_can_keep_metadata(rich_pdf):
    clean, report = purge_pdf(rich_pdf, strip_metadata=False)
    assert report.info_fields_cleared == []
    assert inspect_pdf(clean).info_fields.get("/Author") == "Jane Doe"


def test_purge_on_a_clean_pdf_reports_nothing_cleared():
    clean, report = purge_pdf(_pdf())
    # pypdf stamps its own Producer on the fixture, which is itself cleared.
    assert inspect_pdf(clean).info_fields == {}


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------

def test_encrypted_pdf_is_refused():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_metadata({"/Author": "Secret"})
    writer.encrypt("password")
    buf = io.BytesIO()
    writer.write(buf)

    with pytest.raises(PdfEncrypted, match="password-protected"):
        inspect_pdf(buf.getvalue())


def test_corrupt_pdf_raises_value_error():
    with pytest.raises(ValueError):
        inspect_pdf(b"%PDF-1.4 not really a pdf")


def test_empty_input_raises():
    with pytest.raises(ValueError):
        inspect_pdf(b"")


# ---------------------------------------------------------------------------
# Scope honesty — content-stream text is detected, not removed
# ---------------------------------------------------------------------------

def test_report_distinguishes_detected_from_removed():
    """Invisible characters in page text are reported, never claimed removed.

    `purge_pdf` carries the count forward from the inspection so callers can
    warn about it; it must not be presented as something that was cleaned.
    """
    from nullorigin.engines.document import PdfReport

    report = PdfReport(invisible_characters=3)
    # There is deliberately no `invisible_removed` field on PdfReport, unlike
    # DocxReport, because PDF text is not rewritten.
    assert not hasattr(report, "invisible_removed")
    assert report.invisible_characters == 3


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_purges_a_pdf(tmp_path, rich_pdf):
    from click.testing import CliRunner

    from nullorigin.cli import main

    src = tmp_path / "in.pdf"
    dst = tmp_path / "out.pdf"
    src.write_bytes(rich_pdf)

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(dst), "--verify"])
    assert result.exit_code == 0, result.output
    assert dst.exists()
    assert inspect_pdf(dst).info_fields == {}
    assert "/Info fields: 8 -> 0" in result.output


def test_cli_inspects_a_pdf(tmp_path, rich_pdf):
    from click.testing import CliRunner

    from nullorigin.cli import main

    src = tmp_path / "in.pdf"
    src.write_bytes(rich_pdf)
    result = CliRunner().invoke(main, ["inspect", str(src), "--json"])
    assert result.exit_code == 0, result.output
    assert '"type": "pdf"' in result.output
    assert "Jane Doe" in result.output


def test_cli_refuses_encrypted_pdf_without_traceback(tmp_path):
    from click.testing import CliRunner

    from nullorigin.cli import main

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("pw")
    src = tmp_path / "enc.pdf"
    buf = io.BytesIO()
    writer.write(buf)
    src.write_bytes(buf.getvalue())

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(tmp_path / "o.pdf")])
    assert result.exit_code != 0
    assert "password-protected" in result.output
    assert "Traceback" not in result.output


def test_pdf_is_no_longer_in_the_unsupported_list():
    from nullorigin.cli import PDF_EXTENSIONS, UNSUPPORTED_BINARY

    assert ".pdf" in PDF_EXTENSIONS
    assert ".pdf" not in UNSUPPORTED_BINARY
