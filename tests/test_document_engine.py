"""
Office Open XML (.docx) sanitization tests.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io
import zipfile

import pytest

from nullorigin.engines.document import extract_text, inspect_docx, purge_docx
from nullorigin.engines.text.unicode_cleaner import CONFUSABLE_MAP, TYPOGRAPHY_MAP

ZWSP = "​"


def _build_docx(body_runs, creator="Jane Doe", last_modified_by="John Smith") -> bytes:
    """Minimal but structurally valid .docx."""
    runs = "".join(f"<w:r><w:t xml:space=\"preserve\">{t}</w:t></w:r>" for t in body_runs)
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p>{runs}</w:p></w:body></w:document>"
    )
    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"'
        ' xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/">'
        f"<dc:creator>{creator}</dc:creator>"
        f"<cp:lastModifiedBy>{last_modified_by}</cp:lastModifiedBy>"
        "<cp:revision>7</cp:revision>"
        "<dcterms:created>2026-01-01T00:00:00Z</dcterms:created>"
        "<dcterms:modified>2026-01-02T00:00:00Z</dcterms:modified>"
        "</cp:coreProperties>"
    )
    app = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        "<Template>Normal.dotm</Template><Company>Acme Corp</Company>"
        "<Application>Microsoft Office Word</Application><AppVersion>16.0000</AppVersion>"
        "<Pages>1</Pages><Words>42</Words>"
        "</Properties>"
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        z.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships/>')
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", styles)
        z.writestr("docProps/core.xml", core)
        z.writestr("docProps/app.xml", app)
    return buf.getvalue()


@pytest.fixture
def clean_docx() -> bytes:
    """A document with no provenance indicators in its body."""
    return _build_docx(["This is an ordinary sentence. "])


@pytest.fixture
def dirty_docx() -> bytes:
    """A document carrying invisible characters and Cyrillic confusables."""
    return _build_docx(
        [f"Hidden{ZWSP}payload here. ", "Сyrillic о and typography — dash’s. "]
    )


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def test_inspect_finds_invisible_characters(dirty_docx):
    report = inspect_docx(dirty_docx)
    assert report.invisible_removed == 1
    assert "U+200B" in report.invisible_detail


def test_inspect_finds_confusables(dirty_docx):
    report = inspect_docx(dirty_docx)
    assert report.homoglyphs_folded == 2  # Cyrillic C and o


def test_inspect_separates_typography_from_confusables(dirty_docx):
    """An em dash is typography, not a provenance indicator."""
    report = inspect_docx(dirty_docx)
    assert report.typography_flattened == 2  # em dash + curly apostrophe
    assert report.homoglyphs_folded == 2


def test_inspect_reports_metadata(dirty_docx):
    report = inspect_docx(dirty_docx)
    assert report.metadata["dc:creator"] == "Jane Doe"
    assert report.metadata["cp:lastModifiedBy"] == "John Smith"
    assert report.metadata["Company"] == "Acme Corp"


def test_found_anything_ignores_typography():
    """An em dash alone is not a finding; metadata is."""
    from nullorigin.engines.document import DocxReport

    # Typography only — nothing to report.
    assert DocxReport(typography_flattened=12).found_anything is False

    # Each genuine indicator counts.
    assert DocxReport(invisible_removed=1).found_anything is True
    assert DocxReport(homoglyphs_folded=1).found_anything is True
    assert DocxReport(metadata={"dc:creator": "Jane"}).found_anything is True


def test_typography_alone_is_not_reported_as_a_watermark():
    """A real document full of Word autocorrect must not read as watermarked."""
    doc = _build_docx(["Ordinary prose — with an em dash and a curly ’quote’."])
    report = inspect_docx(doc)
    assert report.typography_flattened > 0
    assert report.invisible_removed == 0
    assert report.homoglyphs_folded == 0


def test_inspect_accepts_a_path(tmp_path, dirty_docx):
    path = tmp_path / "in.docx"
    path.write_bytes(dirty_docx)
    assert inspect_docx(str(path)).invisible_removed == 1


# ---------------------------------------------------------------------------
# Purging
# ---------------------------------------------------------------------------

def test_purge_produces_a_valid_docx(dirty_docx):
    clean, _ = purge_docx(dirty_docx)
    with zipfile.ZipFile(io.BytesIO(clean)) as z:
        assert z.testzip() is None
        assert "word/document.xml" in z.namelist()


def test_purge_removes_invisible_characters(dirty_docx):
    clean, report = purge_docx(dirty_docx)
    assert report.invisible_removed >= 1
    assert inspect_docx(clean).invisible_removed == 0
    assert ZWSP not in extract_text(clean)


def test_purge_folds_confusables(dirty_docx):
    clean, report = purge_docx(dirty_docx, fold_homoglyphs=True)
    assert report.homoglyphs_folded == 2
    body = extract_text(clean)
    assert "Cyrillic o" in body
    assert not any(c in CONFUSABLE_MAP for c in body)


def test_purge_preserves_typography_by_default(dirty_docx):
    """Flattening em dashes degrades a document; it must be opt-in."""
    clean, report = purge_docx(dirty_docx)
    assert report.typography_flattened == 0
    body = extract_text(clean)
    assert "—" in body
    assert "’" in body


def test_purge_flattens_typography_when_asked(dirty_docx):
    clean, report = purge_docx(dirty_docx, flatten_typography=True)
    assert report.typography_flattened == 2
    body = extract_text(clean)
    assert not any(c in TYPOGRAPHY_MAP for c in body)


def test_purge_clears_metadata(dirty_docx):
    clean, report = purge_docx(dirty_docx, strip_metadata=True)
    after = inspect_docx(clean)
    assert "dc:creator" in report.metadata_fields_cleared
    assert "cp:lastModifiedBy" in report.metadata_fields_cleared
    assert "dc:creator" not in after.metadata
    assert "cp:lastModifiedBy" not in after.metadata
    assert "Company" not in after.metadata


def test_purge_can_keep_metadata(dirty_docx):
    clean, report = purge_docx(dirty_docx, strip_metadata=False)
    assert report.metadata_fields_cleared == []
    assert inspect_docx(clean).metadata["dc:creator"] == "Jane Doe"


def test_purge_preserves_body_text_when_nothing_to_remove(clean_docx):
    before = extract_text(clean_docx)
    clean, report = purge_docx(clean_docx)
    assert extract_text(clean) == before
    assert report.invisible_removed == 0
    assert report.homoglyphs_folded == 0


def test_purge_preserves_unrelated_parts(dirty_docx):
    """Styles, themes, and relationships must survive byte-for-byte."""
    clean, _ = purge_docx(dirty_docx)
    with zipfile.ZipFile(io.BytesIO(dirty_docx)) as a, zipfile.ZipFile(io.BytesIO(clean)) as b:
        assert set(a.namelist()) == set(b.namelist())
        assert a.read("word/styles.xml") == b.read("word/styles.xml")
        assert a.read("_rels/.rels") == b.read("_rels/.rels")


def test_purge_preserves_xml_space_attribute(dirty_docx):
    """Dropping xml:space="preserve" would collapse intentional whitespace."""
    clean, _ = purge_docx(dirty_docx)
    with zipfile.ZipFile(io.BytesIO(clean)) as z:
        doc = z.read("word/document.xml").decode("utf-8")
    assert 'xml:space="preserve"' in doc


def test_purge_does_not_rewrite_xml_markup():
    """Folding must apply to run text only, never to tag names or attributes."""
    doc = _build_docx(["plain text"])
    clean, _ = purge_docx(doc, fold_homoglyphs=True, flatten_typography=True)
    with zipfile.ZipFile(io.BytesIO(clean)) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    assert "<w:document" in xml and "<w:body>" in xml and "</w:document>" in xml


def test_purge_is_idempotent(dirty_docx):
    once, _ = purge_docx(dirty_docx)
    twice, report = purge_docx(once)
    assert report.invisible_removed == 0
    assert report.homoglyphs_folded == 0
    assert extract_text(twice) == extract_text(once)


def test_purge_accepts_a_path(tmp_path, dirty_docx):
    path = tmp_path / "in.docx"
    path.write_bytes(dirty_docx)
    clean, report = purge_docx(str(path))
    assert report.invisible_removed >= 1
    assert zipfile.ZipFile(io.BytesIO(clean)).testzip() is None


# ---------------------------------------------------------------------------
# CLI guards
# ---------------------------------------------------------------------------

def test_cli_refuses_unsupported_binary_formats(tmp_path):
    """Legacy OLE2 Office read as UTF-8 text would be destroyed; refuse it."""
    from click.testing import CliRunner

    from nullorigin.cli import main

    legacy = tmp_path / "doc.doc"
    legacy.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    result = CliRunner().invoke(main, ["purge", str(legacy), "-o", str(tmp_path / "o.doc")])
    assert result.exit_code != 0
    assert "not supported" in result.output
    assert "re-save as .docx" in result.output


def test_cli_refuses_binary_files(tmp_path):
    """A NUL byte means binary, not text in an unusual encoding."""
    from click.testing import CliRunner

    from nullorigin.cli import main

    blob = tmp_path / "mystery.bin"
    blob.write_bytes(b"\x00\x91\xfe\xff not utf-8")
    result = CliRunner().invoke(main, ["purge", str(blob), "-o", str(tmp_path / "o.bin")])
    assert result.exit_code != 0
    assert "binary" in result.output.lower()


def test_cli_purges_a_docx(tmp_path, dirty_docx):
    from click.testing import CliRunner

    from nullorigin.cli import main

    src = tmp_path / "in.docx"
    dst = tmp_path / "out.docx"
    src.write_bytes(dirty_docx)

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(dst), "--verify"])
    assert result.exit_code == 0, result.output
    assert dst.exists()
    assert inspect_docx(dst).invisible_removed == 0
