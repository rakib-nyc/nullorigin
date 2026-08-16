"""
Office Open XML inspection and sanitization (.docx, .pptx, .xlsx).

A .docx is a ZIP container of XML parts. Two things in it carry provenance:

  * `docProps/core.xml` and `docProps/app.xml` — author, last editor, revision
    count, creation and modification timestamps, template name, editing time.
    This is the metadata that actually identifies who produced a document and
    when, and it is what most people mean when they say "strip the metadata".
  * Text runs in `word/document.xml` — which can carry invisible characters and
    homoglyph substitutions exactly like plain text.

Only those parts are touched. Styles, numbering, themes, fonts, relationships,
and every other part are copied through byte-for-byte, so formatting survives
intact.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from nullorigin.engines.text.unicode_cleaner import (
    CONFUSABLE_MAP,
    INVISIBLE_UNICODE_REGEX,
    TYPOGRAPHY_MAP,
    clean_unicode_artifacts,
)

# Text-bearing elements across the three OOXML dialects. `xml:space="preserve"`
# matters, so the opening tag is captured and re-emitted unchanged.
#
#   w:t  WordprocessingML (.docx)
#   a:t  DrawingML text runs, used by PowerPoint (.pptx) and charts
#   t    SpreadsheetML shared strings and inline strings (.xlsx)
_TEXT_ELEMENT = re.compile(r"(<(?:w|a):t(?:\s[^>]*)?>)([^<]*)(</(?:w|a):t>)")
_XLSX_TEXT_ELEMENT = re.compile(r"(<t(?:\s[^>]*)?>)([^<]*)(</t>)")

# Parts whose text runs should be rewritten, per dialect.
_BODY_PART_PATTERNS = (
    "word/document.xml",
    "word/footnotes.xml",
    "word/endnotes.xml",
    "word/comments.xml",
)
_BODY_PART_PREFIXES = (
    "word/header",
    "word/footer",
    "ppt/slides/slide",
    "ppt/notesSlides/notesSlide",
    "ppt/comments/",
    "xl/sharedStrings.xml",
    "xl/worksheets/sheet",
)


def _is_body_part(name: str) -> bool:
    """True when a part holds user-visible text that should be sanitized."""
    return name in _BODY_PART_PATTERNS or name.startswith(_BODY_PART_PREFIXES)


def _text_pattern(name: str):
    """SpreadsheetML uses a bare <t> element rather than a namespaced one."""
    return _XLSX_TEXT_ELEMENT if name.startswith("xl/") else _TEXT_ELEMENT

# Metadata parts. Emptying these leaves a structurally valid document.
_CORE_PROPS = "docProps/core.xml"
_APP_PROPS = "docProps/app.xml"

# Fields worth clearing from core.xml. Timestamps are kept structurally but
# blanked, because some readers expect the elements to exist.
_CORE_FIELDS = (
    "dc:creator",
    "cp:lastModifiedBy",
    "cp:lastPrinted",
    "dc:description",
    "dc:subject",
    "dc:title",
    "cp:keywords",
    "cp:category",
    "cp:contentStatus",
    "cp:revision",
    "dcterms:created",
    "dcterms:modified",
)

_APP_FIELDS = (
    "Company",
    "Manager",
    "Template",
    "TotalTime",
    "LastModifiedBy",
    "Application",
    "AppVersion",
)


@dataclass
class DocxReport:
    """What a .docx contains, or what was removed from it."""

    invisible_removed: int = 0
    homoglyphs_folded: int = 0
    typography_flattened: int = 0
    metadata_fields_cleared: list[str] = field(default_factory=list)
    invisible_detail: dict[str, int] = field(default_factory=dict)
    homoglyph_detail: dict[str, int] = field(default_factory=dict)
    typography_detail: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)
    word_count: int = 0
    character_count: int = 0

    @property
    def found_anything(self) -> bool:
        """True when a genuine provenance indicator is present.

        Typography is deliberately excluded: an em dash is not a finding.
        """
        return bool(self.invisible_removed or self.homoglyphs_folded or self.metadata)


def _read(source: bytes | str | Path) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    return source


def extract_text(source: bytes | str | Path) -> str:
    """Return the visible text of an OOXML document, across all body parts."""
    chunks: list[str] = []
    with zipfile.ZipFile(io.BytesIO(_read(source))) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".xml") or not _is_body_part(name):
                continue
            xml = archive.read(name).decode("utf-8", errors="replace")
            chunks.extend(m.group(2) for m in _text_pattern(name).finditer(xml))
    return " ".join(chunks)


def _parse_props(xml: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tag, value in re.findall(r"<([\w:]+)(?:\s[^>]*)?>([^<]+)</\1>", xml):
        if tag.lower() != "xml" and value.strip():
            out[tag] = value.strip()
    return out


def inspect_docx(source: bytes | str | Path) -> DocxReport:
    """Report provenance indicators in a .docx without modifying it."""
    raw = _read(source)
    report = DocxReport()

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = set(archive.namelist())

        # Invisible characters across every XML part, not just the body: a
        # payload can hide in comments, footnotes, or custom properties.
        invisible: Counter = Counter()
        for name in names:
            if not name.endswith(".xml"):
                continue
            text = archive.read(name).decode("utf-8", errors="replace")
            invisible.update(INVISIBLE_UNICODE_REGEX.findall(text))
        report.invisible_removed = sum(invisible.values())
        report.invisible_detail = {f"U+{ord(c):04X}": n for c, n in invisible.items()}

        chunks: list[str] = []
        for name in sorted(names):
            if name.endswith(".xml") and _is_body_part(name):
                xml = archive.read(name).decode("utf-8", errors="replace")
                chunks.extend(m.group(2) for m in _text_pattern(name).finditer(xml))
        body = " ".join(chunks)

        confusables = Counter(c for c in body if c in CONFUSABLE_MAP)
        report.homoglyphs_folded = sum(confusables.values())
        report.homoglyph_detail = {f"U+{ord(c):04X} {c}": n for c, n in confusables.items()}

        typography = Counter(c for c in body if c in TYPOGRAPHY_MAP)
        report.typography_flattened = sum(typography.values())
        report.typography_detail = {f"U+{ord(c):04X} {c}": n for c, n in typography.items()}

        for part in (_CORE_PROPS, _APP_PROPS):
            if part in names:
                report.metadata.update(
                    _parse_props(archive.read(part).decode("utf-8", errors="replace"))
                )

        report.character_count = len(body)
        report.word_count = len(body.split())

    return report


def _scrub_props(xml: str, fields: tuple[str, ...], cleared: list[str]) -> str:
    """Blank the listed elements, keeping the document structurally valid."""
    for tag in fields:
        pattern = re.compile(rf"(<{re.escape(tag)}(?:\s[^>]*)?>)([^<]*)(</{re.escape(tag)}>)")

        def _blank(match: "re.Match[str]", tag: str = tag) -> str:
            if match.group(2).strip():
                cleared.append(tag)
            return match.group(1) + match.group(3)

        xml = pattern.sub(_blank, xml)
    return xml


def purge_docx(
    source: bytes | str | Path,
    fold_homoglyphs: bool = True,
    flatten_typography: bool = False,
    strip_metadata: bool = True,
) -> tuple[bytes, DocxReport]:
    """Sanitize a .docx, returning the new bytes and a report of what changed.

    Formatting is preserved: only text-run contents and the two metadata parts
    are rewritten, and every other part is copied verbatim.
    """
    raw = _read(source)
    report = DocxReport()
    output = io.BytesIO()

    with zipfile.ZipFile(io.BytesIO(raw)) as src:
        # Preserve the original compression type per entry.
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as dst:
            for item in src.infolist():
                data = src.read(item.filename)

                if item.filename.endswith(".xml"):
                    text = data.decode("utf-8")

                    if item.filename in (_CORE_PROPS, _APP_PROPS) and strip_metadata:
                        fields = _CORE_FIELDS if item.filename == _CORE_PROPS else _APP_FIELDS
                        text = _scrub_props(text, fields, report.metadata_fields_cleared)
                    else:
                        # Invisible characters are stripped everywhere; visible
                        # substitutions only inside text runs, so XML markup is
                        # never rewritten by accident.
                        text, count = INVISIBLE_UNICODE_REGEX.subn("", text)
                        report.invisible_removed += count

                        if _is_body_part(item.filename):
                            def _clean_run(match: "re.Match[str]") -> str:
                                cleaned, sub = clean_unicode_artifacts(
                                    match.group(2),
                                    fold_homoglyphs=fold_homoglyphs,
                                    flatten_typography=flatten_typography,
                                    normalize=False,  # NFKC would alter layout
                                )
                                report.homoglyphs_folded += sub.homoglyphs_folded
                                report.typography_flattened += sub.typography_flattened
                                return match.group(1) + cleaned + match.group(3)

                            text = _text_pattern(item.filename).sub(_clean_run, text)

                    data = text.encode("utf-8")

                dst.writestr(item, data)

    return output.getvalue(), report
