"""
PDF provenance inspection and sanitization.

A PDF carries identifying information in several distinct places:

  * The `/Info` dictionary — Title, Author, Subject, Keywords, Creator,
    Producer, CreationDate, ModDate. This is what a file-properties dialog
    shows and what most people mean by "the metadata".
  * An XMP packet in `/Root/Metadata` — the same fields again in RDF/XML,
    plus tool-specific extensions. Stripping only `/Info` leaves this intact,
    which is a common mistake.
  * Document-level `/Names` entries: embedded file attachments and JavaScript.
  * Per-page annotations, which can carry author names and timestamps.

All four are removed by rebuilding the document from its pages.

**What this does not do.** Invisible characters inside page *content streams*
are detected and reported but not removed. PDF text is drawn glyph by glyph
through a font-specific encoding — a zero-width space in a CID-keyed font is a
two-byte glyph index, not a literal U+200B — so a generic rewrite would corrupt
text rather than clean it. `inspect` reports what it finds; removing it
requires extracting the text and regenerating the PDF, which is a different
operation than sanitizing one.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

from nullorigin.engines.text.unicode_cleaner import (
    CONFUSABLE_MAP,
    INVISIBLE_UNICODE_REGEX,
    TYPOGRAPHY_MAP,
)

try:
    from pypdf import PdfReader, PdfWriter
    from pypdf.errors import FileNotDecryptedError, PdfReadError
except ImportError:  # pragma: no cover - optional dependency
    PdfReader = None
    PdfWriter = None
    FileNotDecryptedError = Exception
    PdfReadError = Exception


# pypdf logs recoverable structural quirks ("Ignoring wrong pointing object") at
# WARNING, and logging's default handler writes them to stderr — or to stdout in
# some configurations, which corrupts `inspect --json`. These are informational:
# the file still parses. Silence them and let real failures surface as
# exceptions instead.
logging.getLogger("pypdf").setLevel(logging.ERROR)


class PdfSupportMissing(RuntimeError):
    """Raised when pypdf is not installed."""


class PdfEncrypted(ValueError):
    """Raised when a PDF is password-protected and cannot be read."""


@dataclass
class PdfReport:
    """What a PDF contains, or what was removed from it."""

    pages: int = 0
    info_fields: dict[str, str] = field(default_factory=dict)
    info_fields_cleared: list[str] = field(default_factory=list)
    had_xmp: bool = False
    xmp_removed: bool = False
    embedded_files: int = 0
    javascript_actions: int = 0
    annotations: int = 0
    invisible_characters: int = 0
    invisible_detail: dict[str, int] = field(default_factory=dict)
    homoglyph_confusables: int = 0
    typography_characters: int = 0
    word_count: int = 0
    character_count: int = 0
    text_extractable: bool = True

    @property
    def found_anything(self) -> bool:
        """True when a genuine provenance indicator is present.

        Typography is excluded: an em dash is not a finding.
        """
        return bool(
            self.info_fields
            or self.had_xmp
            or self.embedded_files
            or self.javascript_actions
            or self.invisible_characters
            or self.homoglyph_confusables
        )


def _require_pypdf() -> None:
    if PdfReader is None:
        raise PdfSupportMissing(
            "PDF support requires pypdf. Install it with: pip install 'nullorigin[pdf]'"
        )


def _read(source: bytes | str | Path) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    return source


def _open(raw: bytes) -> "PdfReader":
    try:
        reader = PdfReader(io.BytesIO(raw))
    except PdfReadError as exc:
        raise ValueError(f"could not parse PDF: {exc}") from None
    if reader.is_encrypted:
        # An empty user password is common and decrypts silently; a real one
        # cannot be worked around and must be reported.
        try:
            if reader.decrypt("") == 0:
                raise PdfEncrypted(
                    "PDF is password-protected. Remove the password and run it again."
                )
        except FileNotDecryptedError:
            raise PdfEncrypted(
                "PDF is password-protected. Remove the password and run it again."
            ) from None
    return reader


def _extract_text(reader: "PdfReader") -> tuple[str, bool]:
    """Return the document text and whether extraction succeeded.

    Scanned PDFs hold images, not text, so an empty result is not an error.
    """
    chunks: list[str] = []
    ok = True
    for page in reader.pages:
        try:
            chunks.append(page.extract_text() or "")
        except Exception:
            ok = False
    return "\n".join(chunks), ok


def _count_names(reader: "PdfReader") -> tuple[int, int]:
    """Count embedded file attachments and JavaScript actions."""
    embedded = javascript = 0
    try:
        names = reader.trailer["/Root"].get("/Names")
        if names:
            names = names.get_object()
            ef = names.get("/EmbeddedFiles")
            if ef:
                kids = ef.get_object().get("/Names") or []
                embedded = len(kids) // 2
            js = names.get("/JavaScript")
            if js:
                kids = js.get_object().get("/Names") or []
                javascript = len(kids) // 2
    except Exception:
        pass
    return embedded, javascript


def inspect_pdf(source: bytes | str | Path) -> PdfReport:
    """Report provenance indicators in a PDF without modifying it."""
    _require_pypdf()
    reader = _open(_read(source))
    report = PdfReport(pages=len(reader.pages))

    if reader.metadata:
        report.info_fields = {
            str(k): str(v)[:200] for k, v in reader.metadata.items() if str(v).strip()
        }

    try:
        report.had_xmp = reader.xmp_metadata is not None
    except Exception:
        # A malformed XMP packet still counts as present.
        report.had_xmp = "/Metadata" in reader.trailer["/Root"]

    report.embedded_files, report.javascript_actions = _count_names(reader)
    report.annotations = sum(len(p.get("/Annots") or []) for p in reader.pages)

    text, ok = _extract_text(reader)
    report.text_extractable = ok
    report.character_count = len(text)
    report.word_count = len(text.split())

    invisible = INVISIBLE_UNICODE_REGEX.findall(text)
    report.invisible_characters = len(invisible)
    counts: dict[str, int] = {}
    for ch in invisible:
        counts[f"U+{ord(ch):04X}"] = counts.get(f"U+{ord(ch):04X}", 0) + 1
    report.invisible_detail = counts
    report.homoglyph_confusables = sum(1 for c in text if c in CONFUSABLE_MAP)
    report.typography_characters = sum(1 for c in text if c in TYPOGRAPHY_MAP)

    return report


def purge_pdf(
    source: bytes | str | Path,
    strip_metadata: bool = True,
    strip_attachments: bool = True,
    strip_annotations: bool = False,
) -> tuple[bytes, PdfReport]:
    """Sanitize a PDF, returning the new bytes and a report of what changed.

    The document is rebuilt page by page. That drops the XMP packet, the
    `/Names` tree (attachments and JavaScript), and the outline, while
    preserving page content, size, and order.

    `strip_annotations` is off by default because annotations include links and
    form fields, not only comments; removing them changes how the document
    behaves, not just what it discloses.
    """
    _require_pypdf()
    raw = _read(source)
    before = inspect_pdf(raw)
    reader = _open(raw)

    writer = PdfWriter()
    for page in reader.pages:
        if strip_annotations and "/Annots" in page:
            del page["/Annots"]
        writer.add_page(page)

    report = PdfReport(
        pages=len(reader.pages),
        info_fields=dict(before.info_fields),
        had_xmp=before.had_xmp,
        invisible_characters=before.invisible_characters,
        invisible_detail=dict(before.invisible_detail),
        homoglyph_confusables=before.homoglyph_confusables,
        typography_characters=before.typography_characters,
        word_count=before.word_count,
        character_count=before.character_count,
        text_extractable=before.text_extractable,
        embedded_files=before.embedded_files,
        javascript_actions=before.javascript_actions,
        annotations=before.annotations,
    )

    if strip_metadata:
        # pypdf writes its own "/Producer: pypdf" unless the info dictionary is
        # cleared explicitly. Leaving that in place would have the sanitizer
        # stamp a fresh provenance marker onto the output it just cleaned.
        report.info_fields_cleared = sorted(before.info_fields)
        try:
            writer._info = None
        except (AttributeError, TypeError):
            try:
                info = writer._info.get_object()
                for key in list(info.keys()):
                    del info[key]
            except Exception:
                pass
    elif reader.metadata:
        # Rebuilding page by page drops /Info entirely, and pypdf then supplies
        # its own Producer. Without this, strip_metadata=False would destroy the
        # original metadata and substitute a new marker — the opposite of what
        # the caller asked for.
        writer.add_metadata(dict(reader.metadata))

    # Rebuilding from pages does not carry the XMP packet across, but assert it
    # rather than assume it.
    output = io.BytesIO()
    writer.write(output)
    result = output.getvalue()

    after = inspect_pdf(result)
    report.xmp_removed = before.had_xmp and not after.had_xmp

    return result, report
