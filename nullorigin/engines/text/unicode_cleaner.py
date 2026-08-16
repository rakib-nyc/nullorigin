"""
Zero-width, bidi-control, and homoglyph sanitization.

Invisible-character watermarking is the cheapest provenance channel there is:
a run of U+200B/U+200C encodes bits directly in the text. Homoglyph
substitution (Cyrillic 'а' for Latin 'a') is the same trick in a form that
survives naive whitespace normalization.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import re
import unicodedata
from dataclasses import dataclass

# Zero-width, bidi overrides, invisible operators, interlinear annotation,
# variation selectors, and the Tags block (U+E0000-U+E007F) which has been used
# to smuggle full ASCII payloads into otherwise clean-looking text.
INVISIBLE_UNICODE_REGEX = re.compile(
    "["
    "­"              # soft hyphen
    "᠎"              # Mongolian vowel separator
    "​-‏"       # ZWSP, ZWNJ, ZWJ, LRM, RLM
    "‪-‮"       # bidi embedding/override
    "⁠-⁤"       # word joiner, invisible operators
    "⁦-⁯"       # bidi isolates, deprecated format chars
    "﻿"              # BOM / zero-width no-break space
    "￹-￻"       # interlinear annotation
    "︀-️"       # variation selectors
    "\U000e0000-\U000e007f"  # Tags block
    "\U000e0100-\U000e01ef"  # variation selectors supplement
    "]"
)

# Confusables that render as ASCII but carry a different codepoint. Restricted
# to unambiguous cases: folding these cannot change the visible text.
# Tier 1 - CONFUSABLES. Characters from another script that render as ASCII.
# There is no legitimate reason for a Cyrillic small o to appear mid-word in
# English text, so folding these is safe and is what defeats homoglyph
# substitution.
CONFUSABLE_MAP = {
    # Cyrillic -> Latin
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M",
    "\u041d": "H", "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T",
    "\u0425": "X", "\u0430": "a", "\u0432": "b", "\u0435": "e", "\u043a": "k",
    "\u043c": "m", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0443": "y",
    "\u0445": "x", "\u0455": "s", "\u0456": "i", "\u0458": "j",
    # Greek -> Latin
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
    "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X", "\u03bf": "o",
    # Fullwidth and mathematical look-alikes
    "\uff0d": "-", "\u2212": "-", "\u2044": "/",
    # Exotic spaces that are not ordinary typography
    "\u2000": " ", "\u2001": " ", "\u2002": " ", "\u2003": " ", "\u2004": " ",
    "\u2005": " ", "\u2006": " ", "\u2007": " ", "\u2008": " ", "\u2009": " ",
    "\u200a": " ", "\u202f": " ", "\u205f": " ", "\u3000": " ",
}

# Tier 2 - TYPOGRAPHY. Correct, intentional punctuation that word processors and
# typesetters produce automatically.
#
# These are NOT watermarks. An em dash is not evidence of anything, and folding
# curly quotes to straight ones degrades a document rather than sanitizing it.
# Kept separate and OFF by default; enable only when you specifically want
# ASCII-flattened output.
TYPOGRAPHY_MAP = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
    "\u2026": "...", "\u00a0": " ",
}

# Union of both tiers, retained for backwards compatibility.
HOMOGLYPH_MAP = {**CONFUSABLE_MAP, **TYPOGRAPHY_MAP}

_CONFUSABLE_REGEX = re.compile("[" + re.escape("".join(CONFUSABLE_MAP)) + "]")
_TYPOGRAPHY_REGEX = re.compile("[" + re.escape("".join(TYPOGRAPHY_MAP)) + "]")


@dataclass
class CleanReport:
    """What the cleaner actually removed, for telemetry and benchmarking."""

    invisible_removed: int = 0
    homoglyphs_folded: int = 0
    typography_flattened: int = 0

    @property
    def total(self) -> int:
        return self.invisible_removed + self.homoglyphs_folded + self.typography_flattened


def clean_unicode_artifacts(
    text: str,
    fold_homoglyphs: bool = True,
    flatten_typography: bool = False,
    normalize: bool = True,
) -> tuple[str, CleanReport]:
    """Strip invisible characters and optionally fold look-alike characters.

    `fold_homoglyphs` handles cross-script confusables (Cyrillic/Greek rendering
    as ASCII) — these have no legitimate use in English text and are a real
    substitution channel.

    `flatten_typography` is separate and off by default. Em dashes, curly
    quotes, and ellipses are ordinary word-processor output, not provenance
    markers; flattening them degrades a document without sanitizing anything.
    Enable it only when you explicitly want ASCII output.

    Returns the cleaned text plus a report of what changed.
    """
    report = CleanReport()
    if not text:
        return "", report

    cleaned, count = INVISIBLE_UNICODE_REGEX.subn("", text)
    report.invisible_removed = count

    if fold_homoglyphs:
        def _fold(match: "re.Match[str]") -> str:
            report.homoglyphs_folded += 1
            return CONFUSABLE_MAP[match.group(0)]

        cleaned = _CONFUSABLE_REGEX.sub(_fold, cleaned)

    if flatten_typography:
        def _flatten(match: "re.Match[str]") -> str:
            report.typography_flattened += 1
            return TYPOGRAPHY_MAP[match.group(0)]

        cleaned = _TYPOGRAPHY_REGEX.sub(_flatten, cleaned)

    if normalize:
        cleaned = unicodedata.normalize("NFKC", cleaned)

    return cleaned, report


def purge_invisible_tokens(text: str) -> str:
    """Convenience wrapper returning only the cleaned text.

    Retained as the stable public entrypoint used by the CLI and directive.
    """
    cleaned, _ = clean_unicode_artifacts(text)
    return cleaned


def count_invisible_tokens(text: str) -> int:
    """Number of invisible codepoints present, without modifying the text."""
    if not text:
        return 0
    return len(INVISIBLE_UNICODE_REGEX.findall(text))
