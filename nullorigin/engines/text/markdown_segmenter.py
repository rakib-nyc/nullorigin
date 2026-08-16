"""
Markdown segmentation, used to keep code out of the rewriter.

Assistant responses routinely mix prose and code in one string. Handing that
whole string to a paraphrasing model rewrites the code along with the prose,
which produces something that no longer runs. The z-score still drops, so
nothing in the pipeline notices.

This module splits a response into prose and protected spans so the two can be
treated differently:

  * **prose** — unicode-cleaned, then optionally rewritten
  * **fenced code** and **inline code** — unicode- and bidi-cleaned only, never
    normalized, never rewritten

The parser follows CommonMark closely enough for the cases that matter: fences
of three or more backticks or tildes, up to three leading spaces of
indentation, closing fences at least as long as the opening one, info strings,
and inline spans delimited by matched backtick runs. An unclosed fence is
treated as running to the end of the input, which fails safe: the tail is
protected rather than rewritten.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import re
from dataclasses import dataclass

PROSE = "prose"
FENCED_CODE = "fenced_code"
INLINE_CODE = "inline_code"

# Opening or closing fence: up to 3 spaces, then a run of >=3 backticks/tildes.
_FENCE = re.compile(r"^(?P<indent> {0,3})(?P<marker>`{3,}|~{3,})(?P<info>[^\n]*)$")

# A run of backticks, the delimiter for inline code spans.
_BACKTICK_RUN = re.compile(r"`+")


@dataclass(frozen=True)
class Segment:
    """A contiguous run of one kind of content."""

    kind: str
    text: str

    @property
    def is_protected(self) -> bool:
        """True when this segment must not be rewritten or normalized."""
        return self.kind != PROSE


def _split_inline_code(text: str) -> list[Segment]:
    """Split prose into alternating prose and inline-code spans.

    Inline spans are delimited by equal-length backtick runs, so ``a`b`` closes
    on the matching double run rather than the first single one.
    """
    segments: list[Segment] = []
    position = 0

    while True:
        opener = _BACKTICK_RUN.search(text, position)
        if opener is None:
            break

        run = opener.group(0)
        closer = None
        search_from = opener.end()
        while True:
            candidate = _BACKTICK_RUN.search(text, search_from)
            if candidate is None:
                break
            if candidate.group(0) == run:
                closer = candidate
                break
            search_from = candidate.end()

        if closer is None:
            # Unmatched backtick run: not a code span, keep scanning past it.
            position = opener.end()
            continue

        if opener.start() > position:
            segments.append(Segment(PROSE, text[position:opener.start()]))
        segments.append(Segment(INLINE_CODE, text[opener.start():closer.end()]))
        position = closer.end()

    if position < len(text):
        segments.append(Segment(PROSE, text[position:]))
    return segments


def segment_markdown(text: str, protect_inline: bool = True) -> list[Segment]:
    """Split `text` into prose and protected code segments.

    Reassembling `"".join(s.text for s in segments)` reproduces the input
    exactly, so the caller can transform segments independently and rejoin
    without losing whitespace or fence markers.
    """
    if not text:
        return []

    segments: list[Segment] = []
    lines = text.splitlines(keepends=True)
    buffer: list[str] = []
    fence_marker: str | None = None
    index = 0

    def flush_prose() -> None:
        if not buffer:
            return
        chunk = "".join(buffer)
        buffer.clear()
        if protect_inline:
            segments.extend(_split_inline_code(chunk))
        else:
            segments.append(Segment(PROSE, chunk))

    while index < len(lines):
        line = lines[index]
        stripped = line.rstrip("\n").rstrip("\r")

        if fence_marker is None:
            match = _FENCE.match(stripped)
            if match:
                flush_prose()
                fence_marker = match.group("marker")
                code_lines = [line]
                index += 1
                # Consume until a closing fence of the same character and at
                # least the same length, or end of input.
                while index < len(lines):
                    candidate = lines[index]
                    close = _FENCE.match(candidate.rstrip("\n").rstrip("\r"))
                    code_lines.append(candidate)
                    index += 1
                    if (
                        close
                        and close.group("marker")[0] == fence_marker[0]
                        and len(close.group("marker")) >= len(fence_marker)
                        and not close.group("info").strip()
                    ):
                        break
                segments.append(Segment(FENCED_CODE, "".join(code_lines)))
                fence_marker = None
                continue

        buffer.append(line)
        index += 1

    flush_prose()
    return [s for s in segments if s.text]


def has_protected_content(text: str) -> bool:
    """True when `text` contains any code that must be shielded."""
    return any(s.is_protected for s in segment_markdown(text))


def open_fence_marker(text: str) -> str | None:
    """Return the marker of a fence left open at the end of `text`, if any.

    Used by the streaming path, where a fence may open in one delta and close
    several deltas later. While a fence is open the rewriter must not touch
    anything.
    """
    marker: str | None = None
    for raw in text.splitlines():
        stripped = raw.rstrip("\r")
        match = _FENCE.match(stripped)
        if not match:
            continue
        candidate = match.group("marker")
        if marker is None:
            marker = candidate
        elif candidate[0] == marker[0] and len(candidate) >= len(marker) and not match.group(
            "info"
        ).strip():
            marker = None
    return marker


class FenceTracker:
    """Tracks whether a stream is currently inside a fenced code block.

    A fence opens in one delta and closes several deltas later, so the decision
    of how to treat a delta cannot be made from that delta alone. Text is
    consumed incrementally; only complete lines change the state, and a partial
    trailing line is carried until its newline arrives.
    """

    def __init__(self) -> None:
        self._partial = ""
        self._marker: str | None = None

    @property
    def inside_fence(self) -> bool:
        return self._marker is not None

    def feed(self, text: str) -> bool:
        """Consume `text`; return True if a fence is open after consuming it."""
        self._partial += text
        while "\n" in self._partial:
            line, self._partial = self._partial.split("\n", 1)
            self._consume_line(line)
        return self.inside_fence

    def split(self, text: str) -> list[tuple[bool, str]]:
        """Consume `text`, returning (inside_fence, chunk) runs in order.

        A single delta can straddle a fence boundary — `x = 1\n``` \n\nprose`
        is code, then a closing marker, then prose. Returning one flag for the
        whole delta would apply the wrong cleaner to part of it, which is how
        NFKC reached a string literal despite fence tracking being in place.
        Attribution is therefore per line.

        The fence marker lines themselves count as part of the block, so the
        opening and closing backticks are never normalized either.
        """
        runs: list[tuple[bool, str]] = []
        position = 0

        while True:
            newline = text.find("\n", position)
            if newline == -1:
                break
            line = self._partial + text[position:newline]
            self._partial = ""
            was_inside = self.inside_fence
            self._consume_line(line)
            # A line belongs to the block if we were already inside it, or if
            # this line is the one that opened it.
            runs.append((was_inside or self.inside_fence, text[position:newline + 1]))
            position = newline + 1

        if position < len(text):
            self._partial += text[position:]
            runs.append((self.inside_fence, text[position:]))

        # Merge adjacent runs sharing a flag, so callers see whole spans.
        merged: list[tuple[bool, str]] = []
        for inside, chunk in runs:
            if merged and merged[-1][0] == inside:
                merged[-1] = (inside, merged[-1][1] + chunk)
            else:
                merged.append((inside, chunk))
        return merged

    def _consume_line(self, line: str) -> None:
        match = _FENCE.match(line.rstrip("\r"))
        if not match:
            return
        candidate = match.group("marker")
        if self._marker is None:
            self._marker = candidate
        elif (
            candidate[0] == self._marker[0]
            and len(candidate) >= len(self._marker)
            and not match.group("info").strip()
        ):
            self._marker = None
