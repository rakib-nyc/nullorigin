"""
Request/response interception and stream buffering.

The SSE path is the delicate one: the network hands us arbitrary byte chunks
that routinely split a single `data:` line in half. Anything that parses those
chunks directly will corrupt JSON, so we reassemble complete SSE frames
(terminated by a blank line) before touching their contents.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import json
from collections.abc import AsyncGenerator
from typing import Any

from nullorigin.config import Settings
from nullorigin.engines.code import purge_code
from nullorigin.engines.text.markdown_segmenter import (
    FenceTracker,
    segment_markdown,
)
from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
from nullorigin.engines.text.unicode_cleaner import clean_unicode_artifacts
from nullorigin.proxy.telemetry import SanitizationStats, Telemetry

# Longest possible UTF-8 encoding of a single codepoint.
_MAX_UTF8_SEQUENCE = 4
# Cap on unterminated SSE data held in memory (1 MiB). A well-behaved stream
# never approaches this; a misbehaving one gets passed through instead of
# consuming the process.
_MAX_SSE_BUFFER = 1024 * 1024

# ---------------------------------------------------------------------------
# Non-streaming JSON payloads
# ---------------------------------------------------------------------------

def _clean_protected(text: str, settings: Settings, stats: SanitizationStats) -> str:
    """Sanitize a code segment without normalizing or rewriting it.

    Invisible and bidi characters are removed because they are dangerous in
    code. NFKC is not applied — it rewrites string literal values — and
    confusables are reported rather than folded, because folding merges
    identifiers the compiler treats as distinct.
    """
    if not settings.text.clean_unicode:
        return text
    cleaned, report = purge_code(text, fold_homoglyphs=False)
    stats.invisible_chars_removed += report.invisible_characters + report.bidi_controls
    stats.code_segments_protected += 1
    return cleaned


async def _sanitize_prose(
    text: str, settings: Settings, neutralizer: StatisticalTextNeutralizer, stats: SanitizationStats
) -> str:
    """Unicode-clean and optionally rewrite one run of prose."""
    if settings.text.clean_unicode:
        text, report = clean_unicode_artifacts(text, fold_homoglyphs=settings.text.fold_homoglyphs)
        stats.invisible_chars_removed += report.invisible_removed
        stats.homoglyphs_folded += report.homoglyphs_folded

    if neutralizer.enabled and text.strip():
        # Preserve the surrounding whitespace. Models strip it, and losing the
        # blank line before a fence collapses "prose\n\n```python" onto one
        # line, which stops it rendering as a code block at all.
        core = text.strip()
        lead = text[: len(text) - len(text.lstrip())]
        trail = text[len(text.rstrip()):]
        result = await neutralizer.neutralize(core)
        if result.ok:
            stats.paraphrased_blocks += 1
            text = lead + result.text.strip() + trail
        else:
            stats.paraphrase_failures += 1

    return text


async def _sanitize_text(
    text: str, settings: Settings, neutralizer: StatisticalTextNeutralizer, stats: SanitizationStats
) -> str:
    """Sanitize one assistant message, keeping code out of the rewriter.

    Assistant replies mix prose and code. Handing the whole string to a
    rewriting model rewrites the code too, producing something that no longer
    runs — and the z-score still drops, so nothing downstream notices. Prose
    and code are therefore separated and treated differently.
    """
    if not isinstance(text, str) or not text:
        return text

    stats.text_blocks += 1

    if not settings.text.protect_code_blocks:
        return await _sanitize_prose(text, settings, neutralizer, stats)

    parts = []
    for segment in segment_markdown(text, protect_inline=settings.text.protect_inline_code):
        if segment.is_protected:
            parts.append(_clean_protected(segment.text, settings, stats))
        else:
            parts.append(await _sanitize_prose(segment.text, settings, neutralizer, stats))
    return "".join(parts)


async def sanitize_json_response(
    data: Any,
    settings: Settings,
    neutralizer: StatisticalTextNeutralizer,
) -> tuple[Any, SanitizationStats]:
    """Sanitize assistant text in an OpenAI-, Anthropic-, or Gemini-shaped response.

    Returns the mutated payload and the accounting for it. Unknown shapes are
    returned untouched rather than guessed at, so the proxy stays transparent.
    """
    stats = SanitizationStats()
    if not isinstance(data, dict):
        return data, stats

    # OpenAI: {"choices": [{"message": {"content": ...}}]}
    if isinstance(data.get("choices"), list):
        for choice in data["choices"]:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                message["content"] = await _sanitize_text(
                    message["content"], settings, neutralizer, stats
                )
            # Legacy /v1/completions shape
            elif isinstance(choice.get("text"), str):
                choice["text"] = await _sanitize_text(choice["text"], settings, neutralizer, stats)

    # Anthropic: {"content": [{"type": "text", "text": ...}]}
    elif isinstance(data.get("content"), list):
        for block in data["content"]:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(
                block.get("text"), str
            ):
                block["text"] = await _sanitize_text(block["text"], settings, neutralizer, stats)

    # Gemini: {"candidates": [{"content": {"parts": [{"text": ...}]}}]}
    elif isinstance(data.get("candidates"), list):
        for candidate in data["candidates"]:
            if not isinstance(candidate, dict):
                continue
            content = candidate.get("content")
            if isinstance(content, dict) and isinstance(content.get("parts"), list):
                for part in content["parts"]:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"] = await _sanitize_text(
                            part["text"], settings, neutralizer, stats
                        )

    return data, stats


# ---------------------------------------------------------------------------
# SSE frame parsing
# ---------------------------------------------------------------------------

class SSEFrame:
    """One SSE event: its ordered raw field lines plus the parsed data payload."""

    __slots__ = ("lines", "data_indices")

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.data_indices: list[int] = []

    def add(self, line: str) -> None:
        if line.startswith("data:"):
            self.data_indices.append(len(self.lines))
        self.lines.append(line)

    def data_payload(self) -> str:
        """Concatenate data: lines per the SSE spec (joined with newlines)."""
        return "\n".join(self.lines[i][5:].lstrip(" ") for i in self.data_indices)

    def replace_data(self, payload: str) -> None:
        """Replace the data payload, collapsing to a single data: line."""
        if not self.data_indices:
            return
        first = self.data_indices[0]
        new_lines = [
            line for i, line in enumerate(self.lines) if i not in set(self.data_indices[1:])
        ]
        # Recompute the index of the first data line in the filtered list.
        offset = sum(1 for i in self.data_indices[1:] if i < first)
        new_lines[first - offset] = "data: " + payload.replace("\n", "\ndata: ")
        self.lines = new_lines
        self.data_indices = [first - offset]

    def encode(self) -> bytes:
        return ("\n".join(self.lines) + "\n\n").encode("utf-8")


def _iter_frames(buffer: str) -> tuple[list[SSEFrame], str]:
    """Split a buffer into complete frames, returning the unconsumed remainder."""
    frames: list[SSEFrame] = []
    # SSE frames are separated by a blank line; tolerate CRLF.
    normalized = buffer.replace("\r\n", "\n").replace("\r", "\n")
    while True:
        idx = normalized.find("\n\n")
        if idx == -1:
            break
        raw, normalized = normalized[:idx], normalized[idx + 2:]
        frame = SSEFrame()
        for line in raw.split("\n"):
            if line:
                frame.add(line)
        if frame.lines:
            frames.append(frame)
    return frames, normalized


def _extract_delta(data: dict[str, Any]) -> tuple[dict[str, Any], str, str] | None:
    """Locate the incremental text field in a streaming chunk.

    Returns (container_dict, key, current_text) so the caller can write back,
    or None when the chunk carries no assistant text (role headers, usage,
    tool-call deltas, ping events).
    """
    # OpenAI: choices[0].delta.content
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            delta = first.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                return delta, "content", delta["content"]
            if isinstance(first.get("text"), str):
                return first, "text", first["text"]

    # Anthropic: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": ...}}
    delta = data.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("text"), str):
        return delta, "text", delta["text"]

    # Gemini: candidates[0].content.parts[0].text
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
        if isinstance(content, dict):
            parts = content.get("parts")
            if isinstance(parts, list) and parts and isinstance(parts[0], dict):
                if isinstance(parts[0].get("text"), str):
                    return parts[0], "text", parts[0]["text"]

    return None


class SlidingWindowRewriter:
    """Accumulates deltas and rewrites them a span at a time.

    Streaming and paraphrasing pull against each other: a rewriter needs enough
    context to preserve meaning, but a stream needs to keep flowing. We hold
    tokens until the window fills *and* we reach a sentence boundary, rewrite
    that span as a unit, then emit it. Text after the last boundary is flushed
    verbatim at end of stream.
    """

    _BOUNDARIES = (". ", "! ", "? ", ".\n", "!\n", "?\n", "\n\n")

    def __init__(
        self,
        neutralizer: StatisticalTextNeutralizer,
        window_tokens: int = 40,
        protect_code: bool = True,
    ):
        self.neutralizer = neutralizer
        self.window_tokens = window_tokens
        self.protect_code = protect_code
        self._buffer = ""
        self._fence = FenceTracker()

    def _split_at_boundary(self) -> tuple[str, str] | None:
        best = -1
        for marker in self._BOUNDARIES:
            pos = self._buffer.rfind(marker)
            if pos > best:
                best = pos + len(marker)
        if best <= 0:
            return None
        return self._buffer[:best], self._buffer[best:]

    async def feed(self, text: str, stats: SanitizationStats) -> str | None:
        """Add a delta; return rewritten text when a span is ready, else None."""
        self._buffer += text
        # Never emit a span while a fence is open: the closing ``` has not
        # arrived, so the code block is incomplete and must not be split.
        if self.protect_code and self._fence.feed(text):
            return None
        if len(self._buffer.split()) < self.window_tokens:
            return None
        split = self._split_at_boundary()
        if split is None:
            return None
        span, self._buffer = split
        return await self._rewrite(span, stats)

    async def flush(self, stats: SanitizationStats) -> str | None:
        """Rewrite and return whatever remains at end of stream."""
        if not self._buffer:
            return None
        span, self._buffer = self._buffer, ""
        return await self._rewrite(span, stats)

    async def _rewrite(self, span: str, stats: SanitizationStats) -> str:
        # A span can still contain inline code even when no fence is open, so
        # segment it once more before handing anything to the model.
        if self.protect_code:
            parts = []
            for segment in segment_markdown(span, protect_inline=True):
                if segment.is_protected:
                    parts.append(segment.text)
                else:
                    parts.append(await self._rewrite_prose(segment.text, stats))
            return "".join(parts)
        return await self._rewrite_prose(span, stats)

    async def _rewrite_prose(self, span: str, stats: SanitizationStats) -> str:
        if not span.strip():
            return span
        # Same whitespace preservation as the buffered path: the boundary
        # newlines around a fence are structural, not decoration.
        core = span.strip()
        lead = span[: len(span) - len(span.lstrip())]
        trail = span[len(span.rstrip()):]
        result = await self.neutralizer.neutralize(core)
        if result.ok:
            stats.paraphrased_blocks += 1
            return lead + result.text.strip() + trail
        stats.paraphrase_failures += 1
        return span


async def stream_interceptor(
    upstream_iter: AsyncGenerator[bytes, None],
    settings: Settings,
    neutralizer: StatisticalTextNeutralizer,
    telemetry: Telemetry | None = None,
) -> AsyncGenerator[bytes, None]:
    """Sanitize an SSE stream, preserving event framing and ordering.

    Zero-width stripping is applied per delta (it is position-independent and
    cheap). Semantic restructuring, when enabled, batches deltas through a
    sliding window because rewriting three characters at a time would destroy
    both meaning and throughput.
    """
    stats = SanitizationStats()
    buffer = ""
    tail = b""
    rewriter = (
        SlidingWindowRewriter(
            neutralizer,
            settings.text.stream_window_tokens,
            protect_code=settings.text.protect_code_blocks,
        )
        if neutralizer.enabled
        else None
    )
    # Tracks fence state for the per-delta cleaner, which must not apply NFKC
    # to code: normalizing rewrites string literal values.
    delta_fence = FenceTracker()
    events = 0

    def render(frame: SSEFrame, data: dict[str, Any]) -> bytes:
        frame.replace_data(json.dumps(data, ensure_ascii=False))
        return frame.encode()

    async for chunk in upstream_iter:
        if not chunk:
            continue
        # A multi-byte UTF-8 character can straddle a chunk boundary.
        raw = tail + chunk
        try:
            decoded = raw.decode("utf-8")
            tail = b""
        except UnicodeDecodeError as exc:
            decoded = raw[: exc.start].decode("utf-8", errors="ignore")
            tail = raw[exc.start:]
            # A partial UTF-8 sequence is at most 4 bytes. Anything longer is
            # genuinely malformed, not truncated, so carrying it forward would
            # grow without bound on a corrupt stream.
            if len(tail) > _MAX_UTF8_SEQUENCE:
                decoded += tail[:-_MAX_UTF8_SEQUENCE].decode("utf-8", errors="replace")
                tail = tail[-_MAX_UTF8_SEQUENCE:]

        buffer += decoded

        # An upstream that never sends a frame terminator must not be allowed
        # to buffer the whole response in memory. Flush what we have and let it
        # pass through unsanitized rather than growing without limit.
        if len(buffer) > _MAX_SSE_BUFFER:
            yield buffer.encode("utf-8")
            buffer = ""
            continue

        frames, buffer = _iter_frames(buffer)

        for frame in frames:
            events += 1
            payload = frame.data_payload()

            if not frame.data_indices:
                # Comment-only or field-only frame (e.g. ": ping"); pass through.
                yield frame.encode()
                continue

            if payload.strip() == "[DONE]":
                if rewriter is not None:
                    remainder = await rewriter.flush(stats)
                    if remainder:
                        yield _synthetic_delta(remainder)
                yield frame.encode()
                continue

            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                yield frame.encode()
                continue

            extracted = _extract_delta(data)
            if extracted is None:
                yield frame.encode()
                continue

            container, key, text = extracted
            if settings.text.clean_unicode and text:
                if settings.text.protect_code_blocks:
                    # A delta can straddle a fence boundary, so clean each run
                    # of the delta according to where that run actually sits.
                    pieces = []
                    for inside, chunk in delta_fence.split(text):
                        if inside:
                            pieces.append(_clean_protected(chunk, settings, stats))
                        else:
                            cleaned, report = clean_unicode_artifacts(
                                chunk, fold_homoglyphs=settings.text.fold_homoglyphs
                            )
                            stats.invisible_chars_removed += report.invisible_removed
                            stats.homoglyphs_folded += report.homoglyphs_folded
                            pieces.append(cleaned)
                    text = "".join(pieces)
                else:
                    text, report = clean_unicode_artifacts(
                        text, fold_homoglyphs=settings.text.fold_homoglyphs
                    )
                    stats.invisible_chars_removed += report.invisible_removed
                    stats.homoglyphs_folded += report.homoglyphs_folded
            stats.text_blocks += 1

            if rewriter is None:
                container[key] = text
                yield render(frame, data)
                continue

            # Buffer for span rewriting; emit an empty delta to keep the
            # event sequence (and any client-side chunk counters) intact.
            rewritten = await rewriter.feed(text, stats)
            container[key] = rewritten if rewritten is not None else ""
            yield render(frame, data)

    # Upstream ended without a [DONE] sentinel.
    if rewriter is not None:
        remainder = await rewriter.flush(stats)
        if remainder:
            yield _synthetic_delta(remainder)
    if buffer.strip():
        yield (buffer if buffer.endswith("\n\n") else buffer + "\n\n").encode("utf-8")

    if telemetry is not None:
        telemetry.record_text_sanitization(stats)
        telemetry.record_sse_event(events)


def _synthetic_delta(text: str) -> bytes:
    """Emit buffered rewritten text as an OpenAI-shaped delta event."""
    payload = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        "x_nullorigin": "sliding_window_flush",
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
