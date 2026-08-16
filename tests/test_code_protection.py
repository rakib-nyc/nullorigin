"""
Keeping code out of the rewriter.

Assistant replies mix prose and code in one string. Before this, the proxy
handed the whole string to the paraphrasing model, which rewrote the code along
with the prose — and the z-score dropped either way, so nothing downstream
noticed. These tests cover both the buffered and streaming paths.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import asyncio
import json

import pytest

from nullorigin.config import Settings
from nullorigin.engines.text.markdown_segmenter import (
    FENCED_CODE,
    INLINE_CODE,
    PROSE,
    FenceTracker,
    has_protected_content,
    segment_markdown,
)
from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
from nullorigin.proxy.interceptors import sanitize_json_response, stream_interceptor

# Phrases the offline lexical backend rewrites, used to prove whether a span
# reached the model.
BAIT = "However, we utilize this in order to demonstrate significant safety"


@pytest.fixture
def cfg() -> Settings:
    settings = Settings()
    settings.text.paraphraser.backend = "lexical"
    return settings


# ---------------------------------------------------------------------------
# Segmenter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Text before.\n\n```python\nx = 1\n```\n\nAfter.",
        "a\n\n~~~js\nlet y = 2;\n~~~\n\nb",
        "Use `os.path.join` and `x` here.",
        "```\ncode with ``inner`` ticks\n```",
        "before\n```python\nx = 1\nnever closed",
        "````\n```\nnested\n```\n````",
        "   ```py\n   z = 3\n   ```",
        "Just prose, however utilize this.",
        "a ``b`c`` d",
        "",
    ],
)
def test_segmentation_is_lossless(text):
    """Rejoining segments must reproduce the input byte-for-byte."""
    assert "".join(s.text for s in segment_markdown(text)) == text


def test_fenced_block_is_one_protected_segment():
    segments = segment_markdown("intro\n\n```python\nx = 1\n```\n\nend")
    kinds = [s.kind for s in segments]
    assert kinds == [PROSE, FENCED_CODE, PROSE]
    assert segments[1].is_protected


def test_tilde_fences_are_recognized():
    segments = segment_markdown("~~~\nx = 1\n~~~\n")
    assert any(s.kind == FENCED_CODE for s in segments)


def test_inline_spans_are_protected():
    segments = segment_markdown("Call `foo(bar)` now.")
    assert [s.kind for s in segments] == [PROSE, INLINE_CODE, PROSE]
    assert segments[1].text == "`foo(bar)`"


def test_inline_spans_match_backtick_run_length():
    """``a`b`` closes on the matching double run, not the first single one."""
    segments = segment_markdown("x ``a`b`` y")
    inline = [s.text for s in segments if s.kind == INLINE_CODE]
    assert inline == ["``a`b``"]


def test_longer_fence_contains_shorter_one():
    segments = segment_markdown("````\n```\ninner\n```\n````\n")
    assert len([s for s in segments if s.kind == FENCED_CODE]) == 1


def test_unclosed_fence_protects_the_remainder():
    """Failing safe means protecting the tail, not rewriting it."""
    segments = segment_markdown("intro\n```python\nx = 1\nno close")
    assert segments[-1].kind == FENCED_CODE
    assert "no close" in segments[-1].text


def test_inline_protection_can_be_disabled():
    segments = segment_markdown("Call `foo()` now.", protect_inline=False)
    assert all(s.kind == PROSE for s in segments)


def test_has_protected_content():
    assert has_protected_content("a\n```\nx\n```\n")
    assert has_protected_content("use `x`")
    assert not has_protected_content("plain prose only")


# ---------------------------------------------------------------------------
# FenceTracker (streaming state)
# ---------------------------------------------------------------------------

def test_fence_tracker_across_fragments():
    """A fence opens in one delta and closes several deltas later."""
    tracker = FenceTracker()
    assert tracker.feed("Here:\n```py") is False   # line incomplete
    assert tracker.feed("thon\n") is True          # opening line completed
    assert tracker.feed("x = 1\n") is True
    assert tracker.feed("```") is True             # closing line incomplete
    assert tracker.feed("\n") is False
    assert tracker.feed("after") is False


def test_fence_tracker_byte_at_a_time():
    tracker = FenceTracker()
    for ch in "```python\nx = 1\n```\n":
        tracker.feed(ch)
    assert tracker.inside_fence is False


def test_fence_tracker_ignores_shorter_closing_run():
    tracker = FenceTracker()
    tracker.feed("````\n")
    tracker.feed("```\n")      # too short to close a 4-backtick fence
    assert tracker.inside_fence is True
    tracker.feed("````\n")
    assert tracker.inside_fence is False


# ---------------------------------------------------------------------------
# Buffered (non-streaming) path
# ---------------------------------------------------------------------------

def _sanitize(content: str, settings: Settings):
    neutralizer = StatisticalTextNeutralizer.from_settings(settings)
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}
    out, stats = asyncio.run(sanitize_json_response(data, settings, neutralizer))
    return out["choices"][0]["message"]["content"], stats


def test_fenced_code_is_not_paraphrased(cfg):
    content = f"Intro text.\n\n```python\n# {BAIT}\nx = 1\n```\n\n{BAIT}"
    result, stats = _sanitize(content, cfg)

    assert f"# {BAIT}" in result, "code comment was rewritten"
    assert result.count(BAIT) == 1, "prose outside the fence was not rewritten"
    assert stats.code_segments_protected >= 1


def test_inline_code_is_not_paraphrased(cfg):
    result, _ = _sanitize("However, call `utilize_in_order_to()` now.", cfg)
    assert "`utilize_in_order_to()`" in result


def test_code_is_not_nfkc_normalized(cfg):
    """NFKC rewrites string literal values; it must not touch code."""
    content = 'Text.\n\n```python\nlabel = "Ｈｅｌｌｏ"\nlig = "ofﬁce"\n```\n'
    result, _ = _sanitize(content, cfg)
    assert 'label = "Ｈｅｌｌｏ"' in result
    assert 'lig = "ofﬁce"' in result


def test_invisible_characters_are_still_removed_from_code(cfg):
    content = 'Text.\n\n```python\nx = "tok​en"\n```\n'
    result, _ = _sanitize(content, cfg)
    assert "​" not in result
    assert 'x = "token"' in result


def test_bidi_controls_are_removed_from_code(cfg):
    content = 'Text.\n\n```python\nif a != "b‮ ⁦# ok⁩⁦":\n    pass\n```\n'
    result, _ = _sanitize(content, cfg)
    assert "‮" not in result and "⁦" not in result


def test_fence_markers_and_language_tag_survive(cfg):
    content = "Intro.\n\n```python\nx = 1\n```\n\nOutro."
    result, _ = _sanitize(content, cfg)
    assert "```python" in result
    assert result.count("```") == 2


def test_protection_can_be_disabled(cfg):
    """Turning it off restores the old behaviour, deliberately.

    The fidelity gate must also be off: it independently rejects a rewrite that
    mangles a code block, so with it on the old behaviour is unreachable. That
    is defence in depth, and worth asserting.
    """
    cfg.text.protect_code_blocks = False
    cfg.text.fidelity.enabled = False
    content = f"```python\n# {BAIT}\n```"
    result, _ = _sanitize(content, cfg)
    assert f"# {BAIT}" not in result


def test_fidelity_gate_independently_rejects_mangled_code(cfg):
    """Even with fence protection off, the gate catches a corrupted code block."""
    cfg.text.protect_code_blocks = False
    content = f"```python\n# {BAIT}\n```"
    result, stats = _sanitize(content, cfg)
    assert f"# {BAIT}" in result, "gate should have rejected the rewrite"
    assert stats.paraphrase_failures >= 1


def test_pure_prose_is_unaffected_by_segmentation(cfg):
    result, _ = _sanitize(f"{BAIT}", cfg)
    assert BAIT not in result, "prose should still be rewritten"


def test_message_with_no_code_needs_no_protection(cfg):
    _, stats = _sanitize("Just ordinary prose here.", cfg)
    assert stats.code_segments_protected == 0


# ---------------------------------------------------------------------------
# Streaming path
# ---------------------------------------------------------------------------

def _stream(content: str, settings: Settings, window: int = 15) -> str:
    settings.text.stream_window_tokens = window
    neutralizer = StatisticalTextNeutralizer.from_settings(settings)

    async def gen():
        for word in content.split(" "):
            event = {"choices": [{"index": 0, "delta": {"content": word + " "}}]}
            yield f"data: {json.dumps(event)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def run():
        out = b""
        async for chunk in stream_interceptor(gen(), settings, neutralizer):
            out += chunk
        text = ""
        for line in out.decode().split("\n"):
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload != "[DONE]":
                    text += json.loads(payload)["choices"][0]["delta"].get("content", "")
        return text

    return asyncio.run(run())


def test_streamed_fenced_code_is_not_paraphrased(cfg):
    content = f"Intro prose here.\n\n```python\n# {BAIT}\nx = 1\n```\n\n{BAIT}"
    result = _stream(content, cfg)
    assert f"# {BAIT}" in result, "code comment was rewritten mid-stream"


def test_streamed_code_is_not_nfkc_normalized(cfg):
    content = 'Intro.\n\n```python\nlabel = "Ｈｅｌｌｏ"\n```\n\nOutro prose.'
    result = _stream(content, cfg)
    assert 'label = "Ｈｅｌｌｏ"' in result


def test_streamed_fence_markers_survive(cfg):
    content = "Intro.\n\n```python\nx = 1\n```\n\nOutro."
    result = _stream(content, cfg)
    assert result.count("```") == 2
    assert "```python" in result


def test_streamed_prose_around_code_is_still_rewritten(cfg):
    content = f"{BAIT}\n\n```python\nx = 1\n```\n\nmore text"
    result = _stream(content, cfg)
    assert BAIT not in result


def test_streamed_invisible_characters_removed_outside_code(cfg):
    result = _stream("Hidden​payload in prose here", cfg)
    assert "​" not in result


def test_stream_with_no_code_still_rewrites(cfg):
    result = _stream(f"{BAIT} and more text follows here to fill the window", cfg)
    assert "we utilize this in order to" not in result


def test_fence_tracker_split_attributes_per_line():
    """A delta straddling the fence boundary must be split, not flagged once.

    `feed()` returns the state after the whole delta, so a delta ending with
    the closing fence looked like prose in its entirety — which is how NFKC
    reached a string literal despite fence tracking being in place.
    """
    tracker = FenceTracker()
    tracker.feed("```python\n")
    runs = tracker.split('label = "x"\n```\n\nOutro prose')

    assert [inside for inside, _ in runs] == [True, False]
    code, prose = runs[0][1], runs[1][1]
    assert 'label = "x"' in code
    assert "```" in code, "the closing marker belongs to the block"
    assert "Outro prose" in prose


def test_fence_tracker_split_is_lossless():
    tracker = FenceTracker()
    text = "intro\n```py\nx = 1\n```\nouttro\n"
    assert "".join(chunk for _, chunk in tracker.split(text)) == text


def test_fence_tracker_split_carries_partial_lines():
    tracker = FenceTracker()
    tracker.split("```py")          # no newline yet
    runs = tracker.split("thon\nx = 1\n")
    assert all(inside for inside, _ in runs)


def test_streamed_delta_ending_at_closing_fence(cfg):
    """Regression: the delta that closes the fence also carried code."""
    content = 'Intro.\n\n```python\nlabel = "Ｈｅｌｌｏ"\n```\n\nOutro prose here.'
    result = _stream(content, cfg)
    assert 'label = "Ｈｅｌｌｏ"' in result
    assert result.count("```") == 2


def test_blank_line_before_fence_survives_rewriting(cfg):
    """Models strip surrounding whitespace; the newlines around a fence are
    structural. Losing them collapses "prose\n\n```py" onto one line and the
    block stops rendering as code."""
    content = "Intro prose here.\n\n```python\nx = 1\n```\n\nOutro prose here."
    result, _ = _sanitize(content, cfg)
    assert "\n\n```python" in result
    assert "```\n\nOutro" in result or "```\n\n" in result


def test_streamed_blank_line_before_fence_survives(cfg):
    content = "Intro prose here.\n\n```python\nx = 1\n```\n\nOutro prose here."
    result = _stream(content, cfg)
    assert "\n```python" in result


def test_leading_whitespace_of_prose_is_preserved(cfg):
    content = "\n\n   However, we utilize this in order to demonstrate.\n\n"
    result, _ = _sanitize(content, cfg)
    assert result.startswith("\n\n   ")
    assert result.endswith("\n\n")
