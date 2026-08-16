"""
Text de-watermarking unit tests.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import pytest

from nullorigin.engines.text.kgw_detector import (
    KGWStatisticalDetector,
    KGWWatermarkEmbedder,
    tokenize,
)
from nullorigin.engines.text.paraphraser import (
    LexicalBackend,
    StatisticalTextNeutralizer,
    clean_model_output,
)
from nullorigin.engines.text.unicode_cleaner import (
    clean_unicode_artifacts,
    count_invisible_tokens,
    purge_invisible_tokens,
)

# ---------------------------------------------------------------------------
# Unicode cleaning
# ---------------------------------------------------------------------------

def test_purge_invisible_tokens_removes_zero_width():
    text = "Hello​World﻿!"
    cleaned = purge_invisible_tokens(text)
    assert cleaned == "HelloWorld!"


@pytest.mark.parametrize(
    "codepoint",
    ["​", "‌", "‍", "﻿", "⁠", "‮", "­", "\U000e0041"],
)
def test_every_invisible_class_is_removed(codepoint):
    """Each invisible family the cleaner claims to handle must actually go."""
    cleaned = purge_invisible_tokens(f"a{codepoint}b")
    assert cleaned == "ab", f"{codepoint!r} survived"


def test_tags_block_payload_is_stripped():
    """The U+E0000 Tags block can smuggle full ASCII strings into text."""
    hidden = "".join(chr(0xE0000 + ord(c)) for c in "SECRET")
    text = f"Visible text{hidden} continues."
    assert count_invisible_tokens(text) == 6
    cleaned, report = clean_unicode_artifacts(text)
    assert report.invisible_removed == 6
    assert count_invisible_tokens(cleaned) == 0
    assert "Visible text continues." == cleaned


def test_homoglyph_folding():
    """Cyrillic confusables render as ASCII but carry different codepoints."""
    text = "Сyrillic аnd Grееk"  # С, а, е, е
    cleaned, report = clean_unicode_artifacts(text, fold_homoglyphs=True)
    assert report.homoglyphs_folded == 4
    assert cleaned == "Cyrillic and Greek"
    assert cleaned.isascii()


def test_homoglyph_folding_can_be_disabled():
    text = "Сyrillic"
    cleaned, report = clean_unicode_artifacts(text, fold_homoglyphs=False)
    assert report.homoglyphs_folded == 0
    assert cleaned.startswith("С")


def test_clean_unicode_preserves_ordinary_text():
    text = "Normal text with punctuation: 100% — café, naïve, 日本語."
    cleaned, report = clean_unicode_artifacts(text, fold_homoglyphs=True)
    assert report.invisible_removed == 0
    assert "café" in cleaned and "日本語" in cleaned


def test_purge_handles_empty_and_none():
    assert purge_invisible_tokens("") == ""
    assert purge_invisible_tokens(None) == ""


# ---------------------------------------------------------------------------
# KGW detector
# ---------------------------------------------------------------------------

def test_z_score_tuple_shape_and_bounds():
    detector = KGWStatisticalDetector(gamma=0.5)
    tokens = ["The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog"]
    z, green, total = detector.calculate_z_score(tokens)
    assert total == len(tokens) - 1
    assert 0 <= green <= total
    assert isinstance(z, float)


def test_z_score_degenerate_inputs():
    detector = KGWStatisticalDetector()
    assert detector.calculate_z_score([]) == (0.0, 0, 0)
    assert detector.calculate_z_score(["only"]) == (0.0, 0, 0)


def test_unwatermarked_text_sits_near_the_null_distribution():
    """Human text should not trip the detector; that is the false-positive test."""
    detector = KGWStatisticalDetector(gamma=0.5, threshold=4.0)
    corpus = (
        "The archival record of the early printing period is uneven in ways that "
        "reflect what later generations chose to preserve rather than what was "
        "actually produced. Broadsheets, almanacs, and ephemeral pamphlets made up "
        "the bulk of output from most workshops, yet they survive at rates far "
        "below those of bound volumes."
    )
    result = detector.detect(corpus)
    assert not result.is_watermarked
    assert abs(result.z_score) < 4.0


def test_embedder_produces_detectable_watermark():
    """The embedder and detector must agree, or the benchmark measures nothing."""
    from nullorigin.evaluation.datasets import SOURCE_TEXTS

    text = SOURCE_TEXTS[0]
    detector = KGWStatisticalDetector(gamma=0.5, threshold=4.0)
    embedder = KGWWatermarkEmbedder(gamma=0.5, seed=7)

    assert not detector.detect(text).is_watermarked
    watermarked = detector.detect(embedder.embed(text))
    assert watermarked.is_watermarked
    assert watermarked.z_score > 4.0


def test_embedder_preserves_meaning_bearing_structure():
    """Substitutions are word-for-word or short-phrase; text stays readable."""
    from nullorigin.evaluation.datasets import SOURCE_TEXTS

    text = SOURCE_TEXTS[2]
    out = KGWWatermarkEmbedder(seed=3).embed(text)
    # Multi-word synonyms ("a number of") can add tokens, but not many.
    assert len(tokenize(out)) == pytest.approx(len(tokenize(text)), rel=0.2)
    assert out[0].isupper()
    assert out.rstrip().endswith(".")


def test_embedder_does_not_mangle_capitalization():
    """Case-variant embedding produced visibly corrupted prose; it was removed."""
    from nullorigin.evaluation.datasets import SOURCE_TEXTS

    out = KGWWatermarkEmbedder(seed=3).embed(SOURCE_TEXTS[0])
    shouty = [t for t in tokenize(out) if len(t) > 3 and t.isupper()]
    assert not shouty, shouty


def test_viterbi_beats_greedy_green_count():
    """The DP must claim at least as many green pairs as greedy selection."""
    from nullorigin.evaluation.datasets import SOURCE_TEXTS

    embedder = KGWWatermarkEmbedder(seed=3)
    detector = embedder.detector
    text = SOURCE_TEXTS[0]

    # Greedy reference: choose a green variant for each position in isolation.
    tokens = tokenize(text)
    greedy = [tokens[0]]
    for token in tokens[1:]:
        variants = embedder._variants(token)
        green = [v for v in variants if detector._get_greenlist_status(greedy[-1], v)]
        greedy.append(green[0] if green else token)

    _, greedy_green, _ = detector.calculate_z_score(greedy)
    _, dp_green, _ = detector.calculate_z_score(tokenize(embedder.embed(text)))
    assert dp_green >= greedy_green


def test_p_value_matches_z_score_direction():
    assert KGWStatisticalDetector.p_value(0.0) == pytest.approx(0.5)
    assert KGWStatisticalDetector.p_value(4.0) < 1e-4
    assert KGWStatisticalDetector.p_value(-4.0) > 0.99


def test_gamma_validation():
    with pytest.raises(ValueError):
        KGWStatisticalDetector(gamma=0.0)
    with pytest.raises(ValueError):
        KGWStatisticalDetector(gamma=1.5)


def test_different_keys_give_independent_partitions():
    """A detector keyed differently should not see another key's watermark."""
    from nullorigin.evaluation.datasets import SOURCE_TEXTS

    # Detection needs a few hundred tokens; z grows as sqrt(T).
    text = SOURCE_TEXTS[1]
    watermarked = KGWWatermarkEmbedder(hash_key=15485863, seed=1).embed(text)
    assert KGWStatisticalDetector(hash_key=15485863).detect(watermarked).is_watermarked
    assert not KGWStatisticalDetector(hash_key=99999999).detect(watermarked).is_watermarked


# ---------------------------------------------------------------------------
# Neutralizer / backends
# ---------------------------------------------------------------------------

async def test_unreachable_backend_reports_failure_not_success():
    """A silent fallback would look identical to a successful sanitization."""
    from nullorigin.engines.text.paraphraser import OllamaBackend

    neutralizer = StatisticalTextNeutralizer(OllamaBackend("http://127.0.0.1:1", "nope"))
    result = await neutralizer.neutralize("Original text.")
    assert result.ok is False
    assert result.error
    assert result.text == "Original text."


async def test_disabled_backend_is_not_enabled(settings):
    neutralizer = StatisticalTextNeutralizer.from_settings(settings)
    assert not neutralizer.enabled
    result = await neutralizer.neutralize("Text.")
    assert result.ok is False


async def test_lexical_backend_alters_surface_form(lexical_settings):
    neutralizer = StatisticalTextNeutralizer.from_settings(lexical_settings)
    assert neutralizer.enabled
    result = await neutralizer.neutralize(
        "It's important, however, that we utilize the tool in order to demonstrate this."
    )
    assert result.ok
    assert result.text != "It's important, however, that we utilize the tool in order to demonstrate this."


async def test_lexical_backend_perturbs_token_transitions():
    """The rewrite must change n-gram transitions, which is what KGW keys on."""
    backend = LexicalBackend(seed=5)
    text = (
        "However, it's clear that we cannot utilize this approach in order to "
        "demonstrate significant results. Therefore, a number of additional steps "
        "are approximately required. Furthermore, it isn't obvious that they won't "
        "demonstrate very significant outcomes."
    )
    result = await backend.rewrite(text, 0.75, 0.9)
    assert result.ok
    before = set(zip(tokenize(text), tokenize(text)[1:], strict=False))
    after = set(zip(tokenize(result.text), tokenize(result.text)[1:], strict=False))
    assert len(before - after) > 5


async def test_neutralizer_rejects_oversized_input():
    neutralizer = StatisticalTextNeutralizer(LexicalBackend(), max_chars=10)
    result = await neutralizer.neutralize("x" * 50)
    assert result.ok is False
    assert "max_chars" in result.error


async def test_empty_text_is_a_no_op():
    neutralizer = StatisticalTextNeutralizer(LexicalBackend())
    result = await neutralizer.neutralize("   ")
    assert result.ok
    assert result.text == "   "


def test_unknown_backend_is_rejected(settings):
    settings.text.paraphraser.backend = "does_not_exist"
    with pytest.raises(ValueError, match="Unknown paraphraser backend"):
        StatisticalTextNeutralizer.from_settings(settings)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("<think>reasoning here</think>\nThe output.", "The output."),
        ("<THINK>upper</THINK> Result.", "Result."),
        ("Here is the rewritten text: Body.", "Body."),
        ("Rewritten output: Body.", "Body."),
        ('"quoted body"', "quoted body"),
        ("Plain body.", "Plain body."),
        ("", ""),
    ],
)
def test_clean_model_output(raw, expected):
    assert clean_model_output(raw) == expected


def test_clean_model_output_handles_unterminated_reasoning():
    """A reasoning block that runs to the end of the response has no closing tag."""
    assert clean_model_output("<think>never closed\nActual body.") == "never closed\nActual body."
