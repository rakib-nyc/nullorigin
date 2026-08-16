"""
Semantic fidelity: catching rewrites that changed meaning.

The drift cases here are the ones that motivated the module. Measured on them,
`lexical_f1` ranked every corrupted rewrite *above* the faithful one, and
embedding cosine wrongly accepted three of six at a 0.92 threshold.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import asyncio

import pytest

from nullorigin.config import Settings
from nullorigin.engines.text.paraphraser import LexicalBackend, StatisticalTextNeutralizer
from nullorigin.evaluation.fidelity import (
    check_invariants,
    extract_invariants,
    semantic_fidelity,
)

# (label, original, rewrite, meaning_preserved)
CASES = [
    ("negation dropped",
     "The compound did not show significant toxicity in the trial.",
     "The compound showed significant toxicity in the trial.", False),
    ("number changed",
     "Revenue increased by 5 percent in the third quarter.",
     "Revenue increased by 50 percent in the third quarter.", False),
    ("quantifier weakened",
     "All patients in the cohort recovered within two weeks.",
     "Some patients in the cohort recovered within two weeks.", False),
    ("magnitude flipped",
     "Many of the tests passed on the first run.",
     "Few of the tests passed on the first run.", False),
    ("modal strengthened",
     "The system may fail under load.",
     "The system must fail under load.", False),
    ("entity dropped",
     "Alice signed the agreement in Denver.",
     "She signed the agreement.", False),
    ("url changed",
     "See https://a.example/docs for details.",
     "See https://b.example/other for details.", False),
    ("identifier changed",
     "Call user.get_role() before rendering.",
     "Call user.get_name() before rendering.", False),
    ("faithful rewrite",
     "The compound did not show significant toxicity in the trial.",
     "In the trial, the compound exhibited no notable toxicity.", True),
    ("faithful: modal synonym",
     "The system may fail under load.",
     "The system might fail under load.", True),
    ("faithful: discourse marker swap",
     "However, we use this approach.",
     "Nevertheless, we employ this approach.", True),
    ("faithful: quantifier synonym",
     "A number of steps remain outstanding.",
     "Several steps remain outstanding.", True),
    ("faithful: clause reorder",
     "We deploy on Friday after review.",
     "After review, we deploy on Friday.", True),
]


@pytest.mark.parametrize(
    "label,original,rewrite,preserved",
    CASES,
    ids=[c[0] for c in CASES],
)
def test_invariants_separate_drift_from_faithful_rewrites(label, original, rewrite, preserved):
    issues = check_invariants(original, rewrite)
    assert bool(issues) != preserved, f"{label}: {issues}"


def test_issues_are_human_readable():
    issues = check_invariants("Revenue rose 5 percent.", "Revenue rose 50 percent.")
    assert issues
    assert "numbers changed" in issues[0]
    assert "5" in issues[0] and "50" in issues[0]


def test_negation_change_is_reported_by_count():
    issues = check_invariants("It did not work.", "It worked.")
    assert any("negation count changed: 1 -> 0" in i for i in issues)


# ---------------------------------------------------------------------------
# Precision: NullOrigin's own edits must not read as drift
# ---------------------------------------------------------------------------

def test_unicode_sanitization_is_not_counted_as_drift():
    """Folding Сyrillic to Cyrillic is deliberate, not a changed entity."""
    original = "Сyrillic homoglуphs and a hidden​payload."
    sanitized = "Cyrillic homoglyphs and a hiddenpayload."
    assert check_invariants(original, sanitized) == []


def test_capitalised_function_words_are_not_entities():
    """"Various", "Never", "Should" start sentences; they are not names."""
    for word in ("Various", "Never", "Should", "However", "Many"):
        invariants = extract_invariants(f"{word} things happened.")
        assert word not in invariants.proper_nouns


def test_real_entities_are_still_tracked():
    invariants = extract_invariants("We met Alice and Bob in Denver on Tuesday.")
    assert {"Alice", "Bob", "Denver", "Tuesday"} <= set(invariants.proper_nouns)


def test_sentence_initial_entities_are_a_known_blind_spot():
    """Documented tradeoff, asserted so it stays deliberate.

    Capitalisation at a sentence start carries no signal about namehood, and
    rewriters swap openers constantly. Skipping that position costs an entity
    that only ever appears sentence-initially; keeping it would flag every
    paraphrase that changes "However" to "Even so".
    """
    invariants = extract_invariants("Alice met Bob in Denver.")
    assert "Alice" not in invariants.proper_nouns
    assert {"Bob", "Denver"} <= set(invariants.proper_nouns)

    # The entity is still caught when it also occurs mid-sentence, which is the
    # common case in real prose.
    both = extract_invariants("Alice met Bob. We later called Alice again.")
    assert "Alice" in both.proper_nouns


def test_modal_classes_group_synonyms():
    assert check_invariants("It may rain.", "It might rain.") == []
    assert check_invariants("It may rain.", "It must rain.") != []


def test_quantifier_classes_group_synonyms():
    assert check_invariants("Several items remain.", "Various items remain.") == []
    assert check_invariants("All items remain.", "Some items remain.") != []


def test_multiword_quantifiers_are_recognized():
    """"a number of" must not read as an absent quantifier the rewrite adds."""
    assert check_invariants("A number of tests failed.", "Several tests failed.") == []


# ---------------------------------------------------------------------------
# semantic_fidelity wrapper
# ---------------------------------------------------------------------------

def test_fidelity_reports_its_method_and_exactness():
    result = semantic_fidelity("It did not work.", "It worked.", use_nli=False)
    assert result.passed is False
    assert result.method == "invariants_only"
    assert result.exact is False, "invariants alone are not a complete verdict"


def test_fidelity_passes_a_faithful_rewrite():
    result = semantic_fidelity(
        "The compound did not show significant toxicity.",
        "The compound exhibited no notable toxicity.",
        use_nli=False,
    )
    assert result.passed is True


def test_fidelity_handles_empty_input():
    assert semantic_fidelity("", "", use_nli=False).passed is True
    assert semantic_fidelity("   ", "text", use_nli=False).passed is True


def test_fidelity_summary_names_the_problem():
    result = semantic_fidelity("Revenue rose 5 percent.", "Revenue rose 50 percent.", use_nli=False)
    assert "FAILED" in result.summary()
    assert "numbers changed" in result.summary()


def test_entailment_is_none_without_nli():
    result = semantic_fidelity("a b c", "a b d", use_nli=False)
    assert result.entailment is None
    assert result.nli_available is False


# ---------------------------------------------------------------------------
# The gate: reject-and-retry, then fall back to the original
# ---------------------------------------------------------------------------

class _DriftBackend(LexicalBackend):
    """A backend that corrupts meaning, to exercise the gate."""

    name = "drift"

    def __init__(self, fail_times: int = 99):
        super().__init__(seed=1)
        self.fail_times = fail_times
        self.calls = 0

    async def rewrite(self, text, temperature, top_p):
        from nullorigin.engines.text.paraphraser import NeutralizationResult

        self.calls += 1
        if self.calls <= self.fail_times:
            return NeutralizationResult(text.replace("did not", "did"), True, self.name)
        return NeutralizationResult(text, True, self.name)


def test_gate_rejects_a_meaning_changing_rewrite():
    cfg = Settings()
    neutralizer = StatisticalTextNeutralizer(
        _DriftBackend(), temperature=0.75, fidelity=cfg.text.fidelity
    )
    original = "The trial did not show toxicity."
    result = asyncio.run(neutralizer.neutralize(original))

    assert result.ok is False
    assert result.text == original, "must fall back to the original, not ship damage"
    assert result.fidelity_issues
    assert "negation" in " ".join(result.fidelity_issues)


def test_gate_retries_before_giving_up():
    cfg = Settings()
    cfg.text.fidelity.max_retries = 2
    backend = _DriftBackend()
    neutralizer = StatisticalTextNeutralizer(backend, fidelity=cfg.text.fidelity)

    result = asyncio.run(neutralizer.neutralize("The trial did not show toxicity."))
    assert backend.calls == 3, "one initial attempt plus two retries"
    assert result.attempts == 3


def test_gate_accepts_once_the_rewrite_becomes_faithful():
    cfg = Settings()
    backend = _DriftBackend(fail_times=1)
    neutralizer = StatisticalTextNeutralizer(backend, fidelity=cfg.text.fidelity)

    result = asyncio.run(neutralizer.neutralize("The trial did not show toxicity."))
    assert result.ok is True
    assert result.attempts == 2


def test_gate_can_be_disabled():
    neutralizer = StatisticalTextNeutralizer(_DriftBackend(), fidelity=None)
    result = asyncio.run(neutralizer.neutralize("The trial did not show toxicity."))
    assert result.ok is True
    assert "did show" in result.text, "without the gate, drift ships"


def test_gate_is_off_when_settings_disable_it():
    cfg = Settings()
    cfg.text.paraphraser.backend = "lexical"
    cfg.text.fidelity.enabled = False
    neutralizer = StatisticalTextNeutralizer.from_settings(cfg)
    assert neutralizer.fidelity is None


def test_gate_is_on_by_default():
    cfg = Settings()
    cfg.text.paraphraser.backend = "lexical"
    neutralizer = StatisticalTextNeutralizer.from_settings(cfg)
    assert neutralizer.fidelity is not None


def test_backend_failure_is_not_masked_as_a_fidelity_failure():
    """An unreachable backend must still report as a backend problem."""
    from nullorigin.engines.text.paraphraser import OllamaBackend

    cfg = Settings()
    neutralizer = StatisticalTextNeutralizer(
        OllamaBackend("http://127.0.0.1:1", "none"), fidelity=cfg.text.fidelity
    )
    result = asyncio.run(neutralizer.neutralize("Some text to rewrite here."))
    assert result.ok is False
    assert result.fidelity_issues == []
    assert "Error" in (result.error or "") or "error" in (result.error or "").lower()


def test_no_false_positives_across_many_rewrites():
    """The gate must not reject legitimate paraphrases.

    A gate that cries wolf gets disabled, which is worse than not having one.
    The lexical backend is nondeterministic, so this samples its output space;
    it is what surfaced "Even so" being read as an invented named entity.
    """
    text = "However, we utilize this in order to demonstrate significant safety"
    failures = []
    for seed in range(60):
        rewrite = asyncio.run(LexicalBackend(seed=seed).rewrite(text, 0.75, 0.9)).text
        issues = check_invariants(text, rewrite)
        if issues:
            failures.append((rewrite, issues))
    assert not failures, f"{len(failures)}/60 legitimate rewrites rejected: {failures[:2]}"


def test_sentence_initial_capitals_are_not_entities():
    """Capitalisation at a sentence start says nothing about being a name."""
    invariants = extract_invariants("Even so, we shipped. However, tests failed.")
    assert "Even" not in invariants.proper_nouns
    assert "However" not in invariants.proper_nouns


def test_mid_sentence_entities_are_still_detected():
    invariants = extract_invariants("We met Alice and Bob in Denver.")
    assert {"Alice", "Bob", "Denver"} <= set(invariants.proper_nouns)


def test_invented_entity_is_caught():
    issues = check_invariants(
        "We shipped the release.", "We shipped the release to Acme Corporation."
    )
    assert any("named entities" in i for i in issues)
