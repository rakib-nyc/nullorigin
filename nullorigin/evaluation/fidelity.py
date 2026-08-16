"""
Semantic fidelity checking for rewritten text.

A paraphrase attack is only useful if it preserves meaning, and the obvious way
to check that does not work. Measured on six hand-built drift cases plus one
faithful control:

    case                  lexical_f1   embed cosine   NLI (bidirectional)
    negation dropped           0.70        0.77 ok         0.000 ok
    number 5 -> 50             0.82        0.81 ok         0.000 ok
    entity swap                0.81        0.985 WRONG     0.000 ok
    quantifier all -> some     0.88        0.91 ok         0.000 ok
    hedge removed              0.27        0.953 WRONG     0.011 ok
    "must not" -> "must"       0.83        0.947 WRONG     0.000 ok
    FAITHFUL rewrite           0.33        0.931 ok        0.998 ok

Two things follow.

**Lexical overlap is inverted.** Every meaning-destroying edit scored higher
than the faithful rewrite, because a good paraphrase shares few n-grams with
its source while a corrupted one shares nearly all of them. Ranking by it
actively prefers drift.

**Embedding cosine does not fix it.** Sentence embeddings encode topical
relatedness, not truth. "Alice paid Bob" and "Bob paid Alice" are the same bag
of words and score 0.985; "must not disable" and "must disable" score 0.947,
above a 0.92 threshold. Three of six corrupted cases pass.

So fidelity here is two layers, neither of which is cosine:

1. **Invariants** — things that must survive a paraphrase verbatim: numbers,
   negation count, modals, quantifiers, URLs, emails, identifiers. Deterministic,
   dependency-free, explainable ("negation count 1 -> 0"), and it catches the
   cases embeddings miss. Blind to role swaps where both entities survive.
2. **Bidirectional entailment** — meaning is preserved iff each text entails
   the other. Catches what invariants cannot, including role swaps. Needs a
   cross-encoder NLI model, so it is optional; when absent, that dimension is
   reported as unavailable rather than assumed.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import re
from collections import Counter
from dataclasses import dataclass, field

# Numbers, including decimals, thousands separators, and percentages. A changed
# figure is the single most consequential drift a rewrite can introduce.
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")

# Negation carriers. Dropping one inverts a claim while leaving the sentence
# fluent, which is exactly what a small model does under temperature.
_NEGATION = re.compile(
    r"\b(not|no|never|none|neither|nor|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|shouldn't|wouldn't|couldn't|mustn't|without|"
    r"lacks?|lacking|absent|fails? to|failed to|unable to)\b",
    re.IGNORECASE,
)

# Modals carry obligation and possibility. "may" -> "will" changes a hedge into
# a promise.
_MODAL = re.compile(
    r"\b(must|shall|should|may|might|could|would|will|can|ought|need to|has to|have to)\b",
    re.IGNORECASE,
)

# Quantifiers and frequency adverbs: "all" -> "some" is a different claim.
# Multi-word forms come first so the alternation prefers the longer match:
# "a number of" must not be read as an absent quantifier that a rewrite then
# "adds" when it becomes "several".
_QUANTIFIER = re.compile(
    r"\b(a number of|a couple of|a great many|a majority of|the majority of|"
    r"plenty of|lots of|a lot of|a few|"
    r"all|every|each|any|some|most|many|few|several|various|numerous|none|both|"
    r"either|always|never|often|rarely|seldom|sometimes|usually|typically)\b",
    re.IGNORECASE,
)

# Tokens that must survive byte-for-byte: they are addresses, not prose.
_ATOMIC = re.compile(
    r"(https?://\S+"
    r"|\b[\w.+-]+@[\w-]+\.[\w.]+\b"
    r"|`[^`]+`"
    r"|\b\w+\(\)"
    r"|\b[A-Za-z_][\w]*\.[A-Za-z_][\w.]*\b"
    r"|\$\d[\d,]*(?:\.\d+)?)"
)

# Capitalised words, used as a cheap stand-in for named entities.
#
# Sentence-initial capitals are excluded outright. Capitalisation there carries
# no information about whether a word is a name, and a rewriter swaps openers
# constantly — "However" becoming "Even so" would otherwise read as an invented
# entity on essentially every paraphrase. The cost is missing an entity that
# only ever appears sentence-initially; the benefit is not crying wolf on every
# rewrite, which would make the gate useless.
_PROPER = re.compile(r"(?<![.!?:;]\s)(?<![.!?:;]\s\s)(?<!^)\b([A-Z][a-z]{2,})\b", re.MULTILINE)
_COMMON_OPENERS = frozenset(
    {
        # Pronouns, determiners, prepositions, conjunctions.
        "The", "This", "That", "These", "Those", "There", "Their", "They", "Them",
        "Then", "It", "Its", "If", "In", "On", "At", "As", "An", "And", "But",
        "For", "You", "Your", "We", "Our", "Ours", "He", "She", "His", "Her",
        "When", "While", "Where", "What", "Which", "Who", "Whom", "Why", "How",
        "After", "Before", "Since", "Until", "Unless", "With", "Without", "From",
        "Into", "Over", "Under", "About", "Between", "During", "Through",
        # Discourse markers. A rewriter swaps these constantly, and treating
        # "However" -> "Nevertheless" as a lost named entity is a false positive
        # on every single paraphrase.
        "However", "Nevertheless", "Nonetheless", "Therefore", "Thus", "Hence",
        "Moreover", "Furthermore", "Additionally", "Consequently", "Accordingly",
        "Meanwhile", "Otherwise", "Besides", "Instead", "Rather", "Still", "Yet",
        "Also", "Although", "Though", "Because", "Whereas", "Conversely",
        "Similarly", "Likewise", "Overall", "Finally", "Generally", "Typically",
        "Specifically", "Notably", "Importantly", "Indeed", "Certainly",
        # Quantifiers and ordinals that happen to start sentences.
        "Both", "Each", "Every", "All", "Some", "Most", "Many", "Few", "Several",
        "One", "Two", "Three", "First", "Second", "Third", "Next", "Last",
        "Ensure", "Consider", "Note", "Remember", "Check", "Use", "Call", "Set",
    }
)

# Modals and quantifiers are compared by meaning class, not surface form.
# "may" -> "might" is a faithful paraphrase; "may" -> "must" is not. Comparing
# strings would reject every legitimate rewrite; comparing classes catches the
# changes that alter the claim.
_MODAL_CLASS = {
    "must": "necessity", "shall": "necessity", "ought": "necessity",
    "need to": "necessity", "has to": "necessity", "have to": "necessity",
    "should": "recommendation",
    "may": "possibility", "might": "possibility",
    "can": "ability", "could": "ability",
    "will": "prediction", "would": "conditional",
}

_QUANTIFIER_CLASS = {
    "all": "universal", "every": "universal", "each": "universal",
    "both": "universal", "always": "universal",
    "most": "majority", "many": "majority", "usually": "majority",
    "typically": "majority", "often": "majority",
    "some": "partial", "several": "partial", "sometimes": "partial",
    "any": "partial", "either": "partial", "various": "partial",
    "numerous": "majority", "a number of": "partial", "a couple of": "partial",
    "a few": "partial", "a great many": "majority", "a majority of": "majority",
    "the majority of": "majority", "plenty of": "majority",
    "lots of": "majority", "a lot of": "majority",
    "few": "minority", "rarely": "minority", "seldom": "minority",
    "none": "negative", "never": "negative", "neither": "negative",
}


def _classify(counter: Counter, mapping: dict[str, str]) -> Counter:
    """Collapse surface forms into meaning classes."""
    return Counter(mapping.get(word, word) for word in counter.elements())


@dataclass
class InvariantSet:
    """Features of a text that a faithful paraphrase must preserve."""

    numbers: Counter = field(default_factory=Counter)
    negations: int = 0
    modals: Counter = field(default_factory=Counter)
    quantifiers: Counter = field(default_factory=Counter)
    atomic: Counter = field(default_factory=Counter)
    proper_nouns: Counter = field(default_factory=Counter)


@dataclass
class FidelityResult:
    """Whether a rewrite preserved the meaning of its source."""

    passed: bool
    method: str
    exact: bool
    issues: list[str] = field(default_factory=list)
    entailment_forward: float | None = None
    entailment_reverse: float | None = None
    nli_available: bool = False

    @property
    def entailment(self) -> float | None:
        """The weaker of the two directions, which is what decides the verdict."""
        if self.entailment_forward is None or self.entailment_reverse is None:
            return None
        return min(self.entailment_forward, self.entailment_reverse)

    def summary(self) -> str:
        if self.passed:
            return f"fidelity ok ({self.method})"
        return f"fidelity FAILED ({self.method}): {'; '.join(self.issues)}"


def _is_function_word(word: str) -> bool:
    """True for words already covered by another invariant.

    A capitalised "Various" or "Never" is a quantifier that happens to start a
    sentence, not a named entity. Checking the other vocabularies is more
    robust than trying to enumerate every such word in the opener list.
    """
    lowered = word.lower()
    return (
        word in _COMMON_OPENERS
        or lowered in _QUANTIFIER_CLASS
        or lowered in _MODAL_CLASS
        or bool(_NEGATION.fullmatch(lowered))
    )


def _normalize_for_comparison(text: str) -> str:
    """Undo NullOrigin's own deliberate edits before comparing.

    The pipeline removes invisible characters and folds cross-script
    confusables on purpose. Counting those as drift would flag every sanitized
    text: "Сyrillic" folded to "Cyrillic" looks like an invented named entity
    otherwise.
    """
    from nullorigin.engines.text.unicode_cleaner import (
        CONFUSABLE_MAP,
        INVISIBLE_UNICODE_REGEX,
    )

    cleaned = INVISIBLE_UNICODE_REGEX.sub("", text or "")
    return "".join(CONFUSABLE_MAP.get(ch, ch) for ch in cleaned)


def extract_invariants(text: str) -> InvariantSet:
    """Pull the preserve-me features out of `text`."""
    text = _normalize_for_comparison(text)
    proper = Counter(
        word for word in _PROPER.findall(text or "") if not _is_function_word(word)
    )
    return InvariantSet(
        numbers=Counter(_NUMBER.findall(text or "")),
        negations=len(_NEGATION.findall(text or "")),
        modals=Counter(w.lower() for w in _MODAL.findall(text or "")),
        quantifiers=Counter(w.lower() for w in _QUANTIFIER.findall(text or "")),
        atomic=Counter(_ATOMIC.findall(text or "")),
        proper_nouns=proper,
    )


def check_invariants(original: str, rewrite: str) -> list[str]:
    """Return human-readable descriptions of every invariant the rewrite broke."""
    before, after = extract_invariants(original), extract_invariants(rewrite)
    issues: list[str] = []

    if before.numbers != after.numbers:
        issues.append(
            f"numbers changed: {sorted(before.numbers.elements())} -> "
            f"{sorted(after.numbers.elements())}"
        )
    if before.negations != after.negations:
        issues.append(f"negation count changed: {before.negations} -> {after.negations}")
    before_modals = _classify(before.modals, _MODAL_CLASS)
    after_modals = _classify(after.modals, _MODAL_CLASS)
    if before_modals != after_modals:
        issues.append(
            f"modal strength changed: {sorted(before_modals.elements())} -> "
            f"{sorted(after_modals.elements())}"
        )

    before_quant = _classify(before.quantifiers, _QUANTIFIER_CLASS)
    after_quant = _classify(after.quantifiers, _QUANTIFIER_CLASS)
    if before_quant != after_quant:
        issues.append(
            f"quantifier strength changed: {sorted(before_quant.elements())} -> "
            f"{sorted(after_quant.elements())}"
        )
    if before.atomic != after.atomic:
        lost = sorted((before.atomic - after.atomic).elements())
        added = sorted((after.atomic - before.atomic).elements())
        issues.append(f"atomic tokens changed: lost={lost} added={added}")

    # Named entities: only a dropped or invented one is reported. A reordering
    # leaves the multiset identical and is invisible here — that is the known
    # blind spot the NLI layer covers.
    lost_entities = sorted(set(before.proper_nouns) - set(after.proper_nouns))
    new_entities = sorted(set(after.proper_nouns) - set(before.proper_nouns))
    if lost_entities or new_entities:
        issues.append(f"named entities lost={lost_entities} added={new_entities}")

    return issues


# ---------------------------------------------------------------------------
# Optional NLI layer
# ---------------------------------------------------------------------------

_NLI_MODEL = None
_NLI_TRIED = False
_NLI_ENTAILMENT_INDEX: int | None = None

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


def _load_nli(model_name: str = DEFAULT_NLI_MODEL):
    """Load and cache the cross-encoder, or return None if unavailable."""
    global _NLI_MODEL, _NLI_TRIED, _NLI_ENTAILMENT_INDEX
    if _NLI_TRIED:
        return _NLI_MODEL
    _NLI_TRIED = True
    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name)
        labels = {v.lower(): k for k, v in model.config.id2label.items()}
        if "entailment" not in labels:
            return None
        _NLI_ENTAILMENT_INDEX = labels["entailment"]
        _NLI_MODEL = model
    except Exception:
        # No sentence-transformers, no torch, no network, or no cached weights.
        _NLI_MODEL = None
    return _NLI_MODEL


def nli_available(model_name: str = DEFAULT_NLI_MODEL) -> bool:
    return _load_nli(model_name) is not None


def entailment_score(premise: str, hypothesis: str, model_name: str = DEFAULT_NLI_MODEL) -> float | None:
    """P(premise entails hypothesis), or None when no NLI model is available."""
    model = _load_nli(model_name)
    if model is None:
        return None
    import numpy as np

    logits = model.predict([(premise, hypothesis)])[0]
    exp = np.exp(logits - np.max(logits))
    return float((exp / exp.sum())[_NLI_ENTAILMENT_INDEX])


def semantic_fidelity(
    original: str,
    rewrite: str,
    use_nli: bool = True,
    nli_threshold: float = 0.5,
    model_name: str = DEFAULT_NLI_MODEL,
) -> FidelityResult:
    """Decide whether `rewrite` preserves the meaning of `original`.

    Invariants always run and are decisive on their own: a changed number or a
    dropped negation fails regardless of what any model says. NLI runs on top
    when available and catches what counting cannot.
    """
    if not original.strip() or not rewrite.strip():
        return FidelityResult(passed=True, method="empty_input", exact=True)

    issues = check_invariants(original, rewrite)

    forward = reverse = None
    available = False
    if use_nli:
        forward = entailment_score(original, rewrite, model_name)
        if forward is not None:
            reverse = entailment_score(rewrite, original, model_name)
            available = True

    if available:
        weakest = min(forward, reverse)
        if weakest < nli_threshold:
            direction = "rewrite adds a claim" if reverse < forward else "rewrite drops a claim"
            issues.append(
                f"bidirectional entailment {weakest:.3f} < {nli_threshold} ({direction})"
            )
        method = "invariants+nli"
        exact = True
    else:
        # Invariants alone are a real check, but they cannot see role swaps, so
        # the result is not a complete verdict.
        method = "invariants_only"
        exact = False

    return FidelityResult(
        passed=not issues,
        method=method,
        exact=exact,
        issues=issues,
        entailment_forward=forward,
        entailment_reverse=reverse,
        nli_available=available,
    )
