"""
KGW (Kirchenbauer et al.) statistical watermark detection and embedding.

Scope note: this is a *self-consistent* implementation of the KGW scheme over
whitespace tokens, not a decoder for any vendor's production watermark. It
cannot detect a real OpenAI/Google watermark, because those use a private key
and the model's own BPE vocabulary. What it does provide is a mathematically
faithful green/red-list channel that can be embedded, measured, attacked, and
scored end to end — which is what the benchmark harness needs in order to
report a real z-score reduction rather than an assumed one.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import hashlib
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

# Splits on whitespace while keeping trailing punctuation attached, matching the
# tokenization used by both the embedder and the detector.
_TOKEN_REGEX = re.compile(r"\S+")


def tokenize(text: str) -> list[str]:
    """Whitespace tokenizer shared by the embedder, detector, and benchmarks."""
    return _TOKEN_REGEX.findall(text or "")


@dataclass
class DetectionResult:
    """Full detector output, including the decision at a given threshold."""

    z_score: float
    green_count: int
    total_evaluated: int
    p_value: float
    threshold: float
    is_watermarked: bool

    @property
    def green_fraction(self) -> float:
        return self.green_count / self.total_evaluated if self.total_evaluated else 0.0


class KGWStatisticalDetector:
    """Green/red-list watermark detector.

    The vocabulary is partitioned per-step by hashing the preceding token with a
    secret key; a token is "green" if its hash falls below gamma. Under H0
    (unwatermarked text) green hits are Binomial(T, gamma), so the normalized
    count is a z-score.
    """

    def __init__(self, gamma: float = 0.5, hash_key: int = 15485863, threshold: float = 4.0):
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        self.gamma = gamma
        self.hash_key = hash_key
        self.threshold = threshold

    def _hash_unit(self, prev_token: str, current_token: str) -> float:
        """Map a (prev, current) pair to a uniform value in [0, 1).

        Uses the full 256-bit digest rather than a modulo-1000 bucket, so the
        partition is not quantized to 0.001 granularity.
        """
        seed_str = f"{self.hash_key}_{prev_token}_{current_token}"
        digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / float(1 << 64)

    def _get_greenlist_status(self, prev_token: str, current_token: str) -> bool:
        return self._hash_unit(prev_token, current_token) < self.gamma

    def greenlist_for(self, prev_token: str, candidates: Sequence[str]) -> list[str]:
        """Return the subset of `candidates` that is green after `prev_token`."""
        return [c for c in candidates if self._get_greenlist_status(prev_token, c)]

    def calculate_z_score(self, tokens: list[str]) -> tuple[float, int, int]:
        """Return (z, green_count, pairs_evaluated). Tuple shape kept stable."""
        if tokens is None or len(tokens) < 2:
            return 0.0, 0, 0
        green_count = sum(
            1 for i in range(1, len(tokens)) if self._get_greenlist_status(tokens[i - 1], tokens[i])
        )
        total_evaluated = len(tokens) - 1
        expected_count = self.gamma * total_evaluated
        std_dev = math.sqrt(total_evaluated * self.gamma * (1.0 - self.gamma))
        if std_dev == 0:
            return 0.0, green_count, total_evaluated
        return (green_count - expected_count) / std_dev, green_count, total_evaluated

    def detect(self, text_or_tokens) -> DetectionResult:
        """Score text (or a token list) and decide at the configured threshold."""
        tokens = (
            tokenize(text_or_tokens) if isinstance(text_or_tokens, str) else list(text_or_tokens)
        )
        z, green, total = self.calculate_z_score(tokens)
        return DetectionResult(
            z_score=z,
            green_count=green,
            total_evaluated=total,
            p_value=self.p_value(z),
            threshold=self.threshold,
            is_watermarked=z > self.threshold,
        )

    @staticmethod
    def p_value(z_score: float) -> float:
        """One-sided p-value for a z-score under the normal approximation."""
        return 0.5 * math.erfc(z_score / math.sqrt(2.0))


# Interchangeable alternatives used to steer token choice toward the green list
# without damaging readability. Each group is mutually substitutable in ordinary
# prose; the embedder picks whichever member is green at that position.
SYNONYM_GROUPS: list[list[str]] = [
    ["significant", "substantial", "considerable", "notable"],
    ["represents", "constitutes", "amounts to"],
    ["expanded", "grown", "increased", "risen"],
    ["nearly", "almost", "practically", "virtually"],
    ["projection", "forecast", "estimate", "prediction"],
    ["decade", "ten years", "ten-year period"],
    ["accordingly", "correspondingly", "in turn"],
    ["problem", "issue", "difficulty", "challenge"],
    ["remain", "stay", "continue to be", "persist as"],
    ["difficult", "hard", "challenging", "tricky"],
    ["because", "since", "as", "given that"],
    ["partial", "incomplete", "fractional"],
    ["easy", "simple", "straightforward", "trivial"],
    ["considerably", "substantially", "markedly", "far"],
    ["precisely", "exactly", "specifically"],
    ["encountered", "met", "seen", "run into"],
    ["underestimate", "undervalue", "discount"],
    ["strange", "odd", "peculiar", "unusual"],
    ["uneven", "irregular", "inconsistent", "patchy"],
    ["reflect", "mirror", "indicate", "show"],
    ["produced", "created", "made", "generated"],
    ["survive", "persist", "endure", "last"],
    ["treat", "regard", "consider", "view"],
    ["representative", "typical", "indicative"],
    ["changed", "altered", "shifted", "transformed"],
    ["continues", "keeps on", "goes on", "persists"],
    ["evaluated", "assessed", "judged", "appraised"],
    ["documented", "recorded", "catalogued", "described"],
    ["derive", "obtain", "draw", "get"],
    ["emerging", "issuing", "rising", "coming"],
    ["supports", "sustains", "maintains", "underpins"],
    ["specialized", "specialised", "particular", "distinct"],
    ["immediately", "instantly", "at once", "right away"],
    ["altered", "changed", "modified", "revised"],
    ["conditions", "circumstances", "settings"],
    ["beyond", "outside", "past", "further than"],
    ["operates", "works", "functions", "acts"],
    ["affect", "influence", "impact", "shape"],
    ["unfolds", "develops", "plays out", "proceeds"],
    ["therefore", "so", "thus", "hence"],
    ["identifiable", "detectable", "recognizable"],
    ["rarely", "seldom", "infrequently", "hardly ever"],
    ["settled", "resolved", "decided", "concluded"],
    ["capacity", "capability", "ability", "output"],
    ["faster", "quicker", "more rapidly", "sooner"],
    ["published", "released", "issued", "printed"],
    ["cost", "price", "expense", "charge"],
    ["fallen", "dropped", "declined", "decreased"],
    ["face", "confront", "encounter", "meet"],
    ["different", "distinct", "other", "unlike"],
    ["scarcity", "shortage", "lack", "deficit"],
    ["helped", "assisted", "aided", "contributed"],
    ["unresolved", "open", "undecided", "unsettled"],
    ["accounts for", "makes up", "comprises", "represents"],
    ["majority", "bulk", "greater part", "most"],
    ["installed", "deployed", "built", "in place"],
    ["worldwide", "globally", "across the world"],
    ["receiving", "getting", "drawing", "attracting"],
    ["attention", "notice", "focus", "regard"],
    ["discussion", "debate", "conversation", "talk"],
    ["handle", "manage", "deal with", "address"],
    ["correctly", "properly", "accurately", "rightly"],
    ["convert", "turn", "change", "transform"],
    ["certainty", "assurance", "sureness"],
    ["occasionally", "sometimes", "now and then", "at times"],
    ["discarding", "dropping", "throwing away", "shedding"],
    ["succeeded", "worked", "gone through"],
    ["exist", "are present", "occur", "obtain"],
    ["achieved", "reached", "attained", "arrived at"],
    ["simpler", "easier", "more basic", "plainer"],
    ["tend", "are inclined", "are apt", "have a tendency"],
    ["resulting", "consequent", "ensuing", "following"],
    ["appear", "look", "seem", "come across"],
    ["record", "archive", "documentation", "register"],
    ["period", "era", "time", "span"],
    ["later", "subsequent", "following", "future"],
    ["chose", "elected", "opted", "decided"],
    ["preserve", "keep", "retain", "conserve"],
    ["actually", "in fact", "really", "genuinely"],
    ["bulk", "majority", "greater part", "mass"],
    ["output", "production", "yield", "product"],
    ["rates", "levels", "proportions", "frequencies"],
    ["below", "under", "beneath", "lower than"],
    ["working", "operating", "engaged", "laboring"],
    ["learned", "come to", "found", "discovered"],
    ["surviving", "extant", "remaining", "persisting"],
    ["evidence", "proof", "testimony", "data"],
    ["shift", "change", "move", "transition"],
    ["accepted", "received", "standard", "established"],
    ["account", "description", "narrative", "story"],
    ["substantially", "considerably", "greatly", "materially"],
    ["inform", "shape", "guide", "influence"],
    ["quantitative", "numerical", "statistical"],
    ["claims", "assertions", "statements", "contentions"],
    ["studying", "examining", "investigating", "researching"],
    ["rather than", "instead of", "as opposed to"],
    ["form", "make up", "constitute", "create"],
    ["base", "foundation", "bottom", "ground"],
    ["fatal", "lethal", "deadly", "mortal"],
    ["spanning", "covering", "ranging over", "crossing"],
    ["discovery", "finding", "detection", "identification"],
    ["assumptions", "presumptions", "premises", "beliefs"],
    ["reshaped", "recast", "remade", "reformed"],
    ["search", "hunt", "quest", "look"],
    ["several", "various", "a number of", "multiple"],
    ["channels", "routes", "paths", "avenues"],
    ["changes", "shifts", "alterations", "moves"],
    ["effect", "impact", "influence", "consequence"],
    ["decisions", "choices", "determinations", "calls"],
    ["levels", "amounts", "degrees", "measures"],
    ["forecasts", "projections", "predictions", "estimates"],
    ["current", "present", "existing", "prevailing"],
    ["errors", "mistakes", "faults", "slips"],
    ["debates", "arguments", "disputes", "discussions"],
    ["given", "particular", "specific", "certain"],
    ["aggressive", "forceful", "assertive", "strong"],
    ["unobservable", "unmeasurable", "hidden", "invisible"],
    # High-frequency function and content words. Coverage density drives the
    # achievable green fraction: with only rare words substitutable, most
    # positions fall back to an unbiased 50% and the z-score stays near zero.
    ["that", "which"],
    ["but", "yet", "though"],
    ["also", "as well", "too"],
    ["many", "numerous", "a great many"],
    ["some", "certain", "a few"],
    ["often", "frequently", "commonly", "regularly"],
    ["still", "nonetheless", "even now", "yet"],
    ["while", "whereas", "although", "even as"],
    ["about", "around", "roughly", "approximately"],
    ["must", "has to", "needs to", "is required to"],
    ["can", "is able to", "may"],
    ["make", "produce", "create", "generate"],
    ["use", "employ", "apply", "utilise"],
    ["show", "reveal", "display", "demonstrate"],
    ["need", "require", "demand", "call for"],
    ["help", "aid", "assist", "support"],
    ["keep", "retain", "hold", "maintain"],
    ["find", "locate", "discover", "identify"],
    ["give", "provide", "supply", "offer"],
    ["take", "accept", "receive", "obtain"],
    ["work", "function", "operate", "run"],
    ["look", "appear", "seem"],
    ["think", "believe", "hold", "reckon"],
    ["know", "understand", "recognize", "grasp"],
    ["become", "turn into", "grow into", "develop into"],
    ["mean", "signify", "denote", "indicate"],
    ["begin", "start", "commence", "open"],
    ["end", "finish", "conclude", "close"],
    ["allow", "permit", "enable", "let"],
    ["include", "contain", "comprise", "cover"],
    ["follow", "come after", "succeed", "trail"],
    ["consider", "regard", "deem", "view"],
    ["likely", "probable", "apt", "prone"],
    ["important", "crucial", "vital", "key"],
    ["large", "big", "sizeable", "substantial"],
    ["small", "little", "minor", "modest"],
    ["high", "elevated", "steep", "great"],
    ["low", "reduced", "modest", "slight"],
    ["new", "fresh", "recent", "novel"],
    ["old", "former", "prior", "earlier"],
    ["good", "sound", "solid", "strong"],
    ["long", "extended", "lengthy", "prolonged"],
    ["short", "brief", "quick", "compact"],
    ["early", "initial", "first", "opening"],
    ["late", "delayed", "later", "subsequent"],
    ["most", "the majority of", "nearly all"],
    ["more", "greater", "further", "additional"],
    ["very", "highly", "extremely", "particularly"],
    ["now", "currently", "at present", "today"],
    ["when", "once", "as soon as", "at the point"],
    ["if", "provided", "assuming", "in case"],
    ["through", "via", "by way of", "across"],
    ["between", "among", "amid", "across"],
    ["without", "lacking", "absent", "minus"],
    ["against", "versus", "opposed to", "counter to"],
    ["under", "beneath", "below", "underneath"],
    ["over", "above", "across", "beyond"],
    ["within", "inside", "in", "internal to"],
    ["during", "throughout", "over", "in the course of"],
    ["before", "prior to", "ahead of", "preceding"],
    ["after", "following", "subsequent to", "past"],
    ["because of", "owing to", "due to", "on account of"],
    ["result", "outcome", "consequence", "upshot"],
    ["reason", "cause", "grounds", "basis"],
    ["system", "framework", "structure", "arrangement"],
    ["method", "approach", "technique", "procedure"],
    ["process", "procedure", "operation", "routine"],
    ["question", "issue", "matter", "query"],
    ["answer", "response", "reply", "solution"],
    ["number", "count", "quantity", "figure"],
    ["amount", "quantity", "volume", "sum"],
    ["level", "degree", "extent", "measure"],
    ["value", "worth", "merit", "figure"],
    ["case", "instance", "example", "situation"],
    ["point", "aspect", "matter", "detail"],
    ["part", "portion", "section", "segment"],
    ["group", "set", "cluster", "collection"],
    ["area", "region", "zone", "field"],
    ["time", "period", "span", "interval"],
    ["place", "location", "site", "spot"],
    ["thing", "item", "object", "element"],
    ["people", "individuals", "persons", "folk"],
    ["work", "labor", "effort", "activity"],
]

# Word (lowercased, punctuation-stripped) -> its interchangeable group.
_SYNONYM_INDEX = {
    word.lower(): group for group in SYNONYM_GROUPS for word in group
}


class KGWWatermarkEmbedder:
    """Embeds a KGW watermark into text by biasing token choice toward green.

    This is the counterpart the benchmark needs: to prove a sanitizer reduces a
    watermark's detectability you must first hold text that genuinely carries
    one. Rather than simulating logit bias over a model vocabulary, this
    operates on the surface form. At each position it considers the original
    word plus its interchangeable synonyms and emits whichever is green given
    the previously emitted token, at a rate controlled by `strength`.

    Substitutions preserve meaning and capitalization, so the fixture reads as
    ordinary prose — which matters, because a sanitizer benchmarked against
    visibly mangled text would not be measuring anything realistic. Achieved
    z-score depends on passage length and how many words have synonym groups;
    `KGWStatisticalDetector` reports the actual value rather than an assumed one.
    """

    _TRAILING = ".,;:!?)\"'"
    _LEADING = "(\"'"

    def __init__(
        self,
        gamma: float = 0.5,
        hash_key: int = 15485863,
        strength: float = 1.0,
        seed: int | None = None,
    ):
        self.detector = KGWStatisticalDetector(gamma=gamma, hash_key=hash_key)
        self.strength = strength
        self._rng = random.Random(seed)

    def _split_affixes(self, token: str) -> tuple[str, str, str]:
        lead = ""
        while token and token[0] in self._LEADING:
            lead, token = lead + token[0], token[1:]
        trail = ""
        while token and token[-1] in self._TRAILING:
            trail, token = token[-1] + trail, token[:-1]
        return lead, token, trail

    @staticmethod
    def _match_case(source: str, replacement: str) -> str:
        if source.isupper() and len(source) > 1:
            return replacement.upper()
        if source[:1].isupper():
            return replacement[:1].upper() + replacement[1:]
        return replacement

    def _variants(self, token: str) -> list[str]:
        """Meaning- and case-preserving surface variants of a token."""
        lead, core, trail = self._split_affixes(token)
        if not core:
            return [token]
        group = _SYNONYM_INDEX.get(core.lower())
        if not group:
            return [token]
        # Original first, so it wins ties and unmatched words stay put.
        variants = [token]
        variants.extend(
            lead + self._match_case(core, alt) + trail
            for alt in group
            if alt.lower() != core.lower()
        )
        return variants

    def embed(self, text: str) -> str:
        """Return a watermarked rendering of `text` with meaning preserved.

        Uses a Viterbi pass rather than a greedy left-to-right choice. Green
        status is a property of the *pair* (previous, current), so the word
        chosen at position i determines which options are green at i+1. Greedy
        selection maximizes each step in isolation and leaves green pairs
        unclaimed; the DP maximizes the total green count over the whole
        sequence, which is what the z-score actually measures.
        """
        tokens = tokenize(text)
        if len(tokens) < 2:
            return text

        # Positions the caller chose to leave unwatermarked (strength < 1).
        options = [
            self._variants(tok) if self._rng.random() <= self.strength else [tok]
            for tok in tokens
        ]

        # best[j] = (green pairs so far, backpointer) for variant j at position i.
        best = [(0, -1) for _ in options[0]]
        backpointers: list[list[int]] = []

        for i in range(1, len(options)):
            prev_options, cur_options = options[i - 1], options[i]
            row: list[int] = []
            new_best = []
            for cur in cur_options:
                best_score, best_prev = None, 0
                for j, prev in enumerate(prev_options):
                    score = best[j][0] + (
                        1 if self.detector._get_greenlist_status(prev, cur) else 0
                    )
                    if best_score is None or score > best_score:
                        best_score, best_prev = score, j
                new_best.append((best_score, best_prev))
                row.append(best_prev)
            backpointers.append(row)
            best = new_best

        # Walk the backpointers from the highest-scoring final state.
        final = max(range(len(best)), key=lambda j: best[j][0])
        indices = [final]
        for i in range(len(backpointers) - 1, -1, -1):
            indices.append(backpointers[i][indices[-1]])
        indices.reverse()

        return " ".join(options[i][idx] for i, idx in enumerate(indices))

    def embed_tokens(self, tokens: Sequence[str]) -> list[str]:
        """Token-level embedding for synthetic sequences without natural text."""
        return tokenize(self.embed(" ".join(tokens)))

    def achievable_green_fraction(self, text: str) -> float:
        """Upper bound on green fraction for `text`, given its synonym coverage.

        Useful for understanding why a short or synonym-sparse passage cannot
        reach a high z-score no matter the embedding strength.
        """
        tokens = tokenize(text)
        if len(tokens) < 2:
            return 0.0
        reachable = sum(1 for t in tokens[1:] if len(self._variants(t)) > 1)
        # Positions with k variants are green with probability 1 - (1-gamma)^k.
        gamma = self.detector.gamma
        plain = len(tokens) - 1 - reachable
        expected = reachable * (1 - (1 - gamma) ** 3) + plain * gamma
        return expected / (len(tokens) - 1)
