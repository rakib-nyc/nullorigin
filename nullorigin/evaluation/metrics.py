"""
Evaluation metrics: z-score, PSNR, SSIM, perplexity, semantic similarity.

Every metric here reports which implementation produced it. Where a
reference-grade metric requires a heavy optional dependency (torch,
transformers, sentence-transformers), an explicit lightweight fallback is used
and labelled as such — a lexical-overlap score is never reported as BERTScore,
and an n-gram entropy is never reported as GPT-2 perplexity.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from nullorigin.engines.text.kgw_detector import KGWStatisticalDetector, tokenize

try:
    from scipy.ndimage import uniform_filter
except ImportError:  # scipy is a declared dependency
    uniform_filter = None


@dataclass
class MetricResult:
    """A metric value plus the name of the implementation that produced it."""

    value: float
    method: str
    exact: bool

    def __float__(self) -> float:
        return float(self.value)

    def __repr__(self) -> str:
        tag = "" if self.exact else " (approximate)"
        return f"{self.value:.4f} [{self.method}{tag}]"


# ---------------------------------------------------------------------------
# Text metrics
# ---------------------------------------------------------------------------

def calculate_text_z_score(
    tokens_or_text, gamma: float = 0.5, hash_key: int = 15485863
) -> float:
    """KGW z-score for a token list or raw string."""
    detector = KGWStatisticalDetector(gamma=gamma, hash_key=hash_key)
    tokens = tokenize(tokens_or_text) if isinstance(tokens_or_text, str) else list(tokens_or_text)
    z_score, _, _ = detector.calculate_z_score(tokens)
    return z_score


def _ngrams(tokens: Sequence[str], n: int) -> list[tuple]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def semantic_similarity(reference: str, candidate: str) -> MetricResult:
    """Semantic similarity between two texts, in [0, 1].

    Uses sentence-transformers cosine similarity when available. Otherwise
    falls back to a token-level F1 over unigrams and bigrams, reported as
    `lexical_f1` and flagged inexact — it measures surface overlap, which is a
    *lower* bound on semantic preservation and will understate a good
    paraphrase.
    """
    if not reference or not candidate:
        return MetricResult(0.0, "empty_input", exact=True)

    try:
        from sentence_transformers import util

        model = _load_sentence_model()
        if model is not None:
            embeddings = model.encode([reference, candidate], convert_to_tensor=True)
            score = float(util.cos_sim(embeddings[0], embeddings[1]).item())
            return MetricResult(score, "sentence_transformers_cosine", exact=True)
    except Exception:
        # A half-installed or ABI-mismatched sentence-transformers raises
        # ValueError, not ImportError. An optional dependency must never take
        # the metric down with it; fall through to the lexical path.
        pass

    ref_tokens = [t.lower() for t in tokenize(reference)]
    cand_tokens = [t.lower() for t in tokenize(candidate)]
    if not ref_tokens or not cand_tokens:
        return MetricResult(0.0, "lexical_f1", exact=False)

    scores = []
    for n in (1, 2):
        ref_ng = Counter(_ngrams(ref_tokens, n))
        cand_ng = Counter(_ngrams(cand_tokens, n))
        if not ref_ng or not cand_ng:
            continue
        overlap = sum((ref_ng & cand_ng).values())
        precision = overlap / max(sum(cand_ng.values()), 1)
        recall = overlap / max(sum(ref_ng.values()), 1)
        scores.append(
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

    return MetricResult(sum(scores) / len(scores) if scores else 0.0, "lexical_f1", exact=False)


_SENTENCE_MODEL = None
_SENTENCE_MODEL_TRIED = False


def _load_sentence_model():
    """Load and cache the sentence-transformers model, or return None."""
    global _SENTENCE_MODEL, _SENTENCE_MODEL_TRIED
    if _SENTENCE_MODEL_TRIED:
        return _SENTENCE_MODEL
    _SENTENCE_MODEL_TRIED = True
    try:
        from sentence_transformers import SentenceTransformer

        _SENTENCE_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        # Network unavailable, no torch, or model not cached locally.
        _SENTENCE_MODEL = None
    return _SENTENCE_MODEL


def perplexity(text: str, model_name: str = "gpt2") -> MetricResult:
    """Perplexity of `text`.

    Returns true GPT-2 perplexity when torch + transformers are installed and
    the weights are available locally. Otherwise returns a unigram-entropy
    proxy labelled `unigram_entropy_proxy` and flagged inexact — it is *not*
    comparable to published PPL figures and is only meaningful as a relative
    before/after signal within one benchmark run.
    """
    if not text or not text.strip():
        return MetricResult(0.0, "empty_input", exact=True)

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
        model.eval()
        encodings = tok(text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            out = model(**encodings, labels=encodings["input_ids"])
        return MetricResult(float(torch.exp(out.loss).item()), f"{model_name}_ppl", exact=True)
    except Exception:
        pass

    tokens = [t.lower() for t in tokenize(text)]
    if len(tokens) < 2:
        return MetricResult(0.0, "unigram_entropy_proxy", exact=False)
    counts = Counter(tokens)
    total = sum(counts.values())
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    return MetricResult(2.0**entropy, "unigram_entropy_proxy", exact=False)


# ---------------------------------------------------------------------------
# Image metrics
# ---------------------------------------------------------------------------

def calculate_psnr(original: np.ndarray, sanitized: np.ndarray, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB. Returns inf for identical inputs."""
    original = np.asarray(original, dtype=np.float64)
    sanitized = np.asarray(sanitized, dtype=np.float64)
    if original.shape != sanitized.shape:
        raise ValueError(f"shape mismatch: {original.shape} vs {sanitized.shape}")
    mse = np.mean((original - sanitized) ** 2)
    if mse == 0:
        return float("inf")
    return float(20.0 * math.log10(data_range / math.sqrt(mse)))


def _uniform_filter(array: np.ndarray, size: int) -> np.ndarray:
    """Local mean over a size x size window, with a numpy fallback."""
    if uniform_filter is not None:
        return uniform_filter(array, size=size, mode="reflect")
    # Separable box filter via cumulative sums along each axis.
    pad = size // 2
    padded = np.pad(array, pad, mode="reflect")
    out = np.empty_like(array)
    for i in range(array.shape[0]):
        for j in range(array.shape[1]):
            out[i, j] = padded[i : i + size, j : j + size].mean()
    return out


def calculate_ssim(
    img1: np.ndarray, img2: np.ndarray, data_range: float = 255.0, win_size: int = 7
) -> float:
    """Structural similarity index (Wang et al. 2004).

    Computes local statistics over a genuine 2D sliding window. Multi-channel
    inputs are scored per channel and averaged, matching the standard
    convention.
    """
    img1 = np.asarray(img1, dtype=np.float64)
    img2 = np.asarray(img2, dtype=np.float64)
    if img1.shape != img2.shape:
        raise ValueError(f"shape mismatch: {img1.shape} vs {img2.shape}")

    if img1.ndim == 3:
        return float(
            np.mean(
                [
                    calculate_ssim(img1[..., c], img2[..., c], data_range, win_size)
                    for c in range(img1.shape[-1])
                ]
            )
        )
    if img1.ndim != 2:
        raise ValueError(f"expected a 2D or 3D array, got {img1.ndim}D")

    # The window must fit inside the image, and an odd size keeps it centered.
    win_size = min(win_size, img1.shape[0], img1.shape[1])
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        # Too small for local statistics; fall back to a global comparison.
        denom = (img1.var() + img2.var()) or 1.0
        return float(1.0 - np.mean((img1 - img2) ** 2) / denom)

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    mu1 = _uniform_filter(img1, win_size)
    mu2 = _uniform_filter(img2, win_size)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    # Unbiased (N/(N-1)) variance, as in the reference implementation.
    npix = win_size**2
    cov_norm = npix / (npix - 1)
    sigma1_sq = cov_norm * (_uniform_filter(img1 * img1, win_size) - mu1_sq)
    sigma2_sq = cov_norm * (_uniform_filter(img2 * img2, win_size) - mu2_sq)
    sigma12 = cov_norm * (_uniform_filter(img1 * img2, win_size) - mu1_mu2)

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = numerator / denominator

    # Crop the border where the window ran off the edge.
    pad = win_size // 2
    return float(np.mean(ssim_map[pad:-pad, pad:-pad])) if pad else float(np.mean(ssim_map))


def image_arrays(image_bytes: bytes) -> np.ndarray:
    """Decode image bytes into a float64 array for metric computation."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        return np.asarray(img.convert("RGB")).astype(np.float64)


def align_for_comparison(a: np.ndarray, b: np.ndarray):
    """Center-crop two arrays to their common size.

    The sanitizer's `trim` crop mode intentionally returns a slightly smaller
    image, so a naive shape check would report "incomparable" for output that is
    in fact pixel-identical over the retained region. Comparing the common
    center measures the distortion that was actually applied.
    """
    if a.shape == b.shape:
        return a, b
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])

    def center(arr: np.ndarray) -> np.ndarray:
        top = (arr.shape[0] - h) // 2
        left = (arr.shape[1] - w) // 2
        return arr[top : top + h, left : left + w]

    return center(a), center(b)
