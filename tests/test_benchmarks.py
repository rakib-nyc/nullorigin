"""
Benchmark harness, metrics, and dataset tests.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import json

import numpy as np
import pytest

from nullorigin.engines.text.kgw_detector import KGWStatisticalDetector, KGWWatermarkEmbedder
from nullorigin.evaluation.datasets import (
    build_image_dataset,
    build_text_dataset,
    load_image_samples,
    load_text_samples,
)
from nullorigin.evaluation.metrics import (
    align_for_comparison,
    calculate_psnr,
    calculate_ssim,
    calculate_text_z_score,
    perplexity,
    semantic_similarity,
)
from nullorigin.evaluation.runner import build_watermarked_corpus, run_benchmarks

# ---------------------------------------------------------------------------
# SSIM / PSNR correctness
# ---------------------------------------------------------------------------

def test_ssim_of_identical_images_is_one():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 64)).astype(np.float64)
    assert calculate_ssim(a, a) == pytest.approx(1.0, abs=1e-9)


def test_psnr_of_identical_images_is_infinite():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (32, 32)).astype(np.float64)
    assert calculate_psnr(a, a) == float("inf")


def test_ssim_degrades_monotonically_with_noise():
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (96, 96)).astype(np.float64)
    scores = [
        calculate_ssim(base, np.clip(base + rng.normal(0, sigma, base.shape), 0, 255))
        for sigma in (1, 5, 20, 60)
    ]
    assert scores == sorted(scores, reverse=True), scores
    assert scores[0] > 0.99
    assert scores[-1] < 0.85


def test_ssim_matches_analytic_value_for_additive_noise():
    """Pin the implementation to the closed-form SSIM for white noise.

    On a uniform-random image the luminance term is ~1 and local variances are
    known, so SSIM reduces to (2*s1 + C2) / (s1 + s1 + sn + C2). This is the
    check that would have caught the old 1D-convolve implementation, which
    reported ~0.96 regardless of noise level.
    """
    rng = np.random.default_rng(9)
    base = rng.uniform(0, 255, (256, 256))
    sigma = 40.0
    noisy = base + rng.normal(0, sigma, base.shape)

    s1 = base.var()
    sn = sigma**2
    C2 = (0.03 * 255) ** 2
    expected = (2 * s1 + C2) / (2 * s1 + sn + C2)

    assert calculate_ssim(base, noisy) == pytest.approx(expected, rel=0.05)


def test_ssim_agrees_with_a_brute_force_reference():
    """Cross-check the vectorized filter against a naive windowed loop."""
    rng = np.random.default_rng(11)
    a = rng.uniform(0, 255, (40, 40))
    b = a + rng.normal(0, 15, a.shape)
    win, C1, C2 = 7, (0.01 * 255) ** 2, (0.03 * 255) ** 2
    pad = win // 2

    values = []
    for i in range(pad, a.shape[0] - pad):
        for j in range(pad, a.shape[1] - pad):
            wa = a[i - pad : i + pad + 1, j - pad : j + pad + 1]
            wb = b[i - pad : i + pad + 1, j - pad : j + pad + 1]
            mu1, mu2 = wa.mean(), wb.mean()
            v1, v2 = wa.var(ddof=1), wb.var(ddof=1)
            cov = ((wa - mu1) * (wb - mu2)).sum() / (win * win - 1)
            values.append(
                ((2 * mu1 * mu2 + C1) * (2 * cov + C2))
                / ((mu1**2 + mu2**2 + C1) * (v1 + v2 + C2))
            )

    assert calculate_ssim(a, b) == pytest.approx(float(np.mean(values)), rel=1e-6)


def test_ssim_of_unrelated_images_is_low():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 255, (64, 64)).astype(np.float64)
    b = rng.integers(0, 255, (64, 64)).astype(np.float64)
    assert calculate_ssim(a, b) < 0.2


def test_ssim_matches_reference_on_a_known_case():
    """A constant offset has a closed-form SSIM under the standard formula."""
    a = np.full((64, 64), 100.0)
    b = np.full((64, 64), 110.0)
    # Zero variance everywhere: contrast/structure terms are 1, luminance drops.
    C1 = (0.01 * 255) ** 2
    expected = (2 * 100 * 110 + C1) / (100**2 + 110**2 + C1)
    assert calculate_ssim(a, b) == pytest.approx(expected, rel=1e-6)


def test_ssim_handles_multichannel():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 255, (48, 48, 3)).astype(np.float64)
    assert calculate_ssim(a, a) == pytest.approx(1.0, abs=1e-9)


def test_ssim_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        calculate_ssim(np.zeros((10, 10)), np.zeros((12, 12)))


def test_align_for_comparison_center_crops():
    a = np.arange(100).reshape(10, 10).astype(float)
    b = np.arange(64).reshape(8, 8).astype(float)
    ca, cb = align_for_comparison(a, b)
    assert ca.shape == cb.shape == (8, 8)


def test_psnr_decreases_with_noise():
    rng = np.random.default_rng(4)
    base = rng.integers(0, 255, (64, 64)).astype(np.float64)
    low = calculate_psnr(base, np.clip(base + rng.normal(0, 1, base.shape), 0, 255))
    high = calculate_psnr(base, np.clip(base + rng.normal(0, 30, base.shape), 0, 255))
    assert low > high


# ---------------------------------------------------------------------------
# Metric honesty
# ---------------------------------------------------------------------------

def test_semantic_similarity_reports_its_method():
    result = semantic_similarity("The cat sat on the mat.", "The cat sat on the mat.")
    assert result.method
    # Whichever backend ran, identical inputs must score at the top.
    assert result.value > 0.95


def test_semantic_similarity_is_labelled_when_approximate():
    """A lexical fallback must never be presented as a neural metric."""
    result = semantic_similarity("alpha beta gamma", "delta epsilon zeta")
    if not result.exact:
        assert result.method == "lexical_f1"
    assert result.value < 0.5


def test_perplexity_reports_its_method():
    result = perplexity("The quick brown fox jumps over the lazy dog repeatedly.")
    assert result.method
    if not result.exact:
        assert result.method == "unigram_entropy_proxy"


def test_metric_result_repr_flags_approximation():
    result = semantic_similarity("one two three", "one two four")
    text = repr(result)
    assert result.method in text
    if not result.exact:
        assert "approximate" in text


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def test_text_dataset_samples_are_actually_watermarked(tmp_path):
    build_text_dataset(tmp_path)
    samples = load_text_samples(tmp_path)
    assert len(samples) >= 5

    detector = KGWStatisticalDetector(gamma=0.5, threshold=4.0)
    watermarked = [s for s in samples if s.get("z_score_at_creation") is not None]
    assert watermarked
    for sample in watermarked:
        result = detector.detect(sample["watermarked_text"])
        assert result.is_watermarked, f"{sample['id']} is not detectable"
        assert result.z_score == pytest.approx(sample["z_score_at_creation"], abs=1e-3)


def test_text_dataset_originals_are_not_watermarked(tmp_path):
    build_text_dataset(tmp_path)
    detector = KGWStatisticalDetector(gamma=0.5, threshold=4.0)
    for sample in load_text_samples(tmp_path):
        if sample.get("z_score_at_creation") is None:
            continue
        assert not detector.detect(sample["text"]).is_watermarked


def test_image_dataset_carries_provenance(tmp_path):
    from nullorigin.engines.media.c2pa_remover import inspect_metadata

    build_image_dataset(tmp_path)
    samples = {s["id"]: s for s in load_image_samples(tmp_path)}
    assert "c2pa_tagged.png" in samples
    meta = inspect_metadata(samples["c2pa_tagged.png"]["bytes"])
    assert "c2pa.manifest" in meta["text_chunks"]

    assert "exif_tagged.jpg" in samples
    assert inspect_metadata(samples["exif_tagged.jpg"]["bytes"])["exif"]


def test_dataset_json_is_valid_and_documented(tmp_path):
    path = build_text_dataset(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == "nullorigin.dataset.text/1"
    assert payload["description"]


def test_build_watermarked_corpus_is_reproducible():
    texts = ["The measurement of a system inevitably perturbs the system being measured."]
    a = build_watermarked_corpus(texts)
    b = build_watermarked_corpus(texts)
    assert a[0]["watermarked_text"] == b[0]["watermarked_text"]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def test_runner_produces_measured_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NULLORIGIN_PARAPHRASER_BACKEND", "none")
    report = run_benchmarks(dataset_path=str(tmp_path / "datasets"))

    assert report.text and report.media and report.audio
    assert report.verdicts["text"]["samples"] == len(report.text)
    assert "overall_pass" in report.verdicts


def test_runner_reports_failure_when_watermark_survives(tmp_path, monkeypatch):
    """With no rewrite backend the statistical watermark must remain, and the
    report must say so rather than claiming success."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NULLORIGIN_PARAPHRASER_BACKEND", "none")
    report = run_benchmarks(dataset_path=str(tmp_path / "datasets"), sections=["text"])

    assert report.verdicts["text"]["still_detected"] > 0
    assert report.verdicts["text"]["pass_no_detection"] is False
    assert report.verdicts["overall_pass"] is False


def test_runner_unicode_layer_always_passes(tmp_path, monkeypatch):
    """Unicode purging needs no backend, so it must succeed unconditionally."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NULLORIGIN_PARAPHRASER_BACKEND", "none")
    report = run_benchmarks(dataset_path=str(tmp_path / "datasets"), sections=["text"])
    assert report.verdicts["text"]["invisible_chars_remaining"] == 0
    assert report.verdicts["text"]["pass_unicode_purge"] is True


def test_runner_media_meets_quality_thresholds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = run_benchmarks(dataset_path=str(tmp_path / "datasets"), sections=["media"])
    assert report.verdicts["media"]["pass_metadata"] is True
    assert report.verdicts["media"]["pass_ssim"] is True
    assert report.verdicts["media"]["pass_psnr"] is True


def test_runner_writes_json_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NULLORIGIN_PARAPHRASER_BACKEND", "none")
    out = tmp_path / "report.json"
    run_benchmarks(
        dataset_path=str(tmp_path / "datasets"), output_json=str(out), sections=["media"]
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["media"]
    assert payload["thresholds"]["image_ssim_min"] == 0.95


def test_z_score_reduction_is_measurable_end_to_end():
    """Rewriting must move the z-score; that is the whole premise of the tool."""
    from nullorigin.evaluation.datasets import SOURCE_TEXTS

    # Detection requires a few hundred tokens; z grows as sqrt(T).
    text = SOURCE_TEXTS[3]
    detector = KGWStatisticalDetector(gamma=0.5)
    watermarked = KGWWatermarkEmbedder(gamma=0.5, seed=4).embed(text)

    z_watermarked = calculate_text_z_score(watermarked)
    z_original = calculate_text_z_score(text)
    assert z_watermarked > z_original
    assert detector.detect(watermarked).is_watermarked

    # A full rewrite back to unwatermarked prose collapses the score.
    assert not detector.detect(text).is_watermarked
