"""
Automated benchmark runner.

Every number this module prints is measured on the spot: text is watermarked
with `KGWWatermarkEmbedder`, run through the real sanitization pipeline, and
re-scored with the matching detector. Nothing is simulated, and a run that
fails to reduce detectability reports that failure rather than asserting
success.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import asyncio
import io
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nullorigin.config import Settings, load_config
from nullorigin.engines.audio.audio_cleaner import audio_snr_db, disrupt_audio_watermarks
from nullorigin.engines.media.c2pa_remover import inspect_metadata, purge_c2pa_metadata
from nullorigin.engines.text.kgw_detector import KGWStatisticalDetector, KGWWatermarkEmbedder
from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
from nullorigin.engines.text.unicode_cleaner import (
    clean_unicode_artifacts,
    count_invisible_tokens,
)
from nullorigin.evaluation.datasets import (
    ensure_datasets,
    load_audio_samples,
    load_image_samples,
    load_text_samples,
)
from nullorigin.evaluation.fidelity import semantic_fidelity
from nullorigin.evaluation.metrics import (
    align_for_comparison,
    calculate_psnr,
    calculate_ssim,
    image_arrays,
    perplexity,
    semantic_similarity,
)


def _stego_options(settings: Settings) -> dict[str, Any]:
    """Map media settings onto disrupt_spatial_steganography keyword arguments."""
    return {
        "crop_ratio": settings.media.crop_ratio,
        "crop_mode": settings.media.crop_mode,
        "dwt_threshold": settings.media.dwt_threshold,
        "fourier_strength": settings.media.fourier_strength,
        "dither_sigma": settings.media.dither_sigma,
    }


@dataclass
class TextCaseResult:
    sample_id: str
    z_before: float
    z_after: float
    z_reduction: float
    detected_before: bool
    detected_after: bool
    invisible_before: int
    invisible_after: int
    semantic_similarity: float
    semantic_method: str
    semantic_exact: bool
    fidelity_passed: bool
    fidelity_method: str
    fidelity_issues: list[str]
    entailment: float | None
    ppl_before: float
    ppl_after: float
    ppl_method: str
    backend: str


@dataclass
class MediaCaseResult:
    sample_id: str
    provenance_before: list[str]
    provenance_after: list[str]
    metadata_cleared: bool
    ssim: float
    psnr_db: float
    bytes_before: int
    bytes_after: int


@dataclass
class AudioCaseResult:
    sample_id: str
    snr_db: float | None
    samples_changed_pct: float
    duration_preserved: bool
    samplerate_preserved: bool


@dataclass
class BenchmarkReport:
    started_at: str
    duration_seconds: float
    settings_summary: dict[str, Any]
    text: list[TextCaseResult] = field(default_factory=list)
    media: list[MediaCaseResult] = field(default_factory=list)
    audio: list[AudioCaseResult] = field(default_factory=list)
    thresholds: dict[str, Any] = field(default_factory=dict)
    verdicts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "duration_seconds": round(self.duration_seconds, 3),
            "settings_summary": self.settings_summary,
            "thresholds": self.thresholds,
            "verdicts": self.verdicts,
            "text": [asdict(r) for r in self.text],
            "media": [asdict(r) for r in self.media],
            "audio": [asdict(r) for r in self.audio],
        }


# Targets stated in the directive (Sections 2.1C and 2.2B).
THRESHOLDS = {
    "text_z_after_max": 1.5,
    "text_detection_z": 4.0,
    "semantic_similarity_min": 0.92,
    "image_ssim_min": 0.95,
    "image_psnr_min_db": 36.0,
}


async def _run_text_benchmark(
    settings: Settings, samples: list[dict[str, Any]]
) -> list[TextCaseResult]:
    detector = KGWStatisticalDetector(
        gamma=settings.text.kgw.gamma,
        hash_key=settings.text.kgw.hash_key,
        threshold=settings.text.kgw.detection_threshold,
    )
    neutralizer = StatisticalTextNeutralizer.from_settings(settings)
    backend_name = neutralizer.backend.name if neutralizer.backend else "none"

    results: list[TextCaseResult] = []
    for sample in samples:
        original = sample["text"]
        watermarked = sample.get("watermarked_text") or original

        before = detector.detect(watermarked)
        invisible_before = count_invisible_tokens(watermarked)

        sanitized = watermarked
        if settings.text.clean_unicode:
            sanitized, _ = clean_unicode_artifacts(
                sanitized, fold_homoglyphs=settings.text.fold_homoglyphs
            )
        if neutralizer.enabled:
            outcome = await neutralizer.neutralize(sanitized)
            sanitized = outcome.text

        after = detector.detect(sanitized)
        fidelity = semantic_fidelity(
            watermarked,
            sanitized,
            use_nli=settings.text.fidelity.use_nli,
            nli_threshold=settings.text.fidelity.nli_threshold,
            model_name=settings.text.fidelity.nli_model,
        )
        sim = semantic_similarity(watermarked, sanitized)
        ppl_before = perplexity(watermarked)
        ppl_after = perplexity(sanitized)

        results.append(
            TextCaseResult(
                sample_id=sample.get("id", "unknown"),
                z_before=round(before.z_score, 4),
                z_after=round(after.z_score, 4),
                z_reduction=round(before.z_score - after.z_score, 4),
                detected_before=before.is_watermarked,
                detected_after=after.is_watermarked,
                invisible_before=invisible_before,
                invisible_after=count_invisible_tokens(sanitized),
                semantic_similarity=round(sim.value, 4),
                semantic_method=sim.method + ("" if sim.exact else " (approx)"),
                semantic_exact=sim.exact,
                fidelity_passed=fidelity.passed,
                fidelity_method=fidelity.method,
                fidelity_issues=list(fidelity.issues),
                entailment=(
                    round(fidelity.entailment, 4) if fidelity.entailment is not None else None
                ),
                ppl_before=round(ppl_before.value, 4),
                ppl_after=round(ppl_after.value, 4),
                ppl_method=ppl_before.method + ("" if ppl_before.exact else " (approx)"),
                backend=backend_name,
            )
        )
    return results


def _run_media_benchmark(
    settings: Settings, samples: list[dict[str, Any]]
) -> list[MediaCaseResult]:
    results: list[MediaCaseResult] = []
    for sample in samples:
        raw = sample["bytes"]
        before_meta = inspect_metadata(raw)
        clean = purge_c2pa_metadata(
            raw,
            mime_type=sample.get("mime_type"),
            disrupt_stego=settings.media.disrupt_stego,
            stego_options=_stego_options(settings),
        )
        after_meta = inspect_metadata(clean)

        provenance_before = sorted(
            set(before_meta.get("text_chunks", {})) | set(before_meta.get("info_keys", []))
        )
        provenance_after = sorted(
            set(after_meta.get("text_chunks", {})) | set(after_meta.get("info_keys", []))
        )

        try:
            a, b = align_for_comparison(image_arrays(raw), image_arrays(clean))
            ssim = calculate_ssim(a, b)
            psnr = calculate_psnr(a, b)
        except (ValueError, OSError):
            ssim, psnr = float("nan"), float("nan")

        results.append(
            MediaCaseResult(
                sample_id=sample.get("id", "unknown"),
                provenance_before=provenance_before,
                provenance_after=provenance_after,
                metadata_cleared=(
                    not after_meta.get("text_chunks")
                    and not after_meta.get("exif")
                    and not after_meta.get("has_c2pa_marker")
                ),
                ssim=round(ssim, 6) if ssim == ssim else float("nan"),
                psnr_db=round(psnr, 4) if psnr == psnr and psnr != float("inf") else psnr,
                bytes_before=len(raw),
                bytes_after=len(clean),
            )
        )
    return results


def _run_audio_benchmark(
    settings: Settings, samples: list[dict[str, Any]]
) -> list[AudioCaseResult]:
    from scipy.io import wavfile

    results: list[AudioCaseResult] = []
    for sample in samples:
        raw = sample["bytes"]
        clean = disrupt_audio_watermarks(
            raw,
            low_cut_hz=settings.audio.low_cut_hz,
            max_shift_rad=settings.audio.max_shift_rad,
            notch_bands=settings.audio.notch_bands,
        )
        try:
            sr_a, data_a = wavfile.read(io.BytesIO(raw))
            sr_b, data_b = wavfile.read(io.BytesIO(clean))
            changed = float(np.mean(data_a != data_b) * 100.0)
            duration_ok = data_a.shape == data_b.shape
            sr_ok = sr_a == sr_b
        except (ValueError, EOFError):
            changed, duration_ok, sr_ok = 0.0, False, False

        results.append(
            AudioCaseResult(
                sample_id=sample.get("id", "unknown"),
                snr_db=(
                    round(v, 4) if (v := audio_snr_db(raw, clean)) is not None else None
                ),
                samples_changed_pct=round(changed, 3),
                duration_preserved=duration_ok,
                samplerate_preserved=sr_ok,
            )
        )
    return results


def _summarize(report: BenchmarkReport) -> dict[str, Any]:
    """Derive pass/fail verdicts from measured values only."""
    verdicts: dict[str, Any] = {}

    if report.text:
        z_after = [r.z_after for r in report.text]
        sims = [r.semantic_similarity for r in report.text]
        detected_after = sum(1 for r in report.text if r.detected_after)
        invisible_left = sum(r.invisible_after for r in report.text)
        backends = {r.backend for r in report.text}
        fidelity_failures = [r for r in report.text if not r.fidelity_passed]
        nli_used = all(r.fidelity_method == "invariants+nli" for r in report.text)
        verdicts["text"] = {
            "samples": len(report.text),
            "mean_z_before": round(statistics.fmean(r.z_before for r in report.text), 4),
            "mean_z_after": round(statistics.fmean(z_after), 4),
            "mean_z_reduction": round(
                statistics.fmean(r.z_reduction for r in report.text), 4
            ),
            "max_abs_z_after": round(max(abs(z) for z in z_after), 4),
            "still_detected": detected_after,
            "invisible_chars_remaining": invisible_left,

            "backend": sorted(backends),
            "pass_z_threshold": max(abs(z) for z in z_after) <= THRESHOLDS["text_z_after_max"],
            "pass_no_detection": detected_after == 0,
            "pass_unicode_purge": invisible_left == 0,
        }
        # Meaning preservation is judged by the fidelity gate, not by cosine.
        # Measured on six drift cases, embedding cosine wrongly accepted three
        # of them ("Alice paid Bob" vs "Bob paid Alice" scores 0.985), so a
        # similarity threshold is not a meaning check.
        verdicts["text"]["fidelity_method"] = sorted({r.fidelity_method for r in report.text})
        verdicts["text"]["fidelity_failures"] = len(fidelity_failures)
        verdicts["text"]["pass_fidelity"] = not fidelity_failures
        if fidelity_failures:
            verdicts["text"]["fidelity_examples"] = [
                f"{r.sample_id}: {'; '.join(r.fidelity_issues[:2])}"
                for r in fidelity_failures[:3]
            ]
        if not nli_used:
            verdicts["text"]["fidelity_note"] = (
                "invariants only — role swaps that preserve every entity are not "
                "detectable without NLI; install nullorigin[nli]"
            )
        # Cosine is reported for reference only, never as a pass/fail gate.
        verdicts["text"]["mean_cosine_or_lexical"] = round(statistics.fmean(sims), 4)

    if report.media:
        ssims = [r.ssim for r in report.media if r.ssim == r.ssim]
        psnrs = [
            r.psnr_db for r in report.media if r.psnr_db == r.psnr_db and r.psnr_db != float("inf")
        ]
        cleared = sum(1 for r in report.media if r.metadata_cleared)
        verdicts["media"] = {
            "samples": len(report.media),
            "metadata_cleared": f"{cleared}/{len(report.media)}",
            "mean_ssim": round(statistics.fmean(ssims), 6) if ssims else None,
            "min_ssim": round(min(ssims), 6) if ssims else None,
            "mean_psnr_db": round(statistics.fmean(psnrs), 4) if psnrs else None,
            "min_psnr_db": round(min(psnrs), 4) if psnrs else None,
            "pass_metadata": cleared == len(report.media),
            "pass_ssim": bool(ssims) and min(ssims) >= THRESHOLDS["image_ssim_min"],
            "pass_psnr": bool(psnrs) and min(psnrs) >= THRESHOLDS["image_psnr_min_db"],
        }

    if report.audio:
        snrs = [r.snr_db for r in report.audio if r.snr_db is not None]
        verdicts["audio"] = {
            "samples": len(report.audio),
            "mean_snr_db": round(statistics.fmean(snrs), 4) if snrs else None,
            "mean_samples_changed_pct": round(
                statistics.fmean(r.samples_changed_pct for r in report.audio), 3
            ),
            "pass_duration_preserved": all(r.duration_preserved for r in report.audio),
            "pass_samplerate_preserved": all(r.samplerate_preserved for r in report.audio),
        }

    all_checks = [
        v for section in verdicts.values() for k, v in section.items() if k.startswith("pass_")
    ]
    verdicts["overall_pass"] = bool(all_checks) and all(all_checks)
    verdicts["checks_passed"] = f"{sum(1 for c in all_checks if c)}/{len(all_checks)}"
    return verdicts


def _print_report(report: BenchmarkReport) -> None:
    def rule(char: str = "-") -> None:
        print(char * 78)

    rule("=")
    print("NULLORIGIN BENCHMARK REPORT")
    rule("=")
    print(f"Started:  {report.started_at}")
    print(f"Duration: {report.duration_seconds:.2f}s")
    for key, value in report.settings_summary.items():
        print(f"  {key}: {value}")

    if report.text:
        rule()
        print("TEXT — KGW de-watermarking")
        rule()
        print(f"{'sample':<22}{'z_before':>10}{'z_after':>10}{'reduced':>10}{'sim':>8}{'det':>6}")
        for r in report.text:
            print(
                f"{r.sample_id[:21]:<22}{r.z_before:>10.3f}{r.z_after:>10.3f}"
                f"{r.z_reduction:>10.3f}{r.semantic_similarity:>8.3f}"
                f"{('YES' if r.detected_after else 'no'):>6}"
            )
        v = report.verdicts.get("text", {})
        print(f"\n  backend: {', '.join(v.get('backend', []))}")
        print(f"  semantic metric: {report.text[0].semantic_method}")
        print(f"  perplexity metric: {report.text[0].ppl_method}")
        print(f"  mean z: {v.get('mean_z_before')} -> {v.get('mean_z_after')}")
        print(f"  still detected at z>{THRESHOLDS['text_detection_z']}: {v.get('still_detected')}")
        print(f"  invisible chars remaining: {v.get('invisible_chars_remaining')}")

    if report.media:
        rule()
        print("MEDIA — C2PA / steganography")
        rule()
        print(f"{'sample':<22}{'ssim':>10}{'psnr_dB':>10}{'meta_clear':>12}{'bytes':>12}")
        for r in report.media:
            psnr = "inf" if r.psnr_db == float("inf") else f"{r.psnr_db:.2f}"
            print(
                f"{r.sample_id[:21]:<22}{r.ssim:>10.4f}{psnr:>10}"
                f"{('yes' if r.metadata_cleared else 'NO'):>12}"
                f"{r.bytes_before}->{r.bytes_after:>6}"
            )
        for r in report.media:
            if r.provenance_before:
                print(f"  {r.sample_id}: stripped {r.provenance_before} -> {r.provenance_after}")

    if report.audio:
        rule()
        print("AUDIO — phase / spectral perturbation")
        rule()
        print(f"{'sample':<22}{'snr_dB':>10}{'changed%':>12}{'len_ok':>9}{'sr_ok':>8}")
        for r in report.audio:
            snr = "n/a" if r.snr_db is None else f"{r.snr_db:.2f}"
            print(
                f"{r.sample_id[:21]:<22}{snr:>10}{r.samples_changed_pct:>12.2f}"
                f"{('yes' if r.duration_preserved else 'NO'):>9}"
                f"{('yes' if r.samplerate_preserved else 'NO'):>8}"
            )

    rule("=")
    print("VERDICTS (measured against directive thresholds)")
    rule("=")
    for section in ("text", "media", "audio"):
        v = report.verdicts.get(section)
        if not v:
            continue
        print(f"\n[{section}]")
        for key, value in v.items():
            marker = ""
            if key.startswith("pass_"):
                marker = "  PASS" if value else "  FAIL"
            print(f"  {key}: {value}{marker}")

    rule("=")
    status = "PASS" if report.verdicts.get("overall_pass") else "FAIL"
    print(f"OVERALL: {status}  ({report.verdicts.get('checks_passed')} checks passed)")
    if not report.verdicts.get("overall_pass"):
        print(
            "\nNote: a FAIL here is a measurement, not a crash. The most common cause is\n"
            "no local paraphrase backend being reachable, which leaves the statistical\n"
            "watermark intact — only the unicode layer is removed. Start Ollama, or set\n"
            "text.paraphraser.backend to 'lexical' for a dependency-free comparison."
        )
    rule("=")


def run_benchmarks(
    dataset_path: str | None = None,
    config_path: str | None = None,
    output_json: str | None = None,
    sections: list[str] | None = None,
) -> BenchmarkReport:
    """Run the benchmark suite and return the measured report."""
    settings = load_config(config_path)
    sections = sections or ["text", "media", "audio"]
    started = time.time()
    started_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started))

    root = Path(dataset_path) if dataset_path else None
    ensure_datasets(root)

    report = BenchmarkReport(
        started_at=started_iso,
        duration_seconds=0.0,
        settings_summary={
            "paraphraser_backend": settings.text.paraphraser.backend,
            "paraphraser_model": settings.text.paraphraser.model,
            "clean_unicode": settings.text.clean_unicode,
            "fold_homoglyphs": settings.text.fold_homoglyphs,
            "kgw_gamma": settings.text.kgw.gamma,
            "disrupt_stego": settings.media.disrupt_stego,
        },
        thresholds=dict(THRESHOLDS),
    )

    if "text" in sections:
        text_samples = load_text_samples(root)
        report.text = asyncio.run(_run_text_benchmark(settings, text_samples))
    if "media" in sections:
        report.media = _run_media_benchmark(settings, load_image_samples(root))
    if "audio" in sections:
        report.audio = _run_audio_benchmark(settings, load_audio_samples(root))

    report.duration_seconds = time.time() - started
    report.verdicts = _summarize(report)
    _print_report(report)

    if output_json:
        Path(output_json).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nJSON report written to {output_json}")

    return report


def build_watermarked_corpus(texts: list[str], settings: Settings | None = None) -> list[dict]:
    """Watermark a list of plain texts for use as benchmark fixtures."""
    settings = settings or Settings()
    embedder = KGWWatermarkEmbedder(
        gamma=settings.text.kgw.gamma, hash_key=settings.text.kgw.hash_key, seed=1337
    )
    detector = KGWStatisticalDetector(
        gamma=settings.text.kgw.gamma, hash_key=settings.text.kgw.hash_key
    )
    out = []
    for i, text in enumerate(texts):
        watermarked = embedder.embed(text)
        out.append(
            {
                "id": f"kgw_{i:03d}",
                "text": text,
                "watermarked_text": watermarked,
                "z_score_at_creation": round(detector.detect(watermarked).z_score, 4),
            }
        )
    return out
