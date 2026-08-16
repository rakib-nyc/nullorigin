"""
Image, C2PA, and audio sanitization tests.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io

import numpy as np
import pytest
from PIL import Image

from nullorigin.engines.audio.audio_cleaner import audio_snr_db, disrupt_audio_watermarks
from nullorigin.engines.media.c2pa_remover import (
    inspect_metadata,
    purge_c2pa_metadata,
    purge_image_metadata,
)
from nullorigin.engines.media.stego_breaker import disrupt_spatial_steganography
from nullorigin.evaluation.metrics import align_for_comparison, calculate_psnr, calculate_ssim


def _array(image_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(image_bytes)) as img:
        return np.asarray(img.convert("RGB")).astype(np.float64)


# ---------------------------------------------------------------------------
# Metadata stripping
# ---------------------------------------------------------------------------

def test_c2pa_manifest_is_removed_from_png(c2pa_png):
    before = inspect_metadata(c2pa_png)
    assert "c2pa.manifest" in before["text_chunks"]
    assert before["has_c2pa_marker"]

    clean = purge_c2pa_metadata(c2pa_png, mime_type="image/png")
    after = inspect_metadata(clean)
    assert after["text_chunks"] == {}
    assert not after["has_c2pa_marker"]


def test_xmp_and_software_tags_are_removed(c2pa_png):
    clean = purge_c2pa_metadata(c2pa_png, mime_type="image/png")
    after = inspect_metadata(clean)
    assert "XML:com.adobe.xmp" not in after["text_chunks"]
    assert "Software" not in after["text_chunks"]


def test_exif_is_removed_from_jpeg(exif_jpeg):
    assert inspect_metadata(exif_jpeg)["exif"]
    clean = purge_c2pa_metadata(exif_jpeg, mime_type="image/jpeg")
    assert not inspect_metadata(clean)["exif"]


def test_pixels_survive_metadata_stripping(c2pa_png):
    """With stego disabled the pixel data must be bit-identical."""
    clean = purge_c2pa_metadata(c2pa_png, mime_type="image/png", disrupt_stego=False)
    assert np.array_equal(_array(c2pa_png), _array(clean))


def test_output_format_follows_mime_type(c2pa_png):
    clean = purge_c2pa_metadata(c2pa_png, mime_type="image/jpeg")
    with Image.open(io.BytesIO(clean)) as img:
        assert img.format == "JPEG"


def test_source_format_preserved_when_mime_absent(c2pa_png):
    clean = purge_c2pa_metadata(c2pa_png)
    with Image.open(io.BytesIO(clean)) as img:
        assert img.format == "PNG"


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "P", "1"])
def test_all_pil_modes_round_trip(textured_image, mode):
    converted = textured_image.convert(mode)
    buf = io.BytesIO()
    converted.save(buf, format="PNG")
    clean = purge_c2pa_metadata(buf.getvalue(), mime_type="image/png")
    with Image.open(io.BytesIO(clean)) as img:
        assert img.size == converted.size


def test_rgba_to_jpeg_flattens_instead_of_crashing(textured_image):
    """JPEG has no alpha channel; the converter must handle it."""
    buf = io.BytesIO()
    textured_image.convert("RGBA").save(buf, format="PNG")
    clean = purge_c2pa_metadata(buf.getvalue(), mime_type="image/jpeg")
    with Image.open(io.BytesIO(clean)) as img:
        assert img.format == "JPEG"
        assert img.mode == "RGB"


def test_empty_input_returns_empty():
    assert purge_c2pa_metadata(b"") == b""


def test_undecodable_input_raises():
    from PIL import UnidentifiedImageError

    with pytest.raises(UnidentifiedImageError):
        purge_c2pa_metadata(b"this is not an image")


def test_legacy_alias_still_works(c2pa_png):
    assert len(purge_image_metadata(c2pa_png)) > 0


# ---------------------------------------------------------------------------
# Steganography disruption
# ---------------------------------------------------------------------------

def test_stego_disruption_changes_pixels(textured_image):
    out = disrupt_spatial_steganography(textured_image, seed=1)
    a, b = align_for_comparison(
        np.asarray(textured_image).astype(np.float64), np.asarray(out).astype(np.float64)
    )
    assert not np.array_equal(a, b)


def test_stego_disruption_meets_quality_thresholds(textured_image):
    """The directive requires SSIM >= 0.95 and PSNR >= 36 dB."""
    out = disrupt_spatial_steganography(textured_image, seed=1)
    a, b = align_for_comparison(
        np.asarray(textured_image).astype(np.float64), np.asarray(out).astype(np.float64)
    )
    assert calculate_ssim(a, b) >= 0.95
    assert calculate_psnr(a, b) >= 36.0


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_stego_preserves_image_mode(textured_image, mode):
    """A palette image must not silently come back as grayscale."""
    converted = textured_image.convert(mode)
    out = disrupt_spatial_steganography(converted, seed=1)
    assert out.mode == mode


def test_trim_mode_shrinks_without_resampling(textured_image):
    out = disrupt_spatial_steganography(
        textured_image, crop_mode="trim", dwt_threshold=0, fourier_strength=0, dither_sigma=0, seed=1
    )
    assert out.size[0] < textured_image.size[0]
    # Retained pixels are untouched when every other pass is disabled.
    a, b = align_for_comparison(
        np.asarray(textured_image).astype(np.float64), np.asarray(out).astype(np.float64)
    )
    assert np.array_equal(a, b)


def test_resample_mode_preserves_dimensions(textured_image):
    out = disrupt_spatial_steganography(textured_image, crop_mode="resample", seed=1)
    assert out.size == textured_image.size


def test_none_mode_preserves_dimensions(textured_image):
    out = disrupt_spatial_steganography(textured_image, crop_mode="none", seed=1)
    assert out.size == textured_image.size


def test_invalid_crop_mode_rejected(textured_image):
    with pytest.raises(ValueError, match="crop_mode"):
        disrupt_spatial_steganography(textured_image, crop_mode="bogus")


def test_stego_is_deterministic_under_a_seed(textured_image):
    a = disrupt_spatial_steganography(textured_image, seed=99)
    b = disrupt_spatial_steganography(textured_image, seed=99)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_stego_handles_tiny_images():
    """Images smaller than the wavelet filter must not crash the pipeline."""
    tiny = Image.new("RGB", (4, 4), "red")
    assert disrupt_spatial_steganography(tiny, seed=1) is not None


def test_alpha_channel_is_not_perturbed(textured_image):
    rgba = textured_image.convert("RGBA")
    out = disrupt_spatial_steganography(rgba, crop_mode="none", seed=1)
    assert np.array_equal(np.asarray(rgba)[..., 3], np.asarray(out)[..., 3])


def test_fourier_pass_disrupts_a_planted_ring():
    """A Tree-Ring style pattern should lose phase coherence."""
    size = 128
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    radius = np.sqrt((yy - size / 2) ** 2 + (xx - size / 2) ** 2)
    base = 128 + 40 * np.sin(xx / 9.0)
    ring = base + 8 * np.cos(radius * 0.9)  # coherent circular structure
    img = Image.fromarray(np.clip(np.stack([ring] * 3, -1), 0, 255).astype(np.uint8), "RGB")

    out = disrupt_spatial_steganography(
        img, crop_mode="none", dwt_threshold=0, dither_sigma=0, fourier_strength=0.4, seed=2
    )
    before = np.fft.fftshift(np.fft.fft2(np.asarray(img)[..., 0].astype(np.float64)))
    after = np.fft.fftshift(np.fft.fft2(np.asarray(out)[..., 0].astype(np.float64)))
    # Phase should shift in the attacked annulus while magnitude is preserved.
    phase_delta = np.abs(np.angle(before) - np.angle(after))
    assert np.mean(phase_delta) > 0.01


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def test_audio_roundtrip_preserves_format(wav_bytes):
    from scipy.io import wavfile

    clean = disrupt_audio_watermarks(wav_bytes, seed=1)
    sr_a, a = wavfile.read(io.BytesIO(wav_bytes))
    sr_b, b = wavfile.read(io.BytesIO(clean))
    assert sr_a == sr_b
    assert a.shape == b.shape
    assert a.dtype == b.dtype


def test_audio_samples_actually_change(wav_bytes):
    from scipy.io import wavfile

    clean = disrupt_audio_watermarks(wav_bytes, seed=1)
    _, a = wavfile.read(io.BytesIO(wav_bytes))
    _, b = wavfile.read(io.BytesIO(clean))
    assert not np.array_equal(a, b)


def test_audio_quality_stays_reasonable(wav_bytes):
    """Perturbation must stay well above the noise floor of the signal."""
    clean = disrupt_audio_watermarks(wav_bytes, seed=1)
    snr = audio_snr_db(wav_bytes, clean)
    assert snr is not None and snr > 15.0


def test_stereo_audio_is_handled(wav_bytes):
    from scipy.io import wavfile

    sr, mono = wavfile.read(io.BytesIO(wav_bytes))
    buf = io.BytesIO()
    wavfile.write(buf, sr, np.stack([mono, mono], axis=1))
    clean = disrupt_audio_watermarks(buf.getvalue(), seed=1)
    _, out = wavfile.read(io.BytesIO(clean))
    assert out.ndim == 2 and out.shape[1] == 2


def test_audio_accepts_a_filesystem_path(tmp_path, wav_bytes):
    """The directive specifies a path-taking signature."""
    path = tmp_path / "in.wav"
    path.write_bytes(wav_bytes)
    assert len(disrupt_audio_watermarks(str(path), seed=1)) > 0


def test_unreadable_audio_is_returned_unchanged():
    """Never destroy a payload we could not parse."""
    garbage = b"not a wav file at all"
    assert disrupt_audio_watermarks(garbage) == garbage


def test_empty_audio_returns_empty():
    assert disrupt_audio_watermarks(b"") == b""


def test_low_frequency_fundamental_is_preserved(wav_bytes):
    """Phase below low_cut_hz is not randomized, protecting intelligibility.

    Only the signal-bearing bins are checked: the broadband dither deliberately
    raises the noise floor in otherwise-empty bins, so an all-bins comparison
    would assert something the design does not promise.
    """
    from scipy.io import wavfile

    clean = disrupt_audio_watermarks(wav_bytes, low_cut_hz=800.0, notch_bands=0, seed=1)
    sr, a = wavfile.read(io.BytesIO(wav_bytes))
    _, b = wavfile.read(io.BytesIO(clean))
    freqs = np.fft.rfftfreq(len(a), d=1.0 / sr)
    fa, fb = np.fft.rfft(a.astype(float)), np.fft.rfft(b.astype(float))

    fundamental = int(np.argmin(np.abs(freqs - 220.0)))
    assert freqs[fundamental] < 800.0
    # Magnitude preserved to within 1%.
    assert np.abs(fb[fundamental]) == pytest.approx(np.abs(fa[fundamental]), rel=0.01)
    # Phase preserved: the low band is explicitly excluded from randomization.
    phase_delta = abs(np.angle(fa[fundamental]) - np.angle(fb[fundamental]))
    assert phase_delta < 0.01


def test_high_frequency_phase_is_randomized(wav_bytes):
    """Above low_cut_hz the phase must actually move, or the attack is a no-op."""
    from scipy.io import wavfile

    clean = disrupt_audio_watermarks(wav_bytes, low_cut_hz=800.0, notch_bands=0, seed=1)
    sr, a = wavfile.read(io.BytesIO(wav_bytes))
    _, b = wavfile.read(io.BytesIO(clean))
    freqs = np.fft.rfftfreq(len(a), d=1.0 / sr)
    fa, fb = np.fft.rfft(a.astype(float)), np.fft.rfft(b.astype(float))

    harmonic = int(np.argmin(np.abs(freqs - 880.0)))
    assert freqs[harmonic] > 800.0
    # Magnitude survives (timbre is preserved) but phase shifts.
    assert np.abs(fb[harmonic]) == pytest.approx(np.abs(fa[harmonic]), rel=0.05)
    assert abs(np.angle(fa[harmonic]) - np.angle(fb[harmonic])) > 1e-3
