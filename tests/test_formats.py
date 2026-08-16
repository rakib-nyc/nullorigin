"""
Cross-format coverage: every input either round-trips correctly or is refused
with a clear message. Nothing crashes, and nothing is silently corrupted.

These are the regressions found by running a 65-file corpus through the CLI.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io
import zipfile

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from nullorigin.cli import main, read_text_any_encoding
from nullorigin.engines.audio.audio_cleaner import disrupt_audio_watermarks
from nullorigin.engines.media.c2pa_remover import purge_c2pa_metadata
from nullorigin.engines.media.stego_breaker import disrupt_spatial_steganography


@pytest.fixture
def textured():
    rng = np.random.default_rng(3)
    h = w = 96
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    a = np.stack([128 + 70 * np.sin(xx / 11), 128 + 60 * np.cos(yy / 13),
                  128 + 50 * np.sin((xx + yy) / 17)], -1)
    return Image.fromarray(np.clip(a + rng.normal(0, 5, a.shape), 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# Image modes — LA and CMYK both used to crash or silently change mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "LA", "P", "1", "I;16", "CMYK", "YCbCr"])
def test_stego_preserves_every_mode(textured, mode):
    """LA was read as RGB (2 channels vs 3) and raised 'not enough image data'."""
    im = textured.convert(mode)
    out = disrupt_spatial_steganography(im, seed=1)
    assert out.mode == mode


def test_alpha_band_is_not_perturbed(textured):
    rgba = textured.convert("RGBA")
    out = disrupt_spatial_steganography(rgba, crop_mode="none", seed=1)
    assert np.array_equal(np.asarray(rgba)[..., 3], np.asarray(out)[..., 3])


def test_la_alpha_band_is_not_perturbed(textured):
    """LA's alpha is band 1, not band 3 — the index depends on the mode."""
    la = textured.convert("LA")
    out = disrupt_spatial_steganography(la, crop_mode="none", seed=1)
    assert np.array_equal(np.asarray(la)[..., 1], np.asarray(out)[..., 1])


# ---------------------------------------------------------------------------
# Small images — a 1px trim on a 32px icon is a 6% dimension change
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [(8, 8), (16, 16), (32, 32), (63, 63)])
def test_small_images_keep_exact_dimensions(size):
    out = disrupt_spatial_steganography(Image.new("RGB", size, "red"), seed=1)
    assert out.size == size


def test_larger_images_are_still_trimmed():
    out = disrupt_spatial_steganography(Image.new("RGB", (128, 128), "red"), seed=1)
    assert out.size != (128, 128)


# ---------------------------------------------------------------------------
# Multi-frame images — every frame but the first used to be discarded
# ---------------------------------------------------------------------------

def _animated(fmt: str, textured, frames: int = 4) -> bytes:
    base = np.asarray(textured)
    imgs = [Image.fromarray(np.roll(base, i * 8, axis=1), "RGB") for i in range(frames)]
    if fmt == "GIF":
        imgs = [i.convert("P") for i in imgs]
    buf = io.BytesIO()
    kwargs = {"save_all": True, "append_images": imgs[1:], "format": fmt}
    if fmt in ("GIF", "WEBP"):
        kwargs.update(duration=120, loop=0)
    imgs[0].save(buf, **kwargs)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["GIF", "WEBP", "TIFF"])
def test_animation_frames_survive(textured, fmt):
    raw = _animated(fmt, textured)
    before = Image.open(io.BytesIO(raw)).n_frames
    assert before == 4

    clean = purge_c2pa_metadata(raw, disrupt_stego=True)
    after = Image.open(io.BytesIO(clean))
    assert getattr(after, "n_frames", 1) == before


def test_animated_gif_keeps_timing(textured):
    clean = purge_c2pa_metadata(_animated("GIF", textured), disrupt_stego=True)
    with Image.open(io.BytesIO(clean)) as im:
        assert im.info.get("duration") == 120
        assert im.info.get("loop") == 0


def test_single_frame_images_are_unaffected_by_the_animation_path(textured):
    buf = io.BytesIO()
    textured.save(buf, format="PNG")
    clean = purge_c2pa_metadata(buf.getvalue())
    with Image.open(io.BytesIO(clean)) as im:
        assert getattr(im, "n_frames", 1) == 1


# ---------------------------------------------------------------------------
# Image formats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "fmt,ext",
    [("PNG", "png"), ("JPEG", "jpg"), ("WEBP", "webp"), ("TIFF", "tif"),
     ("BMP", "bmp"), ("GIF", "gif")],
)
def test_common_formats_round_trip(textured, fmt, ext):
    buf = io.BytesIO()
    (textured.convert("P") if fmt == "GIF" else textured).save(buf, format=fmt)
    clean = purge_c2pa_metadata(buf.getvalue(), disrupt_stego=True)
    with Image.open(io.BytesIO(clean)) as im:
        im.load()
        assert im.format == fmt


def test_truncated_image_raises_rather_than_returning_garbage(textured, tmp_path):
    buf = io.BytesIO()
    textured.save(buf, format="PNG")
    truncated = tmp_path / "cut.png"
    truncated.write_bytes(buf.getvalue()[:80])

    result = CliRunner().invoke(
        main, ["purge", str(truncated), "-o", str(tmp_path / "o.png")]
    )
    assert result.exit_code != 0
    assert "could not be decoded as an image" in result.output
    assert "Traceback" not in result.output


def test_inspect_does_not_traceback_on_a_corrupt_image(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
    result = CliRunner().invoke(main, ["inspect", str(bad)])
    assert result.exit_code != 0
    assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# Audio edge cases
# ---------------------------------------------------------------------------

def _wav(samples: int, dtype=np.int16, rate=16000, channels=1) -> bytes:
    from scipy.io import wavfile

    shape = (samples,) if channels == 1 else (samples, channels)
    buf = io.BytesIO()
    wavfile.write(buf, rate, np.zeros(shape, dtype=dtype))
    return buf.getvalue()


@pytest.mark.parametrize("samples", [0, 1, 2, 4, 8, 64])
def test_short_audio_does_not_crash(samples):
    """A zero-length WAV raised 'Invalid number of FFT data points (0)'."""
    from scipy.io import wavfile

    out = disrupt_audio_watermarks(_wav(samples), seed=1)
    _, data = wavfile.read(io.BytesIO(out))
    assert len(data) == samples


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.uint8, np.float32])
def test_audio_dtypes_round_trip(dtype):
    from scipy.io import wavfile

    out = disrupt_audio_watermarks(_wav(512, dtype=dtype), seed=1)
    _, data = wavfile.read(io.BytesIO(out))
    assert data.dtype == dtype


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_audio_sample_rates_round_trip(rate):
    from scipy.io import wavfile

    out = disrupt_audio_watermarks(_wav(1024, rate=rate), seed=1)
    sr, _ = wavfile.read(io.BytesIO(out))
    assert sr == rate


@pytest.mark.parametrize("channels", [1, 2, 5])
def test_audio_channel_counts_round_trip(channels):
    from scipy.io import wavfile

    out = disrupt_audio_watermarks(_wav(512, channels=channels), seed=1)
    _, data = wavfile.read(io.BytesIO(out))
    assert (data.shape[1] if data.ndim == 2 else 1) == channels


# ---------------------------------------------------------------------------
# Text encodings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "encoding,expected",
    [("utf-8", "utf-8"), ("utf-8-sig", "utf-8-sig"), ("utf-16", "utf-16")],
)
def test_bom_encodings_are_detected(tmp_path, encoding, expected):
    path = tmp_path / "t.txt"
    path.write_text("Héllo wörld — test\n", encoding=encoding)
    text, detected = read_text_any_encoding(path)
    assert detected == expected
    assert "Héllo" in text
    assert not text.startswith("﻿"), "BOM leaked into the decoded text"


def test_latin1_is_not_swallowed_by_utf16(tmp_path):
    """Bare UTF-16 decodes any even-length byte string into garbage."""
    path = tmp_path / "t.txt"
    path.write_bytes("Café naïve résumé\n".encode("latin-1"))
    assert len(path.read_bytes()) % 2 == 0  # the trap condition

    text, encoding = read_text_any_encoding(path)
    assert encoding in ("cp1252", "latin-1")
    assert "Café" in text


def test_empty_file_decodes(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")
    assert read_text_any_encoding(path) == ("", "utf-8")


def test_binary_with_nul_is_rejected(tmp_path):
    import click

    path = tmp_path / "b.bin"
    path.write_bytes(b"abc\x00\x01\x02def")
    with pytest.raises(click.ClickException, match="binary"):
        read_text_any_encoding(path)


def test_text_encoding_round_trips_through_the_cli(tmp_path):
    """A UTF-16 file must not come back as UTF-8."""
    src = tmp_path / "in.txt"
    dst = tmp_path / "out.txt"
    src.write_text("Hidden​payload — text\n", encoding="utf-16")

    result = CliRunner().invoke(
        main, ["purge", str(src), "-o", str(dst), "--no-paraphrase"]
    )
    assert result.exit_code == 0, result.output
    text, encoding = read_text_any_encoding(dst)
    assert encoding == "utf-16"
    assert "​" not in text
    assert "—" in text  # typography preserved


# ---------------------------------------------------------------------------
# Refusals — clear message, no traceback, no output file
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "ext,marker",
    [(".doc", "re-save as .docx"), (".rtf", "not a ZIP"),
     (".mp3", "convert to .wav"), (".flac", "convert to .wav"),
     (".mp4", "video"), (".heic", "pillow-heif"), (".zip", "archives")],
)
def test_unsupported_formats_refuse_with_guidance(tmp_path, ext, marker):
    src = tmp_path / f"file{ext}"
    src.write_bytes(b"\x00\x91 binary payload")
    dst = tmp_path / f"out{ext}"

    result = CliRunner().invoke(main, ["purge", str(src), "-o", str(dst)])
    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert marker in result.output
    assert not dst.exists(), "a refused file must not produce output"


def test_ooxml_extensions_all_dispatch_to_the_document_engine(tmp_path):
    from nullorigin.cli import OOXML_EXTENSIONS

    assert {".docx", ".pptx", ".xlsx"} <= OOXML_EXTENSIONS


def test_image_extension_coverage():
    from nullorigin.cli import IMAGE_EXTENSIONS

    # .tif was missing while .tiff was present, so half of all TIFFs were
    # routed to the text handler.
    assert {".tif", ".tiff", ".ico", ".avif", ".jp2"} <= IMAGE_EXTENSIONS


# ---------------------------------------------------------------------------
# OOXML dialects
# ---------------------------------------------------------------------------

def _ooxml(main_part: str, body_xml: str) -> bytes:
    core = (
        '<?xml version="1.0"?><cp:coreProperties '
        'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:creator>Jane Doe</dc:creator></cp:coreProperties>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types/>')
        z.writestr(main_part, body_xml)
        z.writestr("docProps/core.xml", core)
    return buf.getvalue()


def test_pptx_text_is_sanitized():
    from nullorigin.engines.document import extract_text, inspect_docx, purge_docx

    deck = _ooxml(
        "ppt/slides/slide1.xml",
        '<?xml version="1.0"?><p:sld xmlns:a="x"><a:t>Slide​text</a:t></p:sld>',
    )
    assert inspect_docx(deck).invisible_removed == 1
    clean, _ = purge_docx(deck)
    assert "​" not in extract_text(clean)


def test_xlsx_text_is_sanitized():
    from nullorigin.engines.document import extract_text, inspect_docx, purge_docx

    book = _ooxml(
        "xl/sharedStrings.xml",
        '<?xml version="1.0"?><sst><si><t>Cell​text</t></si></sst>',
    )
    assert inspect_docx(book).invisible_removed == 1
    clean, _ = purge_docx(book)
    assert "​" not in extract_text(clean)


def test_ooxml_metadata_cleared_across_dialects():
    from nullorigin.engines.document import inspect_docx, purge_docx

    for part, body in [
        ("word/document.xml", '<?xml version="1.0"?><w:document xmlns:w="x"><w:t>a</w:t></w:document>'),
        ("ppt/slides/slide1.xml", '<?xml version="1.0"?><p:sld xmlns:a="x"><a:t>a</a:t></p:sld>'),
        ("xl/sharedStrings.xml", '<?xml version="1.0"?><sst><si><t>a</t></si></sst>'),
    ]:
        clean, report = purge_docx(_ooxml(part, body))
        assert "dc:creator" in report.metadata_fields_cleared
        assert "dc:creator" not in inspect_docx(clean).metadata


def test_docker_cmd_can_actually_bind():
    """The container CMD must survive the public-bind guard.

    Adding that guard broke the Docker image: the CMD binds 0.0.0.0, which the
    CLI now refuses without an explicit acknowledgement. CI caught it; this
    keeps the two in sync.
    """
    from pathlib import Path

    dockerfile = Path(__file__).resolve().parent.parent / "Dockerfile"
    cmd_line = next(
        line for line in dockerfile.read_text().splitlines()
        if line.startswith("CMD [")
    )
    if '"0.0.0.0"' in cmd_line:
        assert '"--allow-public-bind"' in cmd_line, (
            "Dockerfile CMD binds 0.0.0.0 but does not pass --allow-public-bind; "
            "the container will refuse to start."
        )
