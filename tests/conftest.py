"""
Shared pytest fixtures.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io
import json

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from nullorigin.config import Settings


def pytest_collection_modifyitems(config, items):
    """Fail loudly if async tests would be silently skipped.

    Without an async plugin, pytest reports `async def` tests as passing or
    skipped without ever awaiting them — the coroutine is created and dropped.
    That is how the original suite reported a green paraphraser test that had
    never run. Turn the misconfiguration into an error instead.
    """
    import inspect

    has_async = any(inspect.iscoroutinefunction(item.function) for item in items
                    if hasattr(item, "function"))
    if not has_async:
        return
    if not (config.pluginmanager.hasplugin("asyncio") or config.pluginmanager.hasplugin("anyio")):
        raise pytest.UsageError(
            "Async tests are present but no async plugin is installed; they would "
            "be skipped without running. Install with: pip install -e '.[dev]'"
        )


@pytest.fixture
def settings() -> Settings:
    """Default settings with the network-dependent paraphraser disabled."""
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    return cfg


@pytest.fixture
def lexical_settings() -> Settings:
    """Settings using the offline lexical backend, so rewrites actually run."""
    cfg = Settings()
    cfg.text.paraphraser.backend = "lexical"
    return cfg


@pytest.fixture
def textured_image() -> Image.Image:
    """A textured RGB image; flat color has no frequency content to perturb."""
    rng = np.random.default_rng(42)
    h = w = 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 128 + 70 * np.sin(xx / 11.0)
    g = 128 + 60 * np.cos(yy / 13.0)
    b = 128 + 50 * np.sin((xx + yy) / 17.0)
    stack = np.stack([r, g, b], axis=-1) + rng.normal(0, 4, (h, w, 3))
    return Image.fromarray(np.clip(stack, 0, 255).astype(np.uint8), mode="RGB")


@pytest.fixture
def c2pa_png(textured_image) -> bytes:
    """PNG carrying a C2PA-shaped iTXt manifest plus XMP and Software tags."""
    meta = PngImagePlugin.PngInfo()
    meta.add_itxt(
        "c2pa.manifest",
        json.dumps({"claim_generator": "TestProvider/1.0", "signature": "MOCK"}),
    )
    meta.add_text("Software", "TestGenerator 1.0")
    meta.add_text("XML:com.adobe.xmp", "<x:xmpmeta>provenance</x:xmpmeta>")
    buf = io.BytesIO()
    textured_image.save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()


@pytest.fixture
def exif_jpeg(textured_image) -> bytes:
    """JPEG carrying EXIF provenance tags."""
    exif = Image.Exif()
    exif[0x0131] = "TestGenerator 1.0"
    exif[0x010E] = "Synthetic image with attached credentials"
    buf = io.BytesIO()
    textured_image.save(buf, format="JPEG", quality=95, exif=exif)
    return buf.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    """A 0.5s harmonic-rich mono WAV at 16 kHz."""
    from scipy.io import wavfile

    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    sig = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)
    buf = io.BytesIO()
    wavfile.write(buf, sr, (sig * 32767).astype(np.int16))
    return buf.getvalue()
