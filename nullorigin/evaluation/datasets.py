"""
Synthetic evaluation fixture construction.

Builds the datasets named in the directive (Agent 4, task 1): KGW-watermarked
text, a C2PA-tagged image, and a watermarked audio clip. Fixtures are generated
deterministically rather than checked in as binaries, so a fresh clone can
regenerate them and the watermark parameters always match the detector.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, PngImagePlugin

DEFAULT_ROOT = Path("datasets")

# Plain source passages, each ~250-300 tokens.
#
# Length is not incidental. The KGW z-score grows as sqrt(T), so a passage of
# ~100 tokens with a 0.70 green fraction only reaches z ~= 3.9 — under the
# detection threshold. Real KGW detection has the same property and is
# unreliable on short spans; the fixtures are sized so the watermark is
# genuinely detectable before sanitization, which is what makes the measured
# reduction meaningful.
SOURCE_TEXTS = [
    (
        "The transition to renewable energy infrastructure represents one of the most "
        "significant industrial undertakings of the present century. Solar photovoltaic "
        "capacity has expanded faster than nearly every projection published a decade ago, "
        "and the levelized cost of generation has fallen accordingly. Grid operators now "
        "face a different problem than they did in the past: not scarcity of generation, "
        "but the intermittency of supply and the corresponding need for storage. Battery "
        "chemistry improvements have helped, though the economics of long duration storage "
        "remain unresolved. Pumped hydroelectric storage still accounts for the majority of "
        "installed grid scale capacity worldwide, despite receiving comparatively little "
        "attention in public discussion of the energy transition. Transmission "
        "capacity has become the binding constraint in several markets, because the "
        "best wind and solar resources are rarely located near the population centers "
        "that consume the power. Building new lines requires permitting across many "
        "jurisdictions, and the timelines involved often exceed the construction time "
        "of the generation itself. Some operators have responded by curtailing output "
        "during periods of oversupply, which is economically wasteful but simpler than "
        "the alternative. Demand response programs offer another route, shifting "
        "consumption toward hours when generation is plentiful rather than forcing "
        "generation to follow demand. Industrial loads are the most promising "
        "candidates because they can tolerate scheduling flexibility that residential "
        "consumers will not accept. The economics of the whole system depend on "
        "assumptions about future fuel prices that no one can verify in advance."
    ),
    (
        "Distributed systems fail in ways that are difficult to reason about because the "
        "failure modes are partial rather than total. A process that has crashed is easy to "
        "handle; a process that responds slowly, or responds correctly to some requests and "
        "not others, is considerably harder. Timeouts convert the ambiguity of a slow "
        "response into the certainty of a failed one, but they do so at the cost of "
        "occasionally discarding work that would have succeeded. Consensus protocols exist "
        "precisely because agreement under partial failure cannot be achieved by simpler "
        "means. Engineers who have not encountered a network partition in production tend "
        "to underestimate how strange the resulting behavior can appear. Retry logic "
        "compounds the problem when it is not paired with backoff, because a struggling "
        "service receives more load precisely when it can handle less. Idempotency "
        "becomes essential once retries are in play, since the same operation may "
        "arrive several times through paths the original author never considered. "
        "Distributed tracing helps to reconstruct what happened, but only if the trace "
        "context survives every hop, and a single service that drops the header creates "
        "a gap that is difficult to reason across. Clock skew introduces another class "
        "of confusion, because timestamps from different machines cannot be ordered "
        "reliably without a logical clock. Engineers frequently reach for a database "
        "transaction as a coordination primitive, then discover that the transaction "
        "boundary does not extend across the network call in the middle of it. The "
        "patterns that survive contact with production tend to be the ones that assume "
        "failure rather than treating it as an exceptional path."
    ),
    (
        "The archival record of the early printing period is uneven in ways that reflect "
        "what later generations chose to preserve rather than what was actually produced. "
        "Broadsheets, almanacs, and ephemeral pamphlets constituted the bulk of output from "
        "most workshops, yet they survive at rates far below those of bound volumes. "
        "Historians working on the period have learned to treat surviving inventories and "
        "booksellers ledgers as more representative evidence than the surviving books "
        "themselves. This methodological shift changed the accepted account of literacy and "
        "reading practice substantially, and it continues to inform how quantitative claims "
        "about the period are evaluated. Watermarks and typographic ornaments provide "
        "another line of evidence, because they identify individual workshops even when "
        "the imprint has been removed or was never present. Paper stock can be matched "
        "across surviving copies to establish which sheets were printed together, and "
        "that in turn constrains the plausible size of a run. Marginalia left by early "
        "readers occasionally record purchase prices, which anchors otherwise abstract "
        "arguments about affordability. Scholars have grown cautious about inferring "
        "popularity from survival, since institutional collecting practices favored "
        "certain genres for reasons unrelated to how widely they circulated. The result "
        "is a field that treats its own archive as a biased sample and corrects for the "
        "bias explicitly rather than hoping it averages out. Digitization has made "
        "large scale comparison feasible, though it has also concentrated attention on "
        "whatever institutions happened to digitize first."
    ),
    (
        "Marine biologists studying deep sea hydrothermal vents have documented ecosystems "
        "that derive their energy from chemosynthesis rather than photosynthesis. Bacteria "
        "oxidize hydrogen sulfide emerging from the vents and form the base of a food web "
        "that supports tube worms, clams, and specialized crustaceans. These communities "
        "exist under pressures that would be immediately fatal to surface organisms and at "
        "temperature gradients spanning hundreds of degrees over a few meters. The discovery "
        "of these systems in the late nineteen seventies altered assumptions about the "
        "conditions under which life can persist, and it reshaped the search for habitable "
        "environments beyond this planet. Individual vent fields are ephemeral on "
        "geological timescales, closing within decades as the plumbing that feeds them "
        "shifts, which raises the question of how the communities disperse to new "
        "sites. Larval stages appear to travel considerable distances in deep currents, "
        "and genetic studies show connectivity between fields separated by hundreds of "
        "kilometers. Symbiosis is the organizing principle of these ecosystems: the "
        "tube worms lack a digestive tract entirely and rely on bacteria housed within "
        "specialized tissue. Sampling remains difficult and expensive, so the record is "
        "built from a small number of expeditions rather than continuous observation. "
        "Commercial interest in seafloor mineral deposits has introduced a policy "
        "dimension, since the same geological processes that support the vents also "
        "concentrate metals that are valuable on land. Regulatory frameworks for the "
        "deep seabed remain incomplete and contested among the states involved. "
        "Temperature tolerance among the resident species turns out to be narrower "
        "than the dramatic gradients suggest, since most organisms position "
        "themselves within a comparatively thin band where conditions stay "
        "survivable. Instrumentation left in place across multiple seasons has "
        "recorded fluctuations that a single expedition would have missed entirely, "
        "and those records changed several earlier conclusions about stability. "
        "Comparisons with cold seep communities, which depend on methane rather than "
        "sulfide, show convergent body plans arising from unrelated lineages. That "
        "convergence is treated as evidence that the chemical environment constrains "
        "morphology more tightly than ancestry does in these settings."
    ),
    (
        "Monetary policy transmission operates through several channels that do not act on "
        "the same timescale. Changes to short term rates affect borrowing costs almost "
        "immediately, but the effect on investment decisions unfolds over quarters, and the "
        "effect on price levels can lag by longer still. Central banks therefore act on "
        "forecasts rather than current conditions, which means policy errors are only "
        "identifiable well after the decisions that produced them. The resulting debates "
        "about whether a given tightening cycle was too aggressive or insufficiently so are "
        "rarely settled by the data, because the counterfactual is unobservable. "
        "Forward guidance was introduced partly to address this lag, on the theory that "
        "shaping expectations directly is faster than working through the credit "
        "channel. Its effectiveness depends on credibility, which accumulates slowly "
        "and can be spent quickly. Balance sheet operations add a further complication, "
        "because the mechanism by which asset purchases affect the real economy is "
        "still disputed among economists who agree on most other points. Exchange rates "
        "transmit policy abroad whether or not that transmission is intended, which "
        "makes coordination across central banks a recurring topic without producing "
        "much actual coordination. Fiscal policy interacts with all of this in ways "
        "that standard models handle awkwardly, since the two authorities optimize "
        "against different objectives on different political clocks. The practical "
        "consequence is that policy is conducted under genuine uncertainty rather than "
        "calculated risk."
    ),
]

# A short passage seeded with invisible characters, to exercise the unicode
# layer independently of the statistical layer.
INVISIBLE_PAYLOAD_TEXT = (
    "This​ paragraph‌ carries‍ a﻿ hidden⁠ payload​ encoded "
    "in‌ zero‍ width﻿ characters, alongside Сyrillic homoglуphs "
    "that render identically to their Latin counterparts."
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_text_dataset(root: Path | None = None) -> Path:
    """Generate `datasets/text/watermarked_kgw.json`."""
    from nullorigin.evaluation.runner import build_watermarked_corpus

    root = Path(root or DEFAULT_ROOT)
    path = root / "text" / "watermarked_kgw.json"
    corpus = build_watermarked_corpus(SOURCE_TEXTS)
    corpus.append(
        {
            "id": "invisible_payload",
            "text": INVISIBLE_PAYLOAD_TEXT,
            "watermarked_text": INVISIBLE_PAYLOAD_TEXT,
            "z_score_at_creation": None,
            "note": "Exercises the unicode/homoglyph layer rather than the KGW layer.",
        }
    )
    _write_json(
        path,
        {
            "schema": "nullorigin.dataset.text/1",
            "description": (
                "KGW-watermarked passages generated by KGWWatermarkEmbedder with "
                "gamma=0.5, hash_key=15485863. Scores are reproducible against "
                "KGWStatisticalDetector with matching parameters."
            ),
            "samples": corpus,
        },
    )
    return path


def _synthetic_image(size=(320, 320), seed: int = 7) -> Image.Image:
    """A textured image; flat color has no high-frequency content to measure."""
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    r = 128 + 80 * np.sin(xx / 22.0) * np.cos(yy / 31.0)
    g = 128 + 70 * np.sin((xx + yy) / 17.0)
    b = 128 + 60 * np.cos(np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / 9.0)
    stack = np.stack([r, g, b], axis=-1)
    stack += rng.normal(0, 6.0, stack.shape)
    return Image.fromarray(np.clip(stack, 0, 255).astype(np.uint8), mode="RGB")


def build_image_dataset(root: Path | None = None) -> list[Path]:
    """Generate `datasets/images/c2pa_tagged.png` and a JPEG EXIF variant."""
    root = Path(root or DEFAULT_ROOT)
    out_dir = root / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    img = _synthetic_image()

    # PNG carrying a C2PA-shaped manifest in an iTXt chunk, as content
    # credentials are stored in practice.
    meta = PngImagePlugin.PngInfo()
    meta.add_itxt(
        "c2pa.manifest",
        json.dumps(
            {
                "claim_generator": "SyntheticProvider/1.0",
                "assertions": [
                    {"label": "c2pa.actions", "data": {"actions": [{"action": "c2pa.created"}]}},
                    {"label": "stds.schema-org.CreativeWork", "data": {"author": "AI Model"}},
                ],
                "signature": "MOCK-SIGNATURE-FOR-TESTING-ONLY",
            }
        ),
    )
    meta.add_text("Software", "SyntheticImageGenerator 2.1")
    meta.add_text("XML:com.adobe.xmp", "<x:xmpmeta>mock provenance</x:xmpmeta>")
    png_path = out_dir / "c2pa_tagged.png"
    img.save(png_path, format="PNG", pnginfo=meta)
    written.append(png_path)

    # JPEG carrying EXIF, the other common provenance carrier.
    exif = Image.Exif()
    exif[0x0131] = "SyntheticImageGenerator 2.1"  # Software
    exif[0x010E] = "Generated by diffusion model; C2PA manifest attached"  # ImageDescription
    exif[0x8298] = "Copyright Synthetic Provider"  # Copyright
    jpeg_path = out_dir / "exif_tagged.jpg"
    img.save(jpeg_path, format="JPEG", quality=95, exif=exif)
    written.append(jpeg_path)

    clean_path = out_dir / "clean_control.png"
    img.save(clean_path, format="PNG")
    written.append(clean_path)
    return written


def build_audio_dataset(root: Path | None = None) -> list[Path]:
    """Generate a watermark-bearing WAV fixture."""
    from scipy.io import wavfile

    root = Path(root or DEFAULT_ROOT)
    out_dir = root / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)

    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    rng = np.random.default_rng(11)

    # A harmonic-rich carrier standing in for speech or music.
    signal = (
        0.40 * np.sin(2 * np.pi * 220 * t)
        + 0.22 * np.sin(2 * np.pi * 440 * t)
        + 0.12 * np.sin(2 * np.pi * 880 * t)
        + 0.05 * rng.normal(0, 1, t.shape)
    )
    signal *= 1.0 - 0.3 * np.sin(2 * np.pi * 1.5 * t)  # slow amplitude envelope

    # An AudioSeal-style watermark: a low-amplitude phase-modulated tone sitting
    # below the masking threshold of the carrier.
    watermark = 0.004 * np.sin(2 * np.pi * 3200 * t + 0.8 * np.sin(2 * np.pi * 12 * t))
    watermarked = np.clip(signal + watermark, -1.0, 1.0)

    mono_path = out_dir / "watermarked_mono.wav"
    wavfile.write(mono_path, sr, (watermarked * 32767).astype(np.int16))

    stereo = np.stack([watermarked, np.roll(watermarked, 64)], axis=1)
    stereo_path = out_dir / "watermarked_stereo.wav"
    wavfile.write(stereo_path, sr, (stereo * 32767).astype(np.int16))

    return [mono_path, stereo_path]


def ensure_datasets(root: Path | None = None) -> Path:
    """Create any missing fixtures and return the dataset root."""
    root = Path(root or DEFAULT_ROOT)
    if not (root / "text" / "watermarked_kgw.json").exists():
        build_text_dataset(root)
    if not (root / "images" / "c2pa_tagged.png").exists():
        build_image_dataset(root)
    if not (root / "audio" / "watermarked_mono.wav").exists():
        try:
            build_audio_dataset(root)
        except ImportError:
            pass  # scipy absent; the audio section will simply find no samples
    return root


def load_text_samples(root: Path | None = None) -> list[dict[str, Any]]:
    root = Path(root or DEFAULT_ROOT)
    path = root / "text" / "watermarked_kgw.json"
    if not path.exists():
        build_text_dataset(root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("samples", [])


def load_image_samples(root: Path | None = None) -> list[dict[str, Any]]:
    root = Path(root or DEFAULT_ROOT)
    directory = root / "images"
    if not directory.exists():
        build_image_dataset(root)
    mimes = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    samples = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in mimes:
            samples.append(
                {
                    "id": path.name,
                    "bytes": path.read_bytes(),
                    "mime_type": mimes[path.suffix.lower()],
                }
            )
    return samples


def load_audio_samples(root: Path | None = None) -> list[dict[str, Any]]:
    root = Path(root or DEFAULT_ROOT)
    directory = root / "audio"
    if not directory.exists():
        try:
            build_audio_dataset(root)
        except ImportError:
            return []
    if not directory.exists():
        return []
    return [
        {"id": path.name, "bytes": path.read_bytes(), "mime_type": "audio/wav"}
        for path in sorted(directory.glob("*.wav"))
    ]
