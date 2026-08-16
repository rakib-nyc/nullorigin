# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2026-08-15

First public release.

### Proxy

- FastAPI reverse proxy mimicking OpenAI (`/v1/chat/completions`), Anthropic
  (`/v1/messages`), and Google Gemini (`/v1beta/models/...`) request and response shapes.
- Server-Sent Events interception with an incremental frame parser that reassembles
  complete SSE frames before parsing, so a chunk boundary splitting a JSON payload
  cannot corrupt it. Handles CRLF framing, comment frames, multi-line `data:` payloads,
  and UTF-8 sequences straddling chunk boundaries.
- `SlidingWindowRewriter` buffers streaming deltas to a sentence boundary so spans can
  be rewritten without breaking stream continuity.
- A single connection-pooled HTTP client owned by the application lifespan, so streaming
  responses are not torn down when the handler returns.
- `/health` and `/telemetry` endpoints with thread-safe runtime counters.
- Transparent pass-through of `Authorization`, `x-api-key`, and provider-specific
  headers; the `x-nullorigin-provider` control header is stripped before forwarding.

### Text engine

- `clean_unicode_artifacts` removes zero-width, bidi-control, variation-selector, and
  Unicode Tags-block (U+E0000) payloads.
- Two-tier confusable handling: `CONFUSABLE_MAP` (Cyrillic/Greek rendering as ASCII) is
  folded by default; `TYPOGRAPHY_MAP` (em dashes, curly quotes, ellipses) is preserved
  by default and only flattened via `--flatten-typography`, because ordinary
  word-processor punctuation is not a provenance marker.
- `StatisticalTextNeutralizer` with pluggable backends: `ollama`, `openai_compatible`,
  `llama_cpp`, `lexical`, and `none`. Backend failures are reported, never swallowed.
- `clean_model_output` strips `<think>` reasoning blocks and instruct-model preambles.
- `KGWStatisticalDetector` uses the full SHA-256 digest rather than a modulo bucket.
- `KGWWatermarkEmbedder` performs Viterbi-optimal embedding over a synonym lattice,
  preserving readability and capitalization.

### Media engine

- `purge_c2pa_metadata` rebuilds images from raw pixel samples, removing JUMBF/C2PA,
  EXIF, XMP, and IPTC. Handles RGB, RGBA, L, LA, P, 1, I;16, CMYK, and YCbCr, and
  coerces to whatever the target container supports.
- Animated GIF/WebP and multipage TIFF keep every frame, with original durations and
  loop count.
- `disrupt_spatial_steganography` applies DWT soft-thresholding, Fourier-annulus phase
  randomization (Tree-Ring), and calibrated dither, with selectable crop modes. Images
  under 64px keep exact dimensions.
- `inspect_metadata` reports provenance non-destructively.

### Audio engine

- `disrupt_audio_watermarks` applies phase randomization above a configurable low cut,
  band-stop notch shifting, and LSB-scaled dither. Accepts bytes or a path; handles
  8/16/32-bit integer and 32-bit float, any sample rate, mono through multichannel, and
  zero-length input.

### Document engines

- **OOXML** (`.docx` `.docm` `.dotx` `.pptx` `.pptm` `.xlsx` `.xlsm`): text runs
  sanitized across body, headers, footers, footnotes, notes slides, and shared strings;
  `docProps` metadata cleared; every other part copied byte-for-byte.
- **PDF**: `/Info` dictionary, XMP packet, embedded attachments, and document-level
  JavaScript removed by rebuilding from pages. Pages, text, and geometry preserved;
  idempotent and byte-stable. Password-protected files refused. Invisible characters in
  content streams are detected and reported but explicitly **not** claimed as removed.

### Code engine

- Trojan Source detection (CVE-2021-42574) across all 12 bidirectional control
  characters, reported CRITICAL with line, column, and codepoint, and removed on purge.
- Homoglyph detection (CVE-2021-42694) using a mixed-script rule: a confusable in a
  token that also holds ASCII letters is MEDIUM; a word written wholly in another
  script is INFO.
- Source code is never NFKC-normalized (it rewrites string literal values) and never
  paraphrased. Confusable folding is opt-in via `--fold-homoglyphs-in-code`.

### Evaluation

- Correct windowed 2D SSIM, PSNR, semantic similarity, and perplexity, each reporting
  which implementation produced it and whether it is exact.
- Deterministic fixture generation (`nullorigin build-datasets`).
- Benchmark harness that measures every value it reports and exits non-zero on failure.
  Thresholds it cannot verify are reported `INCONCLUSIVE`, never PASS or FAIL.

### CLI

- `run`, `purge`, `inspect`, `benchmark`, `build-datasets`, `test`.
- Text encoding auto-detection across UTF-8/16/32, CP1252, and Latin-1, written back in
  the encoding the file arrived in.
- Unsupported formats refused with specific guidance; a refused file never produces
  output.

### Security

- Proxy binds `127.0.0.1` by default; a non-loopback bind is refused unless a telemetry
  token is configured or `--allow-public-bind` is passed.
- `/telemetry` and `/telemetry/reset` gated by a constant-time token comparison.
- Request bodies capped at 100 MiB; SSE buffer capped at 1 MiB.
- Container runs as a non-root user.

### Packaging

- Apache-2.0 with author attribution throughout.
- Multi-architecture Dockerfile with healthcheck, and Docker Compose with an Ollama
  sidecar.
- GitHub Actions CI across Python 3.10–3.12 on Ubuntu and macOS, plus a container
  smoke test.
- 302 tests.

[1.0.0]: https://github.com/rakib-nyc/nullorigin/releases/tag/v1.0.0
