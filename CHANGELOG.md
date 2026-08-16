# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.2.0] — 2026-08-16

Follows the same reader report as 1.1.0: *a paraphrase SLM can quietly change
semantics in a way a z-score drop won't catch.* 1.1.0 fixed the code half. This
is the semantics half.

### Measured first

Six drift cases plus a faithful control, scored three ways:

| case | `lexical_f1` | embedding cosine | bidirectional NLI |
| --- | --- | --- | --- |
| negation dropped | 0.70 | 0.77 ok | 0.000 ok |
| number 5 → 50 | 0.82 | 0.81 ok | 0.000 ok |
| entity/role swap | 0.81 | **0.985 WRONG** | 0.000 ok |
| quantifier all → some | 0.88 | 0.91 ok | 0.000 ok |
| hedge removed | 0.27 | **0.953 WRONG** | 0.011 ok |
| "must not" → "must" | 0.83 | **0.947 WRONG** | 0.000 ok |
| faithful rewrite | **0.33** | 0.931 ok | 0.998 ok |

Lexical overlap is **inverted** — every corrupted rewrite outranked the faithful
one. Embedding cosine wrongly accepts three of six at a 0.92 threshold, so the
previous advice to "install nullorigin[metrics] for a real measurement" was
itself misleading.

### Added
- `nullorigin/evaluation/fidelity.py`:
  - **Invariant extraction** — numbers, negation count, modal strength,
    quantifier strength, URLs, emails, identifiers, named entities.
    Deterministic, dependency-free, explainable. Modals and quantifiers compare
    by *meaning class*, so `may → might` passes while `may → must` fails.
  - **Bidirectional NLI entailment** via a cross-encoder, gated behind the new
    `nullorigin[nli]` extra. Catches role swaps, which invariant counting
    cannot see when every entity survives.
  - Comparison is blind to NullOrigin's own edits: folding `Сyrillic` to
    `Cyrillic` is deliberate sanitization, not an invented entity.
- **The check is a gate, not a report.** `StatisticalTextNeutralizer.neutralize`
  now validates each candidate rewrite, retries at a lower temperature on
  failure (drift is temperature-driven), and after the retry budget returns the
  **original** with `ok=False` and the reason. Measuring drift after the fact
  does not help if the damaged text has already gone out.
- `text.fidelity.*` settings with `NULLORIGIN_FIDELITY_*` overrides.
- `fidelity_retries` and `fidelity_rejections` telemetry counters.
- Benchmark reports `pass_fidelity`, the method used, and example failures;
  cosine is demoted to `mean_cosine_or_lexical`, reference only.

### Fixed
- **A broken optional dependency crashed a metric.** A half-installed
  `sentence-transformers` raises `ValueError` on import, not `ImportError`, and
  the guard only caught the latter — so `semantic_similarity` propagated it
  instead of degrading to the lexical path.

### Changed
- 38 tests added; suite is now 384. Verified passing both with and without the
  NLI dependencies installed.

---

## [1.1.0] — 2026-08-16

### Fixed
- **The proxy paraphrased code.** Assistant replies mix prose and code in one
  string, and the whole string was handed to the rewriting model — so fenced
  code blocks and inline spans were rewritten along with the prose. The result
  no longer runs, and because the z-score drops either way, nothing downstream
  caught it. Reported by a reader; the code engine added in 1.0.0 only ever
  protected files passed to the CLI, never responses passing through the proxy.
- **NFKC reached code in the streaming path.** Per-delta unicode cleaning ran
  regardless of fence state, so string literal values inside a streamed code
  block were normalized: `"Ｈｅｌｌｏ"` became `"Hello"`.
- **A delta straddling a fence boundary was mis-attributed.** Fence state was
  evaluated once per delta, so a delta ending with the closing ``` looked like
  prose in its entirety. Attribution is now per line.
- **Rewriting collapsed the blank line before a fence.** Models strip
  surrounding whitespace, turning "prose\n\n```python" into "prose```python",
  which stops the block rendering as code. Leading and trailing whitespace of
  each prose span is now preserved across the rewrite.

### Added
- `nullorigin/engines/text/markdown_segmenter.py`: a CommonMark-compatible
  splitter (backtick and tilde fences, 3+ markers, up to 3 spaces of
  indentation, info strings, matched backtick runs for inline spans) whose
  segmentation is lossless — rejoining reproduces the input byte-for-byte.
  Unclosed fences fail safe by protecting the remainder.
- `FenceTracker` for incremental fence state across streaming deltas, including
  `split()` for per-line attribution within one delta.
- `text.protect_code_blocks` and `text.protect_inline_code` settings, both on by
  default, with `NULLORIGIN_PROTECT_CODE_BLOCKS` / `NULLORIGIN_PROTECT_INLINE_CODE`
  environment overrides.
- `code_segments_protected` telemetry counter.

### Changed
- 43 tests added; suite is now 345.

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

[1.2.0]: https://github.com/rakib-nyc/nullorigin/releases/tag/v1.2.0
[1.1.0]: https://github.com/rakib-nyc/nullorigin/releases/tag/v1.1.0
[1.0.0]: https://github.com/rakib-nyc/nullorigin/releases/tag/v1.0.0
