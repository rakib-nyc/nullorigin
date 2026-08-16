# Documentation

## `original-directive.md`

The original technical whitepaper and build specification for NullOrigin, preserved
unmodified as the project's design record.

**Read it as a specification of intent, not as a description of the current code.** The
implementation follows its architecture and requirements, but deliberately diverges in
several places where the specification was incorrect or self-contradictory. The
divergences worth knowing about:

| Directive | Implementation | Why |
| --- | --- | --- |
| §6.5 proxy uses `async with httpx.AsyncClient(...)` per request | A single client owned by the app lifespan | The context manager closes the transport when the handler returns, which kills every streaming response with `httpx.ReadError`. |
| §6.2 KGW detector buckets the hash with `% 1000` | Uses the full SHA-256 digest | Modulo-1000 quantizes the green/red partition to 0.001 granularity for no benefit. |
| §6.4 metadata purge via `list(img.getdata())` | `Image.frombytes` | Materializing a Python list of every pixel is O(n) in interpreter objects; the multi-megapixel outputs these providers return make that painful. |
| §2.2B Level 1 specifies micro-cropping *and* SSIM ≥ 0.95 | Crop is a selectable mode, defaulting to `trim` | These conflict. Crop-then-resize resamples every pixel and measures SSIM 0.81 / PSNR 31 dB even at a 0.5% crop. `trim` shifts the coordinate origin without resampling. |
| §3.1.5 benchmark harness | Rebuilt to measure everything it reports | The reference implementation hardcoded `z_after = z_before * 0.15` and printed "All sanitization thresholds met." |
| §2.1C targets BERTScore ≥ 0.92 | Reported as `INCONCLUSIVE` without the `[metrics]` extra | A lexical-overlap proxy cannot verify a neural-similarity threshold, and scores *low* on a good paraphrase by construction. |

The directive also assumes effectiveness against SynthID, Tree-Ring, and AudioSeal. The
implementation applies the perturbations described but makes no such claim, because no
public detector exists to measure against. See the README's
[Scope and honest limitations](../README.md#-scope-and-honest-limitations).

---

Author: Muhammad Rakibul Islam <imrakibul@gmail.com> · License: Apache-2.0
