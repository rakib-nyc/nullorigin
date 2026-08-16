# PROJECT NULLORIGIN: UNIVERSAL AI PROVENANCE & WATERMARK SANITIZATION MIDDLEWARE

================================================================================
Document Type: Technical Architecture Whitepaper & Autonomous Multi-Agent Directive
Target Environment: MacBook / Gemini CLI Multi-Agent Orchestrator / Local Compute
Primary Author & Attribution: Muhammad Rakibul Islam (imrakibul@gmail.com)
Project Name: NullOrigin (nullorigin-proxy / nullorigin-core)
Release Tier: Research-Grade Open Source / Apache-2.0 License
================================================================================

## SECTION 1: EXECUTIVE SUMMARY, LEGAL SAFEGUARDS, & ATTRIBUTION

### 1.1 Project Mission
`NullOrigin` is an open-source, provider-agnostic, local reverse-proxy middleware and software suite designed to inspect, intercept, and mathematically neutralize synthetic provenance indicators (watermarks, statistical token-selection biases, metadata credentials, and latent steganography) across multimodal generative AI pipelines (Text, Image, and Audio). 

`NullOrigin` acts as a transparent network boundary layer between client applications and upstream AI inference providers (Anthropic Claude, OpenAI GPT/DALL-E/Sora, Google Gemini/Imagen/SynthID, etc.).

### 1.2 Attribution & Intellectual Property Directive
* **Sole Author Attribution:** `Muhammad Rakibul Islam`
* **Contact Email:** `imrakibul@gmail.com`
* **License:** Apache License, Version 2.0.
* **Permissiveness & Freedom:** Highly permissive for academic, developer, and research adoption; guarantees strong patent defense while explicitly mandating retention of the copyright notice and attribution to **Muhammad Rakibul Islam**.

```text
Copyright 2026 Muhammad Rakibul Islam <imrakibul@gmail.com>

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

### 1.3 Disclaimer & Operational Boundaries
This repository and its codebase are **research-grade artifacts** released strictly for statistical research, privacy evaluation, watermarking robustness benchmarking, and cryptographic resilience testing. 
* **NO WARRANTIES:** THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
* **CONTRIBUTIONS:** Welcomes open research contributions, algorithmic enhancements, and public pull requests under the Apache-2.0 governance model.

---

## SECTION 2: THEORETICAL & MATHEMATICAL FOUNDATIONS OF AI WATERMARKING

To construct universal neutralization algorithms, the autonomous agents must understand the mathematical mechanics of contemporary watermarking regimes.

```text
+-----------------------------------------------------------------------------------+
|                           AI WATERMARKING TAXONOMY                                |
+------------------------+---------------------------------+------------------------+
| 1. TEXT DOMAIN         | 2. IMAGE / VIDEO DOMAIN         | 3. AUDIO DOMAIN        |
+------------------------+---------------------------------+------------------------+
| - KGW Green/Red List   | - C2PA / JUMBF Manifests        | - Phase Modulation     |
| - SynthID-Text Bias    | - SynthID Image (Wavelet/Freq)  | - AudioSeal Embedding  |
| - Cryptographic Seeds  | - Zero-Width Unicode   | - Tree-Ring Latent Perturbation | - Spectrogram Masking  |
| - Spatial Patch Injections      | - Inaudible Echoes     |
+------------------------+---------------------------------+------------------------+
```

### 2.1 Text-Domain Watermarking Mechanics

#### A. Kirchenbauer et al. (KGW) Framework
The baseline standard for LLM watermarking partitions the vocabulary $V$ dynamically at each generation step $t$.
1. **Hash Seeding:** A pseudo-random hash generator is seeded with the prefix context token:
   $$s_t = \text{Hash}(w_{t-k}, \dots, w_{t-1})$$
2. **Vocabulary Partitioning:** Vocabulary $V$ is pseudo-randomly partitioned into:
   * **Green List ($G_t$):** Size $\gamma |V|$, where $\gamma \in (0, 1)$ (typically $\gamma = 0.5$).
   * **Red List ($R_t$):** Size $(1 - \gamma)|V|$.
3. **Logit Bias Injection:** A positive constant $\delta > 0$ is added to the unnormalized logits $l_{t, v}$ for all tokens $v \in G_t$:
   $$\tilde{l}_{t, v} = \begin{cases} l_{t, v} + \delta, & \text{if } v \in G_t \\ l_{t, v}, & \text{if } v \in R_t \end{cases}$$
4. **Detection Metric ($z$-score):** Given a token sequence of length $T$, the detector counts green list hits $|S_G| = \sum_{t=1}^T \mathbb{I}(w_t \in G_t)$. Under the null hypothesis $H_0$ (human / unwatermarked text), $|S_G| \sim \text{Binomial}(T, \gamma)$. The test statistic is:
   $$z = \frac{|S_G| - \gamma T}{\sqrt{T \gamma (1 - \gamma)}}$$
   If $z > 4.0$ (corresponding to $p < 3 \times 10^{-5}$), the text is flagged as synthetic.

#### B. Google SynthID-Text (Gumbel & Tournament Sampling)
Rather than hard green/red splits, SynthID-Text modifies sampling using Gumbel distributions or tournament scoring:
* Applies an unkeyed or keyed pseudo-random function $f_\kappa(w_{<t}, v)$ to generate pseudo-random values $g_v \in [0, 1]$.
* Biases token probabilities dynamically while attempting to preserve generation entropy ($H(P)$) and minimize Perplexity (PPL) degradation.

#### C. Neutralization Strategy for Text
* **Mathematical Vector:** The watermark's integrity relies entirely on local n-gram token-transition dependencies seeded by $w_{t-k:t-1}$.
* **Mechanism of Destruction:** 
  1. Strip all zero-width characters (e.g., `U+200B`, `U+200C`, `U+200D`, `U+FEFF`).
  2. Perform **Span-Constrained Stochastic Paraphrasing** via an unwatermarked local Small Language Model (SLM, e.g., LLaMA-3-8B-Instruct, Mistral-7B, or Gemma-2-2B) running via `llama.cpp` / `vLLM` / `ollama`.
  3. The local SLM shifts token boundary alignments, replaces green-listed synonyms, alters clause order, and reduces the detected $z$-score to $|z| \le 1.5$ ($H_0$ distribution) while preserving semantic cosine similarity ($\text{BERTScore} \ge 0.92$).

---

### 2.2 Image-Domain Watermarking Mechanics

#### A. C2PA / Content Credentials Metadata
* **Mechanism:** Cryptographically signed JUMBF (JPEG Universal Metadata Box Format) assertions embedded in image headers (`APP11` markers in JPEG, `tEXt`/`iTXt` chunks in PNG, or `c2pa` boxes in WebP/AVIF).
* **Neutralization:** Cryptographic stripping and raw pixel re-encoding without metadata inheritance.

#### B. Frequency & Latent Steganography (SynthID-Image / Tree-Ring)
* **SynthID-Image:** Uses an adversarial encoder-decoder network that injects subtle imperceptible shifts into discrete cosine transform (DCT) or discrete wavelet transform (DWT) coefficients across specific color channels (e.g., $YC_bC_r$).
* **Tree-Ring:** Embeds a circularly symmetric Fourier pattern into the initial diffusion noise vector $x_T$ in latent diffusion models (e.g., Stable Diffusion, Imagen).
* **Neutralization (Latent Perturbation & Regeneration):**
  * **Level 1 (Fast):** Spatial jitter, micro-cropping (0.5–1%), high-frequency wavelet thresholding, and color-space dither with a calibrated bilateral filter.
  * **Level 2 (Deep Regeneration - `CtrlRegen` pipeline):** Pass the image through a local VAE encoder-decoder or lightweight ControlNet / Latent Inpainting filter with an imperceptible noise budget ($\epsilon \le 0.03$), destroying exact Fourier ring phases and steganographic patterns while maintaining Structural Similarity Index ($\text{SSIM} \ge 0.95$) and Peak Signal-to-Noise Ratio ($\text{PSNR} \ge 36\text{ dB}$).

---

### 2.3 Audio-Domain Watermarking Mechanics (AudioSeal / SynthID-Audio)
* **Mechanism:** Hidden narrow-band phase modulation or low-amplitude localized spectral additions below psychoacoustic masking thresholds.
* **Neutralization:** Dual-channel phase randomization, band-stop notch shifting across non-critical frequencies, and controlled soft psychoacoustic re-quantization.

---

## SECTION 3: SYSTEM ARCHITECTURE & SUBSYSTEM SPECIFICATIONS

```text
                           +------------------------+
                           |  Client / Application  |
                           +------------------------+
                                       |
                   [Target API Request: localhost:8080/v1/...]
                                       v
                     +====================================+
                     |       NULLORIGIN CORE PROXY        |
                     +====================================+
                     | 1. HTTP/SSE Stream Interceptor     |
                     | 2. Provider Schema Adapter         |
                     |    (Anthropic / OpenAI / Gemini)   |
                     +====================================+
                                       |
                         [Forward unmodified prompt]
                                       v
                     +------------------------------------+
                     |    Upstream Provider API Engine    |
                     | (api.anthropic.com / api.openai)   |
                     +------------------------------------+
                                       |
                          [Watermarked Payload Output]
                                       v
                     +====================================+
                     |    SANITIZATION PIPELINE ROUTER    |
                     +====================================+
                                  /    |    \
                                 /     |     \
               (Text Payload)   /      |      \  (Audio Payload)
                               v       |       v
               +-----------------+     |     +-----------------+
               |  MODULE B: TEXT |     |     | MODULE D: AUDIO |
               |  - Unicode Purge|     |     | - Phase Dither  |
               |  - KGW Breaker  |     |     | - Spec Masking  |
               |  - SLM Rewriter |     |     +-----------------+
               +-----------------+     |
                                       v
                              +-----------------+
                              | MODULE C: MEDIA |
                              | - C2PA Scrubber |
                              | - Wavelet Dither|
                              | - VAE CtrlRegen |
                              +-----------------+
                                       \
                                        v
                     +====================================+
                     | 4. Schema Reconstruction & Output  |
                     |    (Preserves tokens, SSE, JSON)   |
                     +====================================+
                                       |
                                       v
                           +------------------------+
                           | Sanitized Stream/File  |
                           +------------------------+
```

### 3.1 Subsystem Component Breakdown

1. **`nullorigin-proxy` (Core Engine):**
   * High-throughput asynchronous proxy engine written in Python (FastAPI/`uvicorn`/`httpx`) or compiled Rust (`hyper`/`tokio`).
   * Transparently mimics OpenAI (`/v1/chat/completions`), Anthropic (`/v1/messages`), and Google Gemini (`/v1beta/models/...`) REST and Server-Sent Event (SSE) streaming formats.
2. **`nullorigin-text` (Statistical De-Watermarking Engine):**
   * Regex-based non-printable Unicode and invisible tag stripper.
   * Semantic mutation engine that hooks into local inference backends (`ollama`, `vLLM`, or embedded `llama-cpp-python`) with adaptive temperature ($T \in [0.6, 0.85]$) to disrupt red/green token selections.
   * Internal verification test ($z$-score calculator) to validate watermark reduction before releasing payloads.
3. **`nullorigin-media` (Image & Provenance Scrubber):**
   * Lossless C2PA / EXIF / XMP / IPTC metadata eliminator.
   * Steganography scrambler utilizing `PyWavelets`, `OpenCV`, and a local lightweight VAE regeneration pipeline.
4. **`nullorigin-audio` (Acoustic Sanitizer):**
   * Audio file processor using `torchaudio` and `scipy.signal` to scramble phase watermarks and strip inaudible high-frequency beacons.
5. **`nullorigin-benchmark` (Validation & Detection Suite):**
   * Implementations of standard watermark detectors: KGW Statistical Detector, SynthID-Text Detector, and C2PA Manifest Inspector.
   * Benchmark metrics harness: Perplexity (PPL via GPT-2 / LLaMA), Semantic Cosine Similarity (via Sentence-Transformers), SSIM, PSNR.

---

## SECTION 4: MULTI-AGENT AUTONOMOUS CODING DIRECTIVE

This section contains the exact operational tasks, dependency graph, and execution directives for multi-agent deployment.

```text
================================================================================
MULTI-AGENT TASK GRAPH & DEPENDENCY TREE
================================================================================

[Agent 1: Proxy Core] ----+
                          |--> [Agent 5: CLI & Packaging] ---> [Agent 6: Deploy]
[Agent 2: Text Scrubber] -+            ^
                          |            |
[Agent 3: Media Scrubber]-+            |
                          |            |
[Agent 4: Benchmarks] ----+------------+
```

### AGENT 1: Reverse Proxy & Schema Mimicry Specialist
* **Objective:** Build the high-performance async interception server.
* **Key Tasks:**
  1. Implement FastAPI reverse proxy supporting Anthropic, OpenAI, and Google Gemini endpoints.
  2. Implement full Server-Sent Events (SSE) streaming support. Build a sliding token window (buffer of 30-50 tokens) to allow real-time paraphrasing without breaking stream continuity.
  3. Ensure transparent pass-through of authentication headers.
  4. Build health check and runtime telemetry endpoints.

### AGENT 2: Text Neutralization & Statistical De-Watermarking Engineer
* **Objective:** Implement text sanitization algorithms neutralizing KGW and SynthID-Text watermarks.
* **Key Tasks:**
  1. Write `clean_unicode_artifacts(text: str) -> str` to scrub all zero-width characters and homoglyphs.
  2. Build `StatisticalTextNeutralizer` with pluggable backends (Ollama API / `llama-cpp-python`).
  3. Design high-precision system prompts for lossless semantic paraphrasing.
  4. Implement an embedded KGW $z$-score calculator.

### AGENT 3: Computer Vision & Media Scrubber Engineer
* **Objective:** Build the image, audio, and metadata sanitization engine.
* **Key Tasks:**
  1. Write `purge_c2pa_metadata(input_bytes: bytes, mime_type: str) -> bytes` using Pillow.
  2. Write `disrupt_spatial_steganography(image: Image) -> Image` applying adaptive color-dither, micro-spatial transformation, and 2D Discrete Wavelet Transform (DWT).
  3. Write `disrupt_audio_watermarks(audio_path: str) -> bytes` applying phase shifts in the frequency domain.

### AGENT 4: Benchmark, Datasets & Quality Verification Engineer
* **Objective:** Build the automated evaluation suite.
* **Key Tasks:**
  1. Construct synthetic test datasets (`datasets/text/watermarked_kgw.json`, `datasets/images/c2pa_tagged.png`).
  2. Implement mathematical evaluation metrics (z-score reduction, PPL delta, BERTScore, SSIM, PSNR).
  3. Write automated end-to-end integration tests using `pytest`.

### AGENT 5: Documentation, Packaging, CI/CD & GitHub Release Engineer
* **Objective:** Package the entire project into a publication-ready GitHub repository.
* **Key Tasks:**
  1. Generate clean `pyproject.toml` with CLI entrypoint `nullorigin`.
  2. Build multi-platform `Dockerfile` and `docker-compose.yml`.
  3. Write a production-grade `README.md` with explicit attribution to **Muhammad Rakibul Islam** (`imrakibul@gmail.com`).

---

## SECTION 5: COMPLETE REPOSITORY SPECIFICATION & SKELETON

```text
nullorigin/
├── LICENSE                        # Apache License 2.0 (Author: Muhammad Rakibul Islam)
├── README.md                      # Comprehensive developer and benchmark documentation
├── pyproject.toml                 # Package dependencies and CLI entrypoints
├── Dockerfile                     # Containerization with Apple Silicon / Linux support
├── docker-compose.yml             # Orchestration with local Ollama service
├── nullorigin.yaml                # Default configuration file
├── nullorigin/
│   ├── __init__.py                # Package version & metadata
│   ├── cli.py                     # CLI commands (run, benchmark, test, purge)
│   ├── config.py                  # Pydantic v2 settings management
│   ├── proxy/
│   │   ├── __init__.py
│   │   ├── server.py              # FastAPI / Uvicorn reverse proxy core
│   │   ├── interceptors.py        # Request/Response routing and stream buffering
│   │   └── schemas.py             # Provider request-response models
│   ├── engines/
│   │   ├── __init__.py
│   │   ├── text/
│   │   │   ├── __init__.py
│   │   │   ├── unicode_cleaner.py # Zero-width and hidden tag remover
│   │   │   ├── paraphraser.py     # Local SLM structural mutation pipeline
│   │   │   └── kgw_detector.py    # Statistical z-score verification engine
│   │   ├── media/
│   │   │   ├── __init__.py
│   │   │   ├── c2pa_remover.py    # JUMBF / EXIF / XMP metadata stripper
│   │   │   └── stego_breaker.py   # DWT/DCT frequency perturbation
│   │   └── audio/
│   │       ├── __init__.py
│   │       └── audio_cleaner.py   # Phase dither & spectral masking
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py             # SSIM, PSNR, BERTScore, z-score
│       └── runner.py              # Automated benchmark runner
├── tests/
│   ├── test_proxy.py              # End-to-end proxy integration tests
│   ├── test_text_engine.py        # Text de-watermarking unit tests
│   ├── test_media_engine.py       # Image/C2PA stripping tests
│   └── test_benchmarks.py         # Verification against sample datasets
└── benchmarks/
    └── sample_data/               # Pre-packaged evaluation fixtures
```

---

## SECTION 6: CONCRETE CODE IMPLEMENTATIONS FOR CORE MODULES

### 6.1 `nullorigin/engines/text/unicode_cleaner.py`
```python
import re
import unicodedata

INVISIBLE_UNICODE_REGEX = re.compile(
    r"[\u200B-\u200D\uFEFF\u200E\u200F\u202A-\u202E\u2060-\u206F\uFFF9-\uFFFB]"
)

def purge_invisible_tokens(text: str) -> str:
    if not text:
        return ""
    cleaned = INVISIBLE_UNICODE_REGEX.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    return cleaned
```

### 6.2 `nullorigin/engines/text/kgw_detector.py`
```python
import hashlib
import math
from typing import List, Tuple

class KGWStatisticalDetector:
    def __init__(self, gamma: float = 0.5, hash_key: int = 15485863):
        self.gamma = gamma
        self.hash_key = hash_key

    def _get_greenlist_status(self, prev_token: str, current_token: str) -> bool:
        seed_str = f"{self.hash_key}_{prev_token}_{current_token}"
        hash_val = int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest(), 16)
        return (hash_val % 1000) / 1000.0 < self.gamma

    def calculate_z_score(self, tokens: List[str]) -> Tuple[float, int, int]:
        if len(tokens) < 2: return 0.0, 0, 0
        green_count = sum(1 for i in range(1, len(tokens)) if self._get_greenlist_status(tokens[i - 1], tokens[i]))
        total_evaluated = len(tokens) - 1
        expected_count = self.gamma * total_evaluated
        std_dev = math.sqrt(total_evaluated * self.gamma * (1.0 - self.gamma))
        if std_dev == 0: return 0.0, green_count, total_evaluated
        return (green_count - expected_count) / std_dev, green_count, total_evaluated
```

### 6.3 `nullorigin/engines/text/paraphraser.py`
```python
import httpx
from typing import Optional

class LocalNeuralParaphraser:
    def __init__(self, ollama_endpoint: str = "http://localhost:11434", model: str = "llama3.2:3b"):
        self.endpoint = ollama_endpoint
        self.model = model
        self.system_prompt = (
            "You are an expert semantic restructuring engine. "
            "Rewrite the provided text to completely alter token sequences while maintaining 100% "
            "of the original factual meaning and formatting. Output ONLY the rewritten text."
        )

    async def paraphrase(self, text: str, temperature: float = 0.75) -> Optional[str]:
        if not text or len(text.strip()) == 0: return text
        payload = {
            "model": self.model,
            "prompt": f"System: {self.system_prompt}\n\nUser Input:\n{text}\n\nRewritten Output:",
            "stream": False,
            "options": {"temperature": temperature, "top_p": 0.9},
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(f"{self.endpoint}/api/generate", json=payload)
            if response.status_code == 200: return response.json().get("response", "").strip()
            return text
```

### 6.4 `nullorigin/engines/media/c2pa_remover.py`
```python
import io
from PIL import Image, ImageOps

def purge_image_metadata(image_bytes: bytes, output_format: str = "PNG") -> bytes:
    input_buffer = io.BytesIO(image_bytes)
    with Image.open(input_buffer) as img:
        img = ImageOps.exif_transpose(img)
        data = list(img.getdata())
        clean_img = Image.new(img.mode, img.size)
        clean_img.putdata(data)
        output_buffer = io.BytesIO()
        clean_img.save(
            output_buffer, format=output_format, optimize=True,
            quality=95 if output_format.upper() in ["JPEG", "JPG"] else None
        )
        return output_buffer.getvalue()
```

### 6.5 `nullorigin/proxy/server.py`
```python
import json
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
import httpx
import uvicorn
from nullorigin.engines.text.unicode_cleaner import purge_invisible_tokens
from nullorigin.engines.text.paraphraser import LocalNeuralParaphraser
from nullorigin.engines.media.c2pa_remover import purge_image_metadata

app = FastAPI(title="NullOrigin Proxy")
paraphraser = LocalNeuralParaphraser()
UPSTREAM_MAP = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com", "gemini": "https://generativelanguage.googleapis.com"}

@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy_handler(request: Request, path: str):
    provider = request.headers.get("x-nullorigin-provider", "openai").lower()
    target_url = f"{UPSTREAM_MAP.get(provider, 'https://api.openai.com')}/v1/{path}"
    body = await request.body()
    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)

    async with httpx.AsyncClient(timeout=120.0) as client:
        upstream_req = client.build_request(method=request.method, url=target_url, headers=headers, content=body)
        upstream_res = await client.send(upstream_req, stream=True)
        content_type = upstream_res.headers.get("content-type", "")

        if "application/json" in content_type:
            raw_content = await upstream_res.aread()
            try:
                data = json.loads(raw_content)
                if "choices" in data:
                    for choice in data["choices"]:
                        if "message" in choice and "content" in choice["message"]:
                            sanitized = await paraphraser.paraphrase(purge_invisible_tokens(choice["message"]["content"]))
                            choice["message"]["content"] = sanitized
                return Response(content=json.dumps(data), status_code=upstream_res.status_code, media_type="application/json")
            except Exception:
                return Response(content=raw_content, status_code=upstream_res.status_code, media_type="application/json")

        elif any(img_type in content_type for img_type in ["image/png", "image/jpeg", "image/webp"]):
            raw_image = await upstream_res.aread()
            return Response(content=purge_image_metadata(raw_image), status_code=upstream_res.status_code, media_type=content_type)

        return StreamingResponse(upstream_res.aiter_raw(), status_code=upstream_res.status_code, media_type=content_type)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
```

---

## SECTION 7: PACKAGING & REPO ARTIFACTS

### 7.1 `pyproject.toml`
```toml
[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "nullorigin"
version = "1.0.0"
description = "Universal AI Provenance & Watermark Sanitization Middleware"
authors = [{ name = "Muhammad Rakibul Islam", email = "imrakibul@gmail.com" }]
readme = "README.md"
license = { text = "Apache-2.0" }
requires-python = ">=3.10"
dependencies = [
    "fastapi>=0.110.0",
    "uvicorn[standard]>=0.28.0",
    "httpx>=0.27.0",
    "pydantic>=2.6.0",
    "pillow>=10.2.0",
    "numpy>=1.26.0",
    "PyWavelets>=1.5.0",
    "scipy>=1.12.0",
    "click>=8.1.0"
]
```

### 7.2 Production `README.md`
```markdown
# NullOrigin 🛡️
> **Universal AI Provenance & Watermark Sanitization Middleware**

`NullOrigin` is an open-source, provider-agnostic, zero-friction local reverse proxy designed to inspect, intercept, and mathematically neutralize AI watermarks, provenance manifests (C2PA), and statistical token biases across Text, Image, and Audio generations.

## 🚀 Quickstart
```bash
git clone https://github.com/imrakibul/nullorigin.git
cd nullorigin
docker-compose up -d
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="your-actual-upstream-api-key")
response = client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "Write an essay"}])
print(response.choices[0].message.content) # Sanitized output
```

## 📜 Legal Notice & Attribution
- **Author & Creator:** Muhammad Rakibul Islam
- **Contact:** imrakibul@gmail.com
- **License:** Apache License, Version 2.0
```

---

## SECTION 8: GEMINI CLI MULTI-AGENT LAUNCH DIRECTIVE

**Instructions for the AI Orchestrator:**

You are an autonomous Lead Software Architect and Multi-Agent Orchestrator. 
Your objective is to read this "Project NullOrigin Technical Whitepaper" 
and autonomously create, research, code, test, benchmark, and package the complete 
`NullOrigin` repository on this local macOS machine.

You must:
1. Initialize the project directory structure exactly as specified in Section 5.
2. Deploy sub-agents to concurrently build the Proxy Engine, Text Scrubber, Media Scrubber, and Benchmarking Suite using the code blocks provided in Section 6.
3. Generate the `pyproject.toml` and `README.md` files as specified in Section 7.
4. Ensure explicit and exclusive author attribution to **Muhammad Rakibul Islam** (`imrakibul@gmail.com`) under the Apache-2.0 License in all relevant files.
5. Create automated tests and confirm structural integrity.

Begin execution now.
