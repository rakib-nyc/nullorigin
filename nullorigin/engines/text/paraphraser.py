"""
Local SLM structural mutation pipeline.

KGW-family watermarks are carried by local n-gram token transitions: the green
list at step t is seeded by the preceding tokens. Rewriting the surface form
with an *unwatermarked* model reseeds every position, which is why paraphrasing
is the standard robustness attack in the literature. This module provides the
rewrite backends; `kgw_detector` measures whether it worked.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import asyncio
import random
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from nullorigin.config import FidelitySettings, Settings

SYSTEM_PROMPT = (
    "You are an expert semantic restructuring engine. "
    "Rewrite the provided text to completely alter token sequences while maintaining 100% "
    "of the original factual meaning, tone, and markdown formatting. "
    "Vary sentence length and clause order. Do not add commentary, preamble, or "
    "explanation. Output ONLY the rewritten text."
)

# Reasoning models (qwen3, deepseek-r1, and similar) prepend a chain-of-thought
# block. Leaving it in would inject the model's deliberation into the payload.
_REASONING_BLOCK = re.compile(
    r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE
)
# Preambles some instruct models emit despite the "output ONLY" instruction.
_PREAMBLE = re.compile(
    r"^\s*(here(?:'s| is)[^:\n]{0,60}:|rewritten (?:text|output|version)\s*:)\s*",
    re.IGNORECASE,
)


def clean_model_output(raw: str) -> str:
    """Strip reasoning blocks, preambles, and wrapping quotes from a rewrite."""
    if not raw:
        return ""
    out = _REASONING_BLOCK.sub("", raw)
    # An unterminated <think> means the block ran to the end of the response.
    if "<think>" in out.lower():
        out = re.split(r"</?think(?:ing)?>", out, flags=re.IGNORECASE)[-1]
    out = _PREAMBLE.sub("", out.strip())
    if len(out) > 1 and out[0] == out[-1] and out[0] in "\"'":
        out = out[1:-1]
    return out.strip()


@dataclass
class NeutralizationResult:
    """Outcome of a rewrite attempt.

    `ok` is False when the backend was unreachable, returned something
    unusable, or produced a rewrite that failed the fidelity gate. Callers fall
    back to the original text but the failure is counted rather than swallowed,
    so a misconfigured Ollama does not silently look like a successful
    sanitization.
    """

    text: str
    ok: bool
    backend: str
    error: str | None = None
    # Populated when the fidelity gate ran.
    attempts: int = 1
    fidelity_issues: list[str] = field(default_factory=list)
    fidelity_method: str | None = None


class ParaphraseBackend:
    """Interface for a rewrite backend."""

    name = "base"

    async def rewrite(self, text: str, temperature: float, top_p: float) -> NeutralizationResult:
        raise NotImplementedError

    async def available(self) -> bool:
        return True


class OllamaBackend(ParaphraseBackend):
    """Rewrite via a local Ollama daemon (`/api/generate`)."""

    name = "ollama"

    def __init__(self, endpoint: str, model: str, timeout: float = 60.0):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                res = await client.get(f"{self.endpoint}/api/tags")
                return res.status_code == 200
        except httpx.HTTPError:
            return False

    async def rewrite(self, text: str, temperature: float, top_p: float) -> NeutralizationResult:
        payload = {
            "model": self.model,
            "prompt": f"System: {SYSTEM_PROMPT}\n\nUser Input:\n{text}\n\nRewritten Output:",
            "stream": False,
            "options": {"temperature": temperature, "top_p": top_p},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.endpoint}/api/generate", json=payload)
            if response.status_code != 200:
                return NeutralizationResult(
                    text, False, self.name, f"HTTP {response.status_code}: {response.text[:200]}"
                )
            out = clean_model_output(response.json().get("response") or "")
            if not out:
                return NeutralizationResult(text, False, self.name, "empty response")
            return NeutralizationResult(out, True, self.name)
        except httpx.HTTPError as exc:
            return NeutralizationResult(text, False, self.name, f"{type(exc).__name__}: {exc}")
        except ValueError as exc:  # malformed JSON
            return NeutralizationResult(text, False, self.name, f"bad JSON: {exc}")


class OpenAICompatibleBackend(ParaphraseBackend):
    """Rewrite via any OpenAI-compatible `/v1/chat/completions` server.

    Covers vLLM, llama.cpp's server, LM Studio, and text-generation-webui.
    """

    name = "openai_compatible"

    def __init__(self, endpoint: str, model: str, api_key: str = "", timeout: float = 60.0):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    async def available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                res = await client.get(f"{self.endpoint}/v1/models", headers=self._headers())
                return res.status_code < 500
        except httpx.HTTPError:
            return False

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def rewrite(self, text: str, temperature: float, top_p: float) -> NeutralizationResult:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.endpoint}/v1/chat/completions", json=payload, headers=self._headers()
                )
            if response.status_code != 200:
                return NeutralizationResult(
                    text, False, self.name, f"HTTP {response.status_code}: {response.text[:200]}"
                )
            data = response.json()
            out = clean_model_output(data["choices"][0]["message"]["content"] or "")
            if not out:
                return NeutralizationResult(text, False, self.name, "empty response")
            return NeutralizationResult(out, True, self.name)
        except httpx.HTTPError as exc:
            return NeutralizationResult(text, False, self.name, f"{type(exc).__name__}: {exc}")
        except (KeyError, IndexError, ValueError) as exc:
            return NeutralizationResult(text, False, self.name, f"bad payload: {exc}")


class LlamaCppBackend(ParaphraseBackend):
    """Rewrite via in-process `llama-cpp-python`, loaded lazily from a GGUF path."""

    name = "llama_cpp"

    def __init__(self, model_path: str, n_ctx: int = 4096, timeout: float = 120.0):
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.timeout = timeout
        self._llm = None

    def _load(self):
        if self._llm is None:
            from llama_cpp import Llama  # imported lazily; heavy optional dep

            self._llm = Llama(model_path=self.model_path, n_ctx=self.n_ctx, verbose=False)
        return self._llm

    async def available(self) -> bool:
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            return False
        import os

        return os.path.exists(self.model_path)

    async def rewrite(self, text: str, temperature: float, top_p: float) -> NeutralizationResult:
        def _run() -> str:
            llm = self._load()
            out = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                temperature=temperature,
                top_p=top_p,
            )
            return clean_model_output(out["choices"][0]["message"]["content"] or "")

        try:
            result = await asyncio.wait_for(asyncio.to_thread(_run), timeout=self.timeout)
            if not result:
                return NeutralizationResult(text, False, self.name, "empty response")
            return NeutralizationResult(result, True, self.name)
        except asyncio.TimeoutError:
            return NeutralizationResult(text, False, self.name, "timed out")
        except Exception as exc:  # llama_cpp raises a wide range of errors
            return NeutralizationResult(text, False, self.name, f"{type(exc).__name__}: {exc}")


class LexicalBackend(ParaphraseBackend):
    """Dependency-free structural mutation, used when no local model is present.

    This deliberately does *not* claim to be a paraphraser. It shifts token
    boundaries via contraction expansion, discourse-marker substitution, and
    clause reordering. That perturbs some n-gram transitions but is far weaker
    than a neural rewrite; the benchmark reports the two separately so the
    difference is visible rather than assumed.
    """

    name = "lexical"

    _SUBSTITUTIONS = [
        (r"\bcannot\b", ["can not", "cannot"]),
        (r"\bdon't\b", ["do not"]),
        (r"\bwon't\b", ["will not"]),
        (r"\bit's\b", ["it is"]),
        (r"\bthat's\b", ["that is"]),
        (r"\bthere's\b", ["there is"]),
        (r"\bdoesn't\b", ["does not"]),
        (r"\bisn't\b", ["is not"]),
        (r"\bhowever\b", ["nevertheless", "even so", "that said"]),
        (r"\btherefore\b", ["consequently", "as a result", "for that reason"]),
        (r"\bfurthermore\b", ["in addition", "beyond that", "moreover"]),
        (r"\badditionally\b", ["on top of that", "as well"]),
        (r"\bvery\b", ["highly", "notably", "particularly"]),
        (r"\butilize\b", ["use", "employ"]),
        (r"\bin order to\b", ["to", "so as to"]),
        (r"\ba number of\b", ["several", "various"]),
        (r"\bsubsequently\b", ["afterwards", "later"]),
        (r"\bapproximately\b", ["roughly", "around"]),
        (r"\bdemonstrate\b", ["show", "illustrate"]),
        (r"\bsignificant\b", ["substantial", "considerable"]),
    ]

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    async def rewrite(self, text: str, temperature: float, top_p: float) -> NeutralizationResult:
        out = text
        for pattern, options in self._SUBSTITUTIONS:
            # Bind `options` explicitly: the closure is consumed inside this
            # iteration today, but a late-binding capture is a trap waiting for
            # anyone who makes the substitution lazy.
            def _sub(match: "re.Match[str]", options: list = options) -> str:
                choice = self._rng.choice(options)
                original = match.group(0)
                if original[:1].isupper():
                    return choice[:1].upper() + choice[1:]
                return choice

            out = re.sub(pattern, _sub, out, flags=re.IGNORECASE)
        return NeutralizationResult(out, True, self.name)


_BACKENDS = {
    "ollama": OllamaBackend,
    "openai_compatible": OpenAICompatibleBackend,
    "llama_cpp": LlamaCppBackend,
    "lexical": LexicalBackend,
}


class StatisticalTextNeutralizer:
    """Front door for text de-watermarking with pluggable rewrite backends."""

    def __init__(
        self,
        backend: ParaphraseBackend | None = None,
        temperature: float = 0.75,
        top_p: float = 0.9,
        max_chars: int = 12000,
        fidelity: "FidelitySettings | None" = None,
    ):
        self.backend = backend
        self.temperature = temperature
        self.top_p = top_p
        self.max_chars = max_chars
        self.fidelity = fidelity

    @property
    def enabled(self) -> bool:
        return self.backend is not None

    @classmethod
    def from_settings(cls, settings: "Settings") -> "StatisticalTextNeutralizer":
        cfg = settings.text.paraphraser
        name = (cfg.backend or "none").lower()
        if name in ("none", "off", "disabled"):
            return cls(None)

        backend_cls = _BACKENDS.get(name)
        if backend_cls is None:
            raise ValueError(
                f"Unknown paraphraser backend {name!r}. "
                f"Choose one of: {sorted(_BACKENDS)} or 'none'."
            )

        fidelity = settings.text.fidelity if settings.text.fidelity.enabled else None

        if name == "ollama":
            backend = OllamaBackend(cfg.endpoint, cfg.model, cfg.timeout_seconds)
        elif name == "openai_compatible":
            backend = OpenAICompatibleBackend(
                cfg.endpoint, cfg.model, cfg.api_key, cfg.timeout_seconds
            )
        elif name == "llama_cpp":
            backend = LlamaCppBackend(cfg.model_path, timeout=cfg.timeout_seconds)
        else:
            backend = LexicalBackend()

        return cls(backend, cfg.temperature, cfg.top_p, fidelity=fidelity)

    async def available(self) -> bool:
        return self.backend is not None and await self.backend.available()

    async def neutralize(self, text: str) -> NeutralizationResult:
        """Rewrite `text`, returning the original with ok=False on failure.

        When a fidelity gate is configured, each candidate rewrite is checked
        for preserved meaning before it is accepted. A failure retries at a
        lower temperature — drift is temperature-driven — and after the retry
        budget the original is returned rather than a damaged rewrite.
        Measuring drift after the fact does not help if the damaged text has
        already gone out.
        """
        if self.backend is None:
            return NeutralizationResult(text, False, "none", "no backend configured")
        if not text or not text.strip():
            return NeutralizationResult(text, True, self.backend.name)
        if len(text) > self.max_chars:
            return NeutralizationResult(
                text, False, self.backend.name, f"input exceeds max_chars ({self.max_chars})"
            )

        if self.fidelity is None:
            return await self.backend.rewrite(text, self.temperature, self.top_p)

        from nullorigin.evaluation.fidelity import semantic_fidelity

        temperature = self.temperature
        last_issues: list[str] = []
        method = None

        for attempt in range(1, self.fidelity.max_retries + 2):
            result = await self.backend.rewrite(text, temperature, self.top_p)
            if not result.ok:
                result.attempts = attempt
                return result

            check = semantic_fidelity(
                text,
                result.text,
                use_nli=self.fidelity.use_nli,
                nli_threshold=self.fidelity.nli_threshold,
                model_name=self.fidelity.nli_model,
            )
            method = check.method
            if check.passed:
                result.attempts = attempt
                result.fidelity_method = check.method
                return result

            last_issues = check.issues
            temperature = max(0.0, temperature - self.fidelity.temperature_step)

        # Budget exhausted: return the original, and say why.
        return NeutralizationResult(
            text,
            False,
            self.backend.name,
            f"rewrite rejected by fidelity gate after {self.fidelity.max_retries + 1} "
            f"attempts: {'; '.join(last_issues)}",
            attempts=self.fidelity.max_retries + 1,
            fidelity_issues=last_issues,
            fidelity_method=method,
        )


class LocalNeuralParaphraser:
    """Backwards-compatible Ollama-only wrapper (directive Section 6.3)."""

    def __init__(
        self, ollama_endpoint: str = "http://localhost:11434", model: str = "llama3.2:3b"
    ):
        self.endpoint = ollama_endpoint
        self.model = model
        self.system_prompt = SYSTEM_PROMPT
        self._backend = OllamaBackend(ollama_endpoint, model)

    async def paraphrase(self, text: str, temperature: float = 0.75) -> str | None:
        """Return rewritten text, or the original if the backend is unreachable."""
        if not text or not text.strip():
            return text
        result = await self._backend.rewrite(text, temperature, 0.9)
        return result.text
