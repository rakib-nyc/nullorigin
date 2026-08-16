"""
Pydantic v2 settings management.

Resolution order (lowest to highest precedence):
  1. Model defaults
  2. YAML config file
  3. NULLORIGIN_* environment variables
  4. Explicit CLI flags

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class ProxySettings(BaseModel):
    # Loopback by default. This proxy forwards upstream API keys, so binding to
    # every interface is opt-in rather than the default. The Docker image passes
    # --host 0.0.0.0 explicitly, which is correct inside a container.
    host: str = "127.0.0.1"
    port: int = 8080
    default_provider: str = "openai"
    timeout_seconds: float = 120.0
    # Guards /telemetry and /telemetry/reset when set. Required in practice
    # whenever `host` is not loopback; the CLI warns loudly if it is missing.
    telemetry_token: str = ""
    # Reject request bodies larger than this (bytes). The proxy buffers the body
    # to forward it, so an unbounded POST is an unbounded allocation.
    max_request_bytes: int = 100 * 1024 * 1024

    upstream_map: dict[str, str] = Field(
        default_factory=lambda: {
            "anthropic": "https://api.anthropic.com",
            "openai": "https://api.openai.com",
            "gemini": "https://generativelanguage.googleapis.com",
        }
    )

    @field_validator("port")
    @classmethod
    def _valid_port(cls, v: int) -> int:
        if not 1 <= v <= 65535:
            raise ValueError(f"port must be in 1..65535, got {v}")
        return v

    @property
    def binds_publicly(self) -> bool:
        """True when the proxy would accept connections beyond loopback."""
        return self.host not in ("127.0.0.1", "localhost", "::1")


class ParaphraserSettings(BaseModel):
    # One of: none, ollama, openai_compatible, llama_cpp, lexical
    backend: str = "ollama"
    endpoint: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    model_path: str = ""
    api_key: str = ""
    temperature: float = 0.75
    top_p: float = 0.9
    # Local models on CPU routinely exceed 60s on a paragraph.
    timeout_seconds: float = 120.0

    @field_validator("temperature")
    @classmethod
    def _valid_temp(cls, v: float) -> float:
        if not 0.0 <= v <= 2.0:
            raise ValueError(f"temperature must be in 0..2, got {v}")
        return v


class FidelitySettings(BaseModel):
    """Gate on whether a rewrite preserved meaning.

    Measuring drift after the fact does not help if the damaged text has
    already been returned, so a failed check retries at a lower temperature and
    ultimately falls back to the original.
    """

    enabled: bool = True
    # Retries at progressively lower temperature; drift is temperature-driven.
    max_retries: int = 2
    temperature_step: float = 0.25
    # Minimum of the two entailment directions required to accept a rewrite.
    nli_threshold: float = 0.5
    # Bidirectional NLI catches role swaps that invariant counting cannot.
    use_nli: bool = True
    nli_model: str = "cross-encoder/nli-deberta-v3-small"


class KGWDetectorSettings(BaseModel):
    gamma: float = 0.5
    hash_key: int = 15485863
    # z > 4.0 corresponds to p < 3e-5, the threshold used in the KGW paper.
    detection_threshold: float = 4.0


class TextSettings(BaseModel):
    clean_unicode: bool = True
    fold_homoglyphs: bool = True
    # Deltas buffered before a streaming span is rewritten.
    stream_window_tokens: int = 40
    # Keep fenced code blocks out of the rewriter. Paraphrasing code produces
    # code that does not run, and the z-score drops either way, so nothing
    # downstream would catch it.
    protect_code_blocks: bool = True
    # Also shield inline `code` spans, which usually hold identifiers or
    # commands that must survive verbatim.
    protect_inline_code: bool = True
    paraphraser: ParaphraserSettings = Field(default_factory=ParaphraserSettings)
    fidelity: FidelitySettings = Field(default_factory=FidelitySettings)
    kgw: KGWDetectorSettings = Field(default_factory=KGWDetectorSettings)


class MediaSettings(BaseModel):
    purge_metadata: bool = True
    disrupt_stego: bool = True
    crop_ratio: float = 0.005
    # trim = shift coordinates without resampling (keeps SSIM/PSNR high);
    # resample = restore exact dimensions at a large fidelity cost; none = off.
    crop_mode: str = "trim"
    dwt_threshold: float = 0.8
    fourier_strength: float = 0.05
    dither_sigma: float = 0.6

    @field_validator("crop_mode")
    @classmethod
    def _valid_crop_mode(cls, v: str) -> str:
        if v not in ("trim", "resample", "none"):
            raise ValueError(f"crop_mode must be 'trim', 'resample', or 'none'; got {v!r}")
        return v


class AudioSettings(BaseModel):
    disrupt_watermarks: bool = True
    low_cut_hz: float = 800.0
    max_shift_rad: float = 0.25
    notch_bands: int = 3


class Settings(BaseModel):
    proxy: ProxySettings = Field(default_factory=ProxySettings)
    text: TextSettings = Field(default_factory=TextSettings)
    media: MediaSettings = Field(default_factory=MediaSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)


# Environment variable -> dotted settings path.
_ENV_OVERRIDES = {
    "NULLORIGIN_HOST": "proxy.host",
    "NULLORIGIN_PORT": "proxy.port",
    "NULLORIGIN_DEFAULT_PROVIDER": "proxy.default_provider",
    "NULLORIGIN_TELEMETRY_TOKEN": "proxy.telemetry_token",
    "NULLORIGIN_MAX_REQUEST_BYTES": "proxy.max_request_bytes",
    "NULLORIGIN_PARAPHRASER_BACKEND": "text.paraphraser.backend",
    "NULLORIGIN_OLLAMA_ENDPOINT": "text.paraphraser.endpoint",
    "NULLORIGIN_PARAPHRASER_ENDPOINT": "text.paraphraser.endpoint",
    "NULLORIGIN_PARAPHRASER_MODEL": "text.paraphraser.model",
    "NULLORIGIN_PARAPHRASER_MODEL_PATH": "text.paraphraser.model_path",
    "NULLORIGIN_PARAPHRASER_API_KEY": "text.paraphraser.api_key",
    "NULLORIGIN_PARAPHRASER_TIMEOUT": "text.paraphraser.timeout_seconds",
    "NULLORIGIN_PARAPHRASER_TEMPERATURE": "text.paraphraser.temperature",
    "NULLORIGIN_CLEAN_UNICODE": "text.clean_unicode",
    "NULLORIGIN_FOLD_HOMOGLYPHS": "text.fold_homoglyphs",
    "NULLORIGIN_PROTECT_CODE_BLOCKS": "text.protect_code_blocks",
    "NULLORIGIN_PROTECT_INLINE_CODE": "text.protect_inline_code",
    "NULLORIGIN_FIDELITY_ENABLED": "text.fidelity.enabled",
    "NULLORIGIN_FIDELITY_USE_NLI": "text.fidelity.use_nli",
    "NULLORIGIN_FIDELITY_MAX_RETRIES": "text.fidelity.max_retries",
    "NULLORIGIN_FIDELITY_NLI_THRESHOLD": "text.fidelity.nli_threshold",
    "NULLORIGIN_PURGE_METADATA": "media.purge_metadata",
    "NULLORIGIN_DISRUPT_STEGO": "media.disrupt_stego",
    "NULLORIGIN_DISRUPT_AUDIO": "audio.disrupt_watermarks",
}

_SEARCH_PATHS = (
    "nullorigin.yaml",
    "../nullorigin.yaml",
    "/app/nullorigin.yaml",
)


def _coerce(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in ("true", "yes", "1", "on"):
        return True
    if lowered in ("false", "no", "0", "off"):
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _assign(data: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            return
    node[keys[-1]] = value


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    for env_name, dotted in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_name)
        if raw is not None and raw != "":
            _assign(data, dotted, _coerce(raw))
    return data


def find_config_path(explicit: str | None = None) -> str | None:
    """Locate the config file, honoring NULLORIGIN_CONFIG and the search path."""
    if explicit:
        return explicit
    env_path = os.environ.get("NULLORIGIN_CONFIG")
    if env_path:
        return env_path
    for candidate in _SEARCH_PATHS:
        if Path(candidate).exists():
            return candidate
    return None


def load_config(config_path: str | None = None, strict: bool = False) -> Settings:
    """Build Settings from file + environment.

    With `strict=True` a malformed or missing explicit config raises instead of
    silently falling back to defaults — the CLI uses this so a typo'd `--config`
    is reported rather than ignored.
    """
    resolved = find_config_path(config_path)
    data: dict[str, Any] = {}

    if resolved:
        path = Path(resolved)
        if not path.exists():
            if strict:
                raise FileNotFoundError(f"Config file not found: {resolved}")
        else:
            try:
                with path.open("r", encoding="utf-8") as handle:
                    data = yaml.safe_load(handle) or {}
                if not isinstance(data, dict):
                    raise ValueError(f"Config root must be a mapping, got {type(data).__name__}")
            except (OSError, yaml.YAMLError, ValueError) as exc:
                if strict:
                    raise
                print(f"Warning: failed to load config from {resolved}: {exc}. Using defaults.")
                data = {}

    data = _apply_env_overrides(data)
    return Settings.model_validate(data)
