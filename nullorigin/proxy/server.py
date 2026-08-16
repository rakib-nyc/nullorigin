"""
NullOrigin reverse-proxy core.

Transparently forwards client requests to upstream inference providers and
applies multimodal sanitization to the response payload on the way back.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import json
import secrets
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from nullorigin import __version__
from nullorigin.config import Settings, load_config
from nullorigin.engines.media.c2pa_remover import purge_c2pa_metadata
from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
from nullorigin.proxy.interceptors import sanitize_json_response, stream_interceptor
from nullorigin.proxy.telemetry import Telemetry

# Hop-by-hop headers must not be forwarded (RFC 7230 6.1). Content-encoding and
# content-length are dropped because httpx decodes the body for us and we may
# change its size during sanitization.
_STRIPPED_REQUEST_HEADERS = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "proxy-authenticate",
    "proxy-authorization",
    "x-nullorigin-provider",
}

_STRIPPED_RESPONSE_HEADERS = {
    "content-length",
    "content-encoding",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
}

_IMAGE_CONTENT_TYPES = ("image/png", "image/jpeg", "image/jpg", "image/webp", "image/avif")

# Module-level state, swapped by set_config() before uvicorn starts.
_settings: Settings = load_config()
_neutralizer: StatisticalTextNeutralizer = StatisticalTextNeutralizer.from_settings(_settings)
_telemetry = Telemetry()
_client: httpx.AsyncClient | None = None


def set_config(config: Settings) -> None:
    """Replace the active settings and rebuild the text neutralizer."""
    global _settings, _neutralizer
    _settings = config
    _neutralizer = StatisticalTextNeutralizer.from_settings(config)


def get_config() -> Settings:
    return _settings


def get_telemetry() -> Telemetry:
    return _telemetry


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Own a single connection-pooled client for the process lifetime.

    A per-request `async with httpx.AsyncClient()` closes the transport as soon
    as the handler returns, which tears the socket out from under any
    StreamingResponse that has not been consumed yet.
    """
    global _client
    _client = httpx.AsyncClient(
        timeout=httpx.Timeout(_settings.proxy.timeout_seconds, connect=10.0),
        follow_redirects=False,
    )
    _telemetry.mark_started()
    try:
        yield
    finally:
        await _client.aclose()
        _client = None


app = FastAPI(title="NullOrigin Proxy", version=__version__, lifespan=lifespan)


async def _get_client() -> httpx.AsyncClient:
    """Return the shared client, creating one if lifespan has not run.

    TestClient and direct ASGI invocation both run lifespan, but unit tests that
    call the handler directly may not.
    """
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(_settings.proxy.timeout_seconds, connect=10.0),
            follow_redirects=False,
        )
    return _client


def _passthrough_headers(headers: httpx.Headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in _STRIPPED_RESPONSE_HEADERS}


@app.get("/health")
async def health() -> JSONResponse:
    """Liveness/readiness probe. Never proxied upstream."""
    return JSONResponse(
        {
            "status": "ok",
            "service": "nullorigin-proxy",
            "version": __version__,
            "uptime_seconds": round(_telemetry.uptime_seconds(), 3),
            "engines": {
                "text_unicode": _settings.text.clean_unicode,
                "text_paraphraser": _settings.text.paraphraser.backend,
                "media_metadata": _settings.media.purge_metadata,
                "media_stego": _settings.media.disrupt_stego,
                "audio": _settings.audio.disrupt_watermarks,
            },
        }
    )


def _telemetry_authorized(request: Request) -> bool:
    """Check the telemetry token when one is configured.

    An unset token leaves the endpoints open, which is fine on the loopback
    default. `nullorigin run` refuses to bind a public interface without one.
    """
    expected = _settings.proxy.telemetry_token
    if not expected:
        return True
    presented = request.headers.get("x-nullorigin-token", "")
    # Constant-time compare: token equality should not leak via timing.
    return secrets.compare_digest(presented, expected)


def _unauthorized() -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "type": "nullorigin_unauthorized",
                "message": "Valid X-NullOrigin-Token header required for telemetry endpoints.",
            }
        },
        status_code=401,
    )


@app.get("/telemetry")
async def telemetry(request: Request) -> JSONResponse:
    """Runtime counters for requests proxied and payloads sanitized."""
    if not _telemetry_authorized(request):
        return _unauthorized()
    return JSONResponse(_telemetry.snapshot())


@app.post("/telemetry/reset")
async def telemetry_reset(request: Request) -> JSONResponse:
    if not _telemetry_authorized(request):
        return _unauthorized()
    _telemetry.reset()
    return JSONResponse({"status": "reset", **_telemetry.snapshot()})


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
)
async def proxy_handler(request: Request, path: str) -> Response:
    """Forward the request upstream, then sanitize the response by content type."""
    provider = request.headers.get("x-nullorigin-provider", _settings.proxy.default_provider).lower()
    base_url = _settings.proxy.upstream_map.get(provider)
    if base_url is None:
        _telemetry.record_error()
        return JSONResponse(
            {
                "error": {
                    "type": "nullorigin_unknown_provider",
                    "message": (
                        f"Unknown provider {provider!r}. Configure it under "
                        f"proxy.upstream_map or set the x-nullorigin-provider header to one of: "
                        f"{sorted(_settings.proxy.upstream_map)}."
                    ),
                }
            },
            status_code=400,
        )

    target_url = f"{base_url.rstrip('/')}/{path}"
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _STRIPPED_REQUEST_HEADERS
    }

    # Reject oversized bodies on the declared length before reading anything, so
    # a large upload is refused rather than buffered into memory first.
    limit = _settings.proxy.max_request_bytes
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        _telemetry.record_error()
        return JSONResponse(
            {
                "error": {
                    "type": "nullorigin_request_too_large",
                    "message": f"Request body exceeds max_request_bytes ({limit}).",
                }
            },
            status_code=413,
        )

    body = await request.body()
    if len(body) > limit:
        _telemetry.record_error()
        return JSONResponse(
            {
                "error": {
                    "type": "nullorigin_request_too_large",
                    "message": f"Request body exceeds max_request_bytes ({limit}).",
                }
            },
            status_code=413,
        )

    client = await _get_client()
    started = time.perf_counter()

    upstream_req = client.build_request(
        method=request.method,
        url=target_url,
        headers=headers,
        content=body,
        params=request.query_params,
    )

    try:
        upstream_res = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as exc:
        _telemetry.record_error()
        return JSONResponse(
            {
                "error": {
                    "type": "nullorigin_upstream_unreachable",
                    "message": f"Could not reach {target_url}: {exc}",
                }
            },
            status_code=502,
        )

    content_type = upstream_res.headers.get("content-type", "")
    out_headers = _passthrough_headers(upstream_res.headers)
    _telemetry.record_request(provider, upstream_res.status_code)

    # --- 1. JSON: text sanitization ------------------------------------------
    if "application/json" in content_type:
        try:
            raw_content = await upstream_res.aread()
        finally:
            await upstream_res.aclose()
        try:
            data = json.loads(raw_content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return Response(
                content=raw_content,
                status_code=upstream_res.status_code,
                headers=out_headers,
                media_type=content_type,
            )
        sanitized, stats = await sanitize_json_response(data, _settings, _neutralizer)
        _telemetry.record_text_sanitization(stats)
        payload = json.dumps(sanitized).encode("utf-8")
        _telemetry.record_latency(time.perf_counter() - started)
        return Response(
            content=payload,
            status_code=upstream_res.status_code,
            headers=out_headers,
            media_type="application/json",
        )

    # --- 2. Images: provenance + steganography scrubbing ---------------------
    if any(t in content_type for t in _IMAGE_CONTENT_TYPES):
        try:
            raw_image = await upstream_res.aread()
        finally:
            await upstream_res.aclose()
        clean = raw_image
        if _settings.media.purge_metadata or _settings.media.disrupt_stego:
            try:
                clean = purge_c2pa_metadata(
                    raw_image,
                    mime_type=content_type.split(";")[0].strip(),
                    disrupt_stego=_settings.media.disrupt_stego,
                    stego_options={
                        "crop_ratio": _settings.media.crop_ratio,
                        "crop_mode": _settings.media.crop_mode,
                        "dwt_threshold": _settings.media.dwt_threshold,
                        "fourier_strength": _settings.media.fourier_strength,
                        "dither_sigma": _settings.media.dither_sigma,
                    },
                )
                _telemetry.record_media_sanitization()
            except Exception:
                # Never destroy a payload we failed to parse; pass the original.
                clean = raw_image
                _telemetry.record_error()
        _telemetry.record_latency(time.perf_counter() - started)
        return Response(
            content=clean,
            status_code=upstream_res.status_code,
            headers=out_headers,
            media_type=content_type,
        )

    # --- 3. SSE: streaming text sanitization ---------------------------------
    if "text/event-stream" in content_type:
        async def sse_body():
            try:
                async for chunk in stream_interceptor(
                    upstream_res.aiter_bytes(), _settings, _neutralizer, _telemetry
                ):
                    yield chunk
            finally:
                await upstream_res.aclose()
                _telemetry.record_latency(time.perf_counter() - started)

        return StreamingResponse(
            sse_body(),
            status_code=upstream_res.status_code,
            headers=out_headers,
            media_type="text/event-stream",
        )

    # --- 4. Everything else: byte-for-byte pass-through ----------------------
    async def passthrough_body():
        try:
            async for chunk in upstream_res.aiter_bytes():
                yield chunk
        finally:
            await upstream_res.aclose()
            _telemetry.record_latency(time.perf_counter() - started)

    return StreamingResponse(
        passthrough_body(),
        status_code=upstream_res.status_code,
        headers=out_headers,
        media_type=content_type or None,
    )
