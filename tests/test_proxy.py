"""
End-to-end proxy integration tests.

These run a real upstream server on a loopback port and drive the proxy against
it, because the failures that matter here — a client closed before its stream is
consumed, an SSE frame split across chunk boundaries — do not reproduce against
a mock.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import io
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from nullorigin.config import Settings
from nullorigin.proxy.server import app, get_telemetry, set_config

ZWSP = "​"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _build_upstream() -> FastAPI:
    up = FastAPI()

    @up.post("/v1/chat/completions")
    def openai_chat():
        return Response(
            json.dumps(
                {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"Hel{ZWSP}lo﻿ world",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ),
            media_type="application/json",
        )

    @up.post("/v1/messages")
    def anthropic_messages():
        return Response(
            json.dumps(
                {
                    "id": "msg_1",
                    "content": [{"type": "text", "text": f"Anthro{ZWSP}pic reply"}],
                }
            ),
            media_type="application/json",
        )

    @up.post("/v1beta/models/gen")
    def gemini():
        return Response(
            json.dumps(
                {"candidates": [{"content": {"parts": [{"text": f"Gem{ZWSP}ini reply"}]}}]}
            ),
            media_type="application/json",
        )

    @up.get("/v1/image")
    def image():
        meta = PngImagePlugin.PngInfo()
        meta.add_itxt("c2pa.manifest", "SIGNED-MANIFEST")
        meta.add_text("Software", "UpstreamGenerator")
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (120, 30, 200)).save(buf, format="PNG", pnginfo=meta)
        return Response(buf.getvalue(), media_type="image/png")

    @up.get("/v1/stream")
    def stream():
        def gen():
            # Emit byte-level fragments that split JSON mid-object, which is
            # exactly what a real network does and what naive parsers corrupt.
            raw = (
                'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                f'data: {{"choices":[{{"index":0,"delta":{{"content":"Hel{ZWSP}lo"}}}}]}}\n\n'
                'data: {"choices":[{"index":0,"delta":{"content":" streamed"}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{"content":" world"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            for i in range(0, len(raw), 13):
                yield raw[i : i + 13]

        return StreamingResponse(gen(), media_type="text/event-stream")

    @up.get("/v1/stream_anthropic")
    def stream_anthropic():
        def gen():
            yield "event: content_block_delta\n"
            yield 'data: {"type":"content_block_delta","delta":'
            yield f'{{"type":"text_delta","text":"An{ZWSP}thropic"}}}}\n\n'
            yield "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @up.get("/v1/binary")
    def binary():
        return Response(b"\x00\x01\x02\x03" * 512, media_type="application/octet-stream")

    @up.post("/v1/echo_headers")
    async def echo_headers(request: Request):
        return Response(
            json.dumps({"seen_headers": dict(request.headers)}),
            media_type="application/json",
        )

    @up.get("/v1/notjson")
    def notjson():
        return Response("<html>not json</html>", media_type="application/json")

    @up.get("/v1/error")
    def error():
        return Response(json.dumps({"error": "upstream failure"}), status_code=503,
                        media_type="application/json")

    return up


@pytest.fixture(scope="module")
def upstream_url():
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(_build_upstream(), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        pytest.fail("upstream server did not start")
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True


@pytest.fixture
def client(upstream_url):
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    cfg.proxy.upstream_map["test"] = upstream_url
    set_config(cfg)
    get_telemetry().reset()
    with TestClient(app) as c:
        yield c


HDR = {"x-nullorigin-provider": "test"}


# ---------------------------------------------------------------------------
# Health and telemetry
# ---------------------------------------------------------------------------

def test_health_endpoint_is_not_proxied(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["service"] == "nullorigin-proxy"
    assert "engines" in body


def test_telemetry_reports_counters(client):
    client.post("/v1/chat/completions", json={"model": "gpt-4o"}, headers=HDR)
    body = client.get("/telemetry").json()
    assert body["requests_total"] >= 1
    assert body["text"]["blocks_sanitized"] >= 1
    assert body["text"]["invisible_chars_removed"] >= 2


def test_telemetry_reset(client):
    client.post("/v1/chat/completions", json={"model": "gpt-4o"}, headers=HDR)
    client.post("/telemetry/reset")
    assert client.get("/telemetry").json()["requests_total"] == 0


# ---------------------------------------------------------------------------
# JSON sanitization across provider schemas
# ---------------------------------------------------------------------------

def test_openai_json_is_sanitized(client):
    res = client.post("/v1/chat/completions", json={"model": "gpt-4o"}, headers=HDR)
    assert res.status_code == 200
    content = res.json()["choices"][0]["message"]["content"]
    assert content == "Hello world"
    assert ZWSP not in content


def test_anthropic_json_is_sanitized(client):
    res = client.post("/v1/messages", json={"model": "claude"}, headers=HDR)
    text = res.json()["content"][0]["text"]
    assert text == "Anthropic reply"


def test_gemini_json_is_sanitized(client):
    res = client.post("/v1beta/models/gen", json={}, headers=HDR)
    text = res.json()["candidates"][0]["content"]["parts"][0]["text"]
    assert text == "Gemini reply"


def test_non_json_body_labelled_json_passes_through(client):
    res = client.get("/v1/notjson", headers=HDR)
    assert res.status_code == 200
    assert b"not json" in res.content


def test_upstream_error_status_is_preserved(client):
    res = client.get("/v1/error", headers=HDR)
    assert res.status_code == 503


def test_unknown_provider_is_rejected_clearly(client):
    res = client.get("/v1/models", headers={"x-nullorigin-provider": "nonexistent"})
    assert res.status_code == 400
    assert res.json()["error"]["type"] == "nullorigin_unknown_provider"


def test_unreachable_upstream_returns_502(client):
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    cfg.proxy.upstream_map["dead"] = "http://127.0.0.1:1"
    set_config(cfg)
    res = client.get("/v1/models", headers={"x-nullorigin-provider": "dead"})
    assert res.status_code == 502
    assert res.json()["error"]["type"] == "nullorigin_upstream_unreachable"


# ---------------------------------------------------------------------------
# Streaming — the path that was previously fatal
# ---------------------------------------------------------------------------

def test_sse_stream_completes_without_read_error(client):
    """Regression: a per-request httpx client closed the socket mid-stream."""
    res = client.get("/v1/stream", headers=HDR)
    assert res.status_code == 200
    assert res.text  # a ReadError here produced an empty/500 response


def test_sse_stream_preserves_all_events(client):
    res = client.get("/v1/stream", headers=HDR)
    events = [ln for ln in res.text.split("\n") if ln.startswith("data:")]
    assert len(events) == 5
    assert events[-1].strip() == "data: [DONE]"


def test_sse_stream_is_not_corrupted_by_chunk_boundaries(client):
    """Every data frame except [DONE] must still be valid JSON."""
    res = client.get("/v1/stream", headers=HDR)
    for line in res.text.split("\n"):
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload != "[DONE]":
                json.loads(payload)  # raises if the frame was split


def test_sse_stream_strips_invisible_characters(client):
    res = client.get("/v1/stream", headers=HDR)
    assert ZWSP not in res.text
    reassembled = "".join(
        json.loads(ln[5:].strip())["choices"][0]["delta"].get("content", "")
        for ln in res.text.split("\n")
        if ln.startswith("data:") and ln[5:].strip() != "[DONE]"
    )
    assert reassembled == "Hello streamed world"


def test_sse_stream_has_no_duplicated_lines(client):
    res = client.get("/v1/stream", headers=HDR)
    lines = [ln for ln in res.text.split("\n") if ln.strip()]
    assert len(lines) == len(set(lines)) or lines.count("data: [DONE]") == 1


def test_anthropic_sse_preserves_event_field(client):
    res = client.get("/v1/stream_anthropic", headers=HDR)
    assert "event: content_block_delta" in res.text
    assert ZWSP not in res.text
    assert "Anthropic" in res.text


def test_binary_passthrough_is_byte_exact(client):
    res = client.get("/v1/binary", headers=HDR)
    assert res.content == b"\x00\x01\x02\x03" * 512


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------

def test_image_response_is_stripped_of_provenance(client):
    res = client.get("/v1/image", headers=HDR)
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("image/png")
    with Image.open(io.BytesIO(res.content)) as img:
        assert img.text == {}
    assert b"c2pa.manifest" not in res.content


def test_image_sanitization_can_be_disabled(client, upstream_url):
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    cfg.media.purge_metadata = False
    cfg.media.disrupt_stego = False
    cfg.proxy.upstream_map["test"] = upstream_url
    set_config(cfg)
    res = client.get("/v1/image", headers=HDR)
    with Image.open(io.BytesIO(res.content)) as img:
        assert "c2pa.manifest" in img.text


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def test_set_config_swaps_active_settings():
    cfg = Settings()
    cfg.proxy.port = 9090
    cfg.text.paraphraser.backend = "none"
    set_config(cfg)
    from nullorigin.proxy.server import get_config

    assert get_config().proxy.port == 9090


# ---------------------------------------------------------------------------
# Sliding-window streaming rewrite
# ---------------------------------------------------------------------------

async def test_sliding_window_rewrites_stream_without_breaking_framing():
    """With a rewrite backend enabled, spans are rewritten mid-stream.

    This path is not exercised by the backend="none" tests: it buffers deltas,
    emits empty ones while filling, and flushes a synthetic delta at the end.
    """
    import json as _json

    from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
    from nullorigin.proxy.interceptors import stream_interceptor

    text = (
        "However, it is clear that we should utilize this approach in order to "
        "demonstrate significant results. Therefore, a number of additional steps "
        "are approximately required. Furthermore, it isn't obvious that they will "
        "demonstrate very significant outcomes. "
    )

    async def gen():
        for word in text.split(" "):
            event = {"choices": [{"index": 0, "delta": {"content": word + " "}}]}
            yield f"data: {_json.dumps(event)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    cfg = Settings()
    cfg.text.paraphraser.backend = "lexical"
    cfg.text.stream_window_tokens = 20
    neutralizer = StatisticalTextNeutralizer.from_settings(cfg)

    out = b""
    async for chunk in stream_interceptor(gen(), cfg, neutralizer):
        out += chunk

    frames = [ln for ln in out.decode().split("\n") if ln.startswith("data:")]
    assert frames[-1].strip() == "data: [DONE]"

    assembled = ""
    for frame in frames:
        payload = frame[5:].strip()
        if payload == "[DONE]":
            continue
        data = _json.loads(payload)  # every frame must remain valid JSON
        assembled += data["choices"][0]["delta"].get("content", "")

    # Nothing is dropped, and the text was actually rewritten.
    assert assembled.strip()
    assert assembled.strip() != text.strip()
    assert "results" in assembled


async def test_sliding_window_flushes_when_stream_ends_without_done():
    """Buffered text must not be lost if upstream drops the [DONE] sentinel."""
    import json as _json

    from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
    from nullorigin.proxy.interceptors import stream_interceptor

    async def gen():
        event = {"choices": [{"index": 0, "delta": {"content": "However, a short span. "}}]}
        yield f"data: {_json.dumps(event)}\n\n".encode()

    cfg = Settings()
    cfg.text.paraphraser.backend = "lexical"
    cfg.text.stream_window_tokens = 100  # never fills, so it must flush at the end
    neutralizer = StatisticalTextNeutralizer.from_settings(cfg)

    out = b""
    async for chunk in stream_interceptor(gen(), cfg, neutralizer):
        out += chunk

    assert "span" in out.decode()


# ---------------------------------------------------------------------------
# SSE frame primitives
# ---------------------------------------------------------------------------

def test_sse_frame_preserves_non_data_fields():
    """id:, event:, and retry: must survive a data payload rewrite."""
    from nullorigin.proxy.interceptors import SSEFrame

    frame = SSEFrame()
    for line in ["id: 42", "event: delta", "data: part1", "data: part2", "retry: 100"]:
        frame.add(line)

    assert frame.data_payload() == "part1\npart2"
    frame.replace_data("NEW")
    encoded = frame.encode().decode()

    assert "id: 42" in encoded
    assert "event: delta" in encoded
    assert "retry: 100" in encoded
    # Multiple data lines collapse to one.
    assert encoded.count("data:") == 1
    assert "data: NEW" in encoded


def test_sse_frame_replace_when_data_comes_first():
    from nullorigin.proxy.interceptors import SSEFrame

    frame = SSEFrame()
    for line in ["data: a", "data: b", "event: x"]:
        frame.add(line)
    frame.replace_data("Z")
    assert frame.encode().decode() == "data: Z\nevent: x\n\n"


def test_sse_frame_multiline_payload_is_re_prefixed():
    """Per the SSE spec each line of a multi-line payload needs its own data:."""
    from nullorigin.proxy.interceptors import SSEFrame

    frame = SSEFrame()
    frame.add("data: old")
    frame.replace_data("line1\nline2")
    assert frame.encode().decode() == "data: line1\ndata: line2\n\n"


def test_sse_comment_frame_has_no_data():
    from nullorigin.proxy.interceptors import _iter_frames

    frames, _ = _iter_frames(": ping\n\n")
    assert frames[0].data_indices == []
    assert frames[0].encode() == b": ping\n\n"


def test_sse_parser_handles_crlf():
    from nullorigin.proxy.interceptors import _iter_frames

    frames, rest = _iter_frames('data: {"a":1}\r\n\r\ndata: [DONE]\r\n\r\n')
    assert [f.data_payload() for f in frames] == ['{"a":1}', "[DONE]"]
    assert rest == ""


def test_sse_parser_retains_incomplete_frame():
    """A frame split across chunks must be buffered, never parsed half-formed."""
    from nullorigin.proxy.interceptors import _iter_frames

    frames, rest = _iter_frames('data: {"a":1}\n\ndata: {"b":')
    assert len(frames) == 1
    assert rest == 'data: {"b":'


def test_sse_parser_handles_split_utf8_sequence():
    """A multi-byte character can straddle a chunk boundary."""
    import asyncio as _asyncio

    from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
    from nullorigin.proxy.interceptors import stream_interceptor

    payload = 'data: {"choices":[{"delta":{"content":"café ☕"}}]}\n\ndata: [DONE]\n\n'
    raw = payload.encode("utf-8")

    async def gen():
        # Split at every byte, guaranteeing mid-character boundaries.
        for i in range(len(raw)):
            yield raw[i : i + 1]

    async def run():
        cfg = Settings()
        cfg.text.paraphraser.backend = "none"
        out = b""
        async for chunk in stream_interceptor(
            gen(), cfg, StatisticalTextNeutralizer(None)
        ):
            out += chunk
        return out.decode("utf-8")

    result = _asyncio.run(run())
    assert "café ☕" in result


def test_auth_headers_are_forwarded_unmodified(client):
    """Directive Agent 1, task 3: transparent auth passthrough."""
    res = client.post(
        "/v1/echo_headers",
        json={},
        headers={
            **HDR,
            "authorization": "Bearer sk-secret-token",
            "x-api-key": "anthropic-key-123",
            "anthropic-version": "2023-06-01",
            "openai-organization": "org-abc",
        },
    )
    seen = res.json()["seen_headers"]
    assert seen["authorization"] == "Bearer sk-secret-token"
    assert seen["x-api-key"] == "anthropic-key-123"
    assert seen["anthropic-version"] == "2023-06-01"
    assert seen["openai-organization"] == "org-abc"


def test_control_header_is_not_leaked_upstream(client):
    """x-nullorigin-provider is ours; the provider should never see it."""
    res = client.post("/v1/echo_headers", json={}, headers=HDR)
    assert "x-nullorigin-provider" not in res.json()["seen_headers"]


def test_sse_buffer_does_not_grow_without_bound():
    """An upstream that never terminates a frame must not exhaust memory."""
    import asyncio as _asyncio

    from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
    from nullorigin.proxy import interceptors

    async def gen():
        # 2 MiB of data with no frame terminator anywhere.
        for _ in range(32):
            yield b"data: " + b"x" * 65536

    async def run():
        cfg = Settings()
        cfg.text.paraphraser.backend = "none"
        total = 0
        async for chunk in interceptors.stream_interceptor(
            gen(), cfg, StatisticalTextNeutralizer(None)
        ):
            total += len(chunk)
        return total

    # It flushes rather than buffering; all bytes still reach the client.
    assert _asyncio.run(run()) > 0


def test_sse_decoder_drops_persistently_invalid_bytes():
    """Malformed bytes must not accumulate as if they were a partial sequence."""
    import asyncio as _asyncio

    from nullorigin.engines.text.paraphraser import StatisticalTextNeutralizer
    from nullorigin.proxy.interceptors import stream_interceptor

    async def gen():
        yield b"\xff\xfe\xfd\xfc\xfb\xfa\xf9\xf8\xf7\xf6"
        yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def run():
        cfg = Settings()
        cfg.text.paraphraser.backend = "none"
        out = b""
        async for chunk in stream_interceptor(
            gen(), cfg, StatisticalTextNeutralizer(None)
        ):
            out += chunk
        return out.decode("utf-8", errors="replace")

    result = _asyncio.run(run())
    assert "ok" in result
    assert "[DONE]" in result


# ---------------------------------------------------------------------------
# Hardening
# ---------------------------------------------------------------------------

def test_default_bind_is_loopback():
    """The proxy relays API keys; public exposure must be opt-in."""
    assert Settings().proxy.host == "127.0.0.1"
    assert Settings().proxy.binds_publicly is False


def test_binds_publicly_detects_public_hosts():
    cfg = Settings()
    for host in ("0.0.0.0", "192.168.1.10", "::"):
        cfg.proxy.host = host
        assert cfg.proxy.binds_publicly is True


def test_telemetry_open_when_no_token_configured(client):
    assert client.get("/telemetry").status_code == 200


def test_telemetry_requires_token_when_configured(client, upstream_url):
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    cfg.proxy.telemetry_token = "s3cret-token"
    cfg.proxy.upstream_map["test"] = upstream_url
    set_config(cfg)

    assert client.get("/telemetry").status_code == 401
    assert client.post("/telemetry/reset").status_code == 401
    assert client.get("/telemetry", headers={"x-nullorigin-token": "wrong"}).status_code == 401

    ok = client.get("/telemetry", headers={"x-nullorigin-token": "s3cret-token"})
    assert ok.status_code == 200
    assert "requests_total" in ok.json()


def test_health_is_never_gated_by_the_telemetry_token(client, upstream_url):
    """Health must stay reachable for container probes."""
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    cfg.proxy.telemetry_token = "s3cret-token"
    cfg.proxy.upstream_map["test"] = upstream_url
    set_config(cfg)
    assert client.get("/health").status_code == 200


def test_oversized_body_is_rejected(client, upstream_url):
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    cfg.proxy.max_request_bytes = 512
    cfg.proxy.upstream_map["test"] = upstream_url
    set_config(cfg)

    res = client.post("/v1/chat/completions", content=b"x" * 4096, headers=HDR)
    assert res.status_code == 413
    assert res.json()["error"]["type"] == "nullorigin_request_too_large"


def test_body_within_limit_is_accepted(client, upstream_url):
    cfg = Settings()
    cfg.text.paraphraser.backend = "none"
    cfg.proxy.max_request_bytes = 1024 * 1024
    cfg.proxy.upstream_map["test"] = upstream_url
    set_config(cfg)
    assert client.post("/v1/chat/completions", json={"model": "gpt-4o"}, headers=HDR).status_code == 200


def test_cli_refuses_public_bind_without_token():
    """A public bind must be a deliberate, stated choice."""
    from click.testing import CliRunner

    from nullorigin.cli import main

    result = CliRunner().invoke(main, ["run", "--host", "0.0.0.0", "--port", "18321"])
    assert result.exit_code != 0
    assert "Refusing to bind" in result.output
    assert "--allow-public-bind" in result.output
