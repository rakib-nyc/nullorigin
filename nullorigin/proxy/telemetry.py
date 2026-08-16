"""
Runtime telemetry counters for the NullOrigin proxy.

Author: Muhammad Rakibul Islam <imrakibul@gmail.com>
License: Apache-2.0
"""

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SanitizationStats:
    """Per-payload accounting returned by the sanitization engines."""

    text_blocks: int = 0
    invisible_chars_removed: int = 0
    homoglyphs_folded: int = 0
    paraphrased_blocks: int = 0
    paraphrase_failures: int = 0
    code_segments_protected: int = 0
    fidelity_retries: int = 0
    fidelity_rejections: int = 0

    def merge(self, other: "SanitizationStats") -> None:
        self.text_blocks += other.text_blocks
        self.invisible_chars_removed += other.invisible_chars_removed
        self.homoglyphs_folded += other.homoglyphs_folded
        self.paraphrased_blocks += other.paraphrased_blocks
        self.paraphrase_failures += other.paraphrase_failures
        self.code_segments_protected += other.code_segments_protected
        self.fidelity_retries += other.fidelity_retries
        self.fidelity_rejections += other.fidelity_rejections


@dataclass
class Telemetry:
    """Thread-safe counters exposed on /telemetry."""

    _started_at: float = field(default_factory=time.monotonic)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _requests: int = 0
    _errors: int = 0
    _by_provider: Counter = field(default_factory=Counter)
    _by_status: Counter = field(default_factory=Counter)
    _text: SanitizationStats = field(default_factory=SanitizationStats)
    _media_payloads: int = 0
    _sse_events: int = 0
    _latency_total: float = 0.0
    _latency_count: int = 0

    def mark_started(self) -> None:
        with self._lock:
            self._started_at = time.monotonic()

    def uptime_seconds(self) -> float:
        return time.monotonic() - self._started_at

    def record_request(self, provider: str, status_code: int) -> None:
        with self._lock:
            self._requests += 1
            self._by_provider[provider] += 1
            self._by_status[str(status_code)] += 1

    def record_error(self) -> None:
        with self._lock:
            self._errors += 1

    def record_text_sanitization(self, stats: SanitizationStats) -> None:
        with self._lock:
            self._text.merge(stats)

    def record_media_sanitization(self) -> None:
        with self._lock:
            self._media_payloads += 1

    def record_sse_event(self, count: int = 1) -> None:
        with self._lock:
            self._sse_events += count

    def record_latency(self, seconds: float) -> None:
        with self._lock:
            self._latency_total += seconds
            self._latency_count += 1

    def reset(self) -> None:
        with self._lock:
            self._requests = 0
            self._errors = 0
            self._by_provider.clear()
            self._by_status.clear()
            self._text = SanitizationStats()
            self._media_payloads = 0
            self._sse_events = 0
            self._latency_total = 0.0
            self._latency_count = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg = self._latency_total / self._latency_count if self._latency_count else 0.0
            return {
                "uptime_seconds": round(time.monotonic() - self._started_at, 3),
                "requests_total": self._requests,
                "errors_total": self._errors,
                "requests_by_provider": dict(self._by_provider),
                "responses_by_status": dict(self._by_status),
                "avg_latency_seconds": round(avg, 6),
                "text": {
                    "blocks_sanitized": self._text.text_blocks,
                    "invisible_chars_removed": self._text.invisible_chars_removed,
                    "homoglyphs_folded": self._text.homoglyphs_folded,
                    "blocks_paraphrased": self._text.paraphrased_blocks,
                    "paraphrase_failures": self._text.paraphrase_failures,
                    "code_segments_protected": self._text.code_segments_protected,
                    "fidelity_retries": self._text.fidelity_retries,
                    "fidelity_rejections": self._text.fidelity_rejections,
                },
                "media": {"payloads_sanitized": self._media_payloads},
                "streaming": {"sse_events_processed": self._sse_events},
            }
