"""LLM / embedding usage telemetry primitives.

This module owns the normalized usage record that every LLM and embedding call
site can build and hand to a :data:`UsageRecorder`, plus the context object that
propagates *who/where/why* a call happened through ``contextvars``.

Standardized ``call_type`` values (keep this catalog in sync with call sites):

* Chat: ``chat_dm``, ``chat_group``, ``chat_followup``
* Proactive: ``proactive_promise``, ``proactive_idle``
* Background governance / memory: ``arbiter_stage1``, ``arbiter_stage2``,
  ``state_reflection``, ``idle_summary``
* Remote embeddings: ``embedding_probe``, ``embedding_lorebook``,
  ``embedding_memory``, ``embedding``
* Fallback for anything unclassified: ``llm_other``
"""

from __future__ import annotations

import contextvars
import math
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aimee.logging_setup import event_id_var

__all__ = [
    "KNOWN_CALL_TYPES",
    "UsageContext",
    "UsageMetrics",
    "UsageRecord",
    "UsageRecorder",
    "build_basic_prompt_breakdown",
    "compute_tokens_per_sec",
    "extract_request_id",
    "extract_usage_metrics",
    "get_usage_context",
    "local_date_from_ms",
    "usage_context",
]

#: Canonical ``call_type`` values understood by the telemetry pipeline.
KNOWN_CALL_TYPES: frozenset[str] = frozenset(
    {
        "chat_dm",
        "chat_group",
        "chat_followup",
        "proactive_promise",
        "proactive_idle",
        "arbiter_stage1",
        "arbiter_stage2",
        "state_reflection",
        "idle_summary",
        "embedding_probe",
        "embedding_lorebook",
        "embedding_memory",
        "embedding",
        "llm_other",
    }
)


@dataclass(frozen=True, slots=True)
class UsageContext:
    """Ambient attribution for a usage record (call type + Matrix identifiers)."""

    call_type: str | None = None
    account_id: str | None = None
    room_id: str | None = None
    event_id: str | None = None


_EMPTY_USAGE_CONTEXT = UsageContext()

_usage_context_var: contextvars.ContextVar[UsageContext] = contextvars.ContextVar(
    "usage_context", default=_EMPTY_USAGE_CONTEXT
)


def get_usage_context() -> UsageContext:
    """Returns the current usage context, inheriting the logging ``event_id`` if unset."""
    ctx = _usage_context_var.get()
    if not ctx.event_id:
        fallback_event_id = event_id_var.get()
        if fallback_event_id:
            return replace(ctx, event_id=fallback_event_id)
    return ctx


@contextmanager
def usage_context(
    *,
    call_type: str | None = None,
    account_id: str | None = None,
    room_id: str | None = None,
    event_id: str | None = None,
) -> Iterator[UsageContext]:
    """Nests a usage context, overriding only the fields explicitly provided."""
    current = get_usage_context()
    updated = UsageContext(
        call_type=call_type if call_type is not None else current.call_type,
        account_id=account_id if account_id is not None else current.account_id,
        room_id=room_id if room_id is not None else current.room_id,
        event_id=event_id if event_id is not None else current.event_id,
    )
    token = _usage_context_var.set(updated)
    try:
        yield updated
    finally:
        _usage_context_var.reset(token)


@dataclass(slots=True)
class UsageMetrics:
    """Normalized token/cache metrics extracted from a provider ``usage`` payload."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    cache_creation_tokens: int | None = None
    cache_miss_tokens: int | None = None
    cache_hit_rate: float | None = None
    reasoning_tokens: int | None = None
    visible_completion_tokens: int | None = None
    raw_usage: dict[str, Any] = field(default_factory=dict)


def _opt_nonneg_int(val: Any) -> int | None:
    """Coerces an int-ish provider value to a non-negative int, else ``None``."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return max(0, val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return max(0, int(val))
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            return max(0, int(float(text)))
        except (TypeError, ValueError):
            return None
    return None


def _details_dict(raw_usage: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = raw_usage.get(key)
    return value if isinstance(value, dict) else {}


def _first_present(raw_usage: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        parsed = _opt_nonneg_int(raw_usage.get(key))
        if parsed is not None:
            return parsed
    return None


def _details_first_present(
    details: Mapping[str, Any],
    details_key: str,
    *field_names: str,
) -> int | None:
    bucket = details.get(details_key)
    if not isinstance(bucket, dict):
        return None
    for field_name in field_names:
        parsed = _opt_nonneg_int(bucket.get(field_name))
        if parsed is not None:
            return parsed
    return None


def extract_usage_metrics(raw_usage: Any) -> UsageMetrics:
    """Extracts normalized :class:`UsageMetrics` from any supported provider usage shape."""
    if not isinstance(raw_usage, dict):
        return UsageMetrics()

    prompt_tokens = _first_present(raw_usage, "prompt_tokens", "input_tokens")
    completion_tokens = _first_present(raw_usage, "completion_tokens", "output_tokens")

    total_tokens = _opt_nonneg_int(raw_usage.get("total_tokens"))
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    prompt_details = _details_dict(raw_usage, "prompt_tokens_details")
    input_details = _details_dict(raw_usage, "input_tokens_details")

    cached_tokens = _opt_nonneg_int(prompt_details.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _opt_nonneg_int(input_details.get("cached_tokens"))
    if cached_tokens is None:
        cached_tokens = _opt_nonneg_int(raw_usage.get("prompt_cache_hit_tokens"))
    if cached_tokens is None:
        cached_tokens = _opt_nonneg_int(raw_usage.get("cache_read_input_tokens"))

    cache_creation_tokens = _opt_nonneg_int(prompt_details.get("cache_creation_tokens"))
    if cache_creation_tokens is None:
        cache_creation_tokens = _opt_nonneg_int(prompt_details.get("cache_write_tokens"))
    if cache_creation_tokens is None:
        cache_creation_tokens = _opt_nonneg_int(input_details.get("cache_creation_tokens"))
    if cache_creation_tokens is None:
        cache_creation_tokens = _opt_nonneg_int(input_details.get("cache_write_tokens"))
    if cache_creation_tokens is None:
        cache_creation_tokens = _opt_nonneg_int(raw_usage.get("cache_creation_input_tokens"))

    cache_miss_tokens = _opt_nonneg_int(raw_usage.get("prompt_cache_miss_tokens"))
    if cache_miss_tokens is None and prompt_tokens is not None and cached_tokens is not None:
        cache_miss_tokens = max(0, prompt_tokens - cached_tokens)

    cache_hit_rate: float | None = None
    if prompt_tokens is not None and prompt_tokens > 0 and cached_tokens is not None:
        cache_hit_rate = round(min(1.0, cached_tokens / prompt_tokens), 4)

    reasoning_tokens = _details_first_present(
        raw_usage, "completion_tokens_details", "reasoning_tokens"
    )
    if reasoning_tokens is None:
        reasoning_tokens = _details_first_present(
            raw_usage, "output_tokens_details", "reasoning_tokens"
        )
    if reasoning_tokens is None:
        reasoning_tokens = _opt_nonneg_int(raw_usage.get("reasoning_tokens"))

    visible_completion_tokens: int | None = None
    if completion_tokens is not None:
        visible_completion_tokens = max(0, completion_tokens - (reasoning_tokens or 0))

    return UsageMetrics(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cache_miss_tokens=cache_miss_tokens,
        cache_hit_rate=cache_hit_rate,
        reasoning_tokens=reasoning_tokens,
        visible_completion_tokens=visible_completion_tokens,
        raw_usage=dict(raw_usage),
    )


@dataclass(slots=True)
class UsageRecord:
    """A single normalized LLM or embedding call outcome (observability only)."""

    created_at: int
    local_date: str
    call_type: str
    endpoint_kind: str
    account_id: str = ""
    room_id: str = ""
    event_id: str = ""
    request_id: str = ""
    request_model: str = ""
    response_model: str = ""
    temperature: float | None = None
    max_tokens: int | None = None
    json_mode: bool = False
    success: bool = True
    http_status: int | None = None
    finish_reason: str = ""
    attempts: int = 1
    elapsed_ms: int = 0
    tokens_per_sec: float | None = None
    input_messages_count: int = 0
    input_chars: int = 0
    output_chars: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    cache_creation_tokens: int | None = None
    cache_miss_tokens: int | None = None
    cache_hit_rate: float | None = None
    reasoning_tokens: int | None = None
    visible_completion_tokens: int | None = None
    prompt_breakdown: dict[str, Any] = field(default_factory=dict)
    raw_usage: dict[str, Any] = field(default_factory=dict)
    error_type: str = ""
    error_message: str = ""

    def to_log_dict(self) -> dict[str, Any]:
        """Returns every observability field as a JSON-serializable mapping."""
        return {
            "created_at": self.created_at,
            "local_date": self.local_date,
            "call_type": self.call_type,
            "endpoint_kind": self.endpoint_kind,
            "account_id": self.account_id,
            "room_id": self.room_id,
            "event_id": self.event_id,
            "request_id": self.request_id,
            "request_model": self.request_model,
            "response_model": self.response_model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "json_mode": self.json_mode,
            "success": self.success,
            "http_status": self.http_status,
            "finish_reason": self.finish_reason,
            "attempts": self.attempts,
            "elapsed_ms": self.elapsed_ms,
            "tokens_per_sec": self.tokens_per_sec,
            "input_messages_count": self.input_messages_count,
            "input_chars": self.input_chars,
            "output_chars": self.output_chars,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "reasoning_tokens": self.reasoning_tokens,
            "visible_completion_tokens": self.visible_completion_tokens,
            "prompt_breakdown": dict(self.prompt_breakdown),
            "raw_usage": dict(self.raw_usage),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }

    def format_log_summary(self) -> str:
        """Returns a concise single-line summary suitable for human log reading."""
        model = self.response_model or self.request_model or "-"
        if not self.success:
            parts = ["llm usage failed", f"type={self.call_type}", f"model={model}"]
            if self.http_status is not None:
                parts.append(f"status={self.http_status}")
            parts.append(f"attempts={self.attempts}")
            parts.append(f"err={self.error_type or self.error_message or 'unknown'}")
            return " ".join(parts)

        parts = [
            "llm usage ok",
            f"type={self.call_type}",
            f"model={model}",
            f"elapsed_ms={self.elapsed_ms}",
        ]
        if self.prompt_tokens is not None:
            parts.append(f"prompt={self.prompt_tokens}")
        if self.cached_tokens is not None:
            rate = self.cache_hit_rate
            if rate is None and self.prompt_tokens:
                rate = round(min(1.0, self.cached_tokens / self.prompt_tokens), 4)
            pct = "-" if rate is None else f"{rate * 100:.1f}"
            parts.append(f"cached={self.cached_tokens}({pct}%)")
        if self.completion_tokens is not None:
            parts.append(f"completion={self.completion_tokens}")
        if self.reasoning_tokens is not None:
            parts.append(f"reasoning={self.reasoning_tokens}")
        if self.finish_reason:
            parts.append(f"finish={self.finish_reason}")
        if self.tokens_per_sec is not None:
            parts.append(f"tps={self.tokens_per_sec}")
        return " ".join(parts)


type UsageRecorder = Callable[[UsageRecord], Awaitable[None]]


def local_date_from_ms(ts_ms: int, timezone_name: str = "Asia/Shanghai") -> str:
    """Formats an epoch-ms timestamp as ``YYYY-MM-DD`` in the configured timezone."""
    try:
        tz: Any = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz = timezone(timedelta(hours=8))
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=tz)
    return dt.strftime("%Y-%m-%d")


def extract_request_id(
    data: dict[str, Any] | None,
    headers: Mapping[str, str] | None = None,
) -> str:
    """Extracts a provider request id from response JSON or headers (case-insensitive)."""
    if isinstance(data, dict):
        candidate = data.get("id")
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    if headers:
        lowered: dict[str, str] = {}
        for key, value in headers.items():
            if isinstance(key, str) and isinstance(value, str):
                lowered.setdefault(key.lower(), value)
        for header_name in ("x-request-id", "x-tt-logid", "openai-request-id"):
            value = lowered.get(header_name)
            if value and value.strip():
                return value.strip()
    return ""


def build_basic_prompt_breakdown(messages: list[dict[str, str]]) -> dict[str, Any]:
    """Returns character counts per message role plus totals for a chat request."""
    system_chars = 0
    user_chars = 0
    assistant_chars = 0
    for message in messages:
        content = message.get("content") or ""
        if not isinstance(content, str):
            content = str(content)
        role = message.get("role")
        if role == "system":
            system_chars += len(content)
        elif role == "user":
            user_chars += len(content)
        elif role == "assistant":
            assistant_chars += len(content)
    return {
        "system_chars": system_chars,
        "user_chars": user_chars,
        "assistant_chars": assistant_chars,
        "total_chars": system_chars + user_chars + assistant_chars,
        "message_count": len(messages),
    }


def compute_tokens_per_sec(completion_tokens: int | None, elapsed_ms: int) -> float | None:
    """Computes output-token throughput, or ``None`` when it is not measurable."""
    if completion_tokens is not None and completion_tokens > 0 and elapsed_ms > 0:
        return round(completion_tokens / (elapsed_ms / 1000.0), 2)
    return None
