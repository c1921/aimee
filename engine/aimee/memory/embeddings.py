from __future__ import annotations

import hashlib
import logging
import math
import re
import struct
import time
from typing import Protocol, runtime_checkable

import httpx

from aimee.llm.usage import (
    UsageRecord,
    UsageRecorder,
    extract_request_id,
    extract_usage_metrics,
    get_usage_context,
    local_date_from_ms,
    usage_context,
)

logger = logging.getLogger(__name__)

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_WORD_RE = re.compile(r"[a-z0-9_]+")


def serialize_float32(vector: list[float]) -> bytes:
    """Packs a float32 vector in little-endian layout compatible with sqlite-vec."""
    try:
        import sqlite_vec  # type: ignore[import-untyped]

        return bytes(sqlite_vec.serialize_float32(vector))
    except (ImportError, AttributeError, TypeError, ValueError):
        return struct.pack(f"<{len(vector)}f", *vector)


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return [0.0] * len(vector)
    return [v / norm for v in vector]


def is_zero_vector(vector: list[float] | None) -> bool:
    if not vector:
        return True
    return sum(v * v for v in vector) <= 1e-12


@runtime_checkable
class Embedder(Protocol):
    @property
    def signature(self) -> str: ...

    @property
    def dim(self) -> int: ...

    @property
    def is_remote(self) -> bool: ...

    async def initialize(self) -> None: ...

    async def embed_text(self, text: str) -> list[float] | None: ...

    async def embed_texts(self, texts: list[str]) -> list[list[float] | None]: ...

    async def close(self) -> None: ...


class LocalHashEmbedder:
    """Zero-dependency deterministic signed-hash embedder for CJK + Latin text.

    Extracts CJK 1/2/3-grams and Latin words/3-grams into a L2-normalized float32
    vector so sqlite-vec works out of the box even without an external embedding API.
    """

    def __init__(self, dim: int = 256) -> None:
        self._dim = max(32, int(dim))

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def signature(self) -> str:
        return f"local-hash:{self._dim}"

    @property
    def is_remote(self) -> bool:
        return False

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    def embed_sync(self, text: str) -> list[float]:
        cleaned = (text or "").strip().lower()
        if not cleaned:
            return [0.0] * self._dim

        vec = [0.0] * self._dim
        features: list[tuple[str, float]] = []

        for run in _CJK_RUN_RE.findall(cleaned):
            n = len(run)
            for i in range(n):
                features.append((f"c1:{run[i]}", 0.35))
            for i in range(n - 1):
                features.append((f"c2:{run[i : i + 2]}", 1.0))
            for i in range(n - 2):
                features.append((f"c3:{run[i : i + 3]}", 1.25))

        for word in _LATIN_WORD_RE.findall(cleaned):
            if len(word) >= 2:
                features.append((f"w:{word}", 1.2))
            if len(word) >= 4:
                for i in range(len(word) - 2):
                    features.append((f"l3:{word[i : i + 3]}", 0.45))

        if not features:
            return [0.0] * self._dim

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        return l2_normalize(vec)

    async def embed_text(self, text: str) -> list[float] | None:
        vec = self.embed_sync(text)
        return None if is_zero_vector(vec) else vec

    async def embed_texts(self, texts: list[str]) -> list[list[float] | None]:
        out: list[list[float] | None] = []
        for t in texts:
            v = self.embed_sync(t)
            out.append(None if is_zero_vector(v) else v)
        return out


class OpenAIEmbeddingClient:
    """Async OpenAI-compatible `/embeddings` client."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        requested_dim: int = 0,
        timeout_s: float = 15.0,
        on_usage: UsageRecorder | None = None,
        timezone: str = "Asia/Shanghai",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model.strip()
        self.requested_dim = max(0, int(requested_dim))
        self.on_usage = on_usage
        self.timezone = timezone
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout_s,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _emit_usage(self, record: UsageRecord) -> None:
        """Logs a usage record and safely forwards it to the optional recorder callback."""
        log_fields = {"log_fields": {"llm_usage": record.to_log_dict()}}
        if record.success:
            logger.info(record.format_log_summary(), extra=log_fields)
        else:
            logger.warning(record.format_log_summary(), extra=log_fields)
        if self.on_usage is not None:
            try:
                await self.on_usage(record)
            except Exception as exc:  # noqa: BLE001 - telemetry must never break business calls
                logger.warning("usage recorder callback failed: %s", exc)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ctx = get_usage_context()
        call_type = ctx.call_type or "embedding"
        input_chars = sum(len(t) for t in texts)
        prompt_breakdown = {"batch_size": len(texts), "total_chars": input_chars}

        payload: dict[str, object] = {
            "model": self.model,
            "input": texts,
        }
        if self.requested_dim > 0:
            payload["dimensions"] = self.requested_dim

        started = time.monotonic()
        status: int | None = None
        request_id = ""
        response_model = ""
        try:
            resp = await self._client.post("/embeddings", json=payload)
            status = resp.status_code
            resp.raise_for_status()
            body = resp.json()
            request_id = extract_request_id(body, resp.headers)
            response_model = str(body.get("model") or "")
            metrics = extract_usage_metrics(body.get("usage"))
            data = body.get("data")
            if not isinstance(data, list) or len(data) != len(texts):
                raise ValueError("unexpected /embeddings response shape")

            # OpenAI-compatible APIs return `index` on each item; preserve input order.
            ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
            vectors: list[list[float]] = []
            for item in ordered:
                raw_vec = item.get("embedding")
                if not isinstance(raw_vec, list) or not raw_vec:
                    raise ValueError("empty embedding vector returned")
                vectors.append(l2_normalize([float(x) for x in raw_vec]))
            elapsed_ms = int((time.monotonic() - started) * 1000)
            now_ms = int(time.time() * 1000)
            await self._emit_usage(
                UsageRecord(
                    created_at=now_ms,
                    local_date=local_date_from_ms(now_ms, self.timezone),
                    call_type=call_type,
                    endpoint_kind="embeddings",
                    account_id=ctx.account_id or "",
                    room_id=ctx.room_id or "",
                    event_id=ctx.event_id or "",
                    request_id=request_id,
                    request_model=self.model,
                    response_model=response_model,
                    success=True,
                    http_status=resp.status_code,
                    attempts=1,
                    elapsed_ms=elapsed_ms,
                    input_messages_count=len(texts),
                    input_chars=input_chars,
                    output_chars=0,
                    prompt_tokens=metrics.prompt_tokens,
                    completion_tokens=metrics.completion_tokens,
                    total_tokens=metrics.total_tokens,
                    cached_tokens=metrics.cached_tokens,
                    cache_creation_tokens=metrics.cache_creation_tokens,
                    cache_miss_tokens=metrics.cache_miss_tokens,
                    cache_hit_rate=metrics.cache_hit_rate,
                    reasoning_tokens=metrics.reasoning_tokens,
                    visible_completion_tokens=metrics.visible_completion_tokens,
                    prompt_breakdown=prompt_breakdown,
                    raw_usage=metrics.raw_usage,
                )
            )
            return vectors
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            now_ms = int(time.time() * 1000)
            status_code = status
            if isinstance(exc, httpx.HTTPStatusError):
                status_code = exc.response.status_code
                request_id = request_id or extract_request_id(None, exc.response.headers)
            error_message = str(exc)[:300]
            if self.api_key:
                error_message = error_message.replace(self.api_key, "***")
            await self._emit_usage(
                UsageRecord(
                    created_at=now_ms,
                    local_date=local_date_from_ms(now_ms, self.timezone),
                    call_type=call_type,
                    endpoint_kind="embeddings",
                    account_id=ctx.account_id or "",
                    room_id=ctx.room_id or "",
                    event_id=ctx.event_id or "",
                    request_id=request_id,
                    request_model=self.model,
                    response_model=response_model,
                    success=False,
                    http_status=status_code,
                    attempts=1,
                    elapsed_ms=elapsed_ms,
                    input_messages_count=len(texts),
                    input_chars=input_chars,
                    prompt_breakdown=prompt_breakdown,
                    error_type=type(exc).__name__,
                    error_message=error_message,
                )
            )
            raise


class EmbeddingProvider:
    """Dual-mode embedding facade: OpenAI-compatible API when configured, LocalHash fallback otherwise."""

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        requested_dim: int = 0,
        local_dim: int = 256,
        on_usage: UsageRecorder | None = None,
        timezone: str = "Asia/Shanghai",
    ) -> None:
        self._base_url = base_url.strip()
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._requested_dim = max(0, int(requested_dim))
        self._local = LocalHashEmbedder(dim=local_dim)
        self._remote: OpenAIEmbeddingClient | None = None
        self._use_remote: bool = False
        self._dim: int = self._local.dim
        self._initialized: bool = False

        if self._base_url and self._api_key and self._model:
            self._remote = OpenAIEmbeddingClient(
                base_url=self._base_url,
                api_key=self._api_key,
                model=self._model,
                requested_dim=self._requested_dim,
                on_usage=on_usage,
                timezone=timezone,
            )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_remote(self) -> bool:
        return self._use_remote

    @property
    def signature(self) -> str:
        if self._use_remote and self._remote is not None:
            return f"openai:{self._remote.model}:{self._dim}"
        return self._local.signature

    async def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if self._remote is None:
            self._use_remote = False
            self._dim = self._local.dim
            logger.info("embedding provider using %s (no remote embedding model configured)", self.signature)
            return

        try:
            with usage_context(call_type="embedding_probe"):
                probe = await self._remote.embed_texts(["ping"])
            self._dim = len(probe[0])
            self._use_remote = True
            logger.info("embedding provider initialized in remote mode (%s)", self.signature)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            logger.warning(
                "remote embedding model %s unavailable (%s); falling back to %s",
                self._model,
                exc,
                self._local.signature,
            )
            self._use_remote = False
            self._dim = self._local.dim

    async def close(self) -> None:
        if self._remote is not None:
            await self._remote.close()

    async def embed_text(self, text: str) -> list[float] | None:
        results = await self.embed_texts([text])
        return results[0] if results else None

    async def embed_texts(self, texts: list[str]) -> list[list[float] | None]:
        if not self._initialized:
            await self.initialize()
        if not texts:
            return []
        if not self._use_remote or self._remote is None:
            return await self._local.embed_texts(texts)

        non_empty_indices = [i for i, t in enumerate(texts) if (t or "").strip()]
        if not non_empty_indices:
            return [None] * len(texts)

        non_empty_texts = [texts[i].strip() for i in non_empty_indices]
        try:
            vectors = await self._remote.embed_texts(non_empty_texts)
            output: list[list[float] | None] = [None] * len(texts)
            for idx, vec in zip(non_empty_indices, vectors, strict=True):
                if len(vec) == self._dim and not is_zero_vector(vec):
                    output[idx] = vec
            return output
        except (httpx.HTTPError, ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            # Never mix local hash vectors into a remote-embedding vec0 table.
            logger.warning("remote embedding batch failed (%s); skipping vector query/write", exc)
            return [None] * len(texts)
