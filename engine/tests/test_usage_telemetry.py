"""Comprehensive verification suite for LLM / Embedding usage telemetry.

Covers every verification requirement of the usage-telemetry feature:

1. Multi-provider usage & cache/reasoning extraction (``extract_usage_metrics``).
2. Prompt-breakdown exact parity (``build_chat_messages_with_breakdown``).
3. LLM & embedding client observability closed loop (``httpx.MockTransport``).
4. SQLite ``llm_usage_logs`` persistence, aggregation, recent query, pruning & migration.
5. Control Room ``!usage`` / ``!inspect`` integration.
6. Full-chain ``usage_context`` attribution across engine flows.

All identifiers are generic placeholders; no private data is used.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from aimee.actuation.pipeline import ActuationPipeline
from aimee.admin.control_room import ControlRoomHandler
from aimee.config import Settings
from aimee.director.arbiter import CandidateBrief
from aimee.life_loop.wake_gate import ProactiveTrigger, WakeGateLoop
from aimee.llm.client import (
    OpenAICompatibleLLMClient,
    build_chat_messages,
    build_chat_messages_with_breakdown,
)
from aimee.llm.usage import (
    UsageRecord,
    extract_request_id,
    extract_usage_metrics,
    get_usage_context,
    local_date_from_ms,
    usage_context,
)
from aimee.logging_setup import JsonTraceFormatter, event_id_var
from aimee.main import AimeeEngine
from aimee.memory.db import Database
from aimee.memory.embeddings import (
    EmbeddingProvider,
    LocalHashEmbedder,
    OpenAIEmbeddingClient,
)
from aimee.persona.loader import LoadedCharacter
from aimee.protocol import CmdAckEvent, OutboundCommand, RoomMessageEvent

REPO_CHARS_DIR = Path(__file__).resolve().parents[2] / "characters"

LUNA_ID = "@test-luna:matrix.example.com"
KAI_ID = "@test-kai:matrix.example.com"
HUMAN_ID = "@you:matrix.example.com"
DM_ROOM = "!dm:matrix.example.com"
GROUP_ROOM = "!room:matrix.example.com"
CONTROL_ROOM = "!ctrl:matrix.example.com"

LLM_BASE_URL = "https://llm.example.com/v1"
API_KEY = "sk-test-fake-key-12345"
EMBED_DIM = 8

SHANGHAI = timezone(timedelta(hours=8))
DAY1 = datetime(2026, 1, 10, 12, 0, tzinfo=SHANGHAI)
DAY2 = datetime(2026, 1, 11, 12, 0, tzinfo=SHANGHAI)
DAY1_MS = int(DAY1.timestamp() * 1000)
DAY2_MS = int(DAY2.timestamp() * 1000)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _make_settings(tmp_path: Path, **extra: Any) -> Settings:
    defaults: dict[str, Any] = {
        "AIMEE_HOMESERVER_URL": "https://matrix.example.com",
        "AIMEE_DB_PATH": tmp_path / "usage.db",
        "AIMEE_CHARACTERS_DIR": REPO_CHARS_DIR,
        "AIMEE_CONTROL_ROOM_ID": CONTROL_ROOM,
        "AIMEE_HUMAN_USER_IDS": HUMAN_ID,
        "AIMEE_LLM_BASE_URL": "",
        "AIMEE_LLM_API_KEY": "",
        "AIMEE_CHAT_MODEL": "",
        "AIMEE_ARBITER_MODEL": "",
        "AIMEE_STATE_MODEL": "",
        "AIMEE_EMBEDDING_MODEL": "",
        "AIMEE_GROUP_DEBOUNCE_MS": 0,
        "AIMEE_GROUP_FOLLOWUP_GAP_S": 0.0,
        "AIMEE_TIMEZONE": "Asia/Shanghai",
    }
    defaults.update(extra)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


def _online_engine_settings(tmp_path: Path, **extra: Any) -> Settings:
    return _make_settings(
        tmp_path,
        AIMEE_LLM_BASE_URL=LLM_BASE_URL,
        AIMEE_LLM_API_KEY=API_KEY,
        AIMEE_CHAT_MODEL="chat-model",
        AIMEE_ARBITER_MODEL="arbiter-model",
        AIMEE_STATE_MODEL="state-model",
        AIMEE_EMBEDDING_MODEL="embed-model",
        **extra,
    )


def _rich_character() -> LoadedCharacter:
    return LoadedCharacter(
        slug="test-luna",
        account_id=LUNA_ID,
        display_name="Luna (Test)",
        nickname="露娜",
        card_path=Path("characters/test-luna/card.json"),
        description="{{char}} 是自由插画师，{{user}} 的老朋友。",
        personality="嘴硬心软，冷幽默。",
        scenario="深夜的书桌前，台灯还亮着。",
        system_prompt="保持简短口语。",
        mes_example="{{user}}: 在吗？\n{{char}}: 在，说。",
        post_history_instructions="始终记得 {{user}} 不吃香菜。",
        default_mood="平静",
        default_location="书桌前",
        default_activity="赶稿",
        default_energy=70,
    )


class _CollectingRecorder:
    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    async def __call__(self, record: UsageRecord) -> None:
        self.records.append(record)


def _db_recorder(db: Database) -> Any:
    async def _record(record: UsageRecord) -> None:
        await db.record_llm_usage(record)

    return _record


class _MockTransportServer:
    """Callable httpx.MockTransport handler that records every outbound request."""

    def __init__(self, responder: Any) -> None:
        self.requests: list[httpx.Request] = []
        self.responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responder(request, len(self.requests))


def _install_llm_transport(client: OpenAICompatibleLLMClient, handler: Any) -> None:
    transport = httpx.MockTransport(handler)
    client._client = httpx.AsyncClient(transport=transport, timeout=5.0)


def _install_embedding_transport(remote: OpenAIEmbeddingClient, handler: Any) -> None:
    transport = httpx.MockTransport(handler)
    remote._client = httpx.AsyncClient(
        transport=transport,
        base_url=remote.base_url,
        timeout=5.0,
    )


def _chat_completion_body(
    content: str,
    *,
    usage: dict[str, Any] | None = None,
    finish_reason: str = "stop",
    model: str = "chat-model-2026",
    include_id: bool = True,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage
        if usage is not None
        else {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": 400},
            "completion_tokens_details": {"reasoning_tokens": 30},
        },
    }
    if include_id:
        body["id"] = "chatcmpl-body-id"
    return body


def _embedding_vector(seed: int) -> list[float]:
    vec = [0.0] * EMBED_DIM
    vec[seed % EMBED_DIM] = 1.0
    vec[(seed + 1) % EMBED_DIM] += 0.5
    vec[0] += 0.25
    return vec


def _embedding_body(texts: list[str], model: str = "embed-model") -> dict[str, Any]:
    return {
        "object": "list",
        "model": model,
        "data": [
            {"object": "embedding", "index": idx, "embedding": _embedding_vector(idx)}
            for idx, _ in enumerate(texts)
        ],
        "usage": {"prompt_tokens": 10 * len(texts), "total_tokens": 10 * len(texts)},
    }


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


@contextmanager
def _capture_json_logs(logger_name: str) -> Iterator[list[str]]:
    handler = _ListLogHandler()
    handler.setFormatter(JsonTraceFormatter())
    target = logging.getLogger(logger_name)
    previous_level = target.level
    target.addHandler(handler)
    target.setLevel(logging.INFO)
    try:
        yield handler.messages
    finally:
        target.removeHandler(handler)
        target.setLevel(previous_level)


def _find_usage_log(messages: list[str], key: str = "llm_usage") -> dict[str, Any]:
    for message in messages:
        payload = json.loads(message)
        if key in payload:
            return payload
    raise AssertionError(f"no log record containing {key!r} in {messages!r}")


async def _usage_count(db: Database) -> int:
    cursor = await db.conn.execute("SELECT COUNT(*) AS c FROM llm_usage_logs")
    row = await cursor.fetchone()
    assert row is not None
    return int(row["c"])


async def _all_usage_rows(db: Database) -> list[dict[str, Any]]:
    return await db.list_recent_llm_usage(limit=100)


def _single_row(
    rows: list[dict[str, Any]],
    call_type: str,
    *,
    room_id: str | None = None,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["call_type"] == call_type and (room_id is None or row["room_id"] == room_id)
    ]
    assert len(matches) == 1, f"expected one {call_type} row, got {len(matches)}"
    return matches[0]


def _record(**overrides: Any) -> UsageRecord:
    values: dict[str, Any] = {
        "created_at": DAY1_MS,
        "local_date": "2026-01-10",
        "call_type": "chat_dm",
        "endpoint_kind": "chat",
        "success": True,
        "http_status": 200,
        "elapsed_ms": 100,
    }
    values.update(overrides)
    return UsageRecord(**values)


# ===========================================================================
# Suite 1 - extract_usage_metrics: multi-provider cache / reasoning extraction
# ===========================================================================


def test_extract_usage_metrics_openai_cache_and_reasoning() -> None:
    metrics = extract_usage_metrics(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": 700},
            "completion_tokens_details": {"reasoning_tokens": 120},
        }
    )
    assert metrics.prompt_tokens == 1000
    assert metrics.completion_tokens == 200
    assert metrics.total_tokens == 1200
    assert metrics.cached_tokens == 700
    assert metrics.cache_miss_tokens == 300
    assert metrics.cache_hit_rate == pytest.approx(0.7)
    assert metrics.reasoning_tokens == 120
    assert metrics.visible_completion_tokens == 80
    assert metrics.cache_creation_tokens is None
    assert metrics.raw_usage["prompt_tokens"] == 1000


def test_extract_usage_metrics_deepseek_siliconflow_cache_fields() -> None:
    metrics = extract_usage_metrics(
        {
            "prompt_tokens": 800,
            "completion_tokens": 120,
            "total_tokens": 920,
            "prompt_cache_hit_tokens": 500,
            "prompt_cache_miss_tokens": 300,
        }
    )
    assert metrics.cached_tokens == 500
    assert metrics.cache_miss_tokens == 300
    assert metrics.cache_hit_rate == pytest.approx(0.625)
    assert metrics.reasoning_tokens is None
    assert metrics.visible_completion_tokens == 120
    assert metrics.total_tokens == 920

    # Explicit provider miss field wins over the derived (prompt - cached) value.
    overridden = extract_usage_metrics(
        {
            "prompt_tokens": 100,
            "completion_tokens": 9,
            "prompt_cache_hit_tokens": 60,
            "prompt_cache_miss_tokens": 55,
        }
    )
    assert overridden.cached_tokens == 60
    assert overridden.cache_miss_tokens == 55


def test_extract_usage_metrics_volcengine_gemini_qwen_openrouter_shapes() -> None:
    # Volcengine Ark / OpenRouter style: prompt_tokens_details + input/output tokens.
    volc = extract_usage_metrics(
        {
            "input_tokens": 900,
            "output_tokens": 90,
            "prompt_tokens_details": {"cached_tokens": 450},
        }
    )
    assert volc.prompt_tokens == 900
    assert volc.completion_tokens == 90
    assert volc.total_tokens == 990  # auto-summed because total_tokens is missing
    assert volc.cached_tokens == 450
    assert volc.cache_miss_tokens == 450
    assert volc.cache_hit_rate == pytest.approx(0.5)

    # Gemini / Qwen style: input_tokens_details.cached_tokens.
    gemini = extract_usage_metrics(
        {
            "input_tokens": "1200",
            "output_tokens": "80",
            "total_tokens": "1280",
            "input_tokens_details": {"cached_tokens": "300"},
        }
    )
    assert gemini.prompt_tokens == 1200
    assert gemini.completion_tokens == 80
    assert gemini.total_tokens == 1280
    assert gemini.cached_tokens == 300
    assert gemini.cache_hit_rate == pytest.approx(0.25)

    # Missing total with prompt/completion present is auto-summed.
    auto = extract_usage_metrics({"prompt_tokens": 10, "completion_tokens": 5})
    assert auto.total_tokens == 15

    # Malformed detail buckets are ignored rather than raising.
    malformed = extract_usage_metrics(
        {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "prompt_tokens_details": "not-a-dict",
            "input_tokens_details": [1, 2, 3],
            "completion_tokens_details": None,
        }
    )
    assert malformed.cached_tokens is None
    assert malformed.cache_hit_rate is None
    assert malformed.reasoning_tokens is None


def test_extract_usage_metrics_anthropic_proxy_cache_fields() -> None:
    metrics = extract_usage_metrics(
        {
            "input_tokens": 1000,
            "output_tokens": 50,
            "cache_read_input_tokens": 700,
            "cache_creation_input_tokens": 64,
        }
    )
    assert metrics.prompt_tokens == 1000
    assert metrics.completion_tokens == 50
    assert metrics.total_tokens == 1050
    assert metrics.cached_tokens == 700
    assert metrics.cache_creation_tokens == 64
    assert metrics.cache_miss_tokens == 300
    assert metrics.cache_hit_rate == pytest.approx(0.7)

    # prompt_tokens_details.cache_creation_tokens / cache_write_tokens is also honored.
    write = extract_usage_metrics(
        {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "prompt_tokens_details": {"cache_creation_tokens": 30},
        }
    )
    assert write.cache_creation_tokens == 30


def test_extract_usage_metrics_missing_none_and_malformed_inputs_are_safe() -> None:
    for raw in (None, {}, "oops", [1, 2, 3], 42, object()):
        metrics = extract_usage_metrics(raw)
        assert metrics.prompt_tokens is None
        assert metrics.completion_tokens is None
        assert metrics.total_tokens is None
        assert metrics.cached_tokens is None
        assert metrics.cache_creation_tokens is None
        assert metrics.cache_miss_tokens is None
        assert metrics.cache_hit_rate is None
        assert metrics.reasoning_tokens is None
        assert metrics.visible_completion_tokens is None
        assert metrics.raw_usage == {}

    # Negative / boolean / non-numeric values clamp to 0 or fall back to None.
    clamped = extract_usage_metrics(
        {
            "prompt_tokens": -5,
            "completion_tokens": True,
            "total_tokens": None,
            "prompt_tokens_details": {"cached_tokens": "not-a-number"},
            "completion_tokens_details": {"reasoning_tokens": float("nan")},
        }
    )
    assert clamped.prompt_tokens == 0
    assert clamped.completion_tokens is None
    assert clamped.total_tokens is None
    assert clamped.cached_tokens is None
    assert clamped.reasoning_tokens is None
    assert clamped.visible_completion_tokens is None


def test_extract_usage_metrics_strict_none_vs_zero_cache_semantics() -> None:
    # Provider omitted cache fields entirely -> None everywhere (NOT zero).
    omitted = extract_usage_metrics(
        {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}
    )
    assert omitted.cached_tokens is None
    assert omitted.cache_miss_tokens is None
    assert omitted.cache_hit_rate is None
    assert omitted.visible_completion_tokens == 5

    # Provider explicitly reported cached_tokens = 0 -> real zero with 0.0 hit rate.
    reported_zero = extract_usage_metrics(
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
    )
    assert reported_zero.cached_tokens == 0
    assert reported_zero.cache_miss_tokens == 100
    assert reported_zero.cache_hit_rate == 0.0
    assert reported_zero.cache_hit_rate is not None

    # total_tokens == 0 must stay 0 rather than being auto-replaced by None.
    explicit_zero = extract_usage_metrics(
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    assert explicit_zero.total_tokens == 0
    assert explicit_zero.cached_tokens is None
    assert explicit_zero.cache_hit_rate is None


def test_usage_context_nested_overrides_and_event_id_fallback() -> None:
    token = event_id_var.set("$fallback-event")
    try:
        empty = get_usage_context()
        assert empty.call_type is None
        assert empty.account_id is None
        assert empty.room_id is None
        assert empty.event_id == "$fallback-event"

        with usage_context(
            call_type="chat_dm",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            event_id="$ctx-event",
        ) as outer:
            assert outer.call_type == "chat_dm"
            assert outer.event_id == "$ctx-event"
            # Explicit event id wins over the logging fallback.
            assert get_usage_context().event_id == "$ctx-event"

            with usage_context(call_type="embedding_memory") as inner:
                assert inner.call_type == "embedding_memory"
                assert inner.account_id == LUNA_ID
                assert inner.room_id == DM_ROOM
                assert inner.event_id == "$ctx-event"

            # Partial override does not disturb other inherited fields.
            with usage_context(room_id="!other:matrix.example.com") as scoped:
                assert scoped.call_type == "chat_dm"
                assert scoped.room_id == "!other:matrix.example.com"
                assert scoped.account_id == LUNA_ID

            assert get_usage_context().call_type == "chat_dm"
            assert get_usage_context().room_id == DM_ROOM

        restored = get_usage_context()
        assert restored.call_type is None
        assert restored.account_id is None
        assert restored.room_id is None
        assert restored.event_id == "$fallback-event"
    finally:
        event_id_var.reset(token)

    assert get_usage_context().event_id is None


# ===========================================================================
# Suite 2 - build_chat_messages_with_breakdown exact parity & accuracy
# ===========================================================================


def _dm_recent_messages() -> list[dict[str, Any]]:
    return [
        {
            "event_id": "$h1",
            "sender_id": HUMAN_ID,
            "sender_name": "阿明",
            "sender_type": "human",
            "content": "在吗？",
        },
        {
            "event_id": "$ooc1",
            "sender_id": HUMAN_ID,
            "sender_name": "阿明",
            "sender_type": "ooc",
            "content": "[clear]",
        },
        {
            "event_id": "$a1",
            "sender_id": LUNA_ID,
            "sender_name": "露娜",
            "sender_type": "ai",
            "content": "在",
        },
        {
            "event_id": "$a2",
            "sender_id": LUNA_ID,
            "sender_name": "露娜",
            "sender_type": "ai",
            "content": "说",
        },
        {
            "event_id": "$h2",
            "sender_id": HUMAN_ID,
            "sender_name": "阿明",
            "sender_type": "human",
            "content": "晚上吃烧烤？",
            "reply_to_id": "$a2",
        },
        {
            "event_id": "$h3",
            "sender_id": HUMAN_ID,
            "sender_name": "阿明",
            "sender_type": "human",
            "content": "我请客",
        },
    ]


def _rich_prompt_kwargs(*, is_direct: bool, is_followup: bool) -> dict[str, Any]:
    return {
        "character": _rich_character(),
        "state": {"mood": "有点累", "location": "书桌前", "activity": "赶稿", "energy": 62},
        "recent_messages": _dm_recent_messages(),
        "lore_hits": [{"title": "阿豪烧烤摊", "content": "城南老街巷口，{{char}} 常去。"}],
        "memories": [
            {"mem_type": "user_fact", "scope": "shared", "content": "{{user}} 不吃香菜"},
            {"mem_type": "promise", "scope": "shared", "content": "周五去吃关东煮"},
            {"mem_type": "episode", "scope": "dm", "content": "凌晨一起聊吉他"},
            {"mem_type": "episode", "scope": "shared", "content": "一起看过午夜场电影"},
        ],
        "active_promises": [
            {"content": "周五八点吃关东煮", "due_at": 1767225600000},
            {"content": "没有精确时间的约定", "due_at": None},
        ],
        "cross_room_snippets": [
            {"is_direct": True, "sender_name": "阿明", "content": "刚到家"},
            {"is_direct": False, "sender_name": "凯", "content": "在群里喊你"},
        ],
        "ooc_directive": "突然下起了暴雨，门口积水。",
        "relationship": {
            "affinity": 72,
            "trust": 65,
            "dynamic_tag": "损友",
            "private_notes": "总是嘴硬",
        },
        "active_speaker_name": "阿明",
        "is_direct": is_direct,
        "is_followup": is_followup,
        "present_members": None if is_direct else ["阿明", "露娜", "凯"],
        "current_time_str": "2026-01-10 周六 21:30（晚上）",
        "focus_quote": "" if is_direct else "阿明: 晚上吃烧烤？",
        "timezone_name": "Asia/Shanghai",
    }


_EXPECTED_SECTION_KEYS = {
    "persona_core",
    "state_time",
    "relationship",
    "lorebook",
    "memories",
    "promises",
    "cross_room",
    "group_rules",
    "examples_and_post",
    "ooc",
    "format_rules",
    "proactive_directive",
}


def _assert_breakdown_accuracy(
    messages: list[dict[str, str]],
    breakdown: dict[str, Any],
    *,
    group: bool,
) -> None:
    assert set(breakdown["sections"].keys()) == _EXPECTED_SECTION_KEYS
    assert breakdown["sections"]["proactive_directive"] == 0
    assert breakdown["sections"]["persona_core"] > 0
    assert breakdown["sections"]["state_time"] > 0
    assert breakdown["sections"]["relationship"] > 0
    assert breakdown["sections"]["lorebook"] > 0
    assert breakdown["sections"]["memories"] > 0
    assert breakdown["sections"]["promises"] > 0
    assert breakdown["sections"]["cross_room"] > 0
    assert breakdown["sections"]["examples_and_post"] > 0
    assert breakdown["sections"]["ooc"] > 0
    assert breakdown["sections"]["format_rules"] > 0
    if group:
        assert breakdown["sections"]["group_rules"] > 0
    else:
        assert breakdown["sections"]["group_rules"] == 0

    counts = breakdown["counts"]
    assert counts["lorebook"] == 1
    assert counts["memories"] == 4
    assert counts["promises"] == 2
    assert counts["cross_room"] == 2
    assert counts["history_turns"] == 3
    assert counts["history_raw_msgs"] == 5

    assert messages[0]["role"] == "system"
    system_chars = len(messages[0]["content"])
    history_chars = sum(len(message["content"]) for message in messages[1:])
    assert breakdown["system_chars"] == system_chars
    assert breakdown["history_chars"] == history_chars
    assert breakdown["total_chars"] == system_chars + history_chars
    assert breakdown["total_chars"] == system_chars + breakdown["history_chars"]
    assert breakdown["history_turns"] == len(messages) - 1 == 3
    assert breakdown["history_raw_msgs"] == 5


def test_prompt_breakdown_parity_and_sections_dm() -> None:
    kwargs = _rich_prompt_kwargs(is_direct=True, is_followup=False)
    messages, breakdown = build_chat_messages_with_breakdown(**kwargs)
    plain = build_chat_messages(**kwargs)

    # 100% character-for-character parity between the two builders.
    assert plain == messages
    _assert_breakdown_accuracy(messages, breakdown, group=False)

    system_text = messages[0]["content"]
    assert "你是 露娜。" in system_text
    assert "阿豪烧烤摊" in system_text
    assert "凌晨一起聊吉他" in system_text
    assert "[私聊]" in system_text
    assert "突然下起了暴雨" in system_text
    # DM format rules: split into 2-4 bubbles.
    assert "2 到 4 条短气泡" in system_text
    # Macros expanded with the active speaker name.
    assert "{{user}}" not in system_text
    assert "{{char}}" not in system_text

    # Consecutive bubbles merge with ||, consecutive humans merge with newline.
    assert messages[1] == {"role": "user", "content": "阿明: 在吗？"}
    assert messages[2] == {"role": "assistant", "content": "在||说"}
    assert messages[3]["role"] == "user"
    assert "（回复 露娜「说」）" in messages[3]["content"]
    assert messages[3]["content"].count("\n") == 1


def test_prompt_breakdown_parity_group_followup_and_group_rules() -> None:
    kwargs = _rich_prompt_kwargs(is_direct=False, is_followup=True)
    messages, breakdown = build_chat_messages_with_breakdown(**kwargs)
    plain = build_chat_messages(**kwargs)

    assert plain == messages
    _assert_breakdown_accuracy(messages, breakdown, group=True)

    system_text = messages[0]["content"]
    assert "【群聊场景】" in system_text
    assert "当前在场成员：阿明、露娜、凯" in system_text
    assert "本次回复会引用消息「阿明: 晚上吃烧烤？」" in system_text
    assert "顺势接力" in system_text
    # Followup format rules: 1-2 bubbles.
    assert "1 到 2 条简短气泡" in system_text
    assert "[群聊]" in system_text

    # Group breakdown group_rules matches the appended group block exactly.
    group_block_start = system_text.index("【群聊场景】")
    group_block_end = system_text.index("【对话风格参考】")
    group_block = system_text[group_block_start:group_block_end].rstrip("\n")
    assert breakdown["sections"]["group_rules"] == len(group_block)


def test_prompt_breakdown_history_merge_counts_and_max_turns() -> None:
    kwargs = _rich_prompt_kwargs(is_direct=True, is_followup=False)
    kwargs["max_turns"] = 2
    messages, breakdown = build_chat_messages_with_breakdown(**kwargs)

    # System + last 2 merged turns only.
    assert len(messages) == 3
    assert breakdown["history_turns"] == 2
    assert breakdown["counts"]["history_turns"] == 2
    # Raw message counting is independent of max_turns truncation.
    assert breakdown["history_raw_msgs"] == 5
    assert messages[-1]["role"] == "user"
    assert "晚上吃烧烤？" in messages[-1]["content"]

    # OOC-only and blank messages never enter the merged history.
    sparse = build_chat_messages_with_breakdown(
        character=_rich_character(),
        state=None,
        recent_messages=[
            {"event_id": "$x1", "sender_id": HUMAN_ID, "sender_name": "阿明",
             "sender_type": "ooc", "content": "((场景切换))"},
            {"event_id": "$x2", "sender_id": HUMAN_ID, "sender_name": "阿明",
             "sender_type": "human", "content": "   "},
        ],
    )
    sparse_messages, sparse_breakdown = sparse
    assert sparse_messages[1:] == []
    assert sparse_breakdown["history_turns"] == 0
    assert sparse_breakdown["history_raw_msgs"] == 0
    assert sparse_breakdown["history_chars"] == 0


# ===========================================================================
# Suite 3 - LLM & embedding client observability closed loop
# ===========================================================================


@pytest.mark.asyncio
async def test_llm_usage_record_persists_and_json_log_leaks_no_secret(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        server = _MockTransportServer(
            lambda request, count: httpx.Response(
                200,
                json=_chat_completion_body(
                    "REPLY_CANARY_9981",
                    finish_reason="length",
                    include_id=False,
                ),
                headers={"x-request-id": "req-from-header-001"},
            )
        )
        client = OpenAICompatibleLLMClient(
            base_url=LLM_BASE_URL,
            api_key=API_KEY,
            model="chat-model",
            on_usage=_db_recorder(db),
        )
        _install_llm_transport(client, server)

        character = _rich_character()
        character.description = "PROMPT_CANARY_7788 的角色设定"
        character.personality = "嘴硬心软"

        with (
            _capture_json_logs("aimee.llm.client") as captured,
            usage_context(
                call_type="chat_dm",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                event_id="$evt-42",
            ),
        ):
            reply = await client.generate_reply(
                character=character,
                state=None,
                recent_messages=[
                    {
                        "event_id": "$h1",
                        "sender_id": HUMAN_ID,
                        "sender_name": "阿明",
                        "sender_type": "human",
                        "content": "PROMPT_CANARY_7788 晚上吃烧烤吗？",
                    }
                ],
                active_speaker_name="阿明",
            )
        assert reply == "REPLY_CANARY_9981"
        await client.close()

        rows = await db.list_recent_llm_usage(limit=5)
        assert len(rows) == 1
        row = rows[0]
        assert row["endpoint_kind"] == "chat"
        assert row["call_type"] == "chat_dm"
        assert row["account_id"] == LUNA_ID
        assert row["room_id"] == DM_ROOM
        assert row["event_id"] == "$evt-42"
        assert row["request_id"] == "req-from-header-001"
        assert row["request_model"] == "chat-model"
        assert row["response_model"] == "chat-model-2026"
        assert row["finish_reason"] == "length"
        assert row["success"] is True
        assert row["http_status"] == 200
        assert row["attempts"] == 1
        assert row["prompt_tokens"] == 1000
        assert row["completion_tokens"] == 200
        assert row["total_tokens"] == 1200
        assert row["cached_tokens"] == 400
        assert row["cache_miss_tokens"] == 600
        assert row["cache_hit_rate"] == pytest.approx(0.4)
        assert row["reasoning_tokens"] == 30
        assert row["visible_completion_tokens"] == 170
        assert row["input_messages_count"] == 2  # system prompt + one history turn
        assert row["input_chars"] > 0
        assert row["output_chars"] == len("REPLY_CANARY_9981")
        assert row["json_mode"] is False
        assert row["raw_usage"]["prompt_tokens"] == 1000
        assert row["prompt_breakdown"]["system_chars"] > 0

        payload = _find_usage_log(captured)
        dumped_log = json.dumps(payload, ensure_ascii=False)
        usage_log = payload["llm_usage"]
        assert isinstance(usage_log, dict)
        assert usage_log["call_type"] == "chat_dm"
        assert usage_log["cached_tokens"] == 400
        assert usage_log["reasoning_tokens"] == 30

        # Zero API-key / prompt / reply body leakage in logs or log dicts.
        for secret in (API_KEY, "PROMPT_CANARY_7788", "REPLY_CANARY_9981"):
            assert secret not in dumped_log
            assert secret not in json.dumps(usage_log, ensure_ascii=False)
        assert API_KEY not in json.dumps(row, ensure_ascii=False)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_request_id_fallback_to_tt_logid_and_header_priority() -> None:
    # Body id wins over every header.
    assert (
        extract_request_id(
            {"id": "body-id"},
            {"x-request-id": "header-id", "x-tt-logid": "tt-id"},
        )
        == "body-id"
    )
    # Header names are matched case-insensitively, x-request-id before x-tt-logid.
    assert (
        extract_request_id(
            {},
            {"X-Request-Id": " req-1 ", "X-TT-LogId": " tt-1 "},
        )
        == "req-1"
    )
    assert extract_request_id({}, {"X-TT-LogID": "tt-only"}) == "tt-only"
    assert extract_request_id({}, {"openai-request-id": "oa-1"}) == "oa-1"
    assert extract_request_id(None, None) == ""
    assert extract_request_id({"id": "   "}, {}) == ""

    collector = _CollectingRecorder()
    server = _MockTransportServer(
        lambda request, count: httpx.Response(
            200,
            json=_chat_completion_body("好的", include_id=False),
            headers={"x-tt-logid": "tt-logid-xyz"},
        )
    )
    client = OpenAICompatibleLLMClient(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="chat-model",
        on_usage=collector,
    )
    _install_llm_transport(client, server)
    try:
        await client.generate_reply(
            character=_rich_character(),
            state=None,
            recent_messages=[],
        )
    finally:
        await client.close()
    assert len(collector.records) == 1
    assert collector.records[0].request_id == "tt-logid-xyz"


@pytest.mark.asyncio
async def test_json_mode_400_falls_back_to_plain_retry_with_attempts_two() -> None:
    bodies: list[dict[str, Any]] = []

    def responder(request: httpx.Request, count: int) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        bodies.append(body)
        if body.get("response_format"):
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        return httpx.Response(200, json=_chat_completion_body('{"ok": true}'))

    collector = _CollectingRecorder()
    client = OpenAICompatibleLLMClient(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="chat-model",
        on_usage=collector,
    )
    _install_llm_transport(client, _MockTransportServer(responder))
    try:
        result = await client.complete_json([{"role": "user", "content": "输出 JSON"}])
    finally:
        await client.close()

    assert result == {"ok": True}
    assert len(bodies) == 2
    assert bodies[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in bodies[1]
    assert len(collector.records) == 1
    record = collector.records[0]
    assert record.success is True
    assert record.attempts == 2
    assert record.json_mode is False
    assert record.http_status == 200


@pytest.mark.asyncio
async def test_complete_json_invalid_then_valid_records_two_billed_calls(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    responses = ["这不是 JSON", '{"ok": 1}']

    def responder(request: httpx.Request, count: int) -> httpx.Response:
        content = responses[min(count - 1, len(responses) - 1)]
        return httpx.Response(200, json=_chat_completion_body(content))

    client = OpenAICompatibleLLMClient(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="chat-model",
        on_usage=_db_recorder(db),
    )
    _install_llm_transport(client, _MockTransportServer(responder))
    try:
        result = await client.complete_json([{"role": "user", "content": "输出 JSON"}])
    finally:
        await client.close()

    assert result == {"ok": 1}
    rows = await db.list_recent_llm_usage(limit=10)
    assert len(rows) == 2
    assert all(row["success"] is True for row in rows)
    assert all(row["endpoint_kind"] == "chat" for row in rows)
    assert all(row["http_status"] == 200 for row in rows)
    assert all(row["attempts"] == 1 for row in rows)
    assert all(row["json_mode"] is True for row in rows)
    await db.close()


@pytest.mark.asyncio
async def test_http_500_both_attempts_reraises_and_records_failure(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    server = _MockTransportServer(
        lambda request, count: httpx.Response(500, json={"error": "upstream exploded"})
    )
    client = OpenAICompatibleLLMClient(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="chat-model",
        on_usage=_db_recorder(db),
    )
    _install_llm_transport(client, server)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await client.complete_json([{"role": "user", "content": "输出 JSON"}])
    finally:
        await client.close()

    assert len(server.requests) == 2
    rows = await db.list_recent_llm_usage(limit=10)
    assert len(rows) == 1
    row = rows[0]
    assert row["success"] is False
    assert row["http_status"] == 500
    assert row["attempts"] == 2
    assert row["error_type"] == "HTTPStatusError"
    assert row["error_message"]
    assert API_KEY not in row["error_message"]
    await db.close()


@pytest.mark.asyncio
async def test_error_message_redacts_api_key(tmp_path: Path) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()

    def responder(request: httpx.Request, count: int) -> httpx.Response:
        raise httpx.HTTPStatusError(
            f"upstream rejected Authorization Bearer {API_KEY} (api_key={API_KEY})",
            request=request,
            response=httpx.Response(500, request=request),
        )

    client = OpenAICompatibleLLMClient(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="chat-model",
        on_usage=_db_recorder(db),
    )
    _install_llm_transport(client, _MockTransportServer(responder))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await client.complete_json([{"role": "user", "content": "输出 JSON"}])
    finally:
        await client.close()

    rows = await db.list_recent_llm_usage(limit=10)
    assert len(rows) == 1
    row = rows[0]
    assert row["success"] is False
    assert row["error_type"] == "HTTPStatusError"
    assert API_KEY not in row["error_message"]
    assert "***" in row["error_message"]
    await db.close()


@pytest.mark.asyncio
async def test_usage_callback_exception_never_breaks_reply_or_embeddings(
    tmp_path: Path,
) -> None:
    async def boom(record: UsageRecord) -> None:
        raise RuntimeError("recorder backend is down")

    chat_server = _MockTransportServer(
        lambda request, count: httpx.Response(200, json=_chat_completion_body("还是好的"))
    )
    llm = OpenAICompatibleLLMClient(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="chat-model",
        on_usage=boom,
    )
    _install_llm_transport(llm, chat_server)
    try:
        reply = await llm.generate_reply(
            character=_rich_character(),
            state=None,
            recent_messages=[],
        )
    finally:
        await llm.close()
    assert reply == "还是好的"

    embed_server = _MockTransportServer(
        lambda request, count: httpx.Response(
            200,
            json=_embedding_body(json.loads(request.content.decode("utf-8"))["input"]),
        )
    )
    provider = EmbeddingProvider(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="embed-model",
        on_usage=boom,
    )
    assert provider._remote is not None
    _install_embedding_transport(provider._remote, embed_server)
    try:
        await provider.initialize()
        vectors = await provider.embed_texts(["第一段", "第二段"])
    finally:
        await provider.close()
    assert len(vectors) == 2
    assert all(vector is not None and len(vector) == EMBED_DIM for vector in vectors)


@pytest.mark.asyncio
async def test_remote_embedding_rows_and_local_hash_writes_nothing(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    state = {"fail": False}

    def responder(request: httpx.Request, count: int) -> httpx.Response:
        if state["fail"]:
            return httpx.Response(500, json={"error": "embedding backend down"})
        assert request.url.path.endswith("/embeddings")
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_embedding_body(body["input"]))

    provider = EmbeddingProvider(
        base_url=LLM_BASE_URL,
        api_key=API_KEY,
        model="embed-model",
        on_usage=_db_recorder(db),
    )
    assert provider._remote is not None
    _install_embedding_transport(provider._remote, _MockTransportServer(responder))
    try:
        await provider.initialize()
        with usage_context(
            call_type="embedding_memory",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            event_id="$emb-evt",
        ):
            vectors = await provider.embed_texts(["第一段", "第二段"])
        assert len(vectors) == 2
        assert all(vector is not None for vector in vectors)

        state["fail"] = True
        with usage_context(
            call_type="embedding_memory",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            event_id="$emb-fail",
        ):
            failed = await provider.embed_texts(["第三段"])
        assert failed == [None]
    finally:
        await provider.close()

    rows = await db.list_recent_llm_usage(limit=10)
    assert len(rows) == 3
    probe, success, failure = rows[2], rows[1], rows[0]  # newest first
    assert probe["call_type"] == "embedding_probe"
    assert probe["endpoint_kind"] == "embeddings"
    assert probe["prompt_tokens"] == 10
    assert probe["input_messages_count"] == 1
    assert probe["success"] is True

    assert success["call_type"] == "embedding_memory"
    assert success["endpoint_kind"] == "embeddings"
    assert success["account_id"] == LUNA_ID
    assert success["room_id"] == DM_ROOM
    assert success["event_id"] == "$emb-evt"
    assert success["prompt_tokens"] == 20
    assert success["input_messages_count"] == 2
    assert success["success"] is True

    assert failure["call_type"] == "embedding_memory"
    assert failure["endpoint_kind"] == "embeddings"
    assert failure["success"] is False
    assert failure["http_status"] == 500
    assert failure["error_type"] == "HTTPStatusError"
    assert API_KEY not in failure["error_message"]
    assert await _usage_count(db) == 3

    # LocalHashEmbedder is telemetry-free: it never writes usage rows.
    local = LocalHashEmbedder(dim=256)
    before = await _usage_count(db)
    local_vectors = await local.embed_texts(["local-hash", "alpha"])
    assert len(local_vectors) == 2
    single = await local.embed_text("local")
    assert single is not None
    assert await _usage_count(db) == before
    await db.close()


# ===========================================================================
# Suite 4 - SQLite persistence, aggregation, recent query, pruning, migration
# ===========================================================================


@pytest.mark.asyncio
async def test_legacy_database_migrates_usage_table_and_indexes(tmp_path: Path) -> None:
    legacy_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(legacy_path)
    try:
        connection.executescript(
            """
            CREATE TABLE characters (
                account_id      TEXT PRIMARY KEY,
                display_name    TEXT NOT NULL,
                card_path       TEXT NOT NULL,
                last_active_at  INTEGER NOT NULL
            );
            CREATE TABLE memories (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id      TEXT NOT NULL,
                scope           TEXT NOT NULL,
                source_room_id  TEXT,
                mem_type        TEXT NOT NULL,
                content         TEXT NOT NULL,
                importance      INTEGER DEFAULT 5,
                due_at          INTEGER,
                created_at      INTEGER NOT NULL
            );
            CREATE TABLE lorebook_entries (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                world_scope     TEXT DEFAULT 'global',
                title           TEXT NOT NULL,
                trigger_keys    TEXT NOT NULL,
                content         TEXT NOT NULL,
                priority        INTEGER DEFAULT 10,
                enabled         INTEGER DEFAULT 1
            );
            """
        )
        connection.commit()
    finally:
        connection.close()

    db = Database(legacy_path)
    await db.connect()
    try:
        cursor = await db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='llm_usage_logs'"
        )
        assert await cursor.fetchone() is not None

        cursor = await db.conn.execute("PRAGMA index_list('llm_usage_logs')")
        index_names = {str(row["name"]) for row in await cursor.fetchall()}
        assert {
            "idx_llm_usage_created",
            "idx_llm_usage_date_type",
            "idx_llm_usage_account_time",
            "idx_llm_usage_room_time",
            "idx_llm_usage_model_time",
        } <= index_names

        # Legacy additive memory/lorebook columns were migrated in the same pass.
        cursor = await db.conn.execute("PRAGMA table_info(memories)")
        memory_columns = {str(row["name"]) for row in await cursor.fetchall()}
        assert {"target_user_id", "status", "triggered_at", "dedup_key"} <= memory_columns
        cursor = await db.conn.execute("PRAGMA table_info(lorebook_entries)")
        lore_columns = {str(row["name"]) for row in await cursor.fetchall()}
        assert "constant" in lore_columns

        # The migrated database is immediately writable and queryable.
        await db.record_llm_usage(
            _record(
                created_at=DAY1_MS,
                local_date="2026-01-10",
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                cached_tokens=400,
                cache_hit_rate=0.4,
            )
        )
        summary = await db.get_usage_summary()
        assert summary["totals"]["calls"] == 1
        assert summary["totals"]["cache_hit_rate"] == pytest.approx(0.4)
        assert len(await db.list_recent_llm_usage(limit=5)) == 1
    finally:
        await db.close()


_BREAKDOWN_A = {
    "sections": {"persona_core": 400, "format_rules": 300},
    "counts": {
        "lorebook": 2,
        "memories": 1,
        "promises": 0,
        "cross_room": 1,
        "history_turns": 3,
        "history_raw_msgs": 6,
    },
    "system_chars": 700,
    "history_chars": 300,
    "total_chars": 1000,
    "history_turns": 3,
}
_BREAKDOWN_B = {
    "sections": {"persona_core": 200, "group_rules": 200},
    "counts": {
        "lorebook": 0,
        "memories": 0,
        "promises": 1,
        "cross_room": 0,
        "history_turns": 2,
        "history_raw_msgs": 4,
    },
    "system_chars": 400,
    "history_chars": 100,
    "total_chars": 500,
    "history_turns": 2,
}
_BREAKDOWN_C = {
    "sections": {"persona_core": 1000, "proactive_directive": 200},
    "counts": {
        "lorebook": 1,
        "memories": 2,
        "promises": 0,
        "cross_room": 2,
        "history_turns": 4,
        "history_raw_msgs": 7,
    },
    "system_chars": 1200,
    "history_chars": 300,
    "total_chars": 1500,
    "history_turns": 4,
}


async def _seed_usage_rows(db: Database) -> None:
    rows = [
        _record(  # R1
            created_at=DAY1_MS + 0,
            local_date="2026-01-10",
            call_type="chat_dm",
            endpoint_kind="chat",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            request_model="chat-a",
            response_model="chat-a-2026",
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
            cached_tokens=400,
            cache_miss_tokens=600,
            cache_hit_rate=0.4,
            reasoning_tokens=50,
            visible_completion_tokens=150,
            finish_reason="stop",
            elapsed_ms=100,
            tokens_per_sec=20.0,
            prompt_breakdown=_BREAKDOWN_A,
            raw_usage={"prompt_tokens": 1000},
        ),
        _record(  # R2
            created_at=DAY1_MS + 1000,
            local_date="2026-01-10",
            call_type="chat_group",
            endpoint_kind="chat",
            account_id=LUNA_ID,
            room_id=GROUP_ROOM,
            request_model="chat-b",
            response_model="",
            prompt_tokens=500,
            completion_tokens=100,
            total_tokens=600,
            cached_tokens=0,
            cache_miss_tokens=500,
            cache_hit_rate=0.0,
            visible_completion_tokens=100,
            finish_reason="length",
            elapsed_ms=100,
            tokens_per_sec=10.0,
            prompt_breakdown=_BREAKDOWN_B,
        ),
        _record(  # R3 - failed row without cache reporting
            created_at=DAY1_MS + 2000,
            local_date="2026-01-10",
            call_type="chat_group",
            endpoint_kind="chat",
            account_id=KAI_ID,
            room_id=GROUP_ROOM,
            request_model="chat-b",
            response_model="",
            success=False,
            http_status=500,
            error_type="HTTPStatusError",
            error_message="upstream error",
            prompt_tokens=300,
            completion_tokens=50,
            total_tokens=350,
            visible_completion_tokens=50,
            elapsed_ms=100,
        ),
        _record(  # R4 - embedding row (must be excluded from chat cache rate)
            created_at=DAY2_MS + 0,
            local_date="2026-01-11",
            call_type="embedding_memory",
            endpoint_kind="embeddings",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            request_model="embed-x",
            response_model="",
            prompt_tokens=200,
            completion_tokens=None,
            total_tokens=200,
            cached_tokens=None,
            elapsed_ms=100,
        ),
        _record(  # R5 - arbiter row with empty account
            created_at=DAY2_MS + 1000,
            local_date="2026-01-11",
            call_type="arbiter_stage1",
            endpoint_kind="chat",
            account_id="",
            room_id=GROUP_ROOM,
            request_model="arbiter-x",
            response_model="",
            prompt_tokens=400,
            completion_tokens=20,
            total_tokens=420,
            cached_tokens=100,
            cache_miss_tokens=300,
            cache_hit_rate=0.25,
            reasoning_tokens=10,
            visible_completion_tokens=10,
            elapsed_ms=100,
        ),
        _record(  # R6 - proactive row preferring request_model
            created_at=DAY2_MS + 2000,
            local_date="2026-01-11",
            call_type="proactive_promise",
            endpoint_kind="chat",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            request_model="chat-a-2026",
            response_model="",
            prompt_tokens=600,
            completion_tokens=60,
            total_tokens=660,
            visible_completion_tokens=60,
            elapsed_ms=100,
            prompt_breakdown=_BREAKDOWN_C,
        ),
        _record(  # R7 - idle summary with full cache reporting
            created_at=DAY1_MS + 3000,
            local_date="2026-01-10",
            call_type="idle_summary",
            endpoint_kind="chat",
            account_id=KAI_ID,
            room_id=GROUP_ROOM,
            request_model="summary-x",
            response_model="",
            prompt_tokens=700,
            completion_tokens=70,
            total_tokens=770,
            cached_tokens=700,
            cache_miss_tokens=0,
            cache_hit_rate=1.0,
            visible_completion_tokens=70,
            elapsed_ms=100,
        ),
    ]
    for row in rows:
        await db.record_llm_usage(row)


@pytest.mark.asyncio
async def test_usage_summary_aggregates_filters_and_caches(tmp_path: Path) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        await _seed_usage_rows(db)

        summary = await db.get_usage_summary()
        totals = summary["totals"]
        assert totals["calls"] == 7
        assert totals["success_calls"] == 6
        assert totals["failed_calls"] == 1
        assert totals["truncated_calls"] == 1
        assert totals["prompt_tokens"] == 3700
        assert totals["completion_tokens"] == 500
        assert totals["total_tokens"] == 4200
        assert totals["cached_tokens"] == 1200
        assert totals["cache_creation_tokens"] == 0
        assert totals["cache_miss_tokens"] == 1400
        assert totals["reasoning_tokens"] == 60
        assert totals["visible_completion_tokens"] == 440
        assert totals["chat_calls"] == 6
        assert totals["cache_reported_calls"] == 4
        assert totals["cache_reported_prompt_tokens"] == 2600
        assert totals["cache_hit_rate"] == pytest.approx(0.4615)
        assert totals["avg_elapsed_ms"] == pytest.approx(100.0)
        assert totals["avg_tokens_per_sec"] == pytest.approx(15.0)

        by_call_type = {item["call_type"]: item for item in summary["by_call_type"]}
        assert list(by_call_type) == [
            "chat_dm",
            "chat_group",
            "idle_summary",
            "proactive_promise",
            "arbiter_stage1",
            "embedding_memory",
        ]
        assert by_call_type["chat_dm"]["calls"] == 1
        assert by_call_type["chat_dm"]["total_tokens"] == 1200
        assert by_call_type["chat_dm"]["cache_hit_rate"] == pytest.approx(0.4)
        assert by_call_type["chat_dm"]["share"] == pytest.approx(0.2857)
        assert by_call_type["chat_group"]["calls"] == 2
        assert by_call_type["chat_group"]["total_tokens"] == 950
        assert by_call_type["chat_group"]["cache_reported_calls"] == 1
        assert by_call_type["chat_group"]["cache_hit_rate"] == 0.0
        assert by_call_type["embedding_memory"]["cache_reported_calls"] == 0
        assert by_call_type["embedding_memory"]["cache_hit_rate"] is None
        assert by_call_type["idle_summary"]["cache_hit_rate"] == pytest.approx(1.0)
        assert by_call_type["arbiter_stage1"]["cache_hit_rate"] == pytest.approx(0.25)
        assert by_call_type["proactive_promise"]["cache_hit_rate"] is None

        by_model = {item["model"]: item for item in summary["by_model"]}
        # response_model is preferred over request_model when present.
        assert "chat-a" not in by_model
        assert by_model["chat-a-2026"]["calls"] == 2
        assert by_model["chat-a-2026"]["total_tokens"] == 1860
        assert by_model["chat-a-2026"]["share"] == pytest.approx(0.4429)
        assert by_model["chat-a-2026"]["cache_hit_rate"] == pytest.approx(0.4)
        assert by_model["chat-b"]["calls"] == 2
        assert by_model["chat-b"]["total_tokens"] == 950
        assert by_model["chat-b"]["cache_hit_rate"] == 0.0
        assert by_model["embed-x"]["cache_hit_rate"] is None
        assert by_model["summary-x"]["cache_hit_rate"] == pytest.approx(1.0)

        by_account = {item["account_id"]: item for item in summary["by_account"]}
        # Empty-account rows are excluded from the per-character breakdown.
        assert "" not in by_account
        assert by_account[LUNA_ID]["calls"] == 4
        assert by_account[LUNA_ID]["total_tokens"] == 2660
        assert by_account[LUNA_ID]["share"] == pytest.approx(0.6333)
        assert by_account[LUNA_ID]["cached_tokens"] == 400
        assert by_account[KAI_ID]["calls"] == 2
        assert by_account[KAI_ID]["total_tokens"] == 1120
        assert by_account[KAI_ID]["share"] == pytest.approx(0.2667)
        assert list(by_account) == [LUNA_ID, KAI_ID]

        composition = summary["prompt_composition"]
        assert composition["sample_count"] == 3
        assert composition["avg_total_chars"] == pytest.approx(1000.0)
        assert composition["avg_system_chars"] == pytest.approx(766.7)
        assert composition["avg_history_chars"] == pytest.approx(233.3)
        assert composition["sections"]["persona_core"]["avg_chars"] == pytest.approx(533.3)
        assert composition["sections"]["persona_core"]["share"] == pytest.approx(0.5333)
        assert composition["sections"]["format_rules"]["avg_chars"] == pytest.approx(100.0)
        assert composition["sections"]["group_rules"]["avg_chars"] == pytest.approx(66.7)
        assert composition["sections"]["proactive_directive"]["avg_chars"] == pytest.approx(66.7)
        assert composition["sections"]["history"]["avg_chars"] == pytest.approx(233.3)
        assert composition["sections"]["history"]["share"] == pytest.approx(0.2333)
        assert composition["sections"]["state_time"]["avg_chars"] == 0.0
        assert composition["avg_counts"]["lorebook"] == pytest.approx(1.0)
        assert composition["avg_counts"]["memories"] == pytest.approx(1.0)
        assert composition["avg_counts"]["promises"] == pytest.approx(0.33)
        assert composition["avg_counts"]["cross_room"] == pytest.approx(1.0)
        assert composition["avg_counts"]["l1_turns"] == pytest.approx(3.0)

        # ---- filters: local_date ----
        day1 = (await db.get_usage_summary(local_date="2026-01-10"))["totals"]
        assert day1["calls"] == 4
        assert day1["success_calls"] == 3
        assert day1["failed_calls"] == 1
        assert day1["truncated_calls"] == 1
        assert day1["prompt_tokens"] == 2500
        assert day1["completion_tokens"] == 420
        assert day1["total_tokens"] == 2920
        assert day1["cached_tokens"] == 1100
        assert day1["cache_miss_tokens"] == 1100
        assert day1["cache_reported_calls"] == 3
        assert day1["cache_reported_prompt_tokens"] == 2200
        assert day1["cache_hit_rate"] == pytest.approx(0.5)

        day2 = (await db.get_usage_summary(local_date="2026-01-11"))["totals"]
        assert day2["calls"] == 3
        assert day2["total_tokens"] == 1280
        assert day2["chat_calls"] == 2
        assert day2["cache_reported_calls"] == 1
        assert day2["cache_reported_prompt_tokens"] == 400
        assert day2["cache_hit_rate"] == pytest.approx(0.25)

        # ---- filters: account_id ----
        luna = await db.get_usage_summary(account_id=LUNA_ID)
        assert luna["totals"]["calls"] == 4
        assert luna["totals"]["total_tokens"] == 2660
        assert luna["totals"]["cache_reported_calls"] == 2
        assert luna["totals"]["cache_hit_rate"] == pytest.approx(0.2667)
        assert {item["account_id"] for item in luna["by_account"]} == {LUNA_ID}

        # ---- filters: room_id ----
        group = await db.get_usage_summary(room_id=GROUP_ROOM)
        assert group["totals"]["calls"] == 4
        assert group["totals"]["total_tokens"] == 2140
        assert group["totals"]["success_calls"] == 3
        assert group["totals"]["failed_calls"] == 1
        assert group["totals"]["cached_tokens"] == 800
        assert group["totals"]["cache_reported_calls"] == 3
        assert group["totals"]["cache_reported_prompt_tokens"] == 1600
        assert group["totals"]["cache_hit_rate"] == pytest.approx(0.5)

        # ---- filters: combined local_date + since_ms ----
        combined = await db.get_usage_summary(
            since_ms=DAY2_MS,
            local_date="2026-01-11",
        )
        assert combined["totals"]["calls"] == 3
        combined_empty = await db.get_usage_summary(
            since_ms=DAY2_MS,
            local_date="2026-01-10",
        )
        assert combined_empty["totals"]["calls"] == 0
        assert combined_empty["totals"]["cache_hit_rate"] is None
        assert combined_empty["prompt_composition"]["sample_count"] == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_usage_summary_cache_none_vs_zero_and_embedding_exclusion(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        # Chat without cache reporting + chat with explicit 0 + an embedding row
        # carrying cached tokens that must never enter the chat denominator.
        await db.record_llm_usage(
            _record(
                created_at=DAY1_MS,
                local_date="2026-01-10",
                call_type="chat_dm",
                endpoint_kind="chat",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                prompt_tokens=1000,
                completion_tokens=10,
                total_tokens=1010,
                cached_tokens=None,
                cache_hit_rate=None,
            )
        )
        await db.record_llm_usage(
            _record(
                created_at=DAY1_MS + 1,
                local_date="2026-01-10",
                call_type="chat_group",
                endpoint_kind="chat",
                account_id=LUNA_ID,
                room_id=GROUP_ROOM,
                prompt_tokens=500,
                completion_tokens=10,
                total_tokens=510,
                cached_tokens=0,
                cache_miss_tokens=500,
                cache_hit_rate=0.0,
            )
        )
        await db.record_llm_usage(
            _record(
                created_at=DAY1_MS + 2,
                local_date="2026-01-10",
                call_type="embedding_memory",
                endpoint_kind="embeddings",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                prompt_tokens=900,
                total_tokens=900,
                cached_tokens=900,
                cache_miss_tokens=0,
                cache_hit_rate=1.0,
            )
        )

        summary = await db.get_usage_summary()
        totals = summary["totals"]
        assert totals["cache_reported_calls"] == 1
        assert totals["cache_reported_prompt_tokens"] == 500
        assert totals["cached_tokens"] == 0
        assert totals["cache_hit_rate"] == 0.0
        assert totals["cache_hit_rate"] is not None
        by_type = {item["call_type"]: item for item in summary["by_call_type"]}
        assert by_type["chat_dm"]["cache_reported_calls"] == 0
        assert by_type["chat_dm"]["cache_hit_rate"] is None
        assert by_type["embedding_memory"]["cache_reported_calls"] == 0
        assert by_type["embedding_memory"]["cache_hit_rate"] is None

        # Only chat rows actually reporting cache fields count towards the rate.
        group_only = await db.get_usage_summary(room_id=GROUP_ROOM)
        assert group_only["totals"]["cache_reported_calls"] == 1
        assert group_only["totals"]["cache_reported_prompt_tokens"] == 500
        assert group_only["totals"]["cache_hit_rate"] == 0.0
    finally:
        await db.close()

    # A dataset where the provider never reported cache fields yields None.
    db2 = Database(tmp_path / "usage_none.db")
    await db2.connect()
    try:
        await db2.record_llm_usage(
            _record(
                created_at=DAY1_MS,
                local_date="2026-01-10",
                call_type="chat_dm",
                endpoint_kind="chat",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                prompt_tokens=1000,
                completion_tokens=10,
                total_tokens=1010,
                cached_tokens=None,
                cache_hit_rate=None,
            )
        )
        await db2.record_llm_usage(
            _record(
                created_at=DAY1_MS + 1,
                local_date="2026-01-10",
                call_type="embedding_memory",
                endpoint_kind="embeddings",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                prompt_tokens=50,
                total_tokens=50,
                cached_tokens=50,
                cache_hit_rate=1.0,
            )
        )
        summary = await db2.get_usage_summary()
        assert summary["totals"]["cache_reported_calls"] == 0
        assert summary["totals"]["cache_reported_prompt_tokens"] == 0
        assert summary["totals"]["cache_hit_rate"] is None
    finally:
        await db2.close()


@pytest.mark.asyncio
async def test_usage_summary_since_ms_windows(tmp_path: Path) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        now_ms = int(time.time() * 1000)
        for offset_days, model in ((0.04, "model-1h"), (3, "model-3d"), (10, "model-10d")):
            await db.record_llm_usage(
                _record(
                    created_at=now_ms - int(offset_days * 86_400_000),
                    local_date=local_date_from_ms(now_ms - int(offset_days * 86_400_000)),
                    call_type="chat_dm",
                    endpoint_kind="chat",
                    request_model=model,
                    prompt_tokens=100,
                    completion_tokens=10,
                    total_tokens=110,
                )
            )

        last_24h = await db.get_usage_summary(since_ms=now_ms - 86_400_000)
        assert last_24h["totals"]["calls"] == 1
        assert last_24h["by_model"][0]["model"] == "model-1h"

        last_7d = await db.get_usage_summary(since_ms=now_ms - 7 * 86_400_000)
        assert last_7d["totals"]["calls"] == 2
        assert {item["model"] for item in last_7d["by_model"]} == {"model-1h", "model-3d"}

        all_time = await db.get_usage_summary(since_ms=None)
        assert all_time["totals"]["calls"] == 3
        assert {item["model"] for item in all_time["by_model"]} == {
            "model-1h",
            "model-3d",
            "model-10d",
        }
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_list_recent_usage_filters_and_parses_payloads(tmp_path: Path) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        await db.record_llm_usage(
            _record(
                created_at=DAY1_MS,
                local_date="2026-01-10",
                call_type="chat_dm",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                request_model="chat-a",
                response_model="chat-a-2026",
                prompt_breakdown=_BREAKDOWN_A,
                raw_usage={"prompt_tokens": 1000, "total_tokens": 1200},
                json_mode=True,
                success=False,
            )
        )
        await db.record_llm_usage(
            _record(
                created_at=DAY1_MS + 1000,
                local_date="2026-01-10",
                call_type="chat_group",
                account_id=KAI_ID,
                room_id=GROUP_ROOM,
                request_model="chat-b",
                prompt_breakdown=_BREAKDOWN_B,
                raw_usage={"prompt_tokens": 500},
            )
        )
        await db.record_llm_usage(
            _record(
                created_at=DAY1_MS + 2000,
                local_date="2026-01-10",
                call_type="embedding_memory",
                endpoint_kind="embeddings",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                request_model="embed-x",
                prompt_breakdown={"batch_size": 2},
                raw_usage={"prompt_tokens": 40},
            )
        )

        newest_first = await db.list_recent_llm_usage(limit=10)
        assert [row["call_type"] for row in newest_first] == [
            "embedding_memory",
            "chat_group",
            "chat_dm",
        ]
        assert newest_first[0]["prompt_breakdown"] == {"batch_size": 2}
        assert newest_first[0]["raw_usage"] == {"prompt_tokens": 40}

        limited = await db.list_recent_llm_usage(limit=2)
        assert [row["call_type"] for row in limited] == ["embedding_memory", "chat_group"]

        # limit is clamped to the 1..100 range.
        assert len(await db.list_recent_llm_usage(limit=0)) == 1
        assert len(await db.list_recent_llm_usage(limit=500)) == 3

        by_account = await db.list_recent_llm_usage(limit=10, account_id=LUNA_ID)
        assert {row["call_type"] for row in by_account} == {"embedding_memory", "chat_dm"}

        by_room = await db.list_recent_llm_usage(limit=10, room_id=GROUP_ROOM)
        assert [row["call_type"] for row in by_room] == ["chat_group"]

        by_type = await db.list_recent_llm_usage(limit=10, call_type="chat_dm")
        assert len(by_type) == 1
        row = by_type[0]
        assert row["success"] is False
        assert row["json_mode"] is True
        assert row["prompt_breakdown"] == _BREAKDOWN_A
        assert row["raw_usage"] == {"prompt_tokens": 1000, "total_tokens": 1200}
        assert row["account_id"] == LUNA_ID
        assert row["room_id"] == DM_ROOM
        assert row["response_model"] == "chat-a-2026"
        assert row["prompt_breakdown"]["sections"]["persona_core"] == 400
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_prune_usage_before_deletes_only_older_rows(tmp_path: Path) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        cutoff = DAY1_MS + 10_000
        await db.record_llm_usage(_record(created_at=DAY1_MS, local_date="2026-01-10"))
        await db.record_llm_usage(_record(created_at=cutoff, local_date="2026-01-10"))
        await db.record_llm_usage(_record(created_at=cutoff + 5000, local_date="2026-01-10"))

        deleted = await db.prune_llm_usage_before(cutoff)
        assert deleted == 1
        remaining = await db.list_recent_llm_usage(limit=10)
        assert [row["created_at"] for row in remaining] == [cutoff + 5000, cutoff]

        assert await db.prune_llm_usage_before(cutoff) == 0
        assert await db.prune_llm_usage_before(cutoff + 5000) == 1
        assert await _usage_count(db) == 1
    finally:
        await db.close()


# ===========================================================================
# Suite 5 - Control Room !usage / !inspect integration
# ===========================================================================


@asynccontextmanager
async def _offline_engine(tmp_path: Path) -> AsyncIterator[AimeeEngine]:
    engine = AimeeEngine(_make_settings(tmp_path))
    await engine.startup()
    try:
        yield engine
    finally:
        await engine.shutdown()


def _today_local_date() -> str:
    return local_date_from_ms(int(time.time() * 1000), "Asia/Shanghai")


async def _insert_today_chat_rows(db: Database, engine: AimeeEngine) -> None:
    day = _today_local_date()
    now_ms = int(time.time() * 1000)
    await db.record_llm_usage(
        _record(
            created_at=now_ms - 2000,
            local_date=day,
            call_type="chat_dm",
            endpoint_kind="chat",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            request_model="chat-a",
            response_model="chat-a-2026",
            prompt_tokens=1000,
            completion_tokens=200,
            total_tokens=1200,
            cached_tokens=400,
            cache_miss_tokens=600,
            cache_hit_rate=0.4,
            reasoning_tokens=50,
            visible_completion_tokens=150,
            elapsed_ms=120,
            tokens_per_sec=20.0,
            prompt_breakdown=_BREAKDOWN_A,
        )
    )
    await db.record_llm_usage(
        _record(
            created_at=now_ms - 1000,
            local_date=day,
            call_type="embedding_memory",
            endpoint_kind="embeddings",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            request_model="embed-x",
            prompt_tokens=600,
            total_tokens=600,
            elapsed_ms=80,
        )
    )
    # Out-of-window row for window filtering assertions.
    await db.record_llm_usage(
        _record(
            created_at=now_ms - 10 * 86_400_000,
            local_date=local_date_from_ms(now_ms - 10 * 86_400_000, engine.settings.timezone),
            call_type="chat_dm",
            endpoint_kind="chat",
            account_id=KAI_ID,
            room_id=GROUP_ROOM,
            request_model="chat-old",
            prompt_tokens=100,
            total_tokens=110,
        )
    )


@pytest.mark.asyncio
async def test_usage_today_global_empty_and_populated(tmp_path: Path) -> None:
    async with _offline_engine(tmp_path) as engine:
        handler = ControlRoomHandler()
        empty = await handler.handle("!usage", engine)
        assert empty.handled is True
        assert empty.reply_text is not None
        assert empty.reply_text.startswith("【用量统计 · 今日 (")
        assert "· 全局】" in empty.reply_text
        assert "暂无调用记录" in empty.reply_text

        await _insert_today_chat_rows(engine.db, engine)
        populated = await handler.handle("!usage", engine)
        text = populated.reply_text or ""
        assert "总调用：2 次（成功 2 / 失败 0）" in text
        assert "Token：总计 1,800 tok（入 1,600 / 出 200" in text
        assert "思考 50 / 常规 150" in text
        assert "聊天缓存命中率：40.0% (400/1,000，1次上报)" in text
        assert "平均耗时：" in text
        assert "平均 TPS：" in text

        assert "【按用途构成】" in text
        assert "• 私聊对话（chat_dm）：1 次｜1,200 tok (66.7%)｜缓存 40.0%" in text
        assert "• 向量·记忆检索（embedding_memory）：1 次｜600 tok (33.3%)" in text
        assert "【按模型构成】" in text
        assert "• chat-a-2026：" in text
        assert "• embed-x：" in text
        assert "【按角色构成】" in text
        assert "Luna (Test) (@test-luna:matrix.example.com)" in text
        assert "【主对话 Prompt 平均构成】" in text
        assert "样本 1 次｜平均 1,000 字（系统 700 + 历史 300）" in text
        assert "• 人设核心：400 字 (40.0%)" in text
        assert "• 格式规范：300 字 (30.0%)" in text
        assert "• L1历史：300 字 (30.0%)" in text


@pytest.mark.asyncio
async def test_usage_window_and_character_scope_arg_order(tmp_path: Path) -> None:
    async with _offline_engine(tmp_path) as engine:
        handler = ControlRoomHandler()
        now_ms = int(time.time() * 1000)
        day = _today_local_date()
        old_day = local_date_from_ms(now_ms - 3 * 86_400_000, engine.settings.timezone)
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 1000,
                local_date=day,
                call_type="chat_dm",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                request_model="chat-a",
                prompt_tokens=1000,
                completion_tokens=100,
                total_tokens=1100,
            )
        )
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 3 * 86_400_000,
                local_date=old_day,
                call_type="chat_dm",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                request_model="chat-a",
                prompt_tokens=500,
                completion_tokens=50,
                total_tokens=550,
            )
        )
        # Unrelated character must not leak into the scoped report.
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 500,
                local_date=day,
                call_type="chat_group",
                account_id=KAI_ID,
                room_id=GROUP_ROOM,
                request_model="chat-b",
                prompt_tokens=300,
                completion_tokens=30,
                total_tokens=330,
            )
        )

        forward = await handler.handle("!usage 7d @luna", engine)
        reverse = await handler.handle("!usage @luna 7d", engine)
        assert forward.reply_text is not None
        assert forward.reply_text == reverse.reply_text
        text = forward.reply_text
        assert text.startswith("【用量统计 · 近 7 天 · Luna (Test) (@test-luna:matrix.example.com)】")
        assert "总调用：2 次" in text
        assert "1,650 tok" in text
        assert "chat-b" not in text

        # 24h excludes the 3-day-old row.
        last_24h = await handler.handle("!usage 24h @luna", engine)
        assert last_24h.reply_text is not None
        assert "近 24 小时" in last_24h.reply_text
        assert "总调用：1 次" in last_24h.reply_text

        # Unknown character is reported, not silently aggregated.
        missing = await handler.handle("!usage @nobody", engine)
        assert missing.reply_text is not None
        assert "未找到角色" in missing.reply_text


@pytest.mark.asyncio
async def test_usage_room_scope_and_all_window(tmp_path: Path) -> None:
    async with _offline_engine(tmp_path) as engine:
        handler = ControlRoomHandler()
        now_ms = int(time.time() * 1000)
        day = _today_local_date()
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 1000,
                local_date=day,
                call_type="chat_group",
                account_id=LUNA_ID,
                room_id=GROUP_ROOM,
                request_model="chat-b",
                prompt_tokens=400,
                completion_tokens=40,
                total_tokens=440,
            )
        )
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 20 * 86_400_000,
                local_date=local_date_from_ms(now_ms - 20 * 86_400_000, engine.settings.timezone),
                call_type="chat_group",
                account_id=KAI_ID,
                room_id=GROUP_ROOM,
                request_model="chat-b",
                prompt_tokens=600,
                completion_tokens=60,
                total_tokens=660,
            )
        )
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 500,
                local_date=day,
                call_type="chat_dm",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                request_model="chat-a",
                prompt_tokens=100,
                completion_tokens=10,
                total_tokens=110,
            )
        )

        today_room = await handler.handle(f"!usage {GROUP_ROOM}", engine)
        assert today_room.reply_text is not None
        assert today_room.reply_text.startswith("【用量统计 · 今日 (")
        assert f"· 房间 {GROUP_ROOM}】" in today_room.reply_text
        assert "总调用：1 次" in today_room.reply_text
        assert "440 tok" in today_room.reply_text

        all_room = await handler.handle(f"!usage all {GROUP_ROOM}", engine)
        assert all_room.reply_text is not None
        assert f"· 房间 {GROUP_ROOM}】" in all_room.reply_text
        assert "全部历史" in all_room.reply_text
        assert "总调用：2 次" in all_room.reply_text
        assert "1,100 tok" in all_room.reply_text


@pytest.mark.asyncio
async def test_usage_recent_digest_truncation_and_redaction(tmp_path: Path) -> None:
    async with _offline_engine(tmp_path) as engine:
        handler = ControlRoomHandler()
        now_ms = int(time.time() * 1000)
        day = _today_local_date()

        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 6000,
                local_date=day,
                call_type="chat_dm",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                request_model="chat-a",
                response_model="chat-a-2026",
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                cached_tokens=None,
                cache_hit_rate=None,
                reasoning_tokens=50,
                visible_completion_tokens=150,
                finish_reason="length",
                elapsed_ms=120,
                tokens_per_sec=20.0,
                prompt_breakdown=_BREAKDOWN_A,
            )
        )
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 5000,
                local_date=day,
                call_type="chat_group",
                account_id=KAI_ID,
                room_id=GROUP_ROOM,
                request_model="chat-b",
                prompt_tokens=500,
                completion_tokens=10,
                total_tokens=510,
                cached_tokens=0,
                cache_hit_rate=0.0,
                finish_reason="length",
                elapsed_ms=90,
                prompt_breakdown=_BREAKDOWN_B,
            )
        )
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 4000,
                local_date=day,
                call_type="chat_group",
                account_id=LUNA_ID,
                room_id=GROUP_ROOM,
                request_model="chat-b",
                prompt_tokens=300,
                completion_tokens=50,
                total_tokens=350,
                cached_tokens=None,
                success=False,
                http_status=500,
                error_type="HTTPStatusError",
                error_message=(
                    f"500 upstream error api_key={API_KEY} Bearer {API_KEY} "
                    f"for provider {API_KEY}"
                ),
                elapsed_ms=110,
            )
        )
        await engine.db.record_llm_usage(
            _record(
                created_at=now_ms - 3000,
                local_date=day,
                call_type="embedding_memory",
                endpoint_kind="embeddings",
                account_id=LUNA_ID,
                room_id=DM_ROOM,
                request_model="embed-x",
                prompt_tokens=40,
                total_tokens=40,
                cached_tokens=None,
                elapsed_ms=30,
                prompt_breakdown={"batch_size": 2, "total_chars": 12},
            )
        )

        recent = await handler.handle("!usage recent 3", engine)
        text = recent.reply_text or ""
        assert text.startswith("【最近调用明细 · 全局】共 3 条")
        assert "1) " in text
        # Newest first: embedding, failed chat_group, then cached-zero chat_group.
        assert text.index("向量·记忆检索") < text.index("群聊对话")
        assert "未返回" in text  # unreported cache fields
        assert "0(0.0%)" in text  # explicit zero cache
        assert "⚠️截断" in text
        assert "Prompt 500 字：" in text
        assert "人设核心" in text
        assert "群聊规则" in text
        assert "L1历史" in text
        assert "HTTP 500" in text
        assert "HTTPStatusError" in text
        assert API_KEY not in text
        assert "sk-***" in text
        assert text.count("Prompt ") >= 1
        # Embedding rows carry no chat prompt-composition digest.
        embedding_block = text.split("1) ", 1)[1].split("2) ", 1)[0]
        assert "Prompt " not in embedding_block

        scoped = await handler.handle("!usage recent @luna 2", engine)
        scoped_text = scoped.reply_text or ""
        assert scoped_text.startswith(
            "【最近调用明细 · Luna (Test) (@test-luna:matrix.example.com)】共 2 条"
        )
        assert "1) " in scoped_text and "2) " in scoped_text and "3) " not in scoped_text

        empty = await handler.handle("!usage recent @nobody", engine)
        assert empty.reply_text is not None
        assert "未找到角色" in empty.reply_text

        # recent N is capped at 20 rows even when the caller asks for more.
        for index in range(22):
            await engine.db.record_llm_usage(
                _record(
                    created_at=now_ms - 2000 + index,
                    local_date=day,
                    call_type="chat_group",
                    account_id=KAI_ID,
                    room_id=GROUP_ROOM,
                    request_model="chat-b",
                    prompt_tokens=10,
                    total_tokens=10,
                )
            )
        capped = await handler.handle("!usage recent @kai 99", engine)
        assert capped.reply_text is not None
        assert "共 20 条" in capped.reply_text


@pytest.mark.asyncio
async def test_usage_invalid_arguments_return_help(tmp_path: Path) -> None:
    async with _offline_engine(tmp_path) as engine:
        handler = ControlRoomHandler()
        invalid_commands = [
            "!usage 7d 30d",
            "!usage today 7d",
            "!usage recent 0",
            "!usage recent -3",
            "!usage recent 1 2",
            "!usage recent today",
            "!usage recent 5 7d",
            "!usage recent recent",
            "!usage /bad",
        ]
        for command in invalid_commands:
            result = await handler.handle(command, engine)
            assert result.handled is True, command
            assert result.reply_text is not None, command
            assert result.reply_text.startswith("Usage: !usage"), command
            assert "recent" in result.reply_text, command


@pytest.mark.asyncio
async def test_inspect_overview_and_character_include_today_usage(tmp_path: Path) -> None:
    async with _offline_engine(tmp_path) as engine:
        handler = ControlRoomHandler()

        overview = await handler.handle("!inspect", engine)
        overview_text = overview.reply_text or ""
        assert "AIMee 引擎状态：" in overview_text
        assert "已加载角色（2）：" in overview_text
        assert "今日用量：暂无调用" in overview_text

        await _insert_today_chat_rows(engine.db, engine)

        overview2 = await handler.handle("!inspect", engine)
        overview2_text = overview2.reply_text or ""
        assert (
            "今日用量：2 次调用 | 总计 1,800 tok（入 1,600 / 出 200）| 缓存命中：40.0%"
            in overview2_text
        )

        target = await handler.handle("!inspect @luna", engine)
        target_text = target.reply_text or ""
        assert "【角色面板】" in target_text
        assert (
            "【今日用量】2 次调用 | 总计 1,800 tok（入 1,600 / 出 200）| 缓存命中：40.0%"
            in target_text
        )

        # Character with no cache-reporting calls shows 未返回, not a fake 0%.
        await engine.db.record_llm_usage(
            _record(
                created_at=int(time.time() * 1000),
                local_date=_today_local_date(),
                call_type="chat_dm",
                account_id=KAI_ID,
                room_id=GROUP_ROOM,
                request_model="chat-b",
                prompt_tokens=100,
                completion_tokens=10,
                total_tokens=110,
                cached_tokens=None,
            )
        )
        kai = await handler.handle("!inspect @kai", engine)
        kai_text = kai.reply_text or ""
        assert "缓存命中：未返回" in kai_text


# ===========================================================================
# Suite 6 - full-chain usage_context attribution across engine flows
# ===========================================================================


class _EngineServer:
    """Mock OpenAI-compatible server for full engine flows (chat + embeddings)."""

    def __init__(
        self,
        *,
        reply: str = "刚收工||晚上见",
        stage1: dict[str, Any] | None = None,
        stage2: dict[str, Any] | None = None,
        reflection: dict[str, Any] | None = None,
        summary: dict[str, Any] | None = None,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self.reply = reply
        self.stage1 = stage1 or {
            "decision": "reply",
            "primary_account": LUNA_ID,
            "reaction_emoji": None,
            "reply_to_msg_index": None,
            "reason": "stage1",
        }
        self.stage2 = stage2 or {
            "decision": "reply",
            "primary_account": KAI_ID,
            "reaction_emoji": None,
            "reply_to_msg_index": None,
            "reason": "stage2",
        }
        self.reflection = reflection or {
            "mood": "平静",
            "location": None,
            "activity": None,
            "energy_delta": 0,
            "affinity_delta": 0,
            "trust_delta": 0,
            "dynamic_tag": None,
            "private_notes": None,
            "new_promise": None,
            "reason": "no change",
        }
        self.summary = summary or {
            "episode_summary": "两人聊了会烧烤。",
            "importance": 5,
            "user_facts": [],
            "promises": [],
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/embeddings"):
            texts = [str(item) for item in body.get("input") or []]
            return httpx.Response(200, json=_embedding_body(texts))
        messages = body.get("messages") or []
        system = next(
            (str(m.get("content") or "") for m in messages if m.get("role") == "system"),
            "",
        )
        if (body.get("response_format") or {}).get("type") == "json_object":
            if "状态分析器" in system:
                payload: dict[str, Any] = self.reflection
            elif "第一阶段导演仲裁器" in system:
                payload = self.stage1
            elif "第二阶段接力仲裁器" in system:
                payload = self.stage2
            elif "长期记忆压缩器" in system:
                payload = self.summary
            else:
                payload = {}
            return httpx.Response(
                200,
                json=_chat_completion_body(
                    json.dumps(payload, ensure_ascii=False),
                    model="json-model",
                ),
            )
        return httpx.Response(
            200,
            json=_chat_completion_body(self.reply, model="chat-model-2026"),
        )


class _FakeIpc:
    def __init__(self) -> None:
        self.commands: list[OutboundCommand] = []
        self._counter = 0

    @property
    def is_connected(self) -> bool:
        return True

    async def send_command(
        self,
        cmd: OutboundCommand,
        *,
        wait_ack: bool = False,
        timeout: float = 15.0,
    ) -> CmdAckEvent | None:
        _ = timeout
        self.commands.append(cmd)
        if not wait_ack:
            return None
        self._counter += 1
        event_id = (
            f"$sent_{self._counter}"
            if cmd.action in {"room.send_text", "room.send_reaction"}
            else None
        )
        return CmdAckEvent(cmd_id=cmd.cmd_id, action=cmd.action, ok=True, event_id=event_id)

    def stop(self) -> None:
        return None


def _fast_actuation(ipc: _FakeIpc) -> ActuationPipeline:
    return ActuationPipeline(
        ipc,  # type: ignore[arg-type]
        read_delay_range=(0.0, 0.0),
        ms_per_char=0,
        min_typing_ms=0,
        bubble_gap_range=(0.0, 0.0),
    )


@asynccontextmanager
async def _online_engine(
    tmp_path: Path,
    server: _EngineServer,
) -> AsyncIterator[tuple[AimeeEngine, _FakeIpc]]:
    engine = AimeeEngine(_online_engine_settings(tmp_path))
    fake_ipc = _FakeIpc()
    engine.ipc = fake_ipc  # type: ignore[assignment]
    _install_llm_transport(engine.llm, server)
    assert engine.embedder._remote is not None
    _install_embedding_transport(engine.embedder._remote, server)
    await engine.startup()
    engine.actuation = _fast_actuation(fake_ipc)
    try:
        yield engine, fake_ipc
    finally:
        await engine.shutdown()


def _dm_event(
    event_id: str = "$dm_1",
    body: str = "晚上一起去吃烧烤吗？",
) -> RoomMessageEvent:
    return RoomMessageEvent.model_validate(
        {
            "type": "room.message",
            "event_id": event_id,
            "room_id": DM_ROOM,
            "is_direct": True,
            "visible_to": [LUNA_ID],
            "sender": {"user_id": HUMAN_ID, "display_name": "阿明"},
            "mentions": [],
            "reply_to_event_id": None,
            "msg_type": "text",
            "body": body,
            "media_local_path": None,
            "timestamp_ms": 1764918000000,
        }
    )


def _group_event(
    event_id: str = "$grp_1",
    body: str = "晚上一起去吃烧烤吗？",
    *,
    mentions: list[str] | None = None,
) -> RoomMessageEvent:
    return RoomMessageEvent.model_validate(
        {
            "type": "room.message",
            "event_id": event_id,
            "room_id": GROUP_ROOM,
            "is_direct": False,
            "visible_to": [LUNA_ID, KAI_ID],
            "sender": {"user_id": HUMAN_ID, "display_name": "阿明"},
            "mentions": mentions or [],
            "reply_to_event_id": None,
            "msg_type": "text",
            "body": body,
            "media_local_path": None,
            "timestamp_ms": 1764918000000,
        }
    )


@pytest.mark.asyncio
async def test_dm_reply_usage_context_attribution(tmp_path: Path) -> None:
    server = _EngineServer()
    async with _online_engine(tmp_path, server) as (engine, fake_ipc):
        assert engine.db.vec_enabled is True
        await engine.on_room_message(_dm_event())
        await engine.state_machine.drain()

        rows = await _all_usage_rows(engine.db)
        chat = _single_row(rows, "chat_dm")
        assert chat["endpoint_kind"] == "chat"
        assert chat["account_id"] == LUNA_ID
        assert chat["room_id"] == DM_ROOM
        assert chat["event_id"] == "$dm_1"
        assert chat["request_model"] == "chat-model"
        assert chat["response_model"] == "chat-model-2026"
        assert chat["prompt_tokens"] == 1000
        assert chat["cached_tokens"] == 400
        assert chat["success"] is True

        lorebook = _single_row(rows, "embedding_lorebook", room_id=DM_ROOM)
        assert lorebook["endpoint_kind"] == "embeddings"
        assert lorebook["account_id"] == LUNA_ID
        assert lorebook["room_id"] == DM_ROOM
        assert lorebook["event_id"] == "$dm_1"
        assert lorebook["request_model"] == "embed-model"

        memory = _single_row(rows, "embedding_memory")
        assert memory["endpoint_kind"] == "embeddings"
        assert memory["account_id"] == LUNA_ID
        assert memory["room_id"] == DM_ROOM
        assert memory["event_id"] == "$dm_1"

        reflection = _single_row(rows, "state_reflection")
        assert reflection["account_id"] == LUNA_ID
        assert reflection["room_id"] == DM_ROOM
        assert reflection["event_id"] == ""

        # The reply actually got persisted through the fake gateway.
        assert any(command.action == "room.send_text" for command in fake_ipc.commands)
        sent = [c for c in fake_ipc.commands if c.action == "room.send_text"]
        assert len(sent) == 2


@pytest.mark.asyncio
async def test_group_reply_and_followup_usage_context_attribution(tmp_path: Path) -> None:
    server = _EngineServer()
    async with _online_engine(tmp_path, server) as (engine, fake_ipc):
        await engine.on_room_message(_group_event())
        await engine.state_machine.drain()

        rows = await _all_usage_rows(engine.db)
        stage1 = _single_row(rows, "arbiter_stage1")
        assert stage1["endpoint_kind"] == "chat"
        assert stage1["account_id"] == ""
        assert stage1["room_id"] == GROUP_ROOM
        assert stage1["event_id"] == "$grp_1"

        chat_group = _single_row(rows, "chat_group")
        assert chat_group["account_id"] == LUNA_ID
        assert chat_group["room_id"] == GROUP_ROOM
        assert chat_group["event_id"] == "$grp_1"
        assert chat_group["prompt_breakdown"]["sections"]["group_rules"] > 0

        primary_event_id = "$sent_2"  # second bubble sent by Luna
        stage2 = _single_row(rows, "arbiter_stage2")
        assert stage2["account_id"] == ""
        assert stage2["room_id"] == GROUP_ROOM
        assert stage2["event_id"] == primary_event_id

        chat_followup = _single_row(rows, "chat_followup")
        assert chat_followup["account_id"] == KAI_ID
        assert chat_followup["room_id"] == GROUP_ROOM
        assert chat_followup["event_id"] == primary_event_id

        sent = [c for c in fake_ipc.commands if c.action == "room.send_text"]
        assert len(sent) == 4  # 2 bubbles x (primary + followup)


@pytest.mark.asyncio
async def test_proactive_promise_and_idle_usage_context_attribution(tmp_path: Path) -> None:
    server = _EngineServer()
    async with _online_engine(tmp_path, server) as (engine, _fake_ipc):
        await engine.db.ensure_room(DM_ROOM, is_direct=True)
        due_at = int(time.time() * 1000) + 60_000
        promise_id = await engine.db.insert_memory(
            account_id=LUNA_ID,
            scope="shared",
            source_room_id=GROUP_ROOM,
            mem_type="promise",
            content="明晚八点一起吃烧烤",
            importance=8,
            due_at=due_at,
            target_user_id=HUMAN_ID,
        )
        promises = await engine.db.get_active_promises(LUNA_ID, limit=20)
        promise = next(item for item in promises if int(item["id"]) == promise_id)

        today = _today_local_date()
        promise_trigger = ProactiveTrigger(
            kind="promise_due",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            target_user_id=HUMAN_ID,
            local_date=today,
            memory=promise,
        )
        assert await engine.execute_proactive_trigger(promise_trigger) is True

        rows = await _all_usage_rows(engine.db)
        promise_row = _single_row(rows, "proactive_promise")
        assert promise_row["endpoint_kind"] == "chat"
        assert promise_row["account_id"] == LUNA_ID
        assert promise_row["room_id"] == DM_ROOM
        assert promise_row["event_id"] == ""
        assert promise_row["prompt_breakdown"]["sections"]["proactive_directive"] > 0

        idle_trigger = ProactiveTrigger(
            kind="idle_bubble",
            account_id=LUNA_ID,
            room_id=DM_ROOM,
            target_user_id=HUMAN_ID,
            local_date=today,
            memory=None,
        )
        assert await engine.execute_proactive_trigger(idle_trigger) is True

        rows = await _all_usage_rows(engine.db)
        idle_row = _single_row(rows, "proactive_idle")
        assert idle_row["account_id"] == LUNA_ID
        assert idle_row["room_id"] == DM_ROOM
        assert idle_row["event_id"] == ""
        assert idle_row["prompt_breakdown"]["sections"]["proactive_directive"] > 0

        # Both proactive turns also recalled memories/lore with the same attribution.
        embedding_memory_rows = [r for r in rows if r["call_type"] == "embedding_memory"]
        assert len(embedding_memory_rows) == 2
        assert all(r["account_id"] == LUNA_ID for r in embedding_memory_rows)
        assert all(r["room_id"] == DM_ROOM for r in embedding_memory_rows)
        lorebook_rows = [
            r for r in rows if r["call_type"] == "embedding_lorebook" and r["room_id"] == DM_ROOM
        ]
        assert len(lorebook_rows) == 2
        assert all(r["room_id"] == DM_ROOM for r in lorebook_rows)


@pytest.mark.asyncio
async def test_arbiter_stage_context_attribution(tmp_path: Path) -> None:
    server = _EngineServer()
    async with _online_engine(tmp_path, server) as (engine, _fake_ipc):
        candidates = [
            CandidateBrief(
                account_id=LUNA_ID,
                display_name="Luna (Test)",
                personality_summary="嘴硬心软",
                mood="平静",
                activity="赶稿",
                energy=70,
            ),
            CandidateBrief(
                account_id=KAI_ID,
                display_name="Kai (Test)",
                personality_summary="随和爱捧哏",
                mood="神清气爽",
                activity="看群消息",
                energy=90,
            ),
        ]
        recent_messages = [
            {
                "event_id": "$m1",
                "sender_id": HUMAN_ID,
                "sender_name": "阿明",
                "sender_type": "human",
                "content": "晚上去吃烧烤吗？",
            }
        ]
        decision = await engine.arbiter.arbitrate(
            room_id=GROUP_ROOM,
            is_direct=False,
            mentions=[],
            recent_messages=recent_messages,
            candidates=candidates,
            trigger_event_id="$arb_trigger",
            trigger_body="晚上去吃烧烤吗？",
        )
        assert decision.decision == "reply"
        assert decision.primary_account == LUNA_ID

        followup = await engine.arbiter.arbitrate_followup(
            room_id=GROUP_ROOM,
            primary_speaker_name="Luna (Test)",
            recent_messages=recent_messages
            + [
                {
                    "event_id": "$primary_bubble",
                    "sender_id": LUNA_ID,
                    "sender_name": "Luna (Test)",
                    "sender_type": "ai",
                    "content": "晚上见",
                }
            ],
            candidates=[candidates[1]],
            default_target_event_id="$primary_bubble",
        )
        assert followup.decision == "reply"
        assert followup.primary_account == KAI_ID

        rows = await _all_usage_rows(engine.db)
        stage1 = _single_row(rows, "arbiter_stage1")
        assert stage1["room_id"] == GROUP_ROOM
        assert stage1["event_id"] == "$arb_trigger"
        assert stage1["account_id"] == ""
        assert stage1["json_mode"] is True
        stage2 = _single_row(rows, "arbiter_stage2")
        assert stage2["room_id"] == GROUP_ROOM
        assert stage2["event_id"] == "$primary_bubble"
        assert stage2["account_id"] == ""


@pytest.mark.asyncio
async def test_state_reflection_and_promise_embedding_attribution(tmp_path: Path) -> None:
    promise_due = (datetime.now(SHANGHAI) + timedelta(days=1)).replace(
        hour=20, minute=0, second=0, microsecond=0
    )
    server = _EngineServer(
        reflection={
            "mood": "开心",
            "location": None,
            "activity": None,
            "energy_delta": 0,
            "affinity_delta": 1,
            "trust_delta": 1,
            "dynamic_tag": None,
            "private_notes": None,
            "new_promise": {
                "content": "明晚八点一起吃烧烤",
                "due_at_iso": promise_due.isoformat(),
                "importance": 8,
            },
            "reason": "captured promise",
        }
    )
    async with _online_engine(tmp_path, server) as (engine, _fake_ipc):
        luna = engine.characters[LUNA_ID]
        updated = await engine.state_machine.run_reflection_once(
            character=luna,
            room_id=DM_ROOM,
            speaker_id=HUMAN_ID,
            speaker_name="阿明",
            recent_messages=[
                {
                    "event_id": "$h1",
                    "sender_id": HUMAN_ID,
                    "sender_name": "阿明",
                    "sender_type": "human",
                    "content": "明晚八点吃烧烤？",
                }
            ],
            reply_text="好，八点见",
        )
        assert updated is True

        rows = await _all_usage_rows(engine.db)
        reflection = _single_row(rows, "state_reflection")
        assert reflection["account_id"] == LUNA_ID
        assert reflection["room_id"] == DM_ROOM
        assert reflection["event_id"] == ""
        assert reflection["json_mode"] is True

        promise_embedding = _single_row(rows, "embedding_memory")
        assert promise_embedding["endpoint_kind"] == "embeddings"
        assert promise_embedding["account_id"] == LUNA_ID
        assert promise_embedding["room_id"] == DM_ROOM
        assert promise_embedding["event_id"] == ""

        # The fast-track promise itself was persisted with an embedding.
        promises = await engine.db.get_active_promises(LUNA_ID, limit=5)
        assert any("烧烤" in row["content"] for row in promises)


@pytest.mark.asyncio
async def test_idle_summary_usage_context_attribution(tmp_path: Path) -> None:
    server = _EngineServer(
        summary={
            "episode_summary": "两人聊了会烧烤并约好明晚见面。",
            "importance": 6,
            "user_facts": [{"content": "阿明不吃香菜", "importance": 7}],
            "promises": [
                {
                    "content": "明晚八点一起吃烧烤",
                    "due_at_iso": (datetime.now(SHANGHAI) + timedelta(days=1)).isoformat(),
                    "target_user_name": "阿明",
                    "involved_characters": ["Luna (Test)"],
                    "importance": 8,
                }
            ],
        }
    )
    async with _online_engine(tmp_path, server) as (engine, _fake_ipc):
        await engine.db.ensure_room(GROUP_ROOM, is_direct=False)
        now_ms = int(time.time() * 1000)
        await engine.db.upsert_room_participants(
            GROUP_ROOM,
            [(LUNA_ID, "ai"), (HUMAN_ID, "human")],
            seen_at_ms=now_ms,
        )
        await engine.db.record_message(
            event_id="$m1",
            room_id=GROUP_ROOM,
            sender_id=HUMAN_ID,
            sender_name="阿明",
            sender_type="human",
            content="晚上去吃烧烤吗？",
            reply_to_id=None,
            created_at=now_ms - 60_000,
        )
        await engine.db.record_message(
            event_id="$m2",
            room_id=GROUP_ROOM,
            sender_id=LUNA_ID,
            sender_name="Luna (Test)",
            sender_type="ai",
            content="行，明晚八点。",
            reply_to_id=None,
            created_at=now_ms - 30_000,
        )
        room = await engine.db.get_room(GROUP_ROOM)
        assert room is not None

        written = await engine.summarizer.summarize_room(room, now_ms=now_ms)
        assert written > 0

        rows = await _all_usage_rows(engine.db)
        summary_row = _single_row(rows, "idle_summary")
        assert summary_row["room_id"] == GROUP_ROOM
        assert summary_row["account_id"] == ""
        assert summary_row["event_id"] == ""
        assert summary_row["json_mode"] is True
        assert summary_row["max_tokens"] == 2400

        embedding_row = _single_row(rows, "embedding_memory")
        assert embedding_row["endpoint_kind"] == "embeddings"
        assert embedding_row["room_id"] == GROUP_ROOM
        assert embedding_row["account_id"] == ""
        assert embedding_row["event_id"] == ""
        assert embedding_row["input_messages_count"] >= 2

        memories = await engine.db.list_memories(LUNA_ID, limit=10)
        assert any("烧烤" in str(row["content"]) for row in memories)


class _NoopSummarizer:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def scan_and_summarize_once(
        self,
        now_ms: int | None = None,
        *,
        force_room_id: str | None = None,
    ) -> int:
        _ = now_ms
        _ = force_room_id
        return 0


@pytest.mark.asyncio
async def test_wake_gate_daily_retention_prune_runs_once_per_local_date(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "usage.db")
    await db.connect()
    try:
        now = datetime(2026, 1, 10, 4, 0, tzinfo=UTC)  # 12:00 Asia/Shanghai
        now_ms = int(now.timestamp() * 1000)
        await db.record_llm_usage(
            _record(
                created_at=now_ms - 40 * 86_400_000,
                local_date="2025-12-01",
                prompt_tokens=100,
                total_tokens=100,
            )
        )
        await db.record_llm_usage(
            _record(
                created_at=now_ms - 86_400_000,
                local_date="2026-01-09",
                prompt_tokens=200,
                total_tokens=200,
            )
        )

        prune_calls: list[int] = []
        original_prune = db.prune_llm_usage_before

        async def _spy(cutoff_ms: int) -> int:
            prune_calls.append(int(cutoff_ms))
            return await original_prune(cutoff_ms)

        db.prune_llm_usage_before = _spy  # type: ignore[method-assign]

        loop = WakeGateLoop(
            {},
            _NoopSummarizer(db),  # type: ignore[arg-type]
            db=db,
            usage_retention_days=30,
            default_timezone="Asia/Shanghai",
        )
        await loop.run_once(now=now)
        assert len(prune_calls) == 1
        assert prune_calls[0] == now_ms - 30 * 86_400_000
        assert await _usage_count(db) == 1  # only the 40-day-old row was pruned

        # A second tick on the same local date must not prune again.
        await loop.run_once(now=now + timedelta(hours=2))
        assert len(prune_calls) == 1

        # The next local date prunes once more.
        after_midnight = datetime(2026, 1, 10, 20, 0, tzinfo=UTC)  # 2026-01-11 04:00 +08
        await loop.run_once(now=after_midnight)
        assert len(prune_calls) == 2

        # retention disabled -> the wake gate never prunes.
        disabled_loop = WakeGateLoop(
            {},
            _NoopSummarizer(db),  # type: ignore[arg-type]
            db=db,
            usage_retention_days=0,
            default_timezone="Asia/Shanghai",
        )
        await disabled_loop.run_once(now=datetime(2026, 1, 20, tzinfo=UTC))
        assert len(prune_calls) == 2
    finally:
        await db.close()
