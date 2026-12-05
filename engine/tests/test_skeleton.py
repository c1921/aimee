from __future__ import annotations

import sys
from pathlib import Path

import pytest

from aimee.actuation.pipeline import ActuationPipeline, split_bubbles
from aimee.config import Settings
from aimee.director.ooc import parse_ooc
from aimee.director.turn_guard import TurnGuard
from aimee.llm.client import build_chat_messages
from aimee.main import AimeeEngine
from aimee.memory.db import Database
from aimee.memory.lorebook import match_lorebook_entries
from aimee.persona.loader import PersonaLoader
from aimee.protocol import CmdAckEvent, OutboundCommand, PoolWakeCmd, RoomMessageEvent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from provision_accounts import generate_badge_png


def test_python_version_is_314() -> None:
    assert sys.version_info[:2] == (3, 14)


def test_persona_loader_reads_test_characters_and_lorebook() -> None:
    chars_dir = Path(__file__).resolve().parents[2] / "characters"
    loader = PersonaLoader(chars_dir)
    chars = loader.load_all_characters()
    assert "@test-luna:matrix.example.com" in chars
    assert "@test-kai:matrix.example.com" in chars

    luna = chars["@test-luna:matrix.example.com"]
    assert luna.display_name == "Luna (Test)"
    assert luna.pool_policy == "pinned"
    assert luna.schedule is not None
    assert len(luna.schedule.slots) == 4

    lore = loader.load_world_lorebook()
    assert len(lore) == 2


def test_badge_png_generator_produces_valid_png() -> None:
    png_bytes = generate_badge_png("aimee-admin")
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"IEND" in png_bytes


def test_turn_guard_and_ooc_and_bubbles() -> None:
    guard = TurnGuard(max_consecutive_ai_turns=2)
    assert guard.can_ai_respond(is_muted=False, consecutive_ai_turns=0).allowed
    assert guard.can_ai_respond(is_muted=False, consecutive_ai_turns=1).allowed
    assert not guard.can_ai_respond(is_muted=False, consecutive_ai_turns=2).allowed
    assert not guard.can_ai_respond(is_muted=True, consecutive_ai_turns=0).allowed
    assert guard.next_count_on_human() == 0

    ooc = parse_ooc("((场景切换到便利店门口))")
    assert ooc.is_ooc
    assert ooc.instruction == "场景切换到便利店门口"
    assert not parse_ooc("晚上去吃烧烤吗？").is_ooc

    assert split_bubbles("几点？||别去上次那家||太咸了") == ["几点？", "别去上次那家", "太咸了"]


def test_ipc_protocol_roundtrip() -> None:
    msg = RoomMessageEvent.model_validate(
        {
            "type": "room.message",
            "event_id": "$abc123",
            "room_id": "!xyz:matrix.example.com",
            "is_direct": False,
            "visible_to": ["@test-luna:matrix.example.com"],
            "sender": {"user_id": "@you:matrix.example.com", "display_name": "阿明"},
            "mentions": ["@test-luna:matrix.example.com"],
            "reply_to_event_id": "$prev_999",
            "msg_type": "text",
            "body": "晚上去吃烧烤吗？",
            "media_local_path": None,
            "timestamp_ms": 1764918000000,
        }
    )
    assert msg.sender.display_name == "阿明"
    cmd = PoolWakeCmd(account_id="@test-luna:matrix.example.com")
    assert cmd.action == "pool.wake"
    assert cmd.cmd_id.startswith("cmd_")


@pytest.mark.asyncio
async def test_sqlite_schema_fts_and_lorebook(tmp_path: Path) -> None:
    db = Database(tmp_path / "aimee_test.db")
    await db.connect()
    try:
        chars_dir = Path(__file__).resolve().parents[2] / "characters"
        loader = PersonaLoader(chars_dir)
        for c in loader.load_all_characters().values():
            await db.upsert_character(c)
        await db.sync_lorebook(loader.load_world_lorebook())

        hits = await match_lorebook_entries(db, "晚上去吃烧烤吗？")
        assert len(hits) == 1
        assert hits[0]["title"] == "阿豪烧烤摊"

        await db.conn.execute(
            """
            INSERT INTO memories (account_id, scope, source_room_id, mem_type, content, importance, created_at)
            VALUES ('@test-luna:matrix.example.com', 'shared', '!r:d', 'user_fact', '阿明不吃香菜', 8, 1764918000000)
            """
        )
        await db.conn.commit()
        mem_hits = await db.search_memories_fts("@test-luna:matrix.example.com", "香菜")
        assert len(mem_hits) == 1
        assert mem_hits[0]["content"] == "阿明不吃香菜"
        mem_hits_trigram = await db.search_memories_fts("@test-luna:matrix.example.com", "吃香菜")
        assert len(mem_hits_trigram) == 1
    finally:
        await db.close()


def test_split_bubbles_merges_tail_beyond_max() -> None:
    assert split_bubbles("a||b||c||d||e||f", max_bubbles=4) == ["a", "b", "c", "d e f"]


def test_build_chat_messages_injects_persona_state_and_history() -> None:
    chars_dir = Path(__file__).resolve().parents[2] / "characters"
    luna = PersonaLoader(chars_dir).load_all_characters()["@test-luna:matrix.example.com"]
    msgs = build_chat_messages(
        character=luna,
        state={"mood": "有点困", "location": "书桌前", "activity": "赶稿"},
        recent_messages=[
            {
                "sender_id": "@you:matrix.example.com",
                "sender_name": "阿明",
                "sender_type": "human",
                "content": "晚上去吃烧烤吗？",
            },
            {
                "sender_id": "@test-luna:matrix.example.com",
                "sender_name": "Luna (Test)",
                "sender_type": "ai",
                "content": "几点？",
            },
        ],
        lore_hits=[{"title": "阿豪烧烤摊", "content": "城南老街巷口"}],
    )
    assert msgs[0]["role"] == "system"
    assert "Luna (Test)" in msgs[0]["content"]
    assert "阿豪烧烤摊" in msgs[0]["content"]
    assert "||" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "阿明: 晚上去吃烧烤吗？"}
    assert msgs[2] == {"role": "assistant", "content": "几点？"}


class _FakeIpc:
    def __init__(self) -> None:
        self.sent: list[OutboundCommand] = []
        self._counter = 0

    def stop(self) -> None:
        return None

    async def send_command(
        self,
        cmd: OutboundCommand,
        wait_ack: bool = False,
        timeout: float = 10.0,
    ) -> CmdAckEvent | None:
        _ = timeout
        self.sent.append(cmd)
        if not wait_ack:
            return None
        self._counter += 1
        return CmdAckEvent(
            cmd_id=cmd.cmd_id,
            action=cmd.action,
            ok=True,
            event_id=f"$sent_{self._counter}",
        )


@pytest.mark.asyncio
async def test_actuation_pipeline_order_and_typing_cap() -> None:
    fake_ipc = _FakeIpc()
    pipeline = ActuationPipeline(
        fake_ipc,  # type: ignore[arg-type]
        read_delay_range=(0.0, 0.0),
        ms_per_char=70,
        min_typing_ms=0,
        max_typing_ms=8000,
        bubble_gap_range=(0.0, 0.0),
    )
    assert pipeline.compute_typing_ms("x" * 500) == 8000

    # Override sleep-free typing for fast test
    pipeline.ms_per_char = 0
    sent = await pipeline.send_humanized_reply(
        account_id="@test-luna:matrix.example.com",
        room_id="!dm:matrix.example.com",
        trigger_event_id="$in_1",
        raw_reply="刚收工||怎么突然想吃烧烤？||别去上次那家",
    )
    assert len(sent) == 3
    actions = [c.action for c in fake_ipc.sent]
    assert actions == [
        "room.read",
        "room.typing",
        "room.send_text",
        "room.typing",
        "room.send_text",
        "room.typing",
        "room.send_text",
        "room.typing",
    ]
    assert fake_ipc.sent[-1].typing is False  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_engine_dm_reply_persists_ai_bubbles_to_sqlite(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        AIMEE_HOMESERVER_URL="https://matrix.example.com",
        AIMEE_DB_PATH=tmp_path / "engine_phase1.db",
        AIMEE_CHARACTERS_DIR=Path(__file__).resolve().parents[2] / "characters",
        AIMEE_CONTROL_ROOM_ID="!ctrl:matrix.example.com",
        AIMEE_LLM_BASE_URL="",
        AIMEE_LLM_API_KEY="",
    )
    engine = AimeeEngine(settings)
    await engine.startup()
    try:
        fake_ipc = _FakeIpc()
        engine.ipc = fake_ipc  # type: ignore[assignment]
        engine.actuation = ActuationPipeline(
            fake_ipc,  # type: ignore[arg-type]
            read_delay_range=(0.0, 0.0),
            ms_per_char=0,
            min_typing_ms=0,
            bubble_gap_range=(0.0, 0.0),
        )

        async def _fake_generate_reply(**kwargs: object) -> str:
            _ = kwargs
            return "刚画完稿子||晚上几点去？"

        engine.llm.generate_reply = _fake_generate_reply  # type: ignore[method-assign]

        event = RoomMessageEvent.model_validate(
            {
                "type": "room.message",
                "event_id": "$human_1",
                "room_id": "!dm_luna:matrix.example.com",
                "is_direct": True,
                "visible_to": ["@test-luna:matrix.example.com"],
                "sender": {"user_id": "@you:matrix.example.com", "display_name": "阿明"},
                "mentions": [],
                "reply_to_event_id": None,
                "msg_type": "text",
                "body": "晚上去吃烧烤吗？",
                "media_local_path": None,
                "timestamp_ms": 1764918000000,
            }
        )
        await engine.on_room_message(event)

        recent = await engine.db.get_recent_messages("!dm_luna:matrix.example.com", limit=10)
        assert [m["content"] for m in recent] == ["晚上去吃烧烤吗？", "刚画完稿子", "晚上几点去？"]
        assert [m["sender_type"] for m in recent] == ["human", "ai", "ai"]
    finally:
        await engine.shutdown()
