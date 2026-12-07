from __future__ import annotations

import asyncio
import base64
import json
import shutil
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from aimee.actuation.pipeline import ActuationPipeline
from aimee.config import Settings
from aimee.llm.client import OpenAICompatibleLLMClient, _extract_json_object, build_chat_messages
from aimee.main import AimeeEngine
from aimee.memory.db import Database
from aimee.memory.lorebook import match_lorebook_entries
from aimee.persona.identity import IdentityMapper, resolve_character_ref
from aimee.persona.loader import PersonaLoader, expand_card_macros
from aimee.persona.state_machine import PersonaStateMachine
from aimee.protocol import CmdAckEvent, OutboundCommand, RoomMessageEvent, RoomSendTextCmd

REPO_CHARS_DIR = Path(__file__).resolve().parents[2] / "characters"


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


def _make_png_with_card(payload: dict[str, Any], keyword: str = "ccv3") -> bytes:
    """Builds a minimal valid 1x1 PNG containing a SillyTavern tEXt chunk."""

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00\xff")
    encoded = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    text_chunk = keyword.encode("latin-1") + b"\x00" + encoded
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"tEXt", text_chunk)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _make_settings(tmp_path: Path, chars_dir: Path, **extra: Any) -> Settings:
    defaults: dict[str, Any] = {
        "AIMEE_HOMESERVER_URL": "https://matrix.example.com",
        "AIMEE_DB_PATH": tmp_path / "aimee.db",
        "AIMEE_CHARACTERS_DIR": chars_dir,
        "AIMEE_CONTROL_ROOM_ID": "!ctrl:matrix.example.com",
        "AIMEE_HUMAN_USER_IDS": "@you:matrix.example.com",
        "AIMEE_LLM_BASE_URL": "https://llm.example.com/v1",
        "AIMEE_LLM_API_KEY": "test-key",
        "AIMEE_CHAT_MODEL": "chat-test-model",
        "AIMEE_STATE_MODEL": "state-small-model",
    }
    defaults.update(extra)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


@pytest.mark.asyncio
async def test_sqlite_wal_and_five_core_tables_crud(tmp_path: Path) -> None:
    db = Database(tmp_path / "aimee.db")
    await db.connect()
    try:
        assert db.journal_mode == "wal"

        cursor = await db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = {row["name"] for row in await cursor.fetchall()}
        assert {"characters", "character_states", "relationships", "rooms", "messages"} <= tables

        loader = PersonaLoader(REPO_CHARS_DIR)
        luna = loader.load_all_characters()["@test-luna:matrix.example.com"]
        await db.upsert_character(luna)

        state = await db.get_character_state(luna.account_id)
        assert state is not None
        first_ts = int(state["updated_at"])

        ok, updated = await db.update_character_state(
            luna.account_id,
            mood="有点开心",
            energy=150,  # should clamp to 100
            expected_updated_at=first_ts,
        )
        assert ok is True
        assert updated is not None
        assert updated["mood"] == "有点开心"
        assert updated["energy"] == 100
        assert int(updated["updated_at"]) > first_ts

        # Stale optimistic lock must be rejected
        ok_stale, current = await db.update_character_state(
            luna.account_id,
            mood="过期覆盖",
            expected_updated_at=first_ts,
        )
        assert ok_stale is False
        assert current is not None
        assert current["mood"] == "有点开心"

        # Relationships CRUD & clamping
        rel = await db.upsert_relationship(
            luna.account_id,
            "@you:matrix.example.com",
            affinity=60,
            trust=55,
            dynamic_tag="熟人",
            private_notes="聊得来",
        )
        assert rel["affinity"] == 60
        assert rel["trust"] == 55

        rel_ts = int(rel["updated_at"])
        ok_rel, rel2 = await db.apply_relationship_delta(
            luna.account_id,
            "@you:matrix.example.com",
            affinity_delta=50,  # clamps to 100
            trust_delta=-80,  # clamps to 0
            expected_updated_at=rel_ts,
        )
        assert ok_rel is True
        assert rel2["affinity"] == 100
        assert rel2["trust"] == 0

        # Stale relationship delta rejected
        ok_rel_stale, rel3 = await db.apply_relationship_delta(
            luna.account_id,
            "@you:matrix.example.com",
            affinity_delta=-10,
            expected_updated_at=rel_ts,
        )
        assert ok_rel_stale is False
        assert rel3["affinity"] == 100

        # Read-only get_room must not insert ghost rows
        assert await db.get_room("!ghost:matrix.example.com") is None
        await db.ensure_room("!real:matrix.example.com", is_direct=True)
        assert await db.get_room("!real:matrix.example.com") is not None

        # Known sender names extraction
        await db.record_message(
            event_id="$e1",
            room_id="!real:matrix.example.com",
            sender_id="@you:matrix.example.com",
            sender_name="阿明",
            sender_type="human",
            content="hello",
            reply_to_id=None,
            created_at=1000,
        )
        names = await db.get_known_sender_names()
        assert names["@you:matrix.example.com"] == "阿明"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_sillytavern_v2_v3_and_png_card_loader(tmp_path: Path) -> None:
    chars_dir = tmp_path / "characters"
    v3_dir = chars_dir / "nova"
    v3_dir.mkdir(parents=True)
    v3_card = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": {
            "name": "Nova Fullname",
            "nickname": "诺娃",
            "description": "{{char}} 喜欢和 {{user}} 在深夜散步。",
            "personality": "冷静但温柔",
            "scenario": "雨夜街角",
            "first_mes": "雨停了，{{user}} 要出来走走吗？",
            "mes_example": "{{user}}: 下雨了\n{{char}}: 带伞就行。",
            "post_history_instructions": "始终保持 {{char}} 的简洁口吻。",
            "alternate_greetings": ["还没睡？"],
            "character_book": {
                "entries": [
                    {
                        "name": "诺娃的猫",
                        "keys": ["橘猫", "小胖"],
                        "content": "诺娃养了一只叫小胖的橘猫。",
                        "priority": 25,
                        "enabled": True,
                    }
                ]
            },
            "extensions": {
                "aimee": {
                    "account_id": "@nova",
                    "aliases": ["小诺"],
                    "default_energy": 92,
                }
            },
        },
    }
    (v3_dir / "card.json").write_text(json.dumps(v3_card, ensure_ascii=False), encoding="utf-8")

    # PNG-embedded V3 card
    png_dir = chars_dir / "mira"
    png_dir.mkdir(parents=True)
    png_card_payload = {
        "spec": "chara_card_v3",
        "spec_version": "3.0",
        "data": {
            "name": "Mira",
            "description": "书店店员",
            "extensions": {"aimee": {"account_id": "@mira"}},
        },
    }
    (png_dir / "card.png").write_bytes(_make_png_with_card(png_card_payload, keyword="ccv3"))

    # Broken card to ensure fault isolation
    broken_dir = chars_dir / "broken"
    broken_dir.mkdir(parents=True)
    (broken_dir / "card.json").write_text("{not-valid-json", encoding="utf-8")

    loader = PersonaLoader(chars_dir, server_name="matrix.example.com")
    loaded, errors = loader.load_all_characters_with_errors()

    assert len(errors) == 1
    assert "broken" in errors[0]
    assert "@nova:matrix.example.com" in loaded
    assert "@mira:matrix.example.com" in loaded

    nova = loaded["@nova:matrix.example.com"]
    assert nova.spec == "chara_card_v3"
    assert nova.chat_name == "诺娃"
    assert nova.default_energy == 92
    assert nova.post_history_instructions == "始终保持 {{char}} 的简洁口吻。"
    assert nova.aliases == ["小诺"]
    assert len(nova.character_book_entries) == 1

    mira = loaded["@mira:matrix.example.com"]
    assert mira.display_name == "Mira"
    assert mira.avatar_path == png_dir / "card.png"

    assert expand_card_macros("{{char}} 和 {{user}} (<BOT>/<USER>)", char_name="诺娃", user_name="阿明") == (
        "诺娃 和 阿明 (诺娃/阿明)"
    )

    # Character book scoping isolation in DB
    db = Database(tmp_path / "lore.db")
    await db.connect()
    try:
        await db.sync_lorebook(loader.load_all_lorebook_entries(loaded))
        nova_hits = await match_lorebook_entries(db, "小胖今天乖吗", character_id=nova.account_id)
        mira_hits = await match_lorebook_entries(db, "小胖今天乖吗", character_id=mira.account_id)
        assert len(nova_hits) == 1
        assert nova_hits[0]["title"] == "诺娃的猫"
        assert mira_hits == []
    finally:
        await db.close()


def test_identity_mapper_sanitizes_mxids_and_preserves_emails() -> None:
    chars = PersonaLoader(REPO_CHARS_DIR, server_name="matrix.example.com").load_all_characters()
    mapper = IdentityMapper(
        server_name="matrix.example.com",
        static_overrides={"@you:matrix.example.com": "阿明"},
    )
    mapper.sync_characters(chars)
    mapper.observe("@friend:matrix.example.com", "小周")

    raw_text = (
        "喂 @test-luna:matrix.example.com 还有 @test-kai，"
        "叫上 @you:matrix.example.com 和 @friend，发邮件到 dev@example.com"
    )
    cleaned = mapper.sanitize_text(raw_text)
    assert "@test-luna" not in cleaned
    assert "@test-kai" not in cleaned
    assert "@you" not in cleaned
    assert "@friend" not in cleaned
    assert "Luna (Test)" in cleaned
    assert "Kai (Test)" in cleaned
    assert "阿明" in cleaned
    assert "小周" in cleaned
    assert "dev@example.com" in cleaned

    sanitized_msgs = mapper.sanitize_messages(
        [
            {
                "sender_id": "@you:matrix.example.com",
                "sender_name": "@you:matrix.example.com",
                "sender_type": "human",
                "content": "@test-luna:matrix.example.com 晚上吃啥？",
            }
        ]
    )
    assert sanitized_msgs[0]["sender_name"] == "阿明"
    assert sanitized_msgs[0]["content"] == "Luna (Test) 晚上吃啥？"

    # Character shorthand resolution
    c1, err1 = resolve_character_ref("@luna", chars)
    assert err1 is None and c1 is not None and c1.account_id == "@test-luna:matrix.example.com"
    c2, err2 = resolve_character_ref("kai", chars)
    assert err2 is None and c2 is not None and c2.account_id == "@test-kai:matrix.example.com"
    c3, err3 = resolve_character_ref("unknown-person", chars)
    assert c3 is None and err3 is not None


def test_build_chat_messages_merges_bubbles_and_injects_relationship_and_macros() -> None:
    luna = PersonaLoader(REPO_CHARS_DIR).load_all_characters()["@test-luna:matrix.example.com"]
    luna.post_history_instructions = "记住你是 {{char}}，对 {{user}} 嘴硬心软。"

    msgs = build_chat_messages(
        character=luna,
        state={"mood": "小开心", "location": "便利店", "activity": "挑关东煮", "energy": 72},
        relationship={
            "affinity": 76,
            "trust": 68,
            "dynamic_tag": "深夜饭搭子",
            "private_notes": "每次都会记得带热饮",
        },
        active_speaker_name="阿明",
        recent_messages=[
            {"sender_id": "@you:matrix.example.com", "sender_name": "阿明", "sender_type": "human", "content": "在吗"},
            {"sender_id": "@you:matrix.example.com", "sender_name": "阿明", "sender_type": "human", "content": "吃关东煮吗"},
            {"sender_id": luna.account_id, "sender_name": luna.chat_name, "sender_type": "ai", "content": "刚到店门口"},
            {"sender_id": luna.account_id, "sender_name": luna.chat_name, "sender_type": "ai", "content": "帮我留个萝卜"},
        ],
    )
    sys_prompt = msgs[0]["content"]
    assert "精力：72/100" in sys_prompt
    assert "好感度：76/100（亲近/熟络）" in sys_prompt
    assert "信任度：68/100（比较信赖）" in sys_prompt
    assert "深夜饭搭子" in sys_prompt
    assert "每次都会记得带热饮" in sys_prompt
    assert "记住你是 Luna (Test)，对 阿明 嘴硬心软。" in sys_prompt
    assert "{{char}}" not in sys_prompt
    assert "{{user}}" not in sys_prompt
    assert msgs[1] == {"role": "user", "content": "阿明: 在吗\n阿明: 吃关东煮吗"}
    assert msgs[2] == {"role": "assistant", "content": "刚到店门口||帮我留个萝卜"}


def test_extract_json_object_handles_fences_and_wrapper_text() -> None:
    raw = '好的，分析如下：\n```json\n{"mood": "放松", "affinity_delta": 2}\n```'
    assert _extract_json_object(raw) == {"mood": "放松", "affinity_delta": 2}


@pytest.mark.asyncio
async def test_async_state_machine_updates_clamps_and_protects_manual_override(tmp_path: Path) -> None:
    db = Database(tmp_path / "sm.db")
    await db.connect()
    try:
        luna = PersonaLoader(REPO_CHARS_DIR).load_all_characters()["@test-luna:matrix.example.com"]
        await db.upsert_character(luna)

        llm = OpenAICompatibleLLMClient(
            base_url="https://llm.example.com/v1",
            api_key="test-key",
            model="chat-model",
        )

        # 1. Normal background reflection + delta clamping
        async def _fake_complete_json(messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            assert kwargs.get("model") == "small-model"
            assert "@you:matrix.example.com" not in messages[1]["content"]
            return {
                "mood": "被投喂很满足",
                "location": "巷口便利店",
                "activity": "吃热乎关东煮",
                "energy_delta": -30,  # should clamp to -10
                "affinity_delta": 40,  # should clamp to +8
                "trust_delta": 25,  # should clamp to +6
                "dynamic_tag": "深夜饭搭子",
                "private_notes": "阿明记得我不吃香菜",
                "reason": "贴心买夜宵",
            }

        llm.complete_json = _fake_complete_json  # type: ignore[method-assign]
        sm = PersonaStateMachine(db=db, llm=llm, state_model="small-model")
        task = sm.schedule_post_reply_refresh(
            character=luna,
            room_id="!dm:matrix.example.com",
            speaker_id="@you:matrix.example.com",
            speaker_name="阿明",
            recent_messages=[
                {"sender_name": "阿明", "sender_type": "human", "content": "给你买了关东煮，没放香菜"}
            ],
            reply_text="算你还有点良心||快拿进来",
        )
        assert task is not None
        await sm.drain()

        state = await db.get_character_state(luna.account_id)
        rel = await db.get_relationship(luna.account_id, "@you:matrix.example.com")
        assert state is not None and rel is not None
        assert state["mood"] == "被投喂很满足"
        assert state["location"] == "巷口便利店"
        assert state["activity"] == "吃热乎关东煮"
        assert state["energy"] == 70  # 80 - 10 (clamped)
        assert rel["affinity"] == 58  # 50 + 8 (clamped)
        assert rel["trust"] == 56  # 50 + 6 (clamped)
        assert rel["dynamic_tag"] == "深夜饭搭子"

        # 2. Manual override during in-flight reflection must NOT be clobbered
        started_event = asyncio.Event()
        proceed_event = asyncio.Event()

        async def _slow_complete_json(messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            _ = (messages, kwargs)
            started_event.set()
            await proceed_event.wait()
            return {"mood": "过期心情", "affinity_delta": -5}

        llm.complete_json = _slow_complete_json  # type: ignore[method-assign]
        slow_task = sm.schedule_post_reply_refresh(
            character=luna,
            room_id="!dm:matrix.example.com",
            speaker_id="@you:matrix.example.com",
            speaker_name="阿明",
            recent_messages=[],
            reply_text="嗯",
        )
        assert slow_task is not None
        await started_event.wait()

        # User manually changes mood via Control Room while slow reflection is in flight
        await db.update_character_state(luna.account_id, mood="手动设定的生气")
        proceed_event.set()
        await sm.drain()

        final_state = await db.get_character_state(luna.account_id)
        assert final_state is not None
        assert final_state["mood"] == "手动设定的生气"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_control_room_commands_and_hot_reload_and_pause(tmp_path: Path) -> None:
    chars_copy = tmp_path / "characters"
    shutil.copytree(REPO_CHARS_DIR, chars_copy)

    settings = _make_settings(tmp_path, chars_copy)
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

        async def _send_ctrl(
            body: str,
            sender_id: str = "@you:matrix.example.com",
            mentions: list[str] | None = None,
        ) -> str | None:
            before = len(fake_ipc.sent)
            ev = RoomMessageEvent.model_validate(
                {
                    "type": "room.message",
                    "event_id": f"$ctrl_{before + 1}",
                    "room_id": "!ctrl:matrix.example.com",
                    "is_direct": False,
                    "visible_to": ["@test-luna:matrix.example.com", "@aimee-admin:matrix.example.com"],
                    "sender": {"user_id": sender_id, "display_name": "阿明"},
                    "mentions": mentions or [],
                    "msg_type": "text",
                    "body": body,
                    "timestamp_ms": 1764918000000 + before,
                }
            )
            await engine.on_room_message(ev)
            if len(fake_ipc.sent) == before:
                return None
            last_cmd = fake_ipc.sent[-1]
            assert isinstance(last_cmd, RoomSendTextCmd)
            assert last_cmd.account_id == "@aimee-admin:matrix.example.com"
            return last_cmd.text

        # Unauthorized sender ignored
        assert await _send_ctrl("/inspect @luna", sender_id="@stranger:matrix.example.com") is None
        # Admin self-message ignored
        assert await _send_ctrl("/inspect @luna", sender_id="@aimee-admin:matrix.example.com") is None

        # /inspect overview & /inspect @luna (also supports ! and // prefixes for Element)
        overview = await _send_ctrl("/inspect")
        assert overview is not None and "RUNNING" in overview and "Luna (Test)" in overview

        panel_bang = await _send_ctrl("!inspect @luna")
        assert panel_bang is not None and "【角色面板】Luna (Test)" in panel_bang

        panel_double_slash = await _send_ctrl("//inspect @luna")
        assert panel_double_slash is not None and "【角色面板】Luna (Test)" in panel_double_slash

        panel = await _send_ctrl("/inspect @luna")
        assert panel is not None
        assert "【角色面板】Luna (Test)" in panel
        assert "刚收工有点累但心情不错" in panel

        # on_ipc_connected wakes @aimee-admin alongside pinned characters when control_room_id is set
        fake_ipc.sent.clear()
        await engine.on_ipc_connected()
        woken_ids = [getattr(c, "account_id", "") for c in fake_ipc.sent if c.action == "pool.wake"]
        assert "@aimee-admin:matrix.example.com" in woken_ids
        assert "@test-luna:matrix.example.com" in woken_ids
        luna_row = await engine.db.get_character("@test-luna:matrix.example.com")
        assert luna_row is not None and luna_row["pool_state"] == "hot"

        # Element X multi-word mention pills ("Luna (Test)") work for !state view & update
        pill_view = await _send_ctrl(
            "!state Luna (Test)",
            mentions=["@test-luna:matrix.example.com"],
        )
        assert pill_view is not None and "【角色面板】Luna (Test)" in pill_view and "池状态：hot" in pill_view

        pill_update = await _send_ctrl(
            "!state Luna (Test): mood=喝着热可可",
            mentions=["@test-luna:matrix.example.com"],
        )
        assert pill_update is not None and "喝着热可可" in pill_update

        # /state @luna mood=... energy=... affinity=... trust=...
        state_resp = await _send_ctrl(
            '/state @luna mood="有点委屈但想吃关东煮" energy=-15 affinity=+12 trust=70 tag=嘴硬损友 notes="今天下雨没带伞"'
        )
        assert state_resp is not None
        assert "有点委屈但想吃关东煮" in state_resp
        assert "80 -> 65" in state_resp
        assert "50 -> 62" in state_resp
        assert "50 -> 70" in state_resp

        panel_after = await _send_ctrl("/inspect @luna")
        assert panel_after is not None
        assert "有点委屈但想吃关东煮" in panel_after
        assert "好感 62/100" in panel_after
        assert "信任 70/100" in panel_after
        assert "嘴硬损友" in panel_after

        # Edit card.json on disk & /reload -> immediate effect, evolved state preserved
        luna_card_path = chars_copy / "test-luna" / "card.json"
        card_data = json.loads(luna_card_path.read_text(encoding="utf-8"))
        card_data["data"]["personality"] = "热重载后的全新温柔性格"
        luna_card_path.write_text(json.dumps(card_data, ensure_ascii=False), encoding="utf-8")

        reload_resp = await _send_ctrl("/reload")
        assert reload_resp is not None and "热重载完成" in reload_resp
        assert engine.characters["@test-luna:matrix.example.com"].personality == "热重载后的全新温柔性格"
        # Evolved state preserved!
        st = await engine.db.get_character_state("@test-luna:matrix.example.com")
        assert st is not None and st["mood"] == "有点委屈但想吃关东煮"

        # /reload --reset-state resets state to card defaults
        reset_resp = await _send_ctrl("/reload --reset-state")
        assert reset_resp is not None and "已重置为卡片默认值" in reset_resp
        st_reset = await engine.db.get_character_state("@test-luna:matrix.example.com")
        assert st_reset is not None and st_reset["mood"] == "刚收工有点累但心情不错"

        # /pause blocks RP replies while Control Room remains responsive
        pause_resp = await _send_ctrl("/pause")
        assert pause_resp == "Engine paused."
        sent_before_dm = len(fake_ipc.sent)
        await engine.on_room_message(
            RoomMessageEvent.model_validate(
                {
                    "type": "room.message",
                    "event_id": "$dm_paused",
                    "room_id": "!dm:matrix.example.com",
                    "is_direct": True,
                    "visible_to": ["@test-luna:matrix.example.com"],
                    "sender": {"user_id": "@you:matrix.example.com", "display_name": "阿明"},
                    "mentions": [],
                    "msg_type": "text",
                    "body": "在吗？",
                    "timestamp_ms": 1764918100000,
                }
            )
        )
        assert len(fake_ipc.sent) == sent_before_dm

        # Still responsive in Control Room while paused
        paused_overview = await _send_ctrl("/inspect")
        assert paused_overview is not None and "PAUSED" in paused_overview

        resume_resp = await _send_ctrl("/resume")
        assert resume_resp == "Engine resumed."
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_55_turn_single_character_rp_end_to_end(tmp_path: Path) -> None:
    """Phase 2 acceptance simulation: 55 continuous turns, zero @user_id leak, state evolution, live /reload & /state."""
    chars_copy = tmp_path / "characters"
    shutil.copytree(REPO_CHARS_DIR, chars_copy)

    settings = _make_settings(
        tmp_path,
        chars_copy,
        AIMEE_L1_HISTORY_LIMIT=60,
        AIMEE_L1_MAX_TURNS=24,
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

        captured_prompts: list[list[dict[str, str]]] = []
        turn_counter = 0

        async def _mock_generate_reply(**kwargs: Any) -> str:
            nonlocal turn_counter
            turn_counter += 1
            messages = build_chat_messages(**kwargs)
            captured_prompts.append(messages)
            return f"第{turn_counter}轮收到啦||聊得还挺顺的"

        async def _mock_complete_json(messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            # Ensure reflection prompt also has zero raw MXID leakage
            user_text = messages[1]["content"]
            assert "@you:matrix.example.com" not in user_text
            assert "@test-luna:matrix.example.com" not in user_text

            if turn_counter <= 30:
                return {
                    "mood": f"开心第{turn_counter}轮",
                    "activity": "一边画画一边聊天",
                    "energy_delta": -1,
                    "affinity_delta": 1,
                    "trust_delta": 1,
                    "dynamic_tag": "默契搭子",
                    "private_notes": f"聊到第{turn_counter}轮感觉很舒服",
                    "reason": "正向互动",
                }
            if turn_counter <= 38:
                return {
                    "mood": "有点小郁闷",
                    "activity": "刷手机叹气",
                    "energy_delta": -1,
                    "affinity_delta": -2,
                    "trust_delta": -1,
                    "dynamic_tag": "拌嘴中",
                    "private_notes": "刚刚那句有点气人",
                    "reason": "小摩擦",
                }
            return {
                "mood": "雨过天晴很安心",
                "activity": "夜宵散步",
                "energy_delta": 1,
                "affinity_delta": 2,
                "trust_delta": 1,
                "dynamic_tag": "深夜知己",
                "private_notes": "和好之后更信任对方了",
                "reason": "真诚和好",
            }

        engine.llm.generate_reply = _mock_generate_reply  # type: ignore[method-assign]
        engine.llm.complete_json = _mock_complete_json  # type: ignore[method-assign]

        luna_id = "@test-luna:matrix.example.com"
        human_id = "@you:matrix.example.com"
        dm_room = "!dm_luna:matrix.example.com"
        ctrl_room = "!ctrl:matrix.example.com"

        affinity_trace: list[int] = []

        for turn in range(1, 56):
            # Periodically include raw Matrix IDs in user text to verify sanitization every turn
            body = (
                f"第{turn}轮 @test-luna:matrix.example.com 你觉得 @you:matrix.example.com 今天画得咋样？"
                if turn % 5 == 0
                else f"第{turn}轮日常聊天，顺便问问晚上吃什么？"
            )
            await engine.on_room_message(
                RoomMessageEvent.model_validate(
                    {
                        "type": "room.message",
                        "event_id": f"$turn_{turn}",
                        "room_id": dm_room,
                        "is_direct": True,
                        "visible_to": [luna_id],
                        "sender": {"user_id": human_id, "display_name": "阿明"},
                        "mentions": [luna_id] if turn % 5 == 0 else [],
                        "msg_type": "text",
                        "body": body,
                        "timestamp_ms": 1764918000000 + turn * 1000,
                    }
                )
            )
            await engine.state_machine.drain()

            rel = await engine.db.get_relationship(luna_id, human_id)
            assert rel is not None
            affinity_trace.append(int(rel["affinity"]))

            # Turn 25: edit card.json on disk & /reload -> verify immediate effect on turn 26
            if turn == 25:
                card_path = chars_copy / "test-luna" / "card.json"
                card_obj = json.loads(card_path.read_text(encoding="utf-8"))
                card_obj["data"]["personality"] = "【热更新标记】更爱讲冷笑话但依然嘴硬心软"
                card_obj["data"]["post_history_instructions"] = "【长程锚点】永远保持 {{char}} 的夜猫子插画师口吻。"
                card_path.write_text(json.dumps(card_obj, ensure_ascii=False), encoding="utf-8")

                await engine.on_room_message(
                    RoomMessageEvent.model_validate(
                        {
                            "type": "room.message",
                            "event_id": "$ctrl_reload_25",
                            "room_id": ctrl_room,
                            "is_direct": False,
                            "visible_to": [luna_id, "@aimee-admin:matrix.example.com"],
                            "sender": {"user_id": human_id, "display_name": "阿明"},
                            "mentions": [],
                            "msg_type": "text",
                            "body": "/reload",
                            "timestamp_ms": 1764918000000 + turn * 1000 + 500,
                        }
                    )
                )

            # Turn 40: live /state override via Control Room -> verify immediate effect on turn 41
            if turn == 40:
                await engine.on_room_message(
                    RoomMessageEvent.model_validate(
                        {
                            "type": "room.message",
                            "event_id": "$ctrl_state_40",
                            "room_id": ctrl_room,
                            "is_direct": False,
                            "visible_to": [luna_id, "@aimee-admin:matrix.example.com"],
                            "sender": {"user_id": human_id, "display_name": "阿明"},
                            "mentions": [],
                            "msg_type": "text",
                            "body": "/state @luna mood=超级开心 location=老街便利店",
                            "timestamp_ms": 1764918000000 + turn * 1000 + 500,
                        }
                    )
                )

        assert len(captured_prompts) == 55

        # 1. Zero raw @user_id leakage across all 55 turns & L1 window bounded
        for idx, prompt in enumerate(captured_prompts, start=1):
            joined = "\n".join(m["content"] for m in prompt)
            assert "@you:matrix.example.com" not in joined, f"raw human MXID leaked on turn {idx}"
            assert "@test-luna:matrix.example.com" not in joined, f"raw char MXID leaked on turn {idx}"
            assert len(prompt) <= 1 + settings.l1_max_turns

        # 2. Verify /reload took effect immediately on turn 26 (index 25)
        assert "【热更新标记】更爱讲冷笑话但依然嘴硬心软" in captured_prompts[25][0]["content"]
        assert "【长程锚点】永远保持 Luna (Test) 的夜猫子插画师口吻。" in captured_prompts[25][0]["content"]
        # And evolved affinity survived /reload
        assert f"好感度：{affinity_trace[24]}/100" in captured_prompts[25][0]["content"]

        # 3. Verify /state override took effect immediately on turn 41 (index 40)
        assert "心情：超级开心；地点：老街便利店" in captured_prompts[40][0]["content"]

        # 4. Verify smooth emotional & relationship evolution arc (rise -> dip -> recover)
        assert affinity_trace[29] > affinity_trace[0]  # rose during turns 1..30
        assert affinity_trace[37] < affinity_trace[29]  # dipped during turns 31..38
        assert affinity_trace[54] > affinity_trace[37]  # recovered during turns 39..55
        assert all(0 <= a <= 100 for a in affinity_trace)

        # 5. Verify SQLite persisted all 55 human turns + 110 AI bubbles
        total_msgs = await engine.db.count_room_messages(dm_room)
        assert total_msgs == 55 + 55 * 2
    finally:
        await engine.shutdown()
