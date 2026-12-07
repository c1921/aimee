from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from aimee.config import Settings
from aimee.life_loop.schedule import resolve_active_slot
from aimee.life_loop.wake_gate import WakeGateLoop
from aimee.main import AimeeEngine
from aimee.memory.db import Database
from aimee.memory.embeddings import LocalHashEmbedder, l2_normalize
from aimee.memory.lorebook import match_lorebook_entries, sync_lorebook_vectors
from aimee.memory.summarizer import IdleSummarizer
from aimee.persona.identity import IdentityMapper
from aimee.persona.loader import (
    CharacterSchedule,
    LoadedCharacter,
    LorebookItem,
    PersonaLoader,
    ScheduleSlot,
)
from aimee.protocol import (
    AccountPresenceCmd,
    CmdAckEvent,
    OutboundCommand,
    RoomMessageEvent,
    RoomSendTextCmd,
    SenderInfo,
)

SHANGHAI_TZ = timezone(timedelta(hours=8))


class _SemanticMockEmbedder:
    """Deterministic 8-dim semantic embedder where concepts map to orthogonal basis axes."""

    def __init__(self, sig: str = "mock-remote:8") -> None:
        self._sig = sig
        self._dim = 8

    @property
    def signature(self) -> str:
        return self._sig

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_remote(self) -> bool:
        return True

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    def _encode(self, text: str) -> list[float]:
        vec = [0.05] * self._dim
        rules = [
            (0, ("下雨", "伞", "暴雨", "淋湿", "天气")),
            (1, ("关东煮", "夜宵", "萝卜", "老街", "热汤", "烧烤")),
            (2, ("吉他", "和弦", "乐队", "排练", "民谣", "演出")),
            (3, ("赛博", "义体", "霓虹", "夜城", "黑客")),
            (4, ("咖啡", "拿铁", "浓缩", "烘焙", "手冲")),
            (5, ("猫", "橘猫", "小猫", "猫粮", "撸猫")),
            (6, ("电影", "胶片", "影院", "午夜场")),
            (7, ("登山", "徒步", "露营", "帐篷")),
        ]
        for axis, keywords in rules:
            for kw in keywords:
                if kw in text:
                    vec[axis] += 1.0
        return l2_normalize(vec)

    async def embed_text(self, text: str) -> list[float] | None:
        return self._encode(text) if text.strip() else None

    async def embed_texts(self, texts: list[str]) -> list[list[float] | None]:
        return [self._encode(t) if t.strip() else None for t in texts]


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


class _MockSummaryLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[list[dict[str, str]]] = []

    def is_configured_for(self, model_override: str | None = None) -> bool:
        return True

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.25,
        max_tokens: int = 800,
    ) -> dict[str, Any]:
        self.calls.append(messages)
        return self.payload


@pytest.mark.asyncio
async def test_hybrid_memory_search_fts_vec_isolation_and_model_switch_reindex(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "hybrid.db")
    await db.connect()
    assert db.vec_enabled is True

    local_emb = LocalHashEmbedder(dim=256)
    rebuilt = await db.ensure_vector_tables(local_emb.signature, local_emb.dim)
    assert rebuilt is True

    luna = "@test-luna:matrix.example.com"
    kai = "@test-kai:matrix.example.com"

    m1_text = "阿明在群里说最讨厌吃香菜，每次吃烧烤都要提前交代老板不要放香菜。"
    m2_text = "大家约好周五晚上八点去老街路口那家关东煮摊吃热乎萝卜。"
    m3_text = "Luna 和阿明私聊聊到凌晨两点，互相分享了民谣吉他指弹谱。"
    kai_text = "Kai 私下说自己周末要去城郊徒步露营。"

    for acc, scope, mtype, text, imp in [
        (luna, "shared", "user_fact", m1_text, 8),
        (luna, "shared", "episode", m2_text, 9),
        (luna, "dm", "episode", m3_text, 7),
        (kai, "dm", "episode", kai_text, 7),
    ]:
        vec = await local_emb.embed_text(text)
        await db.insert_memory(
            account_id=acc,
            scope=scope,
            source_room_id="!room:matrix.example.com",
            mem_type=mtype,
            content=text,
            importance=imp,
            embedding=vec,
        )

    # 1. Chinese 2-char word query (would fail raw FTS5 trigram!)
    q_2char = "香菜"
    hits_2char = await db.search_memories_hybrid(
        luna,
        q_2char,
        query_embedding=await local_emb.embed_text(q_2char),
        limit=3,
    )
    assert hits_2char and "香菜" in hits_2char[0]["content"]

    # 2. Natural full Chinese sentence query
    q_sentence = "今晚去老街吃关东煮，对了要不要点萝卜？"
    hits_sentence = await db.search_memories_hybrid(
        luna,
        q_sentence,
        query_embedding=await local_emb.embed_text(q_sentence),
        limit=3,
    )
    assert hits_sentence and "关东煮" in hits_sentence[0]["content"]

    # 3. Character isolation: Luna never sees Kai's DM memory
    q_camp = "徒步露营"
    luna_camp = await db.search_memories_hybrid(
        luna,
        q_camp,
        query_embedding=await local_emb.embed_text(q_camp),
        limit=5,
    )
    assert all("徒步露营" not in item["content"] for item in luna_camp)

    # 4. Switch embedding model & dimension (256 -> 8): triggers auto-rebuild & backfill
    semantic_emb = _SemanticMockEmbedder(sig="mock-remote:8")
    rebuilt_again = await db.ensure_vector_tables(semantic_emb.signature, semantic_emb.dim)
    assert rebuilt_again is True
    assert await db.get_meta("embedding_signature") == "mock-remote:8"

    missing = await db.list_memories_without_vectors()
    assert len(missing) == 4
    for row in missing:
        v = await semantic_emb.embed_text(str(row["content"]))
        assert v is not None
        assert await db.upsert_memory_embedding(int(row["id"]), v) is True
    assert await db.list_memories_without_vectors() == []

    # 5. Pure semantic query with ZERO lexical overlap ("和弦排练演出" -> matches "民谣吉他指弹谱")
    q_semantic = "和弦排练演出"
    q_vec = await semantic_emb.embed_text(q_semantic)
    hits_semantic = await db.search_memories_hybrid(
        luna,
        q_semantic,
        query_embedding=q_vec,
        limit=3,
        max_vec_distance=0.5,
    )
    assert hits_semantic and "吉他" in hits_semantic[0]["content"]

    await db.close()


@pytest.mark.asyncio
async def test_dynamic_lorebook_dual_channel_recall_and_budget(tmp_path: Path) -> None:
    db = Database(tmp_path / "lore.db")
    await db.connect()
    emb = _SemanticMockEmbedder(sig="mock-lore:8")
    await db.ensure_vector_tables(emb.signature, emb.dim)

    entries = [
        LorebookItem(
            world_scope="global",
            title="常驻城市气候",
            trigger_keys=[],
            content="雾港市入秋后经常突然下小雨，出门最好常备折叠伞。",
            priority=90,
            constant=True,
        ),
        LorebookItem(
            world_scope="global",
            title="老街关东煮摊",
            trigger_keys=["老街", "关东煮", "夜宵"],
            content="老街路口的深夜关东煮摊每晚八点半出摊，热汤萝卜最受欢迎。",
            priority=70,
        ),
        LorebookItem(
            world_scope="global",
            title="地下排练房",
            trigger_keys=["排练房", "鼓组"],
            content="旧厂区地下室有几间廉价乐队排练房，常能听到吉他和弦与民谣演出彩排。",
            priority=60,
        ),
        LorebookItem(
            world_scope="global",
            title="猫咖角落",
            trigger_keys=["猫咖", "橘猫"],
            content="街角咖啡馆养了一只胖橘猫，总爱趴在窗台晒太阳讨猫粮。",
            priority=50,
        ),
        LorebookItem(
            world_scope="global",
            title="午夜影院",
            trigger_keys=["午夜场", "老电影"],
            content="河畔老影院每周五放映胶片电影午夜场。",
            priority=40,
        ),
        LorebookItem(
            world_scope="global",
            title="手冲咖啡馆",
            trigger_keys=["手冲", "拿铁"],
            content="巷子深处的精品烘焙店主打手冲咖啡与浓缩拿铁。",
            priority=30,
        ),
        LorebookItem(
            world_scope="character:@test-luna:matrix.example.com",
            title="Luna的旧吉他",
            trigger_keys=["木吉他", "弦"],
            content="Luna 有一把贴满贴纸的旧民谣木吉他，总在深夜写歌时拿出来弹。",
            priority=80,
        ),
        LorebookItem(
            world_scope="character:@test-kai:matrix.example.com",
            title="Kai的露营装备",
            trigger_keys=["帐篷", "徒步"],
            content="Kai 后备箱常年放着一套轻量化登山帐篷和炉头。",
            priority=80,
        ),
    ]
    await db.sync_lorebook(entries)
    synced = await sync_lorebook_vectors(db, emb)
    assert synced == len(entries)

    # Pure semantic query ("乐队吉他和弦") + recent context mentioning "夜宵"
    hits = await match_lorebook_entries(
        db,
        "今晚要不要去听现场和弦演出",
        recent_context="刚还在说一会儿要不要吃点夜宵",
        embedder=emb,
        scope="!grp:matrix.example.com",
        character_id="@test-luna:matrix.example.com",
        limit=5,
        max_chars=1200,
    )
    titles = [h["title"] for h in hits]
    assert "常驻城市气候" in titles  # constant entry always included
    assert "老街关东煮摊" in titles  # recalled via recent_context + semantic
    assert "地下排练房" in titles  # recalled semantically without matching trigger_keys
    assert "Kai的露营装备" not in titles  # character scope isolation
    assert len(hits) <= 5

    # Character budget enforcement
    tight_hits = await match_lorebook_entries(
        db,
        "老街关东煮 排练房 猫咖 午夜场 手冲",
        embedder=emb,
        scope="!grp:matrix.example.com",
        character_id="@test-luna:matrix.example.com",
        limit=5,
        max_chars=90,
    )
    assert 1 <= len(tight_hits) < 5

    await db.close()


@pytest.mark.asyncio
async def test_idle_summarizer_30m_compression_and_idempotency(tmp_path: Path) -> None:
    db = Database(tmp_path / "summary.db")
    await db.connect()
    emb = LocalHashEmbedder(dim=256)
    await db.ensure_vector_tables(emb.signature, emb.dim)

    repo_root = Path(__file__).resolve().parents[2]
    loader = PersonaLoader(repo_root / "characters", server_name="matrix.example.com")
    characters = loader.load_all_characters()
    for c in characters.values():
        await db.upsert_character(c)

    luna_id = "@test-luna:matrix.example.com"
    kai_id = "@test-kai:matrix.example.com"
    human_id = "@you:matrix.example.com"
    room_id = "!grp-idle:matrix.example.com"

    mapper = IdentityMapper(
        server_name="matrix.example.com",
        static_overrides={human_id: "阿明"},
    )
    mapper.sync_characters(characters)

    t0 = int(datetime(2026, 12, 7, 18, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    await db.ensure_room(room_id, is_direct=False)
    await db.upsert_room_participants(
        room_id,
        [(human_id, "human"), (luna_id, "ai"), (kai_id, "ai")],
        seen_at_ms=t0,
    )
    await db.record_message(
        event_id="$m1",
        room_id=room_id,
        sender_id=human_id,
        sender_name="阿明",
        sender_type="human",
        content=f"今晚八点去老街路口吃关东煮吧，{luna_id}记得叫我，我最讨厌香菜",
        reply_to_id=None,
        created_at=t0,
    )
    await db.record_message(
        event_id="$m2",
        room_id=room_id,
        sender_id=luna_id,
        sender_name="Luna",
        sender_type="ai",
        content="行啊，晚上八点前我私信喊你，放心不加香菜",
        reply_to_id="$m1",
        created_at=t0 + 10_000,
    )

    mock_llm = _MockSummaryLLM(
        {
            "episode_summary": "阿明在群里约 Luna 和 Kai 今晚八点去老街路口吃关东煮。",
            "importance": 8,
            "user_facts": [{"content": "阿明最讨厌吃香菜", "importance": 8}],
            "promises": [
                {
                    "content": "今晚八点私信喊阿明去老街路口吃关东煮",
                    "due_at_iso": "2026-12-07T20:00:00+08:00",
                    "target_user_name": "阿明",
                    "involved_characters": ["Luna"],
                    "importance": 9,
                }
            ],
        }
    )

    summarizer = IdleSummarizer(
        db,
        idle_threshold_ms=30 * 60 * 1000,
        llm=mock_llm,  # type: ignore[arg-type]
        embedder=emb,
        identity_mapper=mapper,
        characters=characters,
        summary_model="mock-model",
        timezone="Asia/Shanghai",
    )

    # 10 minutes idle -> must NOT summarize yet
    assert await summarizer.scan_and_summarize_once(now_ms=t0 + 10 * 60 * 1000) == 0
    assert len(mock_llm.calls) == 0

    # 35 minutes idle -> summarizes once
    assert await summarizer.scan_and_summarize_once(now_ms=t0 + 35 * 60 * 1000) == 1
    assert len(mock_llm.calls) == 1
    # Verify zero Matrix ID leakage in prompt sent to LLM
    prompt_blob = json.dumps(mock_llm.calls[0], ensure_ascii=False)
    assert "@test-luna:matrix.example.com" not in prompt_blob
    assert "@you:matrix.example.com" not in prompt_blob

    # Both Luna and Kai received the shared episode & user_fact
    luna_mems = await db.list_memories(luna_id, limit=10)
    kai_mems = await db.list_memories(kai_id, limit=10)
    assert any(m["mem_type"] == "episode" and "关东煮" in m["content"] for m in luna_mems)
    assert any(m["mem_type"] == "user_fact" and "香菜" in m["content"] for m in luna_mems)
    assert any(m["mem_type"] == "episode" and "关东煮" in m["content"] for m in kai_mems)

    # Promise belongs to Luna with exact due_at
    luna_proms = await db.get_active_promises(luna_id, target_user_id=human_id)
    assert len(luna_proms) == 1
    expected_due = int(datetime(2026, 12, 7, 20, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    assert luna_proms[0]["due_at"] == expected_due
    assert await db.get_active_promises(kai_id) == []

    # Second scan is idempotent (0 extra LLM calls)
    assert await summarizer.scan_and_summarize_once(now_ms=t0 + 40 * 60 * 1000) == 0
    assert len(mock_llm.calls) == 1

    await db.close()


@pytest.mark.asyncio
async def test_schedule_slot_midnight_wrap_presence_sync_and_protection(tmp_path: Path) -> None:
    db = Database(tmp_path / "sched.db")
    await db.connect()

    repo_root = Path(__file__).resolve().parents[2]
    loader = PersonaLoader(repo_root / "characters", server_name="matrix.example.com")
    characters = loader.load_all_characters()
    luna = characters["@test-luna:matrix.example.com"]
    assert luna.schedule is not None
    await db.upsert_character(luna)

    # Overnight slot matching: 19:00-02:30 (evening_chill), 02:30-10:00 (deep_sleep), 10:00-13:30 (morning_slow)
    slot_2130 = resolve_active_slot(luna.schedule, datetime(2026, 12, 7, 21, 30, tzinfo=SHANGHAI_TZ))
    slot_0115 = resolve_active_slot(luna.schedule, datetime(2026, 12, 8, 1, 15, tzinfo=SHANGHAI_TZ))
    slot_0400 = resolve_active_slot(luna.schedule, datetime(2026, 12, 8, 4, 0, tzinfo=SHANGHAI_TZ))
    slot_1130 = resolve_active_slot(luna.schedule, datetime(2026, 12, 7, 11, 30, tzinfo=SHANGHAI_TZ))
    assert slot_2130 is not None and slot_2130.name == "evening_chill"
    assert slot_0115 is not None and slot_0115.name == "evening_chill"
    assert slot_0400 is not None and slot_0400.name == "deep_sleep" and slot_0400.presence == "offline"
    assert slot_1130 is not None and slot_1130.name == "morning_slow" and slot_1130.presence == "unavailable"

    fake_ipc = _FakeIpc()
    gate = WakeGateLoop(
        {luna.account_id: luna},
        IdleSummarizer(db),
        db=db,
        ipc=fake_ipc,  # type: ignore[arg-type]
        schedule_protect_minutes=30,
    )

    # Set state updated 5 minutes ago (within 30m protection window): presence syncs, location protected!
    t_evening = datetime(2026, 12, 7, 21, 30, tzinfo=SHANGHAI_TZ)
    t_evening_ms = int(t_evening.timestamp() * 1000)
    await db.conn.execute(
        "UPDATE character_states SET location = ?, activity = ?, updated_at = ? WHERE account_id = ?",
        ("手冲咖啡馆", "聊音乐", t_evening_ms - 5 * 60 * 1000, luna.account_id),
    )
    await db.conn.commit()

    synced = await gate.sync_schedules_and_presence_once(now=t_evening)
    assert synced[luna.account_id] == "online"
    assert any(
        isinstance(c, AccountPresenceCmd) and c.status == "online" for c in fake_ipc.commands
    )
    state_after = await db.get_character_state(luna.account_id)
    assert state_after is not None and state_after["location"] == "手冲咖啡馆"

    # Now advance > 30m past last state update and enter sleep slot -> location/activity refresh + offline presence
    t_sleep = datetime(2026, 12, 8, 4, 0, tzinfo=SHANGHAI_TZ)
    synced_sleep = await gate.sync_schedules_and_presence_once(now=t_sleep)
    assert synced_sleep[luna.account_id] == "offline"
    state_sleep = await db.get_character_state(luna.account_id)
    assert state_sleep is not None
    assert state_sleep["location"] == "卧室"
    assert state_sleep["activity"] == "睡觉中"

    await db.close()


@pytest.mark.asyncio
async def test_wake_gate_zero_cost_rule_blocking(tmp_path: Path) -> None:
    db = Database(tmp_path / "gate.db")
    await db.connect()

    luna_id = "@test-luna:matrix.example.com"
    human_id = "@you:matrix.example.com"
    dm_room = "!dm-luna:matrix.example.com"

    char = LoadedCharacter(
        slug="test-luna",
        account_id=luna_id,
        display_name="Luna",
        card_path=tmp_path / "card.json",
        schedule=CharacterSchedule(
            account_id=luna_id,
            timezone="Asia/Shanghai",
            bubble_cooldown_minutes=120,
            proactive_probability=1.0,
            daily_proactive_limit=2,
            slots=[
                ScheduleSlot(
                    name="sleep",
                    start="00:00",
                    end="09:00",
                    presence="offline",
                    proactive_allowed=False,
                ),
                ScheduleSlot(
                    name="evening",
                    start="09:00",
                    end="24:00",
                    presence="online",
                    proactive_allowed=True,
                ),
            ],
        ),
    )
    await db.upsert_character(char)
    await db.ensure_room(dm_room, is_direct=True)

    t_evening = datetime(2026, 12, 7, 20, 0, tzinfo=SHANGHAI_TZ)
    t_evening_ms = int(t_evening.timestamp() * 1000)
    await db.upsert_room_participants(
        dm_room,
        [(luna_id, "ai"), (human_id, "human")],
        seen_at_ms=t_evening_ms - 90 * 60 * 1000,
    )
    # Last DM message was 20 minutes ago (< 60m min idle)
    await db.record_message(
        event_id="$dm1",
        room_id=dm_room,
        sender_id=human_id,
        sender_name="阿明",
        sender_type="human",
        content="刚聊完",
        reply_to_id=None,
        created_at=t_evening_ms - 20 * 60 * 1000,
    )

    gate = WakeGateLoop(
        {luna_id: char},
        IdleSummarizer(db),
        db=db,
        daily_proactive_limit=2,
        proactive_min_idle_minutes=60,
        rng=random.Random(42),
    )

    # Blocked #1: sleep slot (proactive_allowed=False)
    t_sleep = datetime(2026, 12, 7, 3, 0, tzinfo=SHANGHAI_TZ)
    assert await gate.evaluate_idle_bubbles(now=t_sleep) == []

    # Blocked #2: recent interaction gap < 60 min
    assert await gate.evaluate_idle_bubbles(now=t_evening) == []

    # Make DM idle for 90 minutes -> now passes!
    await db.conn.execute(
        "UPDATE rooms SET last_message_at = ? WHERE room_id = ?",
        (t_evening_ms - 90 * 60 * 1000, dm_room),
    )
    await db.conn.commit()
    hits = await gate.evaluate_idle_bubbles(now=t_evening)
    assert len(hits) == 1
    assert hits[0].kind == "idle_bubble"
    assert hits[0].room_id == dm_room

    # Blocked #3: within bubble cooldown (sent 30 min ago < 120 min cooldown)
    await db.record_proactive_log(
        account_id=luna_id,
        room_id=dm_room,
        target_user_id=human_id,
        trigger_type="idle_bubble",
        local_date="2026-12-07",
        created_at=t_evening_ms - 30 * 60 * 1000,
    )
    assert await gate.evaluate_idle_bubbles(now=t_evening) == []

    # Blocked #4: daily proactive limit reached (2/2) even after cooldown elapsed
    await db.record_proactive_log(
        account_id=luna_id,
        room_id=dm_room,
        target_user_id=human_id,
        trigger_type="promise_due",
        local_date="2026-12-07",
        created_at=t_evening_ms - 300 * 60 * 1000,
    )
    t_later = t_evening + timedelta(hours=3)
    assert await gate.evaluate_idle_bubbles(now=t_later) == []

    await db.close()


@pytest.mark.asyncio
async def test_phase4_e2e_group_promise_dm_continuation_and_due_proactive_dm(
    tmp_path: Path,
) -> None:
    """Phase 4 acceptance: group promise -> immediate & post-summary DM continuation -> due_at proactive DM."""
    repo_root = Path(__file__).resolve().parents[2]
    settings = Settings(
        AIMEE_CHARACTERS_DIR=str(repo_root / "characters"),
        AIMEE_DB_PATH=str(tmp_path / "phase4_e2e.db"),
        AIMEE_HOMESERVER_URL="https://matrix.example.com",
        AIMEE_CONTROL_ROOM_ID="!ctrl:matrix.example.com",
        AIMEE_HUMAN_USER_IDS="@you:matrix.example.com",
        AIMEE_USER_DISPLAY_NAMES="@you:matrix.example.com=阿明",
        AIMEE_LLM_BASE_URL="https://mock.llm.local/v1",
        AIMEE_LLM_API_KEY="sk-test",
        AIMEE_CHAT_MODEL="mock-chat",
        AIMEE_ARBITER_MODEL="mock-arbiter",
        AIMEE_STATE_MODEL="mock-state",
        AIMEE_GROUP_DEBOUNCE_MS=0,
        AIMEE_GROUP_FOLLOWUP_GAP_S=0.0,
        AIMEE_IDLE_SUMMARY_MINUTES=30,
    )
    engine = AimeeEngine(settings)
    await engine.startup()

    fake_ipc = _FakeIpc()
    engine.ipc = fake_ipc  # type: ignore[assignment]
    engine.actuation.ipc = fake_ipc  # type: ignore[assignment]
    engine.actuation.read_delay_range = (0.0, 0.0)
    engine.actuation.min_typing_ms = 0
    engine.actuation.max_typing_ms = 0
    engine.actuation.ms_per_char = 0
    engine.actuation.bubble_gap_range = (0.0, 0.0)
    engine.wake_gate.ipc = fake_ipc  # type: ignore[assignment]

    luna_id = "@test-luna:matrix.example.com"
    kai_id = "@test-kai:matrix.example.com"
    human_id = "@you:matrix.example.com"
    group_room = "!grp-phase4:matrix.example.com"
    dm_room = "!dm-luna:matrix.example.com"

    t_group = datetime(2026, 12, 7, 19, 0, tzinfo=SHANGHAI_TZ)
    t_group_ms = int(t_group.timestamp() * 1000)
    t_due = datetime(2026, 12, 7, 20, 0, tzinfo=SHANGHAI_TZ)
    t_due_iso = t_due.isoformat(timespec="seconds")

    captured_chat_calls: list[dict[str, Any]] = []
    captured_proactive_calls: list[dict[str, Any]] = []

    async def fake_generate_reply(**kwargs: Any) -> str:
        captured_chat_calls.append(kwargs)
        if kwargs.get("is_direct"):
            return "记得带把伞||老街路口那家关东煮八点半才不排队"
        return "行啊，八点我私信喊你去老街路口吃关东煮"

    async def fake_generate_proactive(**kwargs: Any) -> str:
        captured_proactive_calls.append(kwargs)
        return "八点啦，收拾好出门没？||老街路口关东煮摊已经支起来了"

    async def fake_complete_json(
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        sys_prompt = messages[0]["content"]
        if "长期记忆压缩器" in sys_prompt:
            return {
                "episode_summary": "阿明和 Luna 在群里约好今晚八点去老街路口吃关东煮。",
                "importance": 9,
                "user_facts": [{"content": "阿明喜欢吃老街关东煮的萝卜", "importance": 7}],
                "promises": [
                    {
                        "content": "今晚八点私信提醒阿明去老街路口吃关东煮",
                        "due_at_iso": t_due_iso,
                        "target_user_name": "阿明",
                        "involved_characters": ["Luna"],
                        "importance": 9,
                    }
                ],
            }
        if "隐式状态分析器" in sys_prompt:
            user_text = messages[1]["content"]
            if "老街路口吃关东煮" in user_text:
                return {
                    "mood": "期待",
                    "location": None,
                    "activity": "准备晚上出门",
                    "energy_delta": 1,
                    "affinity_delta": 1,
                    "trust_delta": 1,
                    "dynamic_tag": "夜宵搭子",
                    "private_notes": "约了今晚八点去老街吃关东煮",
                    "new_promise": {
                        "content": "今晚八点私信喊阿明去老街路口吃关东煮",
                        "due_at_iso": t_due_iso,
                        "importance": 9,
                    },
                    "reason": "群里约好了晚上八点吃关东煮",
                }
            return {"energy_delta": 0, "affinity_delta": 0, "trust_delta": 0, "reason": "ok"}
        # Stage-2 followup arbiter -> ignore so only Luna speaks in group
        return {"decision": "ignore", "reason": "no followup needed"}

    engine.llm.generate_reply = fake_generate_reply  # type: ignore[method-assign]
    engine.llm.generate_proactive_message = fake_generate_proactive  # type: ignore[method-assign]
    engine.llm.complete_json = fake_complete_json  # type: ignore[method-assign]

    # Step A: Human makes an appointment with Luna in group chat
    await engine.on_room_message(
        RoomMessageEvent(
            event_id="$grp_1",
            room_id=group_room,
            is_direct=False,
            visible_to=[luna_id, kai_id],
            sender=SenderInfo(user_id=human_id, display_name="阿明"),
            mentions=[luna_id],
            body="@Luna 今晚八点去老街路口吃关东煮，到点私信喊我呀",
            timestamp_ms=t_group_ms,
        )
    )
    await engine.state_machine.drain(timeout=3.0)

    # Promise captured immediately with zero extra LLM calls
    active_proms = await engine.db.get_active_promises(luna_id, target_user_id=human_id)
    assert len(active_proms) == 1
    assert "关东煮" in active_proms[0]["content"]

    # Step B: Human immediately switches to DM with Luna (2 minutes later, before 30m summary)
    await engine.on_room_message(
        RoomMessageEvent(
            event_id="$dm_1",
            room_id=dm_room,
            is_direct=True,
            visible_to=[luna_id],
            sender=SenderInfo(user_id=human_id, display_name="阿明"),
            body="对了晚上老街那事要带伞吗？",
            timestamp_ms=t_group_ms + 2 * 60 * 1000,
        )
    )
    await engine.state_machine.drain(timeout=3.0)

    assert len(captured_chat_calls) == 2
    dm_call = captured_chat_calls[1]
    assert dm_call["is_direct"] is True
    assert any("关东煮" in p["content"] for p in dm_call["active_promises"])
    assert any("老街" in s["content"] for s in dm_call["cross_room_snippets"])
    assert any("老街" in l["title"] or "老街" in l["content"] for l in dm_call["lore_hits"])

    # Step C: Group room stays idle for 35m -> IdleSummarizer compresses into L2 without duplicating promise
    summarized = await engine.summarizer.scan_and_summarize_once(
        now_ms=t_group_ms + 35 * 60 * 1000,
        force_room_id=group_room,
    )
    assert summarized == 1
    assert len(await engine.db.get_active_promises(luna_id, target_user_id=human_id)) == 1
    assert any(
        m["mem_type"] == "episode" and "关东煮" in m["content"]
        for m in await engine.db.list_memories(luna_id, limit=10)
    )

    # Step D: Clock reaches due_at (20:00) -> WakeGateLoop triggers proactive DM to !dm-luna
    pre_cmd_count = len(fake_ipc.commands)
    fired = await engine.wake_gate.run_once(now=t_due, force_bubble_check=False)
    assert fired == 1
    assert len(captured_proactive_calls) == 1
    assert captured_proactive_calls[0]["trigger_kind"] == "promise_due"

    new_cmds = fake_ipc.commands[pre_cmd_count:]
    sent_dm_texts = [
        c.text for c in new_cmds if isinstance(c, RoomSendTextCmd) and c.room_id == dm_room
    ]
    assert len(sent_dm_texts) == 2
    assert "八点啦" in sent_dm_texts[0]

    # Promise marked triggered; proactive_logs recorded; second tick does NOT re-send
    assert await engine.db.get_active_promises(luna_id, target_user_id=human_id) == []
    assert await engine.db.count_proactive_today(luna_id, "2026-12-07") == 1
    assert await engine.wake_gate.run_once(now=t_due + timedelta(minutes=1), force_bubble_check=False) == 0

    # Control room inspection commands work cleanly
    mem_res = await engine.control_handler.handle("!memories @luna 关东煮", engine)
    assert mem_res.handled and mem_res.reply_text and "关东煮" in mem_res.reply_text
    insp_res = await engine.control_handler.handle("!inspect @luna", engine)
    assert insp_res.handled and insp_res.reply_text and "生活节律" in insp_res.reply_text
    sum_res = await engine.control_handler.handle("!summarize", engine)
    assert sum_res.handled and sum_res.reply_text and "L2 记忆归档" in sum_res.reply_text

    await engine.shutdown()
