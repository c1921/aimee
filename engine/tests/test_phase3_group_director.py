from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from aimee.actuation.pipeline import ActuationPipeline, split_bubbles
from aimee.config import Settings
from aimee.director.arbiter import (
    ArbiterResult,
    CandidateBrief,
    DirectorArbiter,
    build_arbiter_messages,
    build_followup_arbiter_messages,
    detect_explicit_mentions,
)
from aimee.director.ooc import build_scene_context_patch, parse_ooc
from aimee.director.turn_guard import TurnGuard
from aimee.llm.client import OpenAICompatibleLLMClient, build_chat_messages, format_current_time_cn
from aimee.main import AimeeEngine
from aimee.persona.loader import PersonaLoader
from aimee.protocol import (
    CmdAckEvent,
    OutboundCommand,
    RoomMessageEvent,
    RoomReadCmd,
    RoomSendReactionCmd,
    RoomSendTextCmd,
)

REPO_CHARS_DIR = Path(__file__).resolve().parents[2] / "characters"
LUNA_ID = "@test-luna:matrix.example.com"
KAI_ID = "@test-kai:matrix.example.com"
HUMAN_ID = "@you:matrix.example.com"
GROUP_ROOM = "!mix_group:matrix.example.com"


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
            event_id=f"$ai_sent_{self._counter}",
        )


def _make_settings(tmp_path: Path, **extra: Any) -> Settings:
    defaults: dict[str, Any] = {
        "AIMEE_HOMESERVER_URL": "https://matrix.example.com",
        "AIMEE_DB_PATH": tmp_path / "phase3.db",
        "AIMEE_CHARACTERS_DIR": REPO_CHARS_DIR,
        "AIMEE_CONTROL_ROOM_ID": "!ctrl:matrix.example.com",
        "AIMEE_HUMAN_USER_IDS": HUMAN_ID,
        "AIMEE_LLM_BASE_URL": "https://llm.example.com/v1",
        "AIMEE_LLM_API_KEY": "test-key",
        "AIMEE_CHAT_MODEL": "chat-model",
        "AIMEE_ARBITER_MODEL": "fast-arbiter-model",
        "AIMEE_STATE_MODEL": "state-small-model",
        "AIMEE_GROUP_DEBOUNCE_MS": 0,
        "AIMEE_GROUP_FOLLOWUP_GAP_S": 0.0,
        "AIMEE_MAX_AI_TURNS": 2,
    }
    defaults.update(extra)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


def _make_group_event(
    event_id: str,
    body: str,
    *,
    sender_id: str = HUMAN_ID,
    sender_name: str = "阿明",
    visible_to: list[str] | None = None,
    mentions: list[str] | None = None,
    reply_to_event_id: str | None = None,
    timestamp_ms: int = 1764918000000,
) -> RoomMessageEvent:
    return RoomMessageEvent.model_validate(
        {
            "type": "room.message",
            "event_id": event_id,
            "room_id": GROUP_ROOM,
            "is_direct": False,
            "visible_to": visible_to if visible_to is not None else [LUNA_ID, KAI_ID],
            "sender": {"user_id": sender_id, "display_name": sender_name},
            "mentions": mentions or [],
            "reply_to_event_id": reply_to_event_id,
            "msg_type": "text",
            "body": body,
            "timestamp_ms": timestamp_ms,
        }
    )


def _sample_candidates() -> list[CandidateBrief]:
    return [
        CandidateBrief(
            account_id=LUNA_ID,
            display_name="Luna (Test)",
            personality_summary="嘴硬心软、冷幽默、自由插画师",
            mood="刚收工有点累",
            activity="刷手机摸鱼",
            energy=75,
            tags=["illustrator", "night-owl"],
            aliases=["露娜"],
        ),
        CandidateBrief(
            account_id=KAI_ID,
            display_name="Kai (Test)",
            personality_summary="随和爱捧哏、晚班调酒师、爱攒夜宵局",
            mood="神清气爽",
            activity="看群消息",
            energy=90,
            tags=["bartender", "easygoing"],
            aliases=["凯"],
        ),
    ]


def test_ooc_parsing_fullwidth_prefix_and_scene_patch() -> None:
    ooc_std = parse_ooc("((突然停电了，酒馆里一片漆黑))")
    assert ooc_std.is_ooc
    assert ooc_std.instruction == "突然停电了，酒馆里一片漆黑"
    assert ooc_std.trailing_text == ""
    assert not ooc_std.clear

    ooc_fw = parse_ooc("（（外面下起大暴雨）） 你们谁带伞了？")
    assert ooc_fw.is_ooc
    assert ooc_fw.instruction == "外面下起大暴雨"
    assert ooc_fw.trailing_text == "你们谁带伞了？"

    ooc_clear = parse_ooc("((重置))")
    assert ooc_clear.is_ooc and ooc_clear.clear and ooc_clear.instruction == ""

    assert not parse_ooc("普通聊天（带单括号）").is_ooc

    ctx: dict[str, Any] = {}
    for idx in range(1, 5):
        d = parse_ooc(f"((场景{idx}))")
        ctx = build_scene_context_patch(d, ctx, now_ms=1000 + idx)
    assert ctx["ooc_directive"] == "场景4"
    assert ctx["ooc_history"] == ["场景2", "场景3", "场景4"]

    cleared = build_scene_context_patch(ooc_clear, ctx, now_ms=2000)
    assert cleared["ooc_directive"] == ""
    assert cleared["ooc_history"] == []


@pytest.mark.asyncio
async def test_arbiter_decisions_ignore_react_reply_followup_and_mentions() -> None:
    cands = _sample_candidates()

    # Text & protocol mention detection
    assert detect_explicit_mentions("@luna 晚上吃啥", [], cands) == [LUNA_ID]
    assert detect_explicit_mentions("叫上 @kai 和 @露娜", [], cands) == [KAI_ID, LUNA_ID]
    assert detect_explicit_mentions("问下", [KAI_ID], cands) == [KAI_ID]

    llm = OpenAICompatibleLLMClient(
        base_url="https://llm.example.com/v1",
        api_key="test-key",
        model="chat-model",
    )
    arbiter = DirectorArbiter(llm=llm, arbiter_model="fast-arbiter-model")

    # 1. Explicit single mention -> deterministic reply without calling LLM
    res_mention = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=[],
        candidates=cands,
        trigger_event_id="$e_m1",
        trigger_body="@luna 你画完稿子没？",
    )
    assert res_mention.decision == "reply"
    assert res_mention.primary_account == LUNA_ID
    assert res_mention.followup_account is None
    assert res_mention.reply_to_event_id == "$e_m1"

    # 2. Dual explicit mention respects remaining_ai_turns
    res_dual = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[LUNA_ID, KAI_ID],
        recent_messages=[],
        candidates=cands,
        trigger_event_id="$e_m2",
        trigger_body="你们俩晚上出来不",
        remaining_ai_turns=2,
    )
    assert res_dual.primary_account == LUNA_ID
    assert res_dual.followup_account == KAI_ID

    res_dual_capped = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[LUNA_ID, KAI_ID],
        recent_messages=[],
        candidates=cands,
        trigger_event_id="$e_m3",
        trigger_body="你们俩出来不",
        remaining_ai_turns=1,
    )
    assert res_dual_capped.primary_account == LUNA_ID
    assert res_dual_capped.followup_account is None

    # 3. LLM structured decisions: ignore / react / reply+followup + index resolution
    recent = [
        {"event_id": "$e1", "sender_name": "阿明", "sender_type": "human", "content": "刚抢到演唱会票了！"},
        {"event_id": "$e_ooc", "sender_name": "阿明", "sender_type": "ooc", "content": "不应该出现在历史里"},
        {"event_id": "$e2", "sender_name": "阿明", "sender_type": "human", "content": "晚上老街烧烤走起？"},
    ]
    msgs, idx_map = build_arbiter_messages(
        room_id=GROUP_ROOM,
        recent_messages=recent,
        candidates=cands,
        scene_context="老街刚下过雨",
        remaining_ai_turns=2,
    )
    assert "不应该出现在历史里" not in msgs[1]["content"]
    assert "老街刚下过雨" in msgs[1]["content"]
    assert idx_map == {1: "$e1", 2: "$e2"}

    llm_responses: list[dict[str, Any]] = [
        {"decision": "ignore", "reason": "无关过渡语"},
        {
            "decision": "react",
            "primary_account": "Kai (Test)",  # shorthand/display_name normalized
            "reaction_emoji": "🎉",
            "reply_to_msg_index": 1,
            "reason": "恭喜抢票",
        },
        {
            "decision": "reply",
            "primary_account": "luna",
            "followup_account": "kai",
            "reply_to_msg_index": 2,
            "reason": "夜宵邀约适合接力捧哏",
        },
        # Invalid emoji -> safely degrades to ignore
        {
            "decision": "react",
            "primary_account": LUNA_ID,
            "reaction_emoji": "none",
            "reason": "bad emoji",
        },
    ]

    async def _fake_complete_json(messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        _ = messages
        assert kwargs.get("model") == "fast-arbiter-model"
        return llm_responses.pop(0)

    llm.complete_json = _fake_complete_json  # type: ignore[method-assign]

    r_ign = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=recent,
        candidates=cands,
        trigger_event_id="$e2",
        trigger_body="嗯",
    )
    assert r_ign.decision == "ignore"

    r_react = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=recent,
        candidates=cands,
        trigger_event_id="$e2",
        trigger_body="刚抢到演唱会票了！",
    )
    assert r_react.decision == "react"
    assert r_react.primary_account == KAI_ID
    assert r_react.reaction_emoji == "🎉"
    assert r_react.reply_to_event_id == "$e1"

    r_reply = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=recent,
        candidates=cands,
        trigger_event_id="$e2",
        trigger_body="晚上老街烧烤走起？",
    )
    assert r_reply.decision == "reply"
    assert r_reply.primary_account == LUNA_ID
    # Stage 1 never pre-predicts followup from LLM; Stage 2 decides after primary actually speaks
    assert r_reply.followup_account is None
    assert r_reply.reply_to_event_id == "$e2"

    r_bad = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=recent,
        candidates=cands,
        trigger_event_id="$e2",
        trigger_body="测试",
    )
    assert r_bad.decision == "ignore"

    # 4. Stage-2 followup arbitration based on primary's actual bubbles
    post_primary_recent = [
        *recent,
        {"event_id": "$k1", "sender_id": KAI_ID, "sender_name": "Kai (Test)", "sender_type": "ai", "content": "七点半走起"},
        {"event_id": "$k2", "sender_id": KAI_ID, "sender_name": "Kai (Test)", "sender_type": "ai", "content": "Luna围巾别忘了，晚上冷"},
        {"event_id": "$k3", "sender_id": KAI_ID, "sender_name": "Kai (Test)", "sender_type": "ai", "content": "我先过去占座"},
    ]
    f_msgs, f_idx = build_followup_arbiter_messages(
        room_id=GROUP_ROOM,
        primary_speaker_name="Kai (Test)",
        recent_messages=post_primary_recent,
        candidates=[cands[0]],  # Only Luna remaining
        scene_context="老街刚下过雨",
    )
    assert "【刚刚发言的主讲角色】Kai (Test)" in f_msgs[1]["content"]
    assert "Luna围巾别忘了" in f_msgs[1]["content"]
    assert "若主讲刚刚说的内容直接点名" in f_msgs[0]["content"]
    assert f_idx[4] == "$k2"

    llm_responses.extend(
        [
            {"decision": "ignore", "reason": "主讲已说完"},
            {
                "decision": "react",
                "primary_account": LUNA_ID,
                "reaction_emoji": "👍",
                "reply_to_msg_index": 5,
                "reason": "附和靠谱安排",
            },
            {
                "decision": "reply",
                "primary_account": "luna",
                "reply_to_msg_index": 4,  # Specifically quotes bubble $k2 calling out Luna!
                "reason": "Kai 刚点名提醒 Luna 戴围巾，适合 Luna 简短怼回去",
            },
        ]
    )

    f_ign = await arbiter.arbitrate_followup(
        room_id=GROUP_ROOM,
        primary_speaker_name="Kai (Test)",
        recent_messages=post_primary_recent,
        candidates=[cands[0]],
        default_target_event_id="$k3",
    )
    assert f_ign.decision == "ignore"

    f_react = await arbiter.arbitrate_followup(
        room_id=GROUP_ROOM,
        primary_speaker_name="Kai (Test)",
        recent_messages=post_primary_recent,
        candidates=[cands[0]],
        default_target_event_id="$k3",
    )
    assert f_react.decision == "react"
    assert f_react.primary_account == LUNA_ID
    assert f_react.reaction_emoji == "👍"
    assert f_react.reply_to_event_id == "$k3"

    f_reply = await arbiter.arbitrate_followup(
        room_id=GROUP_ROOM,
        primary_speaker_name="Kai (Test)",
        recent_messages=post_primary_recent,
        candidates=[cands[0]],
        default_target_event_id="$k3",
    )
    assert f_reply.decision == "reply"
    assert f_reply.primary_account == LUNA_ID
    assert f_reply.reply_to_event_id == "$k2"


@pytest.mark.asyncio
async def test_group_chat_end_to_end_ignore_react_mention_relay_and_turn_guard(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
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
        # Disable async state reflection calls during deterministic group flow test
        engine.state_machine.llm = None

        arbiter_queue: list[dict[str, Any]] = [
            # $g1 Stage 1 -> ignore
            {"decision": "ignore", "reason": "无关闲聊"},
            # $g2 Stage 1 -> react
            {
                "decision": "react",
                "primary_account": KAI_ID,
                "reaction_emoji": "🍿",
                "reply_to_msg_index": 2,
                "reason": "吃瓜围观",
            },
            # $g3 (@luna explicit mention skips Stage 1) -> Stage 2 ignores after Luna speaks
            {"decision": "ignore", "reason": "Luna 单人回应即可"},
            # $g4 Stage 1 -> Luna primary
            {
                "decision": "reply",
                "primary_account": LUNA_ID,
                "reply_to_msg_index": 6,
                "reason": "夜宵话题由 Luna 主讲",
            },
            # $g4 Stage 2 (after Luna's actual bubbles) -> Kai follows up quoting Luna's last bubble
            {
                "decision": "reply",
                "primary_account": KAI_ID,
                "reason": "顺着 Luna 的提议接力占桌",
            },
            # $g5 (@kai explicit mention skips Stage 1) -> Stage 2 Luna reacts 👍 to Kai's bubble
            {
                "decision": "react",
                "primary_account": LUNA_ID,
                "reaction_emoji": "👍",
                "reason": "给 Kai 的安排点个赞",
            },
        ]

        async def _mock_arbiter_json(messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            _ = (messages, kwargs)
            return arbiter_queue.pop(0)

        generated_calls: list[dict[str, Any]] = []

        async def _mock_generate_reply(**kwargs: Any) -> str:
            generated_calls.append(kwargs)
            char = kwargs["character"]
            if char.account_id == LUNA_ID:
                return "别去阿豪那家太咸了||换巷尾那家吧"
            return "哈哈我下班顺路先去占个桌"

        engine.llm.complete_json = _mock_arbiter_json  # type: ignore[method-assign]
        engine.llm.generate_reply = _mock_generate_reply  # type: ignore[method-assign]

        # 1. Irrelevant chatter -> ignore
        await engine.on_room_message(_make_group_event("$g1", "我去倒杯水", timestamp_ms=1_900_000_001_000))
        assert fake_ipc.sent == []

        # 2. Popcorn/casual -> react
        await engine.on_room_message(_make_group_event("$g2", "楼下大爷跳广场舞太卷了", timestamp_ms=1_900_000_002_000))
        react_cmds = [c for c in fake_ipc.sent if isinstance(c, RoomSendReactionCmd)]
        assert len(react_cmds) == 1
        assert react_cmds[0].account_id == KAI_ID
        assert react_cmds[0].event_id == "$g2"
        assert react_cmds[0].emoji == "🍿"

        # 3. Explicit @mention -> Luna replies directly with m.in_reply_to, Kai does not hijack
        fake_ipc.sent.clear()
        await engine.on_room_message(
            _make_group_event("$g3", "@luna 今天画完稿子没？", mentions=[LUNA_ID], timestamp_ms=1_900_000_003_000)
        )
        text_cmds = [c for c in fake_ipc.sent if isinstance(c, RoomSendTextCmd)]
        assert len(text_cmds) == 2
        assert all(c.account_id == LUNA_ID for c in text_cmds)
        assert text_cmds[0].reply_to == "$g3"
        assert text_cmds[1].reply_to is None
        room_after_mention = await engine.db.get_room(GROUP_ROOM)
        assert room_after_mention is not None and room_after_mention["consecutive_ai_turns"] == 1

        # 4. Lively group topic -> primary (Luna) + followup (Kai) hits max_ai_turns = 2
        fake_ipc.sent.clear()
        generated_calls.clear()
        await engine.on_room_message(_make_group_event("$g4", "今晚大家去吃烧烤吗？", timestamp_ms=1_900_000_004_000))
        text_cmds = [c for c in fake_ipc.sent if isinstance(c, RoomSendTextCmd)]
        assert len(text_cmds) == 3
        # First 2 bubbles from Luna: $g4 is a single trailing message so redundant quote is omitted
        assert text_cmds[0].account_id == LUNA_ID and text_cmds[0].reply_to is None
        assert text_cmds[1].account_id == LUNA_ID and text_cmds[1].reply_to is None
        # 3rd bubble from Kai (followup) quoting Luna's last bubble
        assert text_cmds[2].account_id == KAI_ID
        assert text_cmds[2].reply_to == "$ai_sent_4"
        assert generated_calls[0]["is_direct"] is False and generated_calls[0]["is_followup"] is False
        assert generated_calls[1]["is_direct"] is False and generated_calls[1]["is_followup"] is True

        room_locked = await engine.db.get_room(GROUP_ROOM)
        assert room_locked is not None and room_locked["consecutive_ai_turns"] == 2

        # 5. Hard TurnGuard cap: untracked AI message cannot trigger a 3rd consecutive AI turn
        fake_ipc.sent.clear()
        await engine.on_room_message(
            _make_group_event(
                "$external_ai_msg",
                "我也想吃串！",
                sender_id=KAI_ID,
                sender_name="Kai (Test)",
                visible_to=[LUNA_ID],
                timestamp_ms=1_900_000_005_000,
            )
        )
        assert fake_ipc.sent == []

        # 6. Human message resets consecutive_ai_turns -> 0 and unlocks (+ Stage 2 AI-to-AI react)
        await engine.on_room_message(
            _make_group_event("$g5", "@kai 那九点老地方见！", mentions=[KAI_ID], timestamp_ms=1_900_000_006_000)
        )
        text_cmds = [c for c in fake_ipc.sent if isinstance(c, RoomSendTextCmd)]
        assert len(text_cmds) == 1 and text_cmds[0].account_id == KAI_ID
        followup_reacts = [c for c in fake_ipc.sent if isinstance(c, RoomSendReactionCmd)]
        assert len(followup_reacts) == 1
        assert followup_reacts[0].account_id == LUNA_ID
        assert followup_reacts[0].emoji == "👍"
        assert followup_reacts[0].event_id == "$ai_sent_6"
        room_unlocked = await engine.db.get_room(GROUP_ROOM)
        assert room_unlocked is not None and room_unlocked["consecutive_ai_turns"] == 1
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_multi_account_ai_echo_storm_suppressed(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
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
        engine.state_machine.llm = None

        arbiter_calls = 0

        async def _counting_arbitrate(**kwargs: Any) -> ArbiterResult:
            nonlocal arbiter_calls
            arbiter_calls += 1
            return ArbiterResult(
                decision="reply",
                primary_account=LUNA_ID,
                reply_to_event_id=kwargs.get("trigger_event_id"),
                reason="test",
            )

        async def _mock_reply(**kwargs: Any) -> str:
            _ = kwargs
            return "第一条气泡||第二条气泡"

        async def _mock_followup_ignore(**kwargs: Any) -> ArbiterResult:
            _ = kwargs
            return ArbiterResult(decision="ignore", reason="no followup")

        engine.arbiter.arbitrate = _counting_arbitrate  # type: ignore[method-assign]
        engine.arbiter.arbitrate_followup = _mock_followup_ignore  # type: ignore[method-assign]
        engine.llm.generate_reply = _mock_reply  # type: ignore[method-assign]

        await engine.on_room_message(_make_group_event("$h1", "大家晚上好", timestamp_ms=2001))
        assert arbiter_calls == 1

        # Simulate Kai's Matrix sync echoing back Luna's two sent bubbles ($ai_sent_1, $ai_sent_2)
        await engine.on_room_message(
            _make_group_event(
                "$ai_sent_1",
                "第一条气泡",
                sender_id=LUNA_ID,
                sender_name="Luna (Test)",
                visible_to=[KAI_ID],
                timestamp_ms=2002,
            )
        )
        await engine.on_room_message(
            _make_group_event(
                "$ai_sent_2",
                "第二条气泡",
                sender_id=LUNA_ID,
                sender_name="Luna (Test)",
                visible_to=[KAI_ID],
                timestamp_ms=2003,
            )
        )

        # Zero extra arbiter calls, zero duplicate rows
        assert arbiter_calls == 1
        msgs = await engine.db.get_recent_messages(GROUP_ROOM, limit=10)
        assert len(msgs) == 3
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_high_frequency_human_burst_coalesces_and_preserves_mention(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, AIMEE_GROUP_DEBOUNCE_MS=60)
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
        engine.state_machine.llm = None

        arbiter_invocations: list[dict[str, Any]] = []
        orig_arbitrate = engine.arbiter.arbitrate

        async def _spy_arbitrate(**kwargs: Any) -> ArbiterResult:
            arbiter_invocations.append(kwargs)
            return await orig_arbitrate(**kwargs)

        async def _mock_reply(**kwargs: Any) -> str:
            _ = kwargs
            return "收到啦别刷屏"

        async def _mock_followup_ignore(**kwargs: Any) -> ArbiterResult:
            _ = kwargs
            return ArbiterResult(decision="ignore", reason="no followup")

        engine.arbiter.arbitrate = _spy_arbitrate  # type: ignore[method-assign]
        engine.arbiter.arbitrate_followup = _mock_followup_ignore  # type: ignore[method-assign]
        engine.llm.generate_reply = _mock_reply  # type: ignore[method-assign]

        # Fire 4 rapid human messages concurrently (mention in #2, plain text in #3 and #4)
        burst = [
            _make_group_event("$b1", "在吗", timestamp_ms=3001),
            _make_group_event("$b2", "@luna", mentions=[LUNA_ID], timestamp_ms=3002),
            _make_group_event("$b3", "刚下班好饿", timestamp_ms=3003),
            _make_group_event("$b4", "去不去吃关东煮", timestamp_ms=3004),
        ]
        await asyncio.gather(*(engine.on_room_message(ev) for ev in burst))

        # Only 1 arbitration ran, seeing all 4 burst messages and preserved @luna mention!
        assert len(arbiter_invocations) == 1
        assert LUNA_ID in arbiter_invocations[0]["mentions"]
        assert len(arbiter_invocations[0]["recent_messages"]) == 4

        sent_texts = [c for c in fake_ipc.sent if isinstance(c, RoomSendTextCmd)]
        assert len(sent_texts) == 1
        assert sent_texts[0].account_id == LUNA_ID
        assert sent_texts[0].reply_to == "$b4"
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_human_interruption_cancels_pending_followup(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, AIMEE_GROUP_FOLLOWUP_GAP_S=0.08)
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
        engine.state_machine.llm = None

        decisions = [
            ArbiterResult(
                decision="reply",
                primary_account=LUNA_ID,
                followup_account=KAI_ID,
                reply_to_event_id="$h_first",
                reason="relay",
            ),
            ArbiterResult(decision="ignore", reason="interrupted ack"),
        ]

        async def _mock_arbitrate(**kwargs: Any) -> ArbiterResult:
            _ = kwargs
            return decisions.pop(0)

        async def _mock_reply(**kwargs: Any) -> str:
            return f"reply from {kwargs['character'].chat_name}"

        engine.arbiter.arbitrate = _mock_arbitrate  # type: ignore[method-assign]
        engine.llm.generate_reply = _mock_reply  # type: ignore[method-assign]

        first_task = asyncio.create_task(
            engine.on_room_message(_make_group_event("$h_first", "今晚干嘛", timestamp_ms=4001))
        )
        await asyncio.sleep(0.02)
        # Human interrupts during the 0.08s followup gap
        await engine.on_room_message(_make_group_event("$h_interrupt", "算了我先去开会了", timestamp_ms=4002))
        await first_task

        sent_texts = [c for c in fake_ipc.sent if isinstance(c, RoomSendTextCmd)]
        assert len(sent_texts) == 1
        assert sent_texts[0].account_id == LUNA_ID
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_ooc_plot_twist_updates_scene_without_polluting_perspective(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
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
        engine.state_machine.llm = None

        captured_stage1_inputs: list[dict[str, Any]] = []
        captured_stage2_inputs: list[dict[str, Any]] = []
        captured_prompts: list[list[dict[str, str]]] = []

        async def _mock_complete_json(messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            if "接力判定" in messages[1]["content"]:
                captured_stage2_inputs.append({"user": messages[1]["content"]})
                return {"decision": "ignore", "reason": "单人回复即可"}
            captured_stage1_inputs.append({"user": messages[1]["content"]})
            return {
                "decision": "reply",
                "primary_account": LUNA_ID,
                "reason": "停电剧情触发",
            }

        async def _mock_generate_reply(**kwargs: Any) -> str:
            captured_prompts.append(build_chat_messages(**kwargs))
            return "卧槽怎么突然黑了||我画稿还没保存！"

        engine.llm.complete_json = _mock_complete_json  # type: ignore[method-assign]
        engine.llm.generate_reply = _mock_generate_reply  # type: ignore[method-assign]

        # 1. Standalone OOC updates scene_context, sends clapperboard ack, no text reply
        await engine.on_room_message(
            _make_group_event("$ooc1", "((外面突然下起大暴雨，老街整条街停电了))", timestamp_ms=5001)
        )
        assert len(fake_ipc.sent) == 1
        assert isinstance(fake_ipc.sent[0], RoomSendReactionCmd)
        assert fake_ipc.sent[0].emoji == "🎬"
        assert fake_ipc.sent[0].event_id == "$ooc1"

        room = await engine.db.get_room(GROUP_ROOM)
        assert room is not None
        ctx = json.loads(room["scene_context_json"])
        assert ctx["ooc_directive"] == "外面突然下起大暴雨，老街整条街停电了"

        # 2. Next human IC message receives OOC in scene_context / system prompt, NOT in dialogue history
        fake_ipc.sent.clear()
        await engine.on_room_message(_make_group_event("$ic1", "大家那边也黑了吗？", timestamp_ms=5002))

        assert len(captured_stage1_inputs) == 1
        assert "【当前房间场景/导演设定】" in captured_stage1_inputs[0]["user"]
        assert "老街整条街停电了" in captured_stage1_inputs[0]["user"]
        # Ensure OOC row never appeared as a numbered chat line in either Stage 1 or Stage 2
        assert "[1] 阿明: 外面突然下起大暴雨" not in captured_stage1_inputs[0]["user"]
        assert len(captured_stage2_inputs) == 1
        assert "卧槽怎么突然黑了" in captured_stage2_inputs[0]["user"]
        assert "[1] 阿明: 外面突然下起大暴雨" not in captured_stage2_inputs[0]["user"]

        assert len(captured_prompts) == 1
        sys_msg = captured_prompts[0][0]["content"]
        dialogue_msgs = "\n".join(m["content"] for m in captured_prompts[0][1:])
        assert "【当前正在发生的客观场景事实" in sys_msg
        assert sys_msg.index("【当前正在发生的客观场景事实") > sys_msg.index("【群聊场景】")
        assert "老街整条街停电了" in sys_msg
        assert "老街整条街停电了" not in dialogue_msgs
        assert "大家那边也黑了吗？" in dialogue_msgs

        # 3. Prefix full-width OOC updates scene AND immediately arbitrates on trailing IC text
        fake_ipc.sent.clear()
        await engine.on_room_message(
            _make_group_event("$ooc_prefix", "（（十分钟后来电了，雨也停了）） 终于来电啦！", timestamp_ms=5003)
        )
        room2 = await engine.db.get_room(GROUP_ROOM)
        assert room2 is not None
        assert json.loads(room2["scene_context_json"])["ooc_directive"] == "十分钟后来电了，雨也停了"
        sent_texts = [c for c in fake_ipc.sent if isinstance(c, RoomSendTextCmd)]
        assert len(sent_texts) == 2
        # Arbiter omitted reply_to_msg_index -> no forced redundant quote on immediately preceding message
        assert sent_texts[0].reply_to is None
        read_cmds = [c for c in fake_ipc.sent if isinstance(c, RoomReadCmd)]
        assert len(read_cmds) == 1 and read_cmds[0].event_id == "$ooc_prefix"

        # 4. Clear OOC resets scene directive
        fake_ipc.sent.clear()
        await engine.on_room_message(_make_group_event("$ooc_clear", "((clear))", timestamp_ms=5004))
        room3 = await engine.db.get_room(GROUP_ROOM)
        assert room3 is not None
        assert json.loads(room3["scene_context_json"])["ooc_directive"] == ""
    finally:
        await engine.shutdown()


def test_group_chat_prompt_includes_members_quote_context_and_followup_cue() -> None:
    chars = PersonaLoader(REPO_CHARS_DIR).load_all_characters()
    kai = chars[KAI_ID]
    msgs = build_chat_messages(
        character=kai,
        state={"mood": "轻松", "location": "酒馆", "activity": "看手机", "energy": 88},
        recent_messages=[
            {
                "event_id": "$m1",
                "sender_id": LUNA_ID,
                "sender_name": "Luna (Test)",
                "sender_type": "ai",
                "content": "别去上次那家太咸了",
                "reply_to_id": None,
            },
            {
                "event_id": "$m2",
                "sender_id": HUMAN_ID,
                "sender_name": "阿明",
                "sender_type": "human",
                "content": "那换巷尾那家呗",
                "reply_to_id": "$m1",
            },
        ],
        is_direct=False,
        present_members=["阿明", "Luna (Test)", "Kai (Test)"],
        is_followup=True,
        current_time_str="2026-12-07 周一 12:55（中午）",
        focus_quote="阿明: 那换巷尾那家呗",
    )
    sys_prompt = msgs[0]["content"]
    assert "【当前时间】2026-12-07 周一 12:55（中午）" in sys_prompt
    assert "【群聊场景】" in sys_prompt
    assert "阿明、Luna (Test)、Kai (Test)" in sys_prompt
    assert "顺势接力/捧哏" in sys_prompt
    assert "1 到 2 条简短气泡" in sys_prompt
    assert "禁止在单条气泡内使用换行符" in sys_prompt or "单条气泡内禁止使用换行符" in sys_prompt
    assert "阿明: 那换巷尾那家呗" in sys_prompt
    assert "阿明（回复 Luna (Test)「别去上次那家太咸了」）: 那换巷尾那家呗" in msgs[1]["content"]

    # Primary group chat uses 1-3 bubbles rule rather than DM 2-4 rule
    primary_msgs = build_chat_messages(
        character=kai,
        state=None,
        recent_messages=[],
        is_direct=False,
        present_members=["阿明", "Luna (Test)", "Kai (Test)"],
        is_followup=False,
    )
    assert "1 到 3 条短气泡回复" in primary_msgs[0]["content"]
    assert "2 到 4 条短气泡" not in primary_msgs[0]["content"]

    # Newlines inside LLM replies are split into separate bubbles cleanly,
    # and Chinese overflow merges with `，` instead of an ASCII space
    assert split_bubbles("围巾我戴着呢\n妹妹这事怎么认识的||别让人尴尬", max_bubbles=3) == [
        "围巾我戴着呢",
        "妹妹这事怎么认识的",
        "别让人尴尬",
    ]
    assert split_bubbles("第一句||第二句||七点半我俩先玩着||你要是心里过不去", max_bubbles=3) == [
        "第一句",
        "第二句",
        "七点半我俩先玩着，你要是心里过不去",
    ]

    assert "（" in format_current_time_cn("Asia/Shanghai")
    assert DirectorArbiter().max_tokens == 800

    guard = TurnGuard(max_consecutive_ai_turns=2)
    assert guard.remaining_turns(0) == 2
    assert guard.remaining_turns(1) == 1
    assert guard.remaining_turns(2) == 0


@pytest.mark.asyncio
async def test_arbiter_speaker_fairness_and_optional_quote() -> None:
    cands = _sample_candidates()
    recent = [
        {"event_id": "$h1", "sender_id": HUMAN_ID, "sender_name": "阿明", "sender_type": "human", "content": "晚上玩啥"},
        {"event_id": "$k1", "sender_id": KAI_ID, "sender_name": "Kai (Test)", "sender_type": "ai", "content": "去玩桌游吧"},
        {"event_id": "$h2", "sender_id": HUMAN_ID, "sender_name": "阿明", "sender_type": "human", "content": "几点开桌"},
        {"event_id": "$k2", "sender_id": KAI_ID, "sender_name": "Kai (Test)", "sender_type": "ai", "content": "七点半"},
        {"event_id": "$h3", "sender_id": HUMAN_ID, "sender_name": "阿明", "sender_type": "human", "content": "今天认识了个妹妹"},
    ]
    msgs, _ = build_arbiter_messages(
        room_id=GROUP_ROOM,
        recent_messages=recent,
        candidates=cands,
        remaining_ai_turns=2,
    )
    assert "【最近发言分布】" in msgs[1]["content"]
    assert "已连续主讲 2 轮" in msgs[1]["content"]
    assert "Luna (Test)" in msgs[1]["content"]

    llm = OpenAICompatibleLLMClient(
        base_url="https://llm.example.com/v1",
        api_key="test-key",
        model="chat-model",
    )
    arbiter = DirectorArbiter(llm=llm, arbiter_model="fast-arbiter-model")
    responses: list[dict[str, Any]] = [
        {
            "decision": "reply",
            "primary_account": LUNA_ID,
            "followup_account": KAI_ID,
            "reply_to_msg_index": 5,  # Points to single trailing human message -> suppressed
            "reason": "顺着最新一条接话无需引用",
        },
        {
            "decision": "reply",
            "primary_account": LUNA_ID,
            "followup_account": None,
            "reply_to_msg_index": 1,  # Points to earlier message -> quote preserved
            "reason": "回溯更早的提问需要精准引用",
        },
        {
            "decision": "react",
            "primary_account": KAI_ID,
            "reaction_emoji": "👀",
            "reply_to_msg_index": None,
            "reason": "吃瓜围观",
        },
    ]

    async def _fake_json(prompt_msgs: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        _ = (prompt_msgs, kwargs)
        return responses.pop(0)

    llm.complete_json = _fake_json  # type: ignore[method-assign]

    res_no_quote = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=recent,
        candidates=cands,
        trigger_event_id="$h3",
        trigger_body="今天认识了个妹妹",
    )
    assert res_no_quote.decision == "reply"
    assert res_no_quote.primary_account == LUNA_ID
    assert res_no_quote.followup_account is None
    assert res_no_quote.reply_to_event_id is None

    res_earlier_quote = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=recent,
        candidates=cands,
        trigger_event_id="$h3",
        trigger_body="今天认识了个妹妹",
    )
    assert res_earlier_quote.decision == "reply"
    assert res_earlier_quote.reply_to_event_id == "$h1"

    res_react_fallback = await arbiter.arbitrate(
        room_id=GROUP_ROOM,
        is_direct=False,
        mentions=[],
        recent_messages=recent,
        candidates=cands,
        trigger_event_id="$h3",
        trigger_body="今天认识了个妹妹",
    )
    assert res_react_fallback.decision == "react"
    assert res_react_fallback.reply_to_event_id == "$h3"


@pytest.mark.asyncio
async def test_human_interruption_during_stage2_followup_arbitration_cancels_followup(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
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
        engine.state_machine.llm = None

        stage1_decisions = [
            ArbiterResult(decision="reply", primary_account=LUNA_ID, reason="primary"),
            ArbiterResult(decision="ignore", reason="interrupt ack"),
        ]

        async def _mock_stage1(**kwargs: Any) -> ArbiterResult:
            _ = kwargs
            return stage1_decisions.pop(0)

        async def _slow_stage2(**kwargs: Any) -> ArbiterResult:
            _ = kwargs
            await asyncio.sleep(0.08)
            return ArbiterResult(
                decision="reply",
                primary_account=KAI_ID,
                reply_to_event_id="$ai_sent_1",
                reason="would follow up if uninterrupted",
            )

        async def _mock_reply(**kwargs: Any) -> str:
            return f"reply from {kwargs['character'].chat_name}"

        engine.arbiter.arbitrate = _mock_stage1  # type: ignore[method-assign]
        engine.arbiter.arbitrate_followup = _slow_stage2  # type: ignore[method-assign]
        engine.llm.generate_reply = _mock_reply  # type: ignore[method-assign]

        first_task = asyncio.create_task(
            engine.on_room_message(_make_group_event("$s2_h1", "今晚去哪", timestamp_ms=6001))
        )
        await asyncio.sleep(0.02)
        await engine.on_room_message(_make_group_event("$s2_h2", "先别说了等我五分钟", timestamp_ms=6002))
        await first_task

        sent_texts = [c for c in fake_ipc.sent if isinstance(c, RoomSendTextCmd)]
        assert len(sent_texts) == 1
        assert sent_texts[0].account_id == LUNA_ID
    finally:
        await engine.shutdown()
