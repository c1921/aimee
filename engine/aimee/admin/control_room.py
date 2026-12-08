from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Protocol


class ControlActions(Protocol):
    async def reload_personas_report(self, *, reset_state: bool = False) -> str: ...
    async def inspect_overview(self) -> str: ...
    async def inspect_target(self, target: str, *, mentions: list[str] | None = None) -> str: ...
    async def get_character_state_report(
        self,
        target: str,
        *,
        mentions: list[str] | None = None,
    ) -> str: ...
    async def update_character_state_cmd(
        self,
        target: str,
        updates: dict[str, str],
        *,
        sender_id: str = "",
        mentions: list[str] | None = None,
    ) -> str: ...
    async def wake_account(self, target: str, *, mentions: list[str] | None = None) -> str: ...
    async def set_paused(self, paused: bool) -> str: ...
    async def inspect_memories_cmd(
        self,
        target: str,
        query: str = "",
        *,
        mentions: list[str] | None = None,
    ) -> str: ...
    async def summarize_now_cmd(self, room_id: str | None = None) -> str: ...
    async def usage_report_cmd(
        self,
        *,
        window: str = "today",
        target: str = "",
        recent_limit: int = 0,
        mentions: list[str] | None = None,
    ) -> str: ...


@dataclass(slots=True)
class CommandResult:
    handled: bool
    reply_text: str | None = None


_HELP_TEXT = (
    "AIMee Control Room 指令列表（同时支持 `/`、`//` 与 `!` 前缀，推荐用 `!` 避免 Element 客户端拦截弹窗）：\n"
    "• !inspect — 查看引擎状态与已加载角色概览\n"
    "• !inspect @luna — 查看角色内心状态、关系值与统计\n"
    "• !inspect !room_id:domain — 查看房间状态与场景上下文\n"
    "• !state @luna — 查看角色当前状态与关系\n"
    '• !state @luna mood=有点委屈 energy=60 location=便利店 — 修改状态（支持 +/- 相对增减与引号）\n'
    '• !state @luna affinity=+5 trust=75 tag=损友 notes="请客吃了烧烤" — 微调与发言者的关系（可用 target=@user 指定对象）\n'
    "• !reload [--reset-state] — 热重载角色卡与世界书（默认保留已演化状态）\n"
    "• !memories @luna [关键词] — 查看角色 L2 记忆与约定，或测试混合检索（别名 !mem）\n"
    "• !summarize [!room_id] — 手动触发冷场房间 L2 记忆压缩\n"
    "• !usage [today|24h|7d|30d|all] [@luna|!room_id] — 查看 LLM/Embedding 用量、缓存命中率与 Prompt 构成\n"
    "• !usage recent [N] [@luna|!room_id] — 查看最近 N 次（默认 5，上限 20）单笔调用明细\n"
    "• !pause [on|off] — 暂停或恢复引擎自动回复\n"
    "• !resume — 恢复引擎自动回复\n"
    "• !wake @luna — 手动唤醒角色至网关热池\n"
    "• !help — 显示本帮助"
)

_ALLOWED_STATE_KEYS = {
    "mood",
    "location",
    "activity",
    "energy",
    "affinity",
    "trust",
    "tag",
    "dynamic_tag",
    "notes",
    "private_notes",
    "target",
    "user",
}

_USAGE_WINDOWS = {"today", "24h", "7d", "30d", "all"}
_USAGE_HELP = (
    "Usage: !usage [today|24h|7d|30d|all] [@char|!room_id] "
    "或 !usage recent [1-20] [@char|!room_id]"
)


def _tokenize_command(text: str) -> list[str]:
    normalized = (
        text.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .strip()
    )
    try:
        return shlex.split(normalized)
    except ValueError:
        return normalized.split()


class ControlRoomHandler:
    """Handles Element X admin control-room commands (/inspect, /state, /reload, /pause, /resume, /wake, /help)."""

    async def handle(
        self,
        body: str,
        actions: ControlActions,
        *,
        sender_id: str = "",
        mentions: list[str] | None = None,
    ) -> CommandResult:
        text = body.strip()
        if not text.startswith(("/", "!")):
            return CommandResult(handled=False)

        parts = _tokenize_command(text)
        if not parts:
            return CommandResult(handled=False)

        raw_cmd = parts[0].lower()
        if raw_cmd.startswith("//"):
            cmd = "/" + raw_cmd.lstrip("/")
        elif raw_cmd.startswith("!"):
            cmd = "/" + raw_cmd[1:]
        else:
            cmd = raw_cmd
        args = parts[1:]

        if cmd == "/help":
            return CommandResult(handled=True, reply_text=_HELP_TEXT)

        if cmd == "/reload":
            reset_state = "--reset-state" in args
            unknown_flags = [a for a in args if a != "--reset-state"]
            if unknown_flags:
                return CommandResult(
                    handled=True,
                    reply_text="Usage: /reload [--reset-state]",
                )
            report = await actions.reload_personas_report(reset_state=reset_state)
            return CommandResult(handled=True, reply_text=report)

        if cmd == "/inspect":
            if not args:
                summary = await actions.inspect_overview()
                return CommandResult(handled=True, reply_text=summary)
            target = " ".join(args).rstrip(":：").strip()
            summary = await actions.inspect_target(target, mentions=mentions)
            return CommandResult(handled=True, reply_text=summary)

        if cmd == "/state":
            if not args:
                return CommandResult(
                    handled=True,
                    reply_text="Usage: /state <@character> [mood=... location=... activity=... energy=... affinity=... trust=...]",
                )
            first_kv_idx = next((idx for idx, tok in enumerate(args) if "=" in tok), len(args))
            target_tokens = args[:first_kv_idx]
            kv_tokens = args[first_kv_idx:]
            if not target_tokens:
                return CommandResult(
                    handled=True,
                    reply_text="Usage: /state <@character> [mood=... location=... activity=... energy=... affinity=... trust=...]",
                )

            target = " ".join(target_tokens).rstrip(":：").strip()
            if not kv_tokens:
                summary = await actions.get_character_state_report(target, mentions=mentions)
                return CommandResult(handled=True, reply_text=summary)

            updates: dict[str, str] = {}
            bad_tokens: list[str] = []
            for token in kv_tokens:
                if "=" not in token:
                    bad_tokens.append(token)
                    continue
                key, value = token.split("=", 1)
                key_low = key.strip().lower()
                if key_low not in _ALLOWED_STATE_KEYS:
                    bad_tokens.append(token)
                    continue
                updates[key_low] = value.strip()

            if bad_tokens or not updates:
                return CommandResult(
                    handled=True,
                    reply_text=(
                        f"无效的参数：{', '.join(bad_tokens) or '空'}。\n"
                        "支持字段：mood, location, activity, energy, affinity, trust, tag, notes, target"
                    ),
                )

            msg = await actions.update_character_state_cmd(
                target,
                updates,
                sender_id=sender_id,
                mentions=mentions,
            )
            return CommandResult(handled=True, reply_text=msg)

        if cmd == "/wake":
            if not args:
                return CommandResult(handled=True, reply_text="Usage: /wake <@character>")
            target = " ".join(args).rstrip(":：").strip()
            msg = await actions.wake_account(target, mentions=mentions)
            return CommandResult(handled=True, reply_text=msg)

        if cmd == "/pause":
            if args and args[0].lower() in {"off", "false", "0", "resume"}:
                msg = await actions.set_paused(False)
            elif not args or args[0].lower() in {"on", "true", "1"}:
                msg = await actions.set_paused(True)
            else:
                return CommandResult(handled=True, reply_text="Usage: /pause [on|off]")
            return CommandResult(handled=True, reply_text=msg)

        if cmd == "/resume":
            msg = await actions.set_paused(False)
            return CommandResult(handled=True, reply_text=msg)

        if cmd in {"/memories", "/mem"}:
            if not args:
                return CommandResult(
                    handled=True,
                    reply_text="Usage: /memories <@character> [query]",
                )
            target = args[0].rstrip(":：").strip()
            query = " ".join(args[1:]).strip()
            report = await actions.inspect_memories_cmd(target, query, mentions=mentions)
            return CommandResult(handled=True, reply_text=report)

        if cmd == "/summarize":
            room_id = args[0].strip() if args else None
            report = await actions.summarize_now_cmd(room_id=room_id)
            return CommandResult(handled=True, reply_text=report)

        if cmd == "/usage":
            window = "today"
            window_seen = False
            recent_mode = bool(args) and args[0].lower() == "recent"
            recent_limit = 5 if recent_mode else 0
            count: int | None = None
            target_tokens: list[str] = []
            rest = args[1:] if recent_mode else args

            for token in rest:
                lowered = token.lower()
                if lowered == "recent":
                    return CommandResult(handled=True, reply_text=_USAGE_HELP)
                if lowered in _USAGE_WINDOWS:
                    if recent_mode or window_seen:
                        return CommandResult(handled=True, reply_text=_USAGE_HELP)
                    window_seen = True
                    window = lowered
                    continue
                is_integer = token.isdigit() or (
                    token.startswith(("-", "+")) and token[1:].isdigit()
                )
                if is_integer:
                    if not recent_mode or count is not None:
                        return CommandResult(handled=True, reply_text=_USAGE_HELP)
                    count = int(token)
                    if count <= 0:
                        return CommandResult(handled=True, reply_text=_USAGE_HELP)
                    continue
                if token.startswith(("-", "/")):
                    return CommandResult(handled=True, reply_text=_USAGE_HELP)
                target_tokens.append(token)

            if count is not None:
                recent_limit = min(20, count)
            target = " ".join(target_tokens).rstrip(":：").strip()
            report = await actions.usage_report_cmd(
                window=window,
                target=target,
                recent_limit=recent_limit,
                mentions=mentions,
            )
            return CommandResult(handled=True, reply_text=report)

        return CommandResult(
            handled=True,
            reply_text=(
                "Unknown command. Supported: "
                "/inspect, /state, /memories, /summarize, /usage, /reload, /pause, /resume, /wake, /help"
            ),
        )
