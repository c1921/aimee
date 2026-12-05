from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Protocol


class ControlActions(Protocol):
    async def reload_personas(self) -> int: ...
    async def inspect_room(self, room_id: str) -> str: ...
    async def get_state(self, account_id: str) -> str: ...
    async def wake_account(self, account_id: str) -> str: ...
    async def set_paused(self, paused: bool) -> str: ...


@dataclass(slots=True)
class CommandResult:
    handled: bool
    reply_text: str | None = None


class ControlRoomHandler:
    """Handles Element X admin control-room commands (/inspect, /state, /wake, /reload, /pause)."""

    async def handle(self, body: str, actions: ControlActions) -> CommandResult:
        text = body.strip()
        if not text.startswith("/"):
            return CommandResult(handled=False)

        parts = shlex.split(text)
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd == "/reload":
            count = await actions.reload_personas()
            return CommandResult(handled=True, reply_text=f"Reloaded {count} character(s).")

        if cmd == "/inspect":
            if not args:
                return CommandResult(handled=True, reply_text="Usage: /inspect <room_id>")
            summary = await actions.inspect_room(args[0])
            return CommandResult(handled=True, reply_text=summary)

        if cmd == "/state":
            if not args:
                return CommandResult(handled=True, reply_text="Usage: /state <account_id>")
            summary = await actions.get_state(args[0])
            return CommandResult(handled=True, reply_text=summary)

        if cmd == "/wake":
            if not args:
                return CommandResult(handled=True, reply_text="Usage: /wake <account_id>")
            msg = await actions.wake_account(args[0])
            return CommandResult(handled=True, reply_text=msg)

        if cmd == "/pause":
            msg = await actions.set_paused(True)
            return CommandResult(handled=True, reply_text=msg)

        if cmd == "/resume":
            msg = await actions.set_paused(False)
            return CommandResult(handled=True, reply_text=msg)

        return CommandResult(
            handled=True,
            reply_text="Unknown command. Supported: /inspect, /state, /wake, /reload, /pause, /resume",
        )
