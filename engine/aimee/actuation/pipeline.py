from __future__ import annotations

import asyncio
import random
import re

from aimee.ipc_client import GatewayIpcClient
from aimee.protocol import RoomReadCmd, RoomSendTextCmd, RoomTypingCmd

_BUBBLE_SPLIT_RE = re.compile(r"\|\||\r?\n+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_END_PUNCTUATION = set("，。！？；：、…,.!?;:~～")


def _join_overflow_bubbles(parts: list[str]) -> str:
    merged = parts[0]
    for nxt in parts[1:]:
        if not nxt:
            continue
        if merged[-1] in _END_PUNCTUATION:
            merged = f"{merged}{nxt}" if _CJK_CHAR_RE.search(merged[-1] + nxt[0]) else f"{merged} {nxt}"
        elif _CJK_CHAR_RE.search(merged[-1]) or _CJK_CHAR_RE.search(nxt[0]):
            merged = f"{merged}，{nxt}"
        else:
            merged = f"{merged} {nxt}"
    return merged


def split_bubbles(raw_text: str, max_bubbles: int = 4) -> list[str]:
    """Splits LLM output separated by `||` or newlines into natural short chat bubbles without losing text."""
    parts = [p.strip() for p in _BUBBLE_SPLIT_RE.split(raw_text) if p.strip()]
    if not parts:
        return []
    if len(parts) <= max_bubbles:
        return parts
    head = parts[: max_bubbles - 1]
    tail = _join_overflow_bubbles(parts[max_bubbles - 1 :])
    return [*head, tail]


class ActuationPipeline:
    """Delivers replies with human-like read delay, dynamic typing duration, and bubble pacing."""

    def __init__(
        self,
        ipc: GatewayIpcClient,
        *,
        read_delay_range: tuple[float, float] = (1.5, 4.0),
        ms_per_char: int = 70,
        min_typing_ms: int = 800,
        max_typing_ms: int = 8000,
        bubble_gap_range: tuple[float, float] = (0.8, 1.6),
        max_bubbles: int = 4,
    ) -> None:
        self.ipc = ipc
        self.read_delay_range = read_delay_range
        self.ms_per_char = ms_per_char
        self.min_typing_ms = min_typing_ms
        self.max_typing_ms = max_typing_ms
        self.bubble_gap_range = bubble_gap_range
        self.max_bubbles = max_bubbles
        self._room_locks: dict[str, asyncio.Lock] = {}

    def _get_room_lock(self, room_id: str) -> asyncio.Lock:
        lock = self._room_locks.get(room_id)
        if lock is None:
            lock = asyncio.Lock()
            self._room_locks[room_id] = lock
        return lock

    def compute_typing_ms(self, text: str) -> int:
        raw_ms = len(text) * self.ms_per_char
        return max(self.min_typing_ms, min(raw_ms, self.max_typing_ms))

    async def send_humanized_reply(
        self,
        *,
        account_id: str,
        room_id: str,
        trigger_event_id: str,
        raw_reply: str,
        reply_to_event_id: str | None = None,
        read_delay_range: tuple[float, float] | None = None,
        skip_read_receipt: bool = False,
        max_bubbles: int | None = None,
    ) -> list[tuple[str, str]]:
        """Executes humanized delivery and returns a list of `(event_id, bubble_text)` pairs."""
        effective_max_bubbles = self.max_bubbles if max_bubbles is None else max(1, max_bubbles)
        bubbles = split_bubbles(raw_reply, max_bubbles=effective_max_bubbles)
        if not bubbles:
            return []

        effective_read_range = (
            self.read_delay_range if read_delay_range is None else read_delay_range
        )
        async with self._get_room_lock(room_id):
            if not skip_read_receipt:
                read_delay = random.uniform(*effective_read_range)
                if read_delay > 0:
                    await asyncio.sleep(read_delay)
                await self.ipc.send_command(
                    RoomReadCmd(account_id=account_id, room_id=room_id, event_id=trigger_event_id)
                )

            sent_bubbles: list[tuple[str, str]] = []
            try:
                for idx, bubble in enumerate(bubbles):
                    typing_ms = self.compute_typing_ms(bubble)
                    await self.ipc.send_command(
                        RoomTypingCmd(
                            account_id=account_id,
                            room_id=room_id,
                            typing=True,
                            timeout_ms=typing_ms + 1000,
                        )
                    )
                    if typing_ms > 0:
                        await asyncio.sleep(typing_ms / 1000.0)

                    ack = await self.ipc.send_command(
                        RoomSendTextCmd(
                            account_id=account_id,
                            room_id=room_id,
                            text=bubble,
                            reply_to=reply_to_event_id if idx == 0 else None,
                        ),
                        wait_ack=True,
                    )
                    if ack and ack.ok and ack.event_id:
                        sent_bubbles.append((ack.event_id, bubble))

                    if idx + 1 < len(bubbles):
                        gap = random.uniform(*self.bubble_gap_range)
                        if gap > 0:
                            await asyncio.sleep(gap)
            finally:
                await self.ipc.send_command(
                    RoomTypingCmd(
                        account_id=account_id,
                        room_id=room_id,
                        typing=False,
                        timeout_ms=0,
                    )
                )

            return sent_bubbles
