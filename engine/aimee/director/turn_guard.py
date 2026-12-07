from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TurnDecision:
    allowed: bool
    reason: str


class TurnGuard:
    """Hard loop-prevention lock per room: max consecutive AI turns = 2.

    Tracks per-room `consecutive_ai_turns` (mirrored with SQLite `rooms.consecutive_ai_turns`)
    so AI characters can never fall into an infinite AI-to-AI reply loop. Any human
    message resets the counter to 0 and unlocks AI responses.
    """

    def __init__(self, max_consecutive_ai_turns: int = 2) -> None:
        self.max_consecutive_ai_turns = max(1, int(max_consecutive_ai_turns))
        self._room_turns: dict[str, int] = {}

    def sync_room(self, room_id: str, consecutive_ai_turns: int) -> int:
        val = max(0, int(consecutive_ai_turns))
        self._room_turns[room_id] = val
        return val

    def get_room_turns(self, room_id: str) -> int:
        return self._room_turns.get(room_id, 0)

    def next_count_on_human(self) -> int:
        return 0

    def next_count_on_ai(self, current_count: int) -> int:
        return max(0, int(current_count)) + 1

    def on_human_message(self, room_id: str) -> int:
        self._room_turns[room_id] = 0
        return 0

    def on_ai_turn(self, room_id: str, current_count: int | None = None) -> int:
        base = self._room_turns.get(room_id, 0) if current_count is None else max(0, int(current_count))
        updated = base + 1
        self._room_turns[room_id] = updated
        return updated

    def remaining_turns(self, consecutive_ai_turns: int) -> int:
        return max(0, self.max_consecutive_ai_turns - max(0, int(consecutive_ai_turns)))

    def can_ai_respond(self, is_muted: bool, consecutive_ai_turns: int) -> TurnDecision:
        if is_muted:
            return TurnDecision(allowed=False, reason="room is muted")
        if consecutive_ai_turns >= self.max_consecutive_ai_turns:
            return TurnDecision(
                allowed=False,
                reason=f"consecutive_ai_turns reached limit ({self.max_consecutive_ai_turns})",
            )
        return TurnDecision(allowed=True, reason="ok")

    def can_room_respond(self, room_id: str, *, is_muted: bool = False) -> TurnDecision:
        return self.can_ai_respond(is_muted=is_muted, consecutive_ai_turns=self.get_room_turns(room_id))
