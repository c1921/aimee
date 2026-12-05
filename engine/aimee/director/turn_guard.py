from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TurnDecision:
    allowed: bool
    reason: str


class TurnGuard:
    """Hard loop-prevention lock per room: max consecutive AI turns = 2."""

    def __init__(self, max_consecutive_ai_turns: int = 2) -> None:
        self.max_consecutive_ai_turns = max_consecutive_ai_turns

    def next_count_on_human(self) -> int:
        return 0

    def next_count_on_ai(self, current_count: int) -> int:
        return current_count + 1

    def can_ai_respond(self, is_muted: bool, consecutive_ai_turns: int) -> TurnDecision:
        if is_muted:
            return TurnDecision(allowed=False, reason="room is muted")
        if consecutive_ai_turns >= self.max_consecutive_ai_turns:
            return TurnDecision(
                allowed=False,
                reason=f"consecutive_ai_turns reached limit ({self.max_consecutive_ai_turns})",
            )
        return TurnDecision(allowed=True, reason="ok")
