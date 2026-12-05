from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ArbiterResult(BaseModel):
    decision: Literal["ignore", "react", "reply"]
    primary_account: str | None = None
    followup_account: str | None = None
    reaction_emoji: str | None = None
    reason: str = ""


class CandidateBrief(BaseModel):
    account_id: str
    display_name: str
    mood: str
    energy: int
    tags: list[str] = Field(default_factory=list)


class DirectorArbiter:
    """Lightweight model central arbiter (ignore / react / reply)."""

    async def arbitrate(
        self,
        *,
        room_id: str,
        is_direct: bool,
        mentions: list[str],
        recent_messages: list[dict[str, str]],
        candidates: list[CandidateBrief],
    ) -> ArbiterResult:
        if not candidates:
            return ArbiterResult(decision="ignore", reason="no visible candidates")

        # Mentioned character gets priority; DM always routes to visible candidate.
        for account_id in mentions:
            if any(c.account_id == account_id for c in candidates):
                return ArbiterResult(
                    decision="reply",
                    primary_account=account_id,
                    reason="explicitly mentioned",
                )

        if is_direct:
            return ArbiterResult(
                decision="reply",
                primary_account=candidates[0].account_id,
                reason="direct message",
            )

        # TODO: Call configured low-latency arbiter LLM with recent 15 messages & candidate briefs.
        _ = (room_id, recent_messages)
        return ArbiterResult(
            decision="ignore",
            reason="arbiter LLM not configured; defaulting to ignore in group room",
        )
