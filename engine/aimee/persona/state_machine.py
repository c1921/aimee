from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class PersonaStateMachine:
    """Async silent updater for character mood/location/activity/energy and relationships."""

    async def schedule_post_reply_refresh(
        self,
        *,
        account_id: str,
        room_id: str,
        speaker_id: str,
        reply_text: str,
    ) -> None:
        # TODO: Spawn non-blocking small-LLM reflection to update character_states & relationships.
        logger.debug(
            "queued state refresh for account=%s room=%s speaker=%s len=%d",
            account_id,
            room_id,
            speaker_id,
            len(reply_text),
        )
