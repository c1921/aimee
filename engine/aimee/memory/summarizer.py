from __future__ import annotations

import logging
import time

from aimee.memory.db import Database

logger = logging.getLogger(__name__)


class IdleSummarizer:
    """Compresses idle rooms (>30 min inactivity) into L2 cross-scene memories."""

    def __init__(self, db: Database, idle_threshold_ms: int = 30 * 60 * 1000) -> None:
        self.db = db
        self.idle_threshold_ms = idle_threshold_ms

    async def scan_and_summarize_once(self) -> int:
        cutoff = int(time.time() * 1000) - self.idle_threshold_ms
        cursor = await self.db.conn.execute(
            """
            SELECT room_id
            FROM rooms
            WHERE last_message_at > 0
              AND last_message_at < ?
              AND last_message_at > last_summarized_at
            """,
            (cutoff,),
        )
        rows = await cursor.fetchall()
        for row in rows:
            # TODO: Summarize room messages since last_summarized_at and insert into `memories`.
            logger.debug("room %s eligible for 30m idle episode summarization", row["room_id"])
        return len(rows)
