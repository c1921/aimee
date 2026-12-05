from __future__ import annotations

import json
from typing import Any

from aimee.memory.db import Database


async def match_lorebook_entries(
    db: Database,
    text: str,
    *,
    scope: str = "global",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Keyword + priority matching against lorebook_entries (vector path ready to merge)."""
    cursor = await db.conn.execute(
        """
        SELECT id, world_scope, title, trigger_keys, content, priority
        FROM lorebook_entries
        WHERE enabled = 1 AND (world_scope = 'global' OR world_scope = ?)
        ORDER BY priority DESC, id ASC
        """,
        (scope,),
    )
    rows = await cursor.fetchall()
    lowered = text.lower()
    matched: list[dict[str, Any]] = []
    for row in rows:
        keys = json.loads(row["trigger_keys"])
        if any(str(k).lower() in lowered for k in keys):
            matched.append(dict(row))
            if len(matched) >= limit:
                break
    return matched
