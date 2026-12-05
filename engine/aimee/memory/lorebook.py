from __future__ import annotations

import json
from typing import Any

from aimee.memory.db import Database


async def match_lorebook_entries(
    db: Database,
    text: str,
    *,
    scope: str = "global",
    character_id: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Keyword + priority matching against lorebook_entries (global, room, and character scopes)."""
    scopes = ["global", scope]
    if character_id:
        scopes.append(f"character:{character_id}")
    unique_scopes = list(dict.fromkeys(scopes))
    placeholders = ",".join("?" for _ in unique_scopes)

    cursor = await db.conn.execute(
        f"""
        SELECT id, world_scope, title, trigger_keys, content, priority
        FROM lorebook_entries
        WHERE enabled = 1 AND world_scope IN ({placeholders})
        ORDER BY priority DESC, id ASC
        """,
        unique_scopes,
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
