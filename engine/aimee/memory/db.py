from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import aiosqlite

from aimee.persona.loader import LoadedCharacter, LorebookItem

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS characters (
    account_id      TEXT PRIMARY KEY,
    display_name    TEXT NOT NULL,
    card_path       TEXT NOT NULL,
    pool_policy     TEXT DEFAULT 'auto',
    pool_state      TEXT DEFAULT 'cold',
    last_active_at  INTEGER NOT NULL,
    enabled         INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS character_states (
    account_id      TEXT PRIMARY KEY REFERENCES characters(account_id),
    mood            TEXT NOT NULL,
    location        TEXT NOT NULL,
    activity        TEXT NOT NULL,
    energy          INTEGER DEFAULT 80,
    extra_json      TEXT DEFAULT '{}',
    updated_at      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS relationships (
    account_id      TEXT NOT NULL,
    target_user_id  TEXT NOT NULL,
    affinity        INTEGER DEFAULT 50,
    trust           INTEGER DEFAULT 50,
    dynamic_tag     TEXT DEFAULT '',
    private_notes   TEXT DEFAULT '',
    updated_at      INTEGER NOT NULL,
    PRIMARY KEY (account_id, target_user_id)
);

CREATE TABLE IF NOT EXISTS rooms (
    room_id               TEXT PRIMARY KEY,
    is_direct             INTEGER NOT NULL,
    is_control_room       INTEGER DEFAULT 0,
    is_muted              INTEGER DEFAULT 0,
    consecutive_ai_turns  INTEGER DEFAULT 0,
    last_message_at       INTEGER DEFAULT 0,
    last_summarized_at    INTEGER DEFAULT 0,
    scene_context_json    TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS messages (
    event_id        TEXT PRIMARY KEY,
    room_id         TEXT NOT NULL,
    sender_id       TEXT NOT NULL,
    sender_name     TEXT NOT NULL,
    sender_type     TEXT NOT NULL,
    content         TEXT NOT NULL,
    reply_to_id     TEXT,
    created_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_room_time ON messages(room_id, created_at DESC);

CREATE TABLE IF NOT EXISTS memories (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id      TEXT NOT NULL,
    scope           TEXT NOT NULL,
    source_room_id  TEXT,
    mem_type        TEXT NOT NULL,
    content         TEXT NOT NULL,
    importance      INTEGER DEFAULT 5,
    due_at          INTEGER,
    created_at      INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    content='memories',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TABLE IF NOT EXISTS lorebook_entries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    world_scope     TEXT DEFAULT 'global',
    title           TEXT NOT NULL,
    trigger_keys    TEXT NOT NULL,
    content         TEXT NOT NULL,
    priority        INTEGER DEFAULT 10,
    enabled         INTEGER DEFAULT 1
);
"""


class Database:
    """Single-file SQLite (WAL + FTS5 + optional sqlite-vec) store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self.vec_enabled: bool = False

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._try_load_sqlite_vec()
        await self._conn.executescript(SCHEMA_SQL)
        await self._conn.commit()
        logger.info("database initialized at %s (sqlite_vec=%s)", self.db_path, self.vec_enabled)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    async def _try_load_sqlite_vec(self) -> None:
        try:
            import sqlite_vec  # type: ignore[import-untyped]

            await self.conn.enable_load_extension(True)
            await self.conn.load_extension(sqlite_vec.loadable_path())
            await self.conn.enable_load_extension(False)
            self.vec_enabled = True
        except (ImportError, AttributeError, OSError, aiosqlite.Error) as exc:
            logger.warning("sqlite-vec extension unavailable (%s); continuing with FTS5 only", exc)
            self.vec_enabled = False

    async def upsert_character(self, char: LoadedCharacter) -> None:
        now = int(time.time() * 1000)
        await self.conn.execute(
            """
            INSERT INTO characters (account_id, display_name, card_path, pool_policy, pool_state, last_active_at, enabled)
            VALUES (?, ?, ?, ?, 'cold', ?, 1)
            ON CONFLICT(account_id) DO UPDATE SET
                display_name = excluded.display_name,
                card_path = excluded.card_path,
                pool_policy = excluded.pool_policy
            """,
            (char.account_id, char.display_name, str(char.card_path), char.pool_policy, now),
        )
        await self.conn.execute(
            """
            INSERT INTO character_states (account_id, mood, location, activity, energy, updated_at)
            VALUES (?, ?, ?, ?, 80, ?)
            ON CONFLICT(account_id) DO NOTHING
            """,
            (
                char.account_id,
                char.default_mood,
                char.default_location,
                char.default_activity,
                now,
            ),
        )
        await self.conn.commit()

    async def sync_lorebook(self, entries: list[LorebookItem]) -> None:
        await self.conn.execute("DELETE FROM lorebook_entries")
        for item in entries:
            await self.conn.execute(
                """
                INSERT INTO lorebook_entries (world_scope, title, trigger_keys, content, priority, enabled)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    item.world_scope,
                    item.title,
                    json.dumps(item.trigger_keys, ensure_ascii=False),
                    item.content,
                    item.priority,
                    1 if item.enabled else 0,
                ),
            )
        await self.conn.commit()

    async def ensure_room(self, room_id: str, is_direct: bool, is_control_room: bool = False) -> dict[str, Any]:
        await self.conn.execute(
            """
            INSERT INTO rooms (room_id, is_direct, is_control_room)
            VALUES (?, ?, ?)
            ON CONFLICT(room_id) DO UPDATE SET
                is_direct = excluded.is_direct,
                is_control_room = CASE WHEN excluded.is_control_room = 1 THEN 1 ELSE rooms.is_control_room END
            """,
            (room_id, 1 if is_direct else 0, 1 if is_control_room else 0),
        )
        await self.conn.commit()
        cursor = await self.conn.execute("SELECT * FROM rooms WHERE room_id = ?", (room_id,))
        row = await cursor.fetchone()
        assert row is not None
        return dict(row)

    async def record_message(
        self,
        *,
        event_id: str,
        room_id: str,
        sender_id: str,
        sender_name: str,
        sender_type: str,
        content: str,
        reply_to_id: str | None,
        created_at: int,
    ) -> None:
        await self.conn.execute(
            """
            INSERT OR IGNORE INTO messages
                (event_id, room_id, sender_id, sender_name, sender_type, content, reply_to_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (event_id, room_id, sender_id, sender_name, sender_type, content, reply_to_id, created_at),
        )
        await self.conn.execute(
            "UPDATE rooms SET last_message_at = ? WHERE room_id = ?",
            (created_at, room_id),
        )
        await self.conn.commit()

    async def set_consecutive_ai_turns(self, room_id: str, count: int) -> None:
        await self.conn.execute(
            "UPDATE rooms SET consecutive_ai_turns = ? WHERE room_id = ?",
            (count, room_id),
        )
        await self.conn.commit()

    async def get_recent_messages(self, room_id: str, limit: int = 15) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT event_id, sender_id, sender_name, sender_type, content, reply_to_id, created_at
            FROM messages
            WHERE room_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (room_id, limit),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in reversed(rows)]

    async def update_scene_context(self, room_id: str, patch: dict[str, Any]) -> None:
        cursor = await self.conn.execute(
            "SELECT scene_context_json FROM rooms WHERE room_id = ?",
            (room_id,),
        )
        row = await cursor.fetchone()
        existing: dict[str, Any] = {}
        if row and row["scene_context_json"]:
            existing = json.loads(row["scene_context_json"])
        existing.update(patch)
        await self.conn.execute(
            "UPDATE rooms SET scene_context_json = ? WHERE room_id = ?",
            (json.dumps(existing, ensure_ascii=False), room_id),
        )
        await self.conn.commit()

    async def get_character_state(self, account_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute(
            "SELECT * FROM character_states WHERE account_id = ?",
            (account_id,),
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def search_memories_fts(self, account_id: str, query: str, limit: int = 5) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned:
            return []
        if len(cleaned) < 3:
            cursor = await self.conn.execute(
                """
                SELECT *
                FROM memories
                WHERE account_id = ? AND content LIKE ?
                ORDER BY importance DESC, created_at DESC
                LIMIT ?
                """,
                (account_id, f"%{cleaned}%", limit),
            )
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]

        cursor = await self.conn.execute(
            """
            SELECT m.*
            FROM memories m
            JOIN memories_fts fts ON fts.rowid = m.id
            WHERE m.account_id = ? AND memories_fts MATCH ?
            ORDER BY m.importance DESC, m.created_at DESC
            LIMIT ?
            """,
            (account_id, cleaned, limit),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]
