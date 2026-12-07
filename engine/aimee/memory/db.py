from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import aiosqlite

from aimee.persona.loader import LoadedCharacter, LorebookItem

logger = logging.getLogger(__name__)


def _clamp(value: int, low: int = 0, high: int = 100) -> int:
    return max(low, min(high, value))


def _next_timestamp_ms(prev_ts: int = 0) -> int:
    return max(int(time.time() * 1000), prev_ts + 1)


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
PRAGMA synchronous = NORMAL;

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
        self._write_lock = asyncio.Lock()
        self.vec_enabled: bool = False
        self.journal_mode: str = ""

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._try_load_sqlite_vec()
        await self._conn.executescript(SCHEMA_SQL)
        await self._conn.execute("PRAGMA foreign_keys = ON;")
        await self._conn.execute("PRAGMA busy_timeout = 5000;")
        await self._conn.execute("PRAGMA synchronous = NORMAL;")
        cursor = await self._conn.execute("PRAGMA journal_mode;")
        row = await cursor.fetchone()
        self.journal_mode = str(row[0]).lower() if row else ""
        await self._conn.commit()
        logger.info(
            "database initialized at %s (journal_mode=%s, sqlite_vec=%s)",
            self.db_path,
            self.journal_mode,
            self.vec_enabled,
        )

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

    # ------------------------------------------------------------------
    # characters & character_states
    # ------------------------------------------------------------------

    async def upsert_character(self, char: LoadedCharacter) -> None:
        now = int(time.time() * 1000)
        default_energy = _clamp(int(getattr(char, "default_energy", 80)))
        async with self._write_lock:
            await self.conn.execute(
                """
                INSERT INTO characters (account_id, display_name, card_path, pool_policy, pool_state, last_active_at, enabled)
                VALUES (?, ?, ?, ?, 'cold', ?, 1)
                ON CONFLICT(account_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    card_path = excluded.card_path,
                    pool_policy = excluded.pool_policy,
                    enabled = 1
                """,
                (char.account_id, char.display_name, str(char.card_path), char.pool_policy, now),
            )
            await self.conn.execute(
                """
                INSERT INTO character_states (account_id, mood, location, activity, energy, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO NOTHING
                """,
                (
                    char.account_id,
                    char.default_mood,
                    char.default_location,
                    char.default_activity,
                    default_energy,
                    now,
                ),
            )
            await self.conn.commit()

    async def sync_enabled_characters(self, active_account_ids: set[str]) -> None:
        async with self._write_lock:
            if not active_account_ids:
                await self.conn.execute("UPDATE characters SET enabled = 0")
            else:
                placeholders = ",".join("?" for _ in active_account_ids)
                ids = sorted(active_account_ids)
                await self.conn.execute(
                    f"UPDATE characters SET enabled = 0 WHERE account_id NOT IN ({placeholders})",
                    ids,
                )
                await self.conn.execute(
                    f"UPDATE characters SET enabled = 1 WHERE account_id IN ({placeholders})",
                    ids,
                )
            await self.conn.commit()

    async def get_character(self, account_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute(
            "SELECT * FROM characters WHERE account_id = ?",
            (account_id,),
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def list_characters(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM characters"
        if enabled_only:
            query += " WHERE enabled = 1"
        query += " ORDER BY account_id ASC"
        cursor = await self.conn.execute(query)
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def touch_character_active(self, account_id: str) -> None:
        now = int(time.time() * 1000)
        async with self._write_lock:
            await self.conn.execute(
                "UPDATE characters SET last_active_at = ? WHERE account_id = ?",
                (now, account_id),
            )
            await self.conn.commit()

    async def set_character_pool_state(self, account_id: str, pool_state: str) -> None:
        async with self._write_lock:
            await self.conn.execute(
                "UPDATE characters SET pool_state = ? WHERE account_id = ?",
                (pool_state, account_id),
            )
            await self.conn.commit()

    async def get_character_state(self, account_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute(
            "SELECT * FROM character_states WHERE account_id = ?",
            (account_id,),
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def update_character_state(
        self,
        account_id: str,
        *,
        mood: str | None = None,
        location: str | None = None,
        activity: str | None = None,
        energy: int | None = None,
        energy_delta: int | None = None,
        extra_patch: dict[str, Any] | None = None,
        expected_updated_at: int | None = None,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Updates character_states with optional optimistic concurrency check."""
        async with self._write_lock:
            cursor = await self.conn.execute(
                "SELECT * FROM character_states WHERE account_id = ?",
                (account_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return False, None

            current = dict(row)
            prev_ts = int(current["updated_at"])
            if expected_updated_at is not None and prev_ts != expected_updated_at:
                return False, current

            new_mood = mood.strip() if isinstance(mood, str) and mood.strip() else str(current["mood"])
            new_location = (
                location.strip()
                if isinstance(location, str) and location.strip()
                else str(current["location"])
            )
            new_activity = (
                activity.strip()
                if isinstance(activity, str) and activity.strip()
                else str(current["activity"])
            )

            cur_energy = int(current["energy"])
            if energy is not None:
                new_energy = _clamp(int(energy))
            elif energy_delta is not None:
                new_energy = _clamp(cur_energy + int(energy_delta))
            else:
                new_energy = cur_energy

            extra: dict[str, Any] = {}
            if current.get("extra_json"):
                try:
                    extra = json.loads(current["extra_json"])
                except json.JSONDecodeError:
                    extra = {}
            if extra_patch:
                extra.update(extra_patch)

            next_ts = _next_timestamp_ms(prev_ts)
            extra_str = json.dumps(extra, ensure_ascii=False)
            await self.conn.execute(
                """
                UPDATE character_states
                SET mood = ?, location = ?, activity = ?, energy = ?, extra_json = ?, updated_at = ?
                WHERE account_id = ?
                """,
                (new_mood, new_location, new_activity, new_energy, extra_str, next_ts, account_id),
            )
            await self.conn.commit()
            return True, {
                "account_id": account_id,
                "mood": new_mood,
                "location": new_location,
                "activity": new_activity,
                "energy": new_energy,
                "extra_json": extra_str,
                "updated_at": next_ts,
            }

    async def reset_character_state(self, char: LoadedCharacter) -> dict[str, Any]:
        default_energy = _clamp(int(getattr(char, "default_energy", 80)))
        async with self._write_lock:
            cursor = await self.conn.execute(
                "SELECT updated_at FROM character_states WHERE account_id = ?",
                (char.account_id,),
            )
            row = await cursor.fetchone()
            prev_ts = int(row["updated_at"]) if row else 0
            next_ts = _next_timestamp_ms(prev_ts)
            await self.conn.execute(
                """
                INSERT INTO character_states (account_id, mood, location, activity, energy, extra_json, updated_at)
                VALUES (?, ?, ?, ?, ?, '{}', ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    mood = excluded.mood,
                    location = excluded.location,
                    activity = excluded.activity,
                    energy = excluded.energy,
                    extra_json = '{}',
                    updated_at = excluded.updated_at
                """,
                (
                    char.account_id,
                    char.default_mood,
                    char.default_location,
                    char.default_activity,
                    default_energy,
                    next_ts,
                ),
            )
            await self.conn.commit()
            return {
                "account_id": char.account_id,
                "mood": char.default_mood,
                "location": char.default_location,
                "activity": char.default_activity,
                "energy": default_energy,
                "extra_json": "{}",
                "updated_at": next_ts,
            }

    # ------------------------------------------------------------------
    # relationships
    # ------------------------------------------------------------------

    async def get_relationship(self, account_id: str, target_user_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute(
            """
            SELECT * FROM relationships
            WHERE account_id = ? AND target_user_id = ?
            """,
            (account_id, target_user_id),
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def list_relationships(self, account_id: str) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT * FROM relationships
            WHERE account_id = ?
            ORDER BY updated_at DESC, target_user_id ASC
            """,
            (account_id,),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def upsert_relationship(
        self,
        account_id: str,
        target_user_id: str,
        *,
        affinity: int | None = None,
        trust: int | None = None,
        dynamic_tag: str | None = None,
        private_notes: str | None = None,
    ) -> dict[str, Any]:
        """Creates or updates a character->user relationship with absolute values."""
        async with self._write_lock:
            cursor = await self.conn.execute(
                """
                SELECT * FROM relationships
                WHERE account_id = ? AND target_user_id = ?
                """,
                (account_id, target_user_id),
            )
            row = await cursor.fetchone()
            prev = dict(row) if row else None
            prev_ts = int(prev["updated_at"]) if prev else 0

            new_affinity = _clamp(
                int(affinity) if affinity is not None else int(prev["affinity"] if prev else 50)
            )
            new_trust = _clamp(
                int(trust) if trust is not None else int(prev["trust"] if prev else 50)
            )
            new_tag = (
                dynamic_tag.strip()
                if dynamic_tag is not None
                else str(prev["dynamic_tag"] if prev else "")
            )
            new_notes = (
                private_notes.strip()
                if private_notes is not None
                else str(prev["private_notes"] if prev else "")
            )
            next_ts = _next_timestamp_ms(prev_ts)

            await self.conn.execute(
                """
                INSERT INTO relationships
                    (account_id, target_user_id, affinity, trust, dynamic_tag, private_notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, target_user_id) DO UPDATE SET
                    affinity = excluded.affinity,
                    trust = excluded.trust,
                    dynamic_tag = excluded.dynamic_tag,
                    private_notes = excluded.private_notes,
                    updated_at = excluded.updated_at
                """,
                (account_id, target_user_id, new_affinity, new_trust, new_tag, new_notes, next_ts),
            )
            await self.conn.commit()
            return {
                "account_id": account_id,
                "target_user_id": target_user_id,
                "affinity": new_affinity,
                "trust": new_trust,
                "dynamic_tag": new_tag,
                "private_notes": new_notes,
                "updated_at": next_ts,
            }

    async def apply_relationship_delta(
        self,
        account_id: str,
        target_user_id: str,
        *,
        affinity_delta: int = 0,
        trust_delta: int = 0,
        dynamic_tag: str | None = None,
        private_notes: str | None = None,
        expected_updated_at: int | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Applies incremental affinity/trust deltas with optional optimistic concurrency check."""
        async with self._write_lock:
            cursor = await self.conn.execute(
                """
                SELECT * FROM relationships
                WHERE account_id = ? AND target_user_id = ?
                """,
                (account_id, target_user_id),
            )
            row = await cursor.fetchone()
            prev = dict(row) if row else None
            prev_ts = int(prev["updated_at"]) if prev else 0

            if expected_updated_at is not None and prev_ts != expected_updated_at:
                assert prev is not None
                return False, prev

            base_affinity = int(prev["affinity"]) if prev else 50
            base_trust = int(prev["trust"]) if prev else 50
            new_affinity = _clamp(base_affinity + int(affinity_delta))
            new_trust = _clamp(base_trust + int(trust_delta))
            new_tag = (
                dynamic_tag.strip()
                if isinstance(dynamic_tag, str) and dynamic_tag.strip()
                else str(prev["dynamic_tag"] if prev else "")
            )
            new_notes = (
                private_notes.strip()
                if isinstance(private_notes, str) and private_notes.strip()
                else str(prev["private_notes"] if prev else "")
            )
            next_ts = _next_timestamp_ms(prev_ts)

            await self.conn.execute(
                """
                INSERT INTO relationships
                    (account_id, target_user_id, affinity, trust, dynamic_tag, private_notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, target_user_id) DO UPDATE SET
                    affinity = excluded.affinity,
                    trust = excluded.trust,
                    dynamic_tag = excluded.dynamic_tag,
                    private_notes = excluded.private_notes,
                    updated_at = excluded.updated_at
                """,
                (account_id, target_user_id, new_affinity, new_trust, new_tag, new_notes, next_ts),
            )
            await self.conn.commit()
            return True, {
                "account_id": account_id,
                "target_user_id": target_user_id,
                "affinity": new_affinity,
                "trust": new_trust,
                "dynamic_tag": new_tag,
                "private_notes": new_notes,
                "updated_at": next_ts,
            }

    # ------------------------------------------------------------------
    # lorebook, rooms, messages, memories
    # ------------------------------------------------------------------

    async def sync_lorebook(self, entries: list[LorebookItem]) -> None:
        async with self._write_lock:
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

    async def get_room(self, room_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute("SELECT * FROM rooms WHERE room_id = ?", (room_id,))
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def ensure_room(
        self,
        room_id: str,
        is_direct: bool,
        is_control_room: bool = False,
    ) -> dict[str, Any]:
        async with self._write_lock:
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
        async with self._write_lock:
            await self.conn.execute(
                """
                INSERT OR IGNORE INTO messages
                    (event_id, room_id, sender_id, sender_name, sender_type, content, reply_to_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (event_id, room_id, sender_id, sender_name, sender_type, content, reply_to_id, created_at),
            )
            await self.conn.execute(
                "UPDATE rooms SET last_message_at = MAX(last_message_at, ?) WHERE room_id = ?",
                (created_at, room_id),
            )
            await self.conn.commit()

    async def set_consecutive_ai_turns(self, room_id: str, count: int) -> None:
        async with self._write_lock:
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
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            (room_id, limit),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in reversed(rows)]

    async def count_room_messages(self, room_id: str) -> int:
        cursor = await self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE room_id = ?",
            (room_id,),
        )
        row = await cursor.fetchone()
        return int(row["cnt"]) if row else 0

    async def count_character_messages(self, account_id: str) -> int:
        cursor = await self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM messages WHERE sender_id = ? AND sender_type = 'ai'",
            (account_id,),
        )
        row = await cursor.fetchone()
        return int(row["cnt"]) if row else 0

    async def get_known_sender_names(self) -> dict[str, str]:
        """Returns latest observed non-empty sender_name for each sender_id."""
        cursor = await self.conn.execute(
            """
            SELECT m.sender_id, m.sender_name
            FROM messages m
            INNER JOIN (
                SELECT sender_id, MAX(rowid) AS max_rowid
                FROM messages
                WHERE sender_name IS NOT NULL AND TRIM(sender_name) != ''
                GROUP BY sender_id
            ) latest ON latest.max_rowid = m.rowid
            """
        )
        rows = await cursor.fetchall()
        return {str(r["sender_id"]): str(r["sender_name"]) for r in rows}

    async def update_scene_context(self, room_id: str, patch: dict[str, Any]) -> None:
        async with self._write_lock:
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

    async def search_memories_fts(
        self,
        account_id: str,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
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
