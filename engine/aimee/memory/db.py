from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import aiosqlite

from aimee.llm.usage import UsageRecord
from aimee.memory.embeddings import is_zero_vector, serialize_float32
from aimee.persona.loader import LoadedCharacter, LorebookItem

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-zA-Z0-9_]+")
_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_CJK_STOPWORDS = frozenset(
    "的了是在我你他她它吗呢吧啊嘛就也都还很要会可以这那说有和跟去到个什么怎么那个这个一下"
)


def _clamp(value: int, low: int = 0, high: int = 100) -> int:
    return max(low, min(high, value))


def _next_timestamp_ms(prev_ts: int = 0) -> int:
    return max(int(time.time() * 1000), prev_ts + 1)


_PROMPT_SECTION_KEYS = (
    "persona_core",
    "state_time",
    "relationship",
    "lorebook",
    "memories",
    "promises",
    "cross_room",
    "group_rules",
    "examples_and_post",
    "ooc",
    "format_rules",
    "proactive_directive",
)


def _parse_json_object(raw: Any) -> dict[str, Any]:
    """Parses a JSON object string, returning an empty dict for malformed input."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _cache_hit_rate(
    cached_tokens: int,
    reported_calls: int,
    reported_prompt_tokens: int,
) -> float | None:
    """Chat-only cache hit rate; `None` when the provider never reported cache fields."""
    if reported_calls <= 0 or reported_prompt_tokens <= 0:
        return None
    return round(min(1.0, cached_tokens / reported_prompt_tokens), 4)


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
    target_user_id  TEXT DEFAULT '',
    status          TEXT DEFAULT 'active',
    triggered_at    INTEGER DEFAULT 0,
    dedup_key       TEXT DEFAULT '',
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
    enabled         INTEGER DEFAULT 1,
    constant        INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS kv_meta (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS room_participants (
    room_id         TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    role            TEXT NOT NULL DEFAULT 'unknown',
    last_seen_at    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (room_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_room_participants_user
    ON room_participants(user_id, room_id);

CREATE TABLE IF NOT EXISTS proactive_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id      TEXT NOT NULL,
    room_id         TEXT NOT NULL,
    target_user_id  TEXT DEFAULT '',
    trigger_type    TEXT NOT NULL,
    memory_id       INTEGER,
    local_date      TEXT NOT NULL,
    sent_event_id   TEXT DEFAULT '',
    created_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proactive_logs_acc_date
    ON proactive_logs(account_id, local_date);
CREATE INDEX IF NOT EXISTS idx_proactive_logs_acc_time
    ON proactive_logs(account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS llm_usage_logs (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at              INTEGER NOT NULL,
    local_date              TEXT NOT NULL,
    call_type               TEXT NOT NULL,
    endpoint_kind           TEXT NOT NULL DEFAULT 'chat',
    account_id              TEXT NOT NULL DEFAULT '',
    room_id                 TEXT NOT NULL DEFAULT '',
    event_id                TEXT NOT NULL DEFAULT '',
    request_id              TEXT NOT NULL DEFAULT '',
    request_model           TEXT NOT NULL DEFAULT '',
    response_model          TEXT NOT NULL DEFAULT '',
    temperature             REAL,
    max_tokens              INTEGER,
    json_mode               INTEGER NOT NULL DEFAULT 0,
    success                 INTEGER NOT NULL DEFAULT 1,
    http_status             INTEGER,
    finish_reason           TEXT NOT NULL DEFAULT '',
    attempts                INTEGER NOT NULL DEFAULT 1,
    elapsed_ms              INTEGER NOT NULL DEFAULT 0,
    tokens_per_sec          REAL,
    input_messages_count    INTEGER NOT NULL DEFAULT 0,
    input_chars             INTEGER NOT NULL DEFAULT 0,
    output_chars            INTEGER NOT NULL DEFAULT 0,
    prompt_tokens           INTEGER,
    completion_tokens       INTEGER,
    total_tokens            INTEGER,
    cached_tokens           INTEGER,
    cache_creation_tokens   INTEGER,
    cache_miss_tokens       INTEGER,
    cache_hit_rate          REAL,
    reasoning_tokens        INTEGER,
    visible_completion_tokens INTEGER,
    prompt_breakdown_json   TEXT NOT NULL DEFAULT '{}',
    raw_usage_json          TEXT NOT NULL DEFAULT '{}',
    error_type              TEXT NOT NULL DEFAULT '',
    error_message           TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_created
    ON llm_usage_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_llm_usage_date_type
    ON llm_usage_logs(local_date, call_type);
CREATE INDEX IF NOT EXISTS idx_llm_usage_account_time
    ON llm_usage_logs(account_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_llm_usage_room_time
    ON llm_usage_logs(room_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_llm_usage_model_time
    ON llm_usage_logs(request_model, created_at DESC);
"""


class Database:
    """Single-file SQLite (WAL + FTS5 + optional sqlite-vec) store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()
        self.vec_enabled: bool = False
        self.journal_mode: str = ""
        self._vec_dim: int = 0
        self._vec_tables_ready: bool = False

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._try_load_sqlite_vec()
        await self._conn.executescript(SCHEMA_SQL)
        await self._run_migrations()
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

    async def _run_migrations(self) -> None:
        """Applies additive column/index migrations safely for existing SQLite databases."""
        cursor = await self.conn.execute("PRAGMA table_info(memories)")
        mem_cols = {str(r["name"]) for r in await cursor.fetchall()}
        migrations = [
            ("target_user_id", "ALTER TABLE memories ADD COLUMN target_user_id TEXT DEFAULT ''"),
            ("status", "ALTER TABLE memories ADD COLUMN status TEXT DEFAULT 'active'"),
            ("triggered_at", "ALTER TABLE memories ADD COLUMN triggered_at INTEGER DEFAULT 0"),
            ("dedup_key", "ALTER TABLE memories ADD COLUMN dedup_key TEXT DEFAULT ''"),
        ]
        for col, ddl in migrations:
            if col not in mem_cols:
                await self.conn.execute(ddl)

        cursor = await self.conn.execute("PRAGMA table_info(lorebook_entries)")
        lore_cols = {str(r["name"]) for r in await cursor.fetchall()}
        if "constant" not in lore_cols:
            await self.conn.execute("ALTER TABLE lorebook_entries ADD COLUMN constant INTEGER DEFAULT 0")

        await self.conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_account_type_status
                ON memories(account_id, mem_type, status, created_at DESC)
            """
        )
        await self.conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_due
                ON memories(mem_type, status, due_at)
            """
        )
        await self.conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memories_dedup
                ON memories(account_id, dedup_key)
            """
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
    # kv_meta & sqlite-vec lifecycle
    # ------------------------------------------------------------------

    async def get_meta(self, key: str) -> str | None:
        cursor = await self.conn.execute("SELECT value FROM kv_meta WHERE key = ?", (key,))
        row = await cursor.fetchone()
        return str(row["value"]) if row else None

    async def set_meta(self, key: str, value: str) -> None:
        async with self._write_lock:
            await self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value) VALUES (?, ?)",
                (key, value),
            )
            await self.conn.commit()

    async def _table_exists(self, table_name: str) -> bool:
        cursor = await self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = ? AND type IN ('table', 'view')",
            (table_name,),
        )
        return (await cursor.fetchone()) is not None

    async def ensure_vector_tables(self, signature: str, dim: int) -> bool:
        """Ensures `memories_vec` and `lorebook_vec` match the active embedding signature & dim.

        Returns True when tables were created or rebuilt and callers should backfill vectors.
        """
        if not self.vec_enabled or dim <= 0:
            self._vec_tables_ready = False
            self._vec_dim = 0
            return False

        async with self._write_lock:
            cursor = await self.conn.execute(
                "SELECT value FROM kv_meta WHERE key = 'embedding_signature'"
            )
            row = await cursor.fetchone()
            prev_sig = str(row["value"]) if row else ""
            has_mem_vec = await self._table_exists("memories_vec")
            has_lore_vec = await self._table_exists("lorebook_vec")

            if prev_sig == signature and has_mem_vec and has_lore_vec:
                self._vec_dim = int(dim)
                self._vec_tables_ready = True
                return False

            logger.info(
                "rebuilding sqlite-vec tables (prev_sig=%r -> new_sig=%r, dim=%d)",
                prev_sig,
                signature,
                dim,
            )
            await self.conn.execute("DROP TABLE IF EXISTS memories_vec")
            await self.conn.execute("DROP TABLE IF EXISTS lorebook_vec")
            await self.conn.execute(
                f"""
                CREATE VIRTUAL TABLE memories_vec USING vec0(
                    memory_id INTEGER PRIMARY KEY,
                    embedding float[{int(dim)}] distance_metric=cosine
                )
                """
            )
            await self.conn.execute(
                f"""
                CREATE VIRTUAL TABLE lorebook_vec USING vec0(
                    lore_id INTEGER PRIMARY KEY,
                    embedding float[{int(dim)}] distance_metric=cosine
                )
                """
            )
            await self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value) VALUES ('embedding_signature', ?)",
                (signature,),
            )
            await self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value) VALUES ('embedding_dim', ?)",
                (str(int(dim)),),
            )
            await self.conn.commit()
            self._vec_dim = int(dim)
            self._vec_tables_ready = True
            return True

    # ------------------------------------------------------------------
    # lorebook, rooms, room_participants, messages, memories
    # ------------------------------------------------------------------

    async def sync_lorebook(self, entries: list[LorebookItem]) -> None:
        async with self._write_lock:
            await self.conn.execute("DELETE FROM lorebook_entries")
            if self._vec_tables_ready:
                await self.conn.execute("DELETE FROM lorebook_vec")
            for item in entries:
                await self.conn.execute(
                    """
                    INSERT INTO lorebook_entries
                        (world_scope, title, trigger_keys, content, priority, enabled, constant)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.world_scope,
                        item.title,
                        json.dumps(item.trigger_keys, ensure_ascii=False),
                        item.content,
                        item.priority,
                        1 if item.enabled else 0,
                        1 if item.constant else 0,
                    ),
                )
            await self.conn.commit()

    async def list_lorebook_entries(
        self,
        *,
        enabled_only: bool = True,
        scopes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if enabled_only:
            clauses.append("enabled = 1")
        if scopes:
            placeholders = ",".join("?" for _ in scopes)
            clauses.append(f"world_scope IN ({placeholders})")
            params.extend(scopes)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = await self.conn.execute(
            f"""
            SELECT id, world_scope, title, trigger_keys, content, priority, enabled, constant
            FROM lorebook_entries
            {where_sql}
            ORDER BY constant DESC, priority DESC, id ASC
            """,
            params,
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def replace_lorebook_vectors(
        self,
        vectors: list[tuple[int, list[float]]],
    ) -> int:
        if not self._vec_tables_ready or self._vec_dim <= 0:
            return 0
        written = 0
        async with self._write_lock:
            await self.conn.execute("DELETE FROM lorebook_vec")
            for lore_id, vec in vectors:
                if len(vec) != self._vec_dim or is_zero_vector(vec):
                    continue
                await self.conn.execute(
                    "INSERT INTO lorebook_vec (lore_id, embedding) VALUES (?, ?)",
                    (int(lore_id), serialize_float32(vec)),
                )
                written += 1
            await self.conn.commit()
        return written

    async def search_lorebook_vec(
        self,
        query_embedding: list[float],
        *,
        scopes: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        if (
            not self._vec_tables_ready
            or self._vec_dim <= 0
            or len(query_embedding) != self._vec_dim
            or is_zero_vector(query_embedding)
        ):
            return []
        inner_k = max(limit * 4, 24)
        params: list[Any] = [serialize_float32(query_embedding), inner_k]
        scope_clause = ""
        if scopes:
            placeholders = ",".join("?" for _ in scopes)
            scope_clause = f"AND l.world_scope IN ({placeholders})"
            params.extend(scopes)
        params.append(limit)
        try:
            cursor = await self.conn.execute(
                f"""
                WITH knn AS (
                    SELECT lore_id, distance
                    FROM lorebook_vec
                    WHERE embedding MATCH ? AND k = ?
                )
                SELECT l.id, l.world_scope, l.title, l.trigger_keys, l.content,
                       l.priority, l.enabled, l.constant, knn.distance AS vec_distance
                FROM knn
                JOIN lorebook_entries l ON l.id = knn.lore_id
                WHERE l.enabled = 1 {scope_clause}
                ORDER BY knn.distance ASC, l.priority DESC
                LIMIT ?
                """,
                params,
            )
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]
        except aiosqlite.Error as exc:
            logger.warning("lorebook_vec search failed: %s", exc)
            return []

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
        *,
        scopes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned:
            return []

        scope_clause = ""
        scope_params: list[Any] = []
        if scopes:
            placeholders = ",".join("?" for _ in scopes)
            scope_clause = f"AND m.scope IN ({placeholders})"
            scope_params.extend(scopes)

        fts_terms, like_terms = _extract_search_terms(cleaned)
        results: list[dict[str, Any]] = []
        seen_ids: set[int] = set()

        if fts_terms:
            match_expr = " OR ".join(f'"{t}"' for t in fts_terms)
            try:
                cursor = await self.conn.execute(
                    f"""
                    SELECT m.*, bm25(memories_fts) AS fts_rank
                    FROM memories m
                    JOIN memories_fts fts ON fts.rowid = m.id
                    WHERE m.account_id = ?
                      AND m.status != 'expired'
                      {scope_clause}
                      AND memories_fts MATCH ?
                    ORDER BY bm25(memories_fts) ASC, m.importance DESC, m.created_at DESC
                    LIMIT ?
                    """,
                    [account_id, *scope_params, match_expr, limit],
                )
                for row in await cursor.fetchall():
                    item = dict(row)
                    seen_ids.add(int(item["id"]))
                    results.append(item)
            except aiosqlite.Error as exc:
                logger.debug("FTS5 search skipped for %r: %s", cleaned[:40], exc)

        if len(results) < limit and like_terms:
            like_clauses = " OR ".join("m.content LIKE ?" for _ in like_terms)
            like_params = [f"%{t}%" for t in like_terms]
            cursor = await self.conn.execute(
                f"""
                SELECT m.*
                FROM memories m
                WHERE m.account_id = ?
                  AND m.status != 'expired'
                  {scope_clause}
                  AND ({like_clauses})
                ORDER BY m.importance DESC, m.created_at DESC
                LIMIT ?
                """,
                [account_id, *scope_params, *like_params, max(limit * 3, 15)],
            )
            like_candidates: list[tuple[int, int, int, dict[str, Any]]] = []
            for row in await cursor.fetchall():
                item = dict(row)
                mid = int(item["id"])
                if mid in seen_ids:
                    continue
                content_lower = str(item["content"]).lower()
                hits = sum(1 for t in like_terms if t.lower() in content_lower)
                like_candidates.append(
                    (hits, int(item.get("importance") or 5), int(item.get("created_at") or 0), item)
                )
            like_candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            for _, _, _, item in like_candidates:
                if len(results) >= limit:
                    break
                seen_ids.add(int(item["id"]))
                results.append(item)

        return results[:limit]

    async def insert_memory(
        self,
        *,
        account_id: str,
        scope: str,
        source_room_id: str | None,
        mem_type: str,
        content: str,
        importance: int = 5,
        due_at: int | None = None,
        target_user_id: str = "",
        status: str = "active",
        dedup_key: str = "",
        created_at: int | None = None,
        embedding: list[float] | None = None,
    ) -> int:
        now_ms = int(created_at if created_at is not None else time.time() * 1000)
        imp = max(1, min(10, int(importance)))
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("memory content must not be empty")

        async with self._write_lock:
            if dedup_key:
                cursor = await self.conn.execute(
                    """
                    SELECT id, due_at
                    FROM memories
                    WHERE account_id = ? AND dedup_key = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (account_id, dedup_key),
                )
                existing = await cursor.fetchone()
                if existing is not None:
                    existing_id = int(existing["id"])
                    if due_at is not None and existing["due_at"] is None:
                        await self.conn.execute(
                            "UPDATE memories SET due_at = ? WHERE id = ?",
                            (int(due_at), existing_id),
                        )
                        await self.conn.commit()
                    return existing_id

            cursor = await self.conn.execute(
                """
                INSERT INTO memories (
                    account_id, scope, source_room_id, mem_type, content,
                    importance, due_at, target_user_id, status, triggered_at, dedup_key, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    account_id,
                    scope,
                    source_room_id,
                    mem_type,
                    cleaned_content,
                    imp,
                    int(due_at) if due_at is not None else None,
                    target_user_id.strip(),
                    status,
                    dedup_key.strip(),
                    now_ms,
                ),
            )
            assert cursor.lastrowid is not None
            memory_id = int(cursor.lastrowid)

            if (
                embedding is not None
                and self._vec_tables_ready
                and self._vec_dim > 0
                and len(embedding) == self._vec_dim
                and not is_zero_vector(embedding)
            ):
                await self.conn.execute(
                    "DELETE FROM memories_vec WHERE memory_id = ?",
                    (memory_id,),
                )
                await self.conn.execute(
                    "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
                    (memory_id, serialize_float32(embedding)),
                )

            await self.conn.commit()
            return memory_id

    async def upsert_memory_embedding(self, memory_id: int, embedding: list[float]) -> bool:
        if (
            not self._vec_tables_ready
            or self._vec_dim <= 0
            or len(embedding) != self._vec_dim
            or is_zero_vector(embedding)
        ):
            return False
        async with self._write_lock:
            await self.conn.execute(
                "DELETE FROM memories_vec WHERE memory_id = ?",
                (int(memory_id),),
            )
            await self.conn.execute(
                "INSERT INTO memories_vec (memory_id, embedding) VALUES (?, ?)",
                (int(memory_id), serialize_float32(embedding)),
            )
            await self.conn.commit()
            return True

    async def list_memories_without_vectors(self, limit: int = 500) -> list[dict[str, Any]]:
        if not self._vec_tables_ready:
            return []
        cursor = await self.conn.execute(
            """
            SELECT m.id, m.account_id, m.content
            FROM memories m
            LEFT JOIN memories_vec v ON v.memory_id = m.id
            WHERE v.memory_id IS NULL
            ORDER BY m.id ASC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def list_memories(
        self,
        account_id: str,
        *,
        mem_type: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        clauses = ["account_id = ?"]
        params: list[Any] = [account_id]
        if mem_type:
            clauses.append("mem_type = ?")
            params.append(mem_type)
        if status:
            clauses.append("status = ?")
            params.append(status)
        params.append(limit)
        cursor = await self.conn.execute(
            f"""
            SELECT *
            FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            params,
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def count_memories(self, account_id: str) -> int:
        cursor = await self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM memories WHERE account_id = ? AND status != 'expired'",
            (account_id,),
        )
        row = await cursor.fetchone()
        return int(row["cnt"]) if row else 0

    async def search_memories_vec(
        self,
        account_id: str,
        query_embedding: list[float],
        limit: int = 10,
        *,
        scopes: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if (
            not self._vec_tables_ready
            or self._vec_dim <= 0
            or len(query_embedding) != self._vec_dim
            or is_zero_vector(query_embedding)
        ):
            return []

        inner_k = max(limit * 6, 30)
        params: list[Any] = [serialize_float32(query_embedding), inner_k, account_id]
        scope_clause = ""
        if scopes:
            placeholders = ",".join("?" for _ in scopes)
            scope_clause = f"AND m.scope IN ({placeholders})"
            params.extend(scopes)
        params.append(limit)
        try:
            cursor = await self.conn.execute(
                f"""
                WITH knn AS (
                    SELECT memory_id, distance
                    FROM memories_vec
                    WHERE embedding MATCH ? AND k = ?
                )
                SELECT m.*, knn.distance AS vec_distance
                FROM knn
                JOIN memories m ON m.id = knn.memory_id
                WHERE m.account_id = ?
                  AND m.status != 'expired'
                  {scope_clause}
                ORDER BY knn.distance ASC, m.importance DESC
                LIMIT ?
                """,
                params,
            )
            return [dict(r) for r in await cursor.fetchall()]
        except aiosqlite.Error as exc:
            logger.warning("memories_vec search failed: %s", exc)
            return []

    async def search_memories_hybrid(
        self,
        account_id: str,
        query: str,
        *,
        query_embedding: list[float] | None = None,
        limit: int = 5,
        scopes: list[str] | None = None,
        max_vec_distance: float = 0.85,
        now_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid SQLite FTS5 + sqlite-vec retrieval fused via RRF + importance/recency boost."""
        candidate_k = max(limit * 3, 15)
        fts_rows = await self.search_memories_fts(
            account_id,
            query,
            limit=candidate_k,
            scopes=scopes,
        )
        vec_rows = (
            await self.search_memories_vec(
                account_id,
                query_embedding,
                limit=candidate_k,
                scopes=scopes,
            )
            if query_embedding is not None
            else []
        )

        rrf_k = 60.0
        now_val = int(now_ms if now_ms is not None else time.time() * 1000)
        seven_days_ms = 7 * 24 * 3600 * 1000

        by_id: dict[int, dict[str, Any]] = {}
        scores: dict[int, float] = {}

        for rank, row in enumerate(fts_rows, start=1):
            mid = int(row["id"])
            by_id[mid] = row
            scores[mid] = scores.get(mid, 0.0) + 1.15 / (rrf_k + rank)

        for rank, row in enumerate(vec_rows, start=1):
            dist = float(row.get("vec_distance", 1.0))
            mid = int(row["id"])
            if dist > max_vec_distance and mid not in by_id:
                continue
            by_id.setdefault(mid, row)
            if dist <= max_vec_distance:
                sim_bonus = max(0.0, 1.0 - dist) * 0.012
                scores[mid] = scores.get(mid, 0.0) + 1.0 / (rrf_k + rank) + sim_bonus

        ranked: list[tuple[float, int, dict[str, Any]]] = []
        for mid, item in by_id.items():
            imp = max(1, min(10, int(item.get("importance") or 5)))
            created_at = int(item.get("created_at") or 0)
            recency_bonus = 0.003 if (now_val - created_at) <= seven_days_ms else 0.0
            total = scores.get(mid, 0.0) + (imp / 10.0) * 0.004 + recency_bonus
            enriched = dict(item)
            enriched["hybrid_score"] = round(total, 6)
            ranked.append((total, created_at, enriched))

        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item for _, _, item in ranked[:limit]]

    # ------------------------------------------------------------------
    # promises, room participants, idle summarization & cross-room bridge
    # ------------------------------------------------------------------

    async def get_active_promises(
        self,
        account_id: str,
        *,
        target_user_id: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if target_user_id:
            cursor = await self.conn.execute(
                """
                SELECT *
                FROM memories
                WHERE account_id = ?
                  AND mem_type = 'promise'
                  AND status = 'active'
                  AND (target_user_id = '' OR target_user_id = ?)
                ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END ASC,
                         due_at ASC, created_at DESC
                LIMIT ?
                """,
                (account_id, target_user_id, limit),
            )
        else:
            cursor = await self.conn.execute(
                """
                SELECT *
                FROM memories
                WHERE account_id = ?
                  AND mem_type = 'promise'
                  AND status = 'active'
                ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END ASC,
                         due_at ASC, created_at DESC
                LIMIT ?
                """,
                (account_id, limit),
            )
        return [dict(r) for r in await cursor.fetchall()]

    async def get_due_promises(self, now_ms: int, limit: int = 20) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT *
            FROM memories
            WHERE mem_type = 'promise'
              AND status = 'active'
              AND due_at IS NOT NULL
              AND due_at <= ?
            ORDER BY due_at ASC, id ASC
            LIMIT ?
            """,
            (int(now_ms), limit),
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def mark_promise_status(
        self,
        memory_id: int,
        status: str,
        *,
        triggered_at_ms: int | None = None,
    ) -> None:
        trig = int(triggered_at_ms if triggered_at_ms is not None else time.time() * 1000)
        async with self._write_lock:
            await self.conn.execute(
                """
                UPDATE memories
                SET status = ?, triggered_at = ?
                WHERE id = ?
                """,
                (status, trig if status == "triggered" else 0, int(memory_id)),
            )
            await self.conn.commit()

    async def upsert_room_participants(
        self,
        room_id: str,
        participants: list[tuple[str, str]],
        *,
        seen_at_ms: int | None = None,
    ) -> None:
        if not participants:
            return
        ts = int(seen_at_ms if seen_at_ms is not None else time.time() * 1000)
        async with self._write_lock:
            for user_id, role in participants:
                uid = user_id.strip()
                if not uid:
                    continue
                await self.conn.execute(
                    """
                    INSERT INTO room_participants (room_id, user_id, role, last_seen_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(room_id, user_id) DO UPDATE SET
                        role = CASE
                            WHEN excluded.role != 'unknown' THEN excluded.role
                            ELSE room_participants.role
                        END,
                        last_seen_at = MAX(room_participants.last_seen_at, excluded.last_seen_at)
                    """,
                    (room_id, uid, role or "unknown", ts),
                )
            await self.conn.commit()

    async def get_room_participants(
        self,
        room_id: str,
        *,
        role: str | None = None,
    ) -> list[dict[str, Any]]:
        if role:
            cursor = await self.conn.execute(
                """
                SELECT room_id, user_id, role, last_seen_at
                FROM room_participants
                WHERE room_id = ? AND role = ?
                ORDER BY last_seen_at DESC, user_id ASC
                """,
                (room_id, role),
            )
        else:
            cursor = await self.conn.execute(
                """
                SELECT room_id, user_id, role, last_seen_at
                FROM room_participants
                WHERE room_id = ?
                ORDER BY last_seen_at DESC, user_id ASC
                """,
                (room_id,),
            )
        return [dict(r) for r in await cursor.fetchall()]

    async def find_direct_room(
        self,
        account_id: str,
        target_user_id: str | None = None,
    ) -> str | None:
        if target_user_id:
            cursor = await self.conn.execute(
                """
                SELECT r.room_id
                FROM rooms r
                JOIN room_participants p_ai
                    ON p_ai.room_id = r.room_id AND p_ai.user_id = ?
                JOIN room_participants p_hu
                    ON p_hu.room_id = r.room_id AND p_hu.user_id = ?
                WHERE r.is_direct = 1 AND r.is_control_room = 0
                ORDER BY r.last_message_at DESC
                LIMIT 1
                """,
                (account_id, target_user_id),
            )
            row = await cursor.fetchone()
            if row:
                return str(row["room_id"])

        cursor = await self.conn.execute(
            """
            SELECT r.room_id
            FROM rooms r
            JOIN room_participants p_ai
                ON p_ai.room_id = r.room_id AND p_ai.user_id = ?
            WHERE r.is_direct = 1 AND r.is_control_room = 0
            ORDER BY r.last_message_at DESC
            LIMIT 1
            """,
            (account_id,),
        )
        row = await cursor.fetchone()
        return str(row["room_id"]) if row else None

    async def list_character_direct_rooms(self, account_id: str) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT r.room_id, r.last_message_at, r.is_muted,
                   COALESCE(p_hu.user_id, '') AS target_user_id
            FROM rooms r
            JOIN room_participants p_ai
                ON p_ai.room_id = r.room_id AND p_ai.user_id = ?
            LEFT JOIN room_participants p_hu
                ON p_hu.room_id = r.room_id AND p_hu.role = 'human'
            WHERE r.is_direct = 1 AND r.is_control_room = 0
            ORDER BY r.last_message_at DESC
            """,
            (account_id,),
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def list_idle_rooms_for_summary(
        self,
        now_ms: int,
        idle_threshold_ms: int,
        *,
        force_room_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if force_room_id:
            cursor = await self.conn.execute(
                """
                SELECT *
                FROM rooms
                WHERE room_id = ?
                  AND is_control_room = 0
                  AND last_message_at > last_summarized_at
                """,
                (force_room_id,),
            )
            return [dict(r) for r in await cursor.fetchall()]

        cutoff = int(now_ms) - int(idle_threshold_ms)
        cursor = await self.conn.execute(
            """
            SELECT *
            FROM rooms
            WHERE is_control_room = 0
              AND last_message_at > 0
              AND last_message_at > last_summarized_at
              AND last_message_at <= ?
            ORDER BY last_message_at ASC
            """,
            (cutoff,),
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def get_unsummarized_messages(
        self,
        room_id: str,
        after_ts_ms: int,
        *,
        limit: int = 80,
    ) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT event_id, room_id, sender_id, sender_name, sender_type, content, reply_to_id, created_at
            FROM messages
            WHERE room_id = ? AND created_at > ?
            ORDER BY created_at ASC, rowid ASC
            LIMIT ?
            """,
            (room_id, int(after_ts_ms), limit),
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def mark_room_summarized(self, room_id: str, up_to_ts_ms: int) -> None:
        async with self._write_lock:
            await self.conn.execute(
                """
                UPDATE rooms
                SET last_summarized_at = MAX(last_summarized_at, ?)
                WHERE room_id = ?
                """,
                (int(up_to_ts_ms), room_id),
            )
            await self.conn.commit()

    async def get_recent_cross_room_snippets(
        self,
        account_id: str,
        *,
        exclude_room_id: str,
        since_ms: int,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Read-only bridge for recent unsummarized messages in other rooms the character participated in.

        Once a room is summarized by IdleSummarizer (`last_summarized_at >= created_at`),
        those messages naturally graduate out of this bridge and into L2 hybrid retrieval.
        """
        cursor = await self.conn.execute(
            """
            SELECT m.event_id, m.room_id, m.sender_id, m.sender_name, m.sender_type,
                   m.content, m.created_at, r.is_direct
            FROM messages m
            JOIN rooms r ON r.room_id = m.room_id
            JOIN room_participants p
                ON p.room_id = r.room_id AND p.user_id = ?
            WHERE r.is_control_room = 0
              AND r.room_id != ?
              AND m.created_at > r.last_summarized_at
              AND m.created_at >= ?
            ORDER BY m.created_at DESC, m.rowid DESC
            LIMIT ?
            """,
            (account_id, exclude_room_id, int(since_ms), limit),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in reversed(rows)]

    # ------------------------------------------------------------------
    # proactive_logs (daily caps & cooldown tracking)
    # ------------------------------------------------------------------

    async def count_proactive_today(self, account_id: str, local_date: str) -> int:
        cursor = await self.conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM proactive_logs
            WHERE account_id = ? AND local_date = ?
            """,
            (account_id, local_date),
        )
        row = await cursor.fetchone()
        return int(row["cnt"]) if row else 0

    async def get_last_proactive_at(self, account_id: str) -> int:
        cursor = await self.conn.execute(
            """
            SELECT MAX(created_at) AS last_ts
            FROM proactive_logs
            WHERE account_id = ?
            """,
            (account_id,),
        )
        row = await cursor.fetchone()
        if not row or row["last_ts"] is None:
            return 0
        return int(row["last_ts"])

    async def record_proactive_log(
        self,
        *,
        account_id: str,
        room_id: str,
        target_user_id: str,
        trigger_type: str,
        local_date: str,
        memory_id: int | None = None,
        sent_event_id: str = "",
        created_at: int | None = None,
    ) -> int:
        ts = int(created_at if created_at is not None else time.time() * 1000)
        async with self._write_lock:
            cursor = await self.conn.execute(
                """
                INSERT INTO proactive_logs (
                    account_id, room_id, target_user_id, trigger_type,
                    memory_id, local_date, sent_event_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    account_id,
                    room_id,
                    target_user_id,
                    trigger_type,
                    int(memory_id) if memory_id is not None else None,
                    local_date,
                    sent_event_id,
                    ts,
                ),
            )
            assert cursor.lastrowid is not None
            await self.conn.commit()
            return int(cursor.lastrowid)

    # ------------------------------------------------------------------
    # llm_usage_logs (usage observability, aggregation & retention)
    # ------------------------------------------------------------------

    async def record_llm_usage(self, record: UsageRecord) -> int:
        prompt_breakdown_json = json.dumps(record.prompt_breakdown or {}, ensure_ascii=False)
        raw_usage_json = json.dumps(record.raw_usage or {}, ensure_ascii=False)
        async with self._write_lock:
            cursor = await self.conn.execute(
                """
                INSERT INTO llm_usage_logs (
                    created_at, local_date, call_type, endpoint_kind, account_id,
                    room_id, event_id, request_id, request_model, response_model,
                    temperature, max_tokens, json_mode, success, http_status,
                    finish_reason, attempts, elapsed_ms, tokens_per_sec,
                    input_messages_count, input_chars, output_chars,
                    prompt_tokens, completion_tokens, total_tokens,
                    cached_tokens, cache_creation_tokens, cache_miss_tokens, cache_hit_rate,
                    reasoning_tokens, visible_completion_tokens,
                    prompt_breakdown_json, raw_usage_json, error_type, error_message
                )
                VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?
                )
                """,
                (
                    int(record.created_at),
                    record.local_date,
                    record.call_type,
                    record.endpoint_kind,
                    record.account_id,
                    record.room_id,
                    record.event_id,
                    record.request_id,
                    record.request_model,
                    record.response_model,
                    record.temperature,
                    record.max_tokens,
                    1 if record.json_mode else 0,
                    1 if record.success else 0,
                    record.http_status,
                    record.finish_reason,
                    int(record.attempts),
                    int(record.elapsed_ms),
                    record.tokens_per_sec,
                    int(record.input_messages_count),
                    int(record.input_chars),
                    int(record.output_chars),
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.total_tokens,
                    record.cached_tokens,
                    record.cache_creation_tokens,
                    record.cache_miss_tokens,
                    record.cache_hit_rate,
                    record.reasoning_tokens,
                    record.visible_completion_tokens,
                    prompt_breakdown_json,
                    raw_usage_json,
                    record.error_type,
                    record.error_message,
                ),
            )
            assert cursor.lastrowid is not None
            await self.conn.commit()
            return int(cursor.lastrowid)

    async def get_usage_summary(
        self,
        *,
        since_ms: int | None = None,
        local_date: str | None = None,
        account_id: str | None = None,
        room_id: str | None = None,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if since_ms is not None:
            clauses.append("created_at >= ?")
            params.append(int(since_ms))
        if local_date:
            clauses.append("local_date = ?")
            params.append(local_date)
        if account_id:
            clauses.append("account_id = ?")
            params.append(account_id)
        if room_id:
            clauses.append("room_id = ?")
            params.append(room_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        cursor = await self.conn.execute(
            f"""
            SELECT
                COUNT(*) AS calls,
                COALESCE(SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END), 0) AS success_calls,
                COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) AS failed_calls,
                COALESCE(SUM(CASE WHEN finish_reason = 'length' THEN 1 ELSE 0 END), 0)
                    AS truncated_calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN cached_tokens ELSE 0 END), 0) AS cached_tokens,
                COALESCE(SUM(cache_creation_tokens), 0) AS cache_creation_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cache_miss_tokens IS NOT NULL
                    THEN cache_miss_tokens ELSE 0 END), 0) AS cache_miss_tokens,
                COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                COALESCE(SUM(visible_completion_tokens), 0) AS visible_completion_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' THEN 1 ELSE 0 END), 0)
                    AS chat_calls,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN 1 ELSE 0 END), 0) AS cache_reported_calls,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN COALESCE(prompt_tokens, 0) ELSE 0 END), 0)
                    AS cache_reported_prompt_tokens,
                COALESCE(AVG(elapsed_ms), 0) AS avg_elapsed_ms,
                AVG(tokens_per_sec) AS avg_tokens_per_sec
            FROM llm_usage_logs
            {where_sql}
            """,
            params,
        )
        row = await cursor.fetchone()
        assert row is not None
        cached_tokens = int(row["cached_tokens"] or 0)
        cache_reported_calls = int(row["cache_reported_calls"] or 0)
        cache_reported_prompt_tokens = int(row["cache_reported_prompt_tokens"] or 0)
        avg_tokens_per_sec = row["avg_tokens_per_sec"]
        totals: dict[str, Any] = {
            "calls": int(row["calls"] or 0),
            "success_calls": int(row["success_calls"] or 0),
            "failed_calls": int(row["failed_calls"] or 0),
            "truncated_calls": int(row["truncated_calls"] or 0),
            "prompt_tokens": int(row["prompt_tokens"] or 0),
            "completion_tokens": int(row["completion_tokens"] or 0),
            "total_tokens": int(row["total_tokens"] or 0),
            "cached_tokens": cached_tokens,
            "cache_creation_tokens": int(row["cache_creation_tokens"] or 0),
            "cache_miss_tokens": int(row["cache_miss_tokens"] or 0),
            "reasoning_tokens": int(row["reasoning_tokens"] or 0),
            "visible_completion_tokens": int(row["visible_completion_tokens"] or 0),
            "chat_calls": int(row["chat_calls"] or 0),
            "cache_reported_calls": cache_reported_calls,
            "cache_reported_prompt_tokens": cache_reported_prompt_tokens,
            "cache_hit_rate": _cache_hit_rate(
                cached_tokens, cache_reported_calls, cache_reported_prompt_tokens
            ),
            "avg_elapsed_ms": round(float(row["avg_elapsed_ms"] or 0.0), 1),
            "avg_tokens_per_sec": (
                round(float(avg_tokens_per_sec), 2) if avg_tokens_per_sec is not None else None
            ),
        }
        grand_total = totals["total_tokens"]

        cursor = await self.conn.execute(
            f"""
            SELECT
                call_type,
                COUNT(*) AS calls,
                COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) AS failed_calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN cached_tokens ELSE 0 END), 0) AS cached_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN 1 ELSE 0 END), 0) AS cache_reported_calls,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN COALESCE(prompt_tokens, 0) ELSE 0 END), 0)
                    AS cache_reported_prompt_tokens,
                COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens
            FROM llm_usage_logs
            {where_sql}
            GROUP BY call_type
            ORDER BY total_tokens DESC, calls DESC
            """,
            params,
        )
        by_call_type = [
            self._usage_group_entry(item, "call_type", grand_total)
            for item in await cursor.fetchall()
        ]

        cursor = await self.conn.execute(
            f"""
            SELECT
                COALESCE(NULLIF(response_model, ''), request_model) AS model,
                COUNT(*) AS calls,
                COALESCE(SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END), 0) AS failed_calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN cached_tokens ELSE 0 END), 0) AS cached_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN 1 ELSE 0 END), 0) AS cache_reported_calls,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN COALESCE(prompt_tokens, 0) ELSE 0 END), 0)
                    AS cache_reported_prompt_tokens,
                COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens
            FROM llm_usage_logs
            {where_sql}
            GROUP BY COALESCE(NULLIF(response_model, ''), request_model)
            ORDER BY total_tokens DESC, calls DESC
            """,
            params,
        )
        by_model = [
            self._usage_group_entry(item, "model", grand_total)
            for item in await cursor.fetchall()
        ]

        account_where = "WHERE " + " AND ".join([*clauses, "account_id != ''"])
        cursor = await self.conn.execute(
            f"""
            SELECT
                account_id,
                COUNT(*) AS calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(CASE WHEN endpoint_kind = 'chat' AND cached_tokens IS NOT NULL
                    THEN cached_tokens ELSE 0 END), 0) AS cached_tokens
            FROM llm_usage_logs
            {account_where}
            GROUP BY account_id
            ORDER BY total_tokens DESC, calls DESC
            LIMIT 10
            """,
            params,
        )
        by_account: list[dict[str, Any]] = []
        for item in await cursor.fetchall():
            account_total = int(item["total_tokens"] or 0)
            by_account.append(
                {
                    "account_id": str(item["account_id"]),
                    "calls": int(item["calls"] or 0),
                    "prompt_tokens": int(item["prompt_tokens"] or 0),
                    "completion_tokens": int(item["completion_tokens"] or 0),
                    "total_tokens": account_total,
                    "cached_tokens": int(item["cached_tokens"] or 0),
                    "share": round(account_total / grand_total, 4) if grand_total > 0 else 0.0,
                }
            )

        composition_where = "WHERE " + " AND ".join(
            [*clauses, "(call_type LIKE 'chat_%' OR call_type LIKE 'proactive_%')"]
        )
        cursor = await self.conn.execute(
            f"""
            SELECT prompt_breakdown_json
            FROM llm_usage_logs
            {composition_where}
            ORDER BY created_at DESC, id DESC
            LIMIT 500
            """,
            params,
        )
        samples = [
            data
            for data in (
                _parse_json_object(item["prompt_breakdown_json"])
                for item in await cursor.fetchall()
            )
            if isinstance(data.get("sections"), dict)
        ]

        return {
            "totals": totals,
            "by_call_type": by_call_type,
            "by_model": by_model,
            "by_account": by_account,
            "prompt_composition": self._aggregate_prompt_composition(samples),
        }

    async def list_recent_llm_usage(
        self,
        *,
        limit: int = 5,
        account_id: str | None = None,
        room_id: str | None = None,
        call_type: str | None = None,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(100, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []
        if account_id:
            clauses.append("account_id = ?")
            params.append(account_id)
        if room_id:
            clauses.append("room_id = ?")
            params.append(room_id)
        if call_type:
            clauses.append("call_type = ?")
            params.append(call_type)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)
        cursor = await self.conn.execute(
            f"""
            SELECT *
            FROM llm_usage_logs
            {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            params,
        )
        items: list[dict[str, Any]] = []
        for row in await cursor.fetchall():
            item = dict(row)
            item["json_mode"] = bool(item.get("json_mode"))
            item["success"] = bool(item.get("success"))
            item["prompt_breakdown"] = _parse_json_object(item.get("prompt_breakdown_json"))
            item["raw_usage"] = _parse_json_object(item.get("raw_usage_json"))
            items.append(item)
        return items

    async def prune_llm_usage_before(self, before_ms: int) -> int:
        async with self._write_lock:
            cursor = await self.conn.execute(
                "DELETE FROM llm_usage_logs WHERE created_at < ?",
                (int(before_ms),),
            )
            await self.conn.commit()
            return int(cursor.rowcount or 0)

    @staticmethod
    def _usage_group_entry(
        row: aiosqlite.Row, key_name: str, grand_total: int
    ) -> dict[str, Any]:
        cached_tokens = int(row["cached_tokens"] or 0)
        reported_calls = int(row["cache_reported_calls"] or 0)
        reported_prompt_tokens = int(row["cache_reported_prompt_tokens"] or 0)
        total_tokens = int(row["total_tokens"] or 0)
        return {
            key_name: str(row[key_name]),
            "calls": int(row["calls"] or 0),
            "failed_calls": int(row["failed_calls"] or 0),
            "prompt_tokens": int(row["prompt_tokens"] or 0),
            "completion_tokens": int(row["completion_tokens"] or 0),
            "total_tokens": total_tokens,
            "cached_tokens": cached_tokens,
            "cache_reported_calls": reported_calls,
            "cache_hit_rate": _cache_hit_rate(
                cached_tokens, reported_calls, reported_prompt_tokens
            ),
            "reasoning_tokens": int(row["reasoning_tokens"] or 0),
            "share": round(total_tokens / grand_total, 4) if grand_total > 0 else 0.0,
        }

    @staticmethod
    def _aggregate_prompt_composition(samples: list[dict[str, Any]]) -> dict[str, Any]:
        def _avg(values: list[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        avg_total = round(_avg([float(s.get("total_chars") or 0.0) for s in samples]), 1)
        avg_system = round(_avg([float(s.get("system_chars") or 0.0) for s in samples]), 1)
        avg_history = round(_avg([float(s.get("history_chars") or 0.0) for s in samples]), 1)

        sections: dict[str, dict[str, float]] = {}
        for key in _PROMPT_SECTION_KEYS:
            avg_chars = round(
                _avg([float((s.get("sections") or {}).get(key) or 0.0) for s in samples]), 1
            )
            sections[key] = {
                "avg_chars": avg_chars,
                "share": round(avg_chars / avg_total, 4) if avg_total > 0 else 0.0,
            }
        sections["history"] = {
            "avg_chars": avg_history,
            "share": round(avg_history / avg_total, 4) if avg_total > 0 else 0.0,
        }

        count_keys = ("lorebook", "memories", "promises", "cross_room")
        count_values: dict[str, list[float]] = {key: [] for key in count_keys}
        l1_turns_values: list[float] = []
        for sample in samples:
            counts = sample.get("counts")
            counts = counts if isinstance(counts, dict) else {}
            for key in count_keys:
                count_values[key].append(float(counts.get(key) or 0))
            l1_turns_values.append(
                float(counts.get("history_turns", sample.get("history_turns", 0)) or 0)
            )
        avg_counts = {key: round(_avg(count_values[key]), 2) for key in count_keys}
        avg_counts["l1_turns"] = round(_avg(l1_turns_values), 2)

        return {
            "sample_count": len(samples),
            "avg_total_chars": avg_total,
            "avg_system_chars": avg_system,
            "avg_history_chars": avg_history,
            "sections": sections,
            "avg_counts": avg_counts,
        }


def _extract_search_terms(query: str) -> tuple[list[str], list[str]]:
    """Builds safe FTS5 trigram terms and 2-char CJK LIKE fallback terms from a natural query."""
    fts_terms: list[str] = []
    fts_seen: set[str] = set()
    like_terms: list[str] = []
    like_seen: set[str] = set()

    def _add_fts(term: str) -> None:
        if term not in fts_seen and len(fts_terms) < 18:
            fts_seen.add(term)
            fts_terms.append(term)

    def _add_like(term: str) -> None:
        if term not in like_seen and len(like_terms) < 10:
            like_seen.add(term)
            like_terms.append(term)

    tokens = _TOKEN_RE.findall(query)
    for tok in tokens:
        if _CJK_RE.match(tok):
            n = len(tok)
            if n == 2:
                if not all(ch in _CJK_STOPWORDS for ch in tok):
                    _add_like(tok)
            elif n >= 3:
                for i in range(n - 2):
                    gram3 = tok[i : i + 3]
                    if not all(ch in _CJK_STOPWORDS for ch in gram3):
                        _add_fts(gram3)
                for i in range(n - 1):
                    gram2 = tok[i : i + 2]
                    if gram2[0] not in _CJK_STOPWORDS and gram2[1] not in _CJK_STOPWORDS:
                        _add_like(gram2)
            elif n == 1 and tok not in _CJK_STOPWORDS and len(tokens) == 1:
                _add_like(tok)
        else:
            low = tok.lower()
            if len(low) >= 3:
                _add_fts(low)
            elif len(low) >= 2:
                _add_like(low)

    if not fts_terms and not like_terms and query.strip():
        _add_like(query.strip()[:16])

    return fts_terms, like_terms
