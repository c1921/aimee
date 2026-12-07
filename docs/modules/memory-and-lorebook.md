# Module: Memory, Embeddings, Lorebook & Summarizer

> Tier-2 on-demand doc. Load when modifying SQLite schema/migrations, FTS5/vec hybrid retrieval, embedding providers, dynamic lorebook matching, cross-room memory bridge, or 30-minute idle L2 summarization.

## 1. Scope & Files

- `engine/aimee/memory/db.py` — `Database`, `SCHEMA_SQL`, `_extract_search_terms`.
- `engine/aimee/memory/embeddings.py` — `Embedder` protocol, `LocalHashEmbedder`, `OpenAIEmbeddingClient`, `EmbeddingProvider`, `serialize_float32`.
- `engine/aimee/memory/lorebook.py` — `sync_lorebook_vectors`, `match_lorebook_entries`.
- `engine/aimee/memory/summarizer.py` — `IdleSummarizer`, `SummaryExtractionOutput`, `parse_due_at_ms`, `make_promise_dedup_key`, `_is_duplicate_promise`, `get_zoneinfo`.

## 2. Database & Vector Lifecycle (`memory/db.py`)

- Single `aiosqlite` connection with `WAL`, `foreign_keys=ON`, `busy_timeout=5000`, `synchronous=NORMAL`; all writes guarded by `Database._write_lock`.
- **Additive Migrations (`_run_migrations`)**: Safely adds newer columns (`memories.target_user_id/status/triggered_at/dedup_key`, `lorebook_entries.constant`) and indexes to pre-existing databases.
- **`sqlite-vec` Loading & Auto-Rebuild**:
  - `_try_load_sqlite_vec()` loads `sqlite_vec.loadable_path()`; degrades gracefully to FTS5-only if unavailable.
  - `ensure_vector_tables(signature, dim)` checks `kv_meta['embedding_signature']`. On mismatch or missing tables, drops and recreates `memories_vec` and `lorebook_vec` (`vec0`, `float[dim] distance_metric=cosine`), then `AimeeEngine` backfills missing memory vectors (`_backfill_memory_vectors`) and refreshes `lorebook_vec`.

## 3. Embeddings (`memory/embeddings.py`)

- **`EmbeddingProvider`** (dual-mode):
  - Remote mode (`OpenAIEmbeddingClient`): Activated when `base_url`, `api_key`, and `model` are configured and startup probe `embed_texts(["ping"])` succeeds. Signature: `openai:<model>:<dim>`. All vectors L2-normalized.
  - Local fallback (`LocalHashEmbedder(dim=256)`): Zero-dependency deterministic `blake2b` signed-hash over CJK 1/2/3-grams (`weights 0.35 / 1.0 / 1.25`) + Latin words/3-grams (`1.2 / 0.45`), L2-normalized. Signature: `local-hash:256`.
  - **Vector Space Isolation Invariant**: If remote mode is active and a runtime batch fails, `embed_texts()` returns `[None, ...]` rather than falling back to local hash vectors, so incompatible vector spaces are never mixed in `vec0`.

## 4. Hybrid L2 Memory Retrieval & Cross-Room Bridge (`memory/db.py`)

- **FTS5 + LIKE Lexical Channel (`search_memories_fts`)**:
  - Uses `memories_fts` (`trigram` tokenizer, triggers synced on `memories`).
  - `_extract_search_terms()` builds FTS5 3-grams (`>= 3` chars, filtered against CJK stopwords) and LIKE fallback terms for 2-char CJK words (which trigram FTS5 cannot index).
  - Excludes `status = 'expired'`; respects `account_id` and `scopes` (`["shared", "dm"]` for DM, `["shared"]` for group — prevents DM secrets leaking into group chats).
- **Vector Channel (`search_memories_vec`)**:
  - Cosine KNN on `memories_vec` (`inner_k = max(limit * 6, 30)`), joined back to `memories` filtering `account_id`, `status != 'expired'`, and `scopes`.
- **RRF Fusion (`search_memories_hybrid`)**:
  - `rrf_k = 60.0`: FTS weight `1.15 / (60 + rank)`, Vec weight `1.0 / (60 + rank) + max(0, 1 - dist) * 0.012` (when `dist <= max_vec_distance` default `0.85`).
  - Boosts: `+ (importance / 10) * 0.004` + `0.003` recency bonus if `created_at` within 7 days.
- **Cross-Room Unsummarized Bridge (`get_recent_cross_room_snippets`)**:
  - Read-only query returning up to 6 recent messages from other non-control rooms where the character is in `room_participants`, within 2 hours and `m.created_at > r.last_summarized_at`.
  - Once `IdleSummarizer` compresses a room (`last_summarized_at` advances), those messages automatically graduate out of this bridge into L2 hybrid retrieval.

## 5. Dynamic Lorebook (`memory/lorebook.py`)

- `sync_lorebook_vectors()`: Batch-embeds `title + trigger_keys + content` for all enabled entries into `lorebook_vec` (called on startup and `!reload`).
- `match_lorebook_entries()` queries scopes `["global", room_id, "character:<account_id>"]`:
  - `constant == 1`: `+10.0`
  - Direct message keyword/title hits: `+1.5` each (cap `3.5`)
  - Recent 3-message context keyword/title hits: `+0.8` each (cap `2.0`)
  - Semantic `lorebook_vec` hits (`dist <= 0.58` remote / `<= 0.78` local): `+max(0, 1 - dist) * 2.2`
  - Priority tie-break: `+(priority / 100) * 0.25`.
  - Truncates to `limit` (`AIMEE_LOREBOOK_TOP_K = 5`) and `max_chars` (`AIMEE_LOREBOOK_MAX_CHARS = 1200`; always keeps at least 1 hit).

## 6. 30-Minute Idle L2 Summarizer (`memory/summarizer.py`)

- Triggered every `WakeGateLoop` tick (or manually via `!summarize [!room_id]`).
- Selects non-control rooms where `last_message_at > last_summarized_at` and idle `>= AIMEE_IDLE_SUMMARY_MINUTES` (30m).
- Fetches up to 80 unsummarized messages (`created_at > last_summarized_at`). If `< 2` non-OOC messages or no participating AI characters, advances `last_summarized_at` without calling LLM.
- Calls `effective_state_model` (`temperature=0.2`, **`max_tokens=2400`** to leave headroom for reasoning models) to extract:
  - `episode_summary` -> written to all participating AI accounts (`scope = "dm"` if direct else `"shared"`, `dedup_key = "ep:<room_id>:<last_msg_ts>"`).
  - `user_facts[]` -> written to all participating AI accounts (`scope = "shared"`, `dedup_key = "fact:<blake2b>"`).
  - `promises[]` -> written to `involved_characters` (fallback: all participating AIs), `scope = "shared"`, resolved `target_user_id`, parsed `due_at` (ms).
- **Promise Deduplication**: `make_promise_dedup_key()` (15m time bucket + normalized fingerprint) + `_is_duplicate_promise()` (catches paraphrased duplicates within ±30m sharing `>= 2` normalized chars — prevents duplicating fast-track promises already saved by `PersonaStateMachine`).
- Sanitizes all extracted text through `IdentityMapper` so raw MXIDs never enter `memories`.
