# AIMee Contracts & Interfaces

> Tier-1 context doc. Canonical specification of cross-process IPC, SQLite schema, character/lorebook file schemas, Control Room/OOC syntax, and environment variables.

## 1. Gateway <-> Engine IPC Contract

- **Transport**: Local WebSocket `GET /ws` (default `ws://127.0.0.1:8765/ws`; Docker internal `ws://gateway:8765/ws`).
- **Auth**: HTTP header `Authorization: Bearer <AIMEE_IPC_TOKEN>` (mismatch returns HTTP `401 Unauthorized`).
- **Healthcheck**: `GET /health` -> `{"status": "ok", "hot_accounts": <int>, "hot_account_ids": [<sorted_mxids>]}`.
- **Connection exclusivity**: Single active Engine connection. A new `/ws` connection cancels the previous connection via `active_conn_cancel` and inherits the gateway `inbound_rx` channel.
- **Implementations**: `gateway/src/ipc.rs` <-> `engine/aimee/protocol.py` + `engine/aimee/ipc_client.py`.

### 1.1 Inbound Envelopes (Rust -> Python)

Tagged by `"type"`:

1. **`room.message`**:
   ```json
   {
     "type": "room.message",
     "event_id": "$evt",
     "room_id": "!room:matrix.example.com",
     "is_direct": false,
     "visible_to": ["@test-luna:matrix.example.com", "@test-kai:matrix.example.com"],
     "sender": { "user_id": "@you:matrix.example.com", "display_name": "Nickname" },
     "mentions": ["@test-luna:matrix.example.com"],
     "reply_to_event_id": null,
     "msg_type": "text",
     "body": "message text",
     "media_local_path": null,
     "timestamp_ms": 1764918000000
   }
   ```
   - `msg_type`: `"text" | "notice" | "emote" | "image" | "audio" | "video" | "file" | "other"`.
   - `is_direct`: Guaranteed `false` if `visible_to.len() > 1` or room `active_members_count > 2`.
   - `media_local_path`: Currently always `null` (inbound media decryption not yet implemented).

2. **`cmd.ack`**:
   ```json
   {
     "type": "cmd.ack",
     "cmd_id": "cmd_0123456789ab",
     "action": "room.send_text",
     "ok": true,
     "event_id": "$sent_evt_id",
     "error": null
   }
   ```

### 1.2 Outbound Actions (Python -> Rust)

Tagged by `"action"`; every command includes `"cmd_id"` (`cmd_<12hex>`). Every action returns a `cmd.ack`.

| `action` | Payload Fields (besides `cmd_id`, `action`) | Ack `event_id` | Gateway Behavior / Notes |
|---|---|---|---|
| `pool.wake` | `account_id` | `null` | Restores `MatrixSession` & starts sync; evicts LRU `Auto` if at cap. |
| `pool.sleep` | `account_id` | `null` | Stops sync & marks `Cold`. *(Not currently called by Engine.)* |
| `room.join` | `account_id`, `room_id` | `null` | Auto-wakes if cold; joins room. *(Invites also auto-join in Gateway.)* |
| `room.read` | `account_id`, `room_id`, `event_id` | `null` | Auto-wakes if cold; sends unthreaded `m.read`. |
| `room.typing` | `account_id`, `room_id`, `typing: bool`, `timeout_ms: int\|null` | `null` | Auto-wakes if cold; calls `room.typing_notice(typing)` (`timeout_ms` logged only in `matrix-sdk`). |
| `room.send_text` | `account_id`, `room_id`, `text`, `reply_to: str\|null` | Sent `$event_id` | Auto-wakes if cold; sends `m.text` with optional `m.in_reply_to`. |
| `room.send_reaction` | `account_id`, `room_id`, `event_id`, `emoji` | Sent `$event_id` | Auto-wakes if cold; rejects blank `emoji`; sends `m.annotation`. |
| `room.send_voice` | `account_id`, `room_id`, `ogg_path`, `duration_ms`, `waveform: int[]` | Synthetic `$voice_*` | **Stub**: validates path via `MediaBridge`, does not upload to Matrix yet. |
| `room.send_image` | `account_id`, `room_id`, `file_path`, `mime` | Synthetic `$img_*` | **Stub**: does not upload to Matrix yet. |
| `room.redact` | `account_id`, `room_id`, `event_id` | `null` | Auto-wakes if cold; calls `room.redact`. *(Not currently called by Engine.)* |
| `account.presence` | `account_id`, `status: "online"\|"unavailable"\|"offline"` | `null` | **Cold-skip rule**: if `status == "offline"` and account is already cold, returns `ok: true` without waking. Homeserver unsupported errors (`M_UNRECOGNIZED`/404/405/501) degrade gracefully with warning. |

## 2. SQLite Schema Contract (`data/aimee.db`)

Owner: `engine/aimee/memory/db.py`. Pragmas: `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout=5000`, `synchronous=NORMAL`. All writes serialized by `Database._write_lock`.

| Table | Primary Key / Virtual Type | Key Columns & Semantics |
|---|---|---|
| `characters` | `account_id` | `display_name`, `card_path`, `pool_policy` (`pinned\|auto\|disabled`), `pool_state` (`hot\|cold`), `last_active_at` (ms), `enabled` (`0\|1`). |
| `character_states` | `account_id` (FK -> `characters`) | `mood`, `location`, `activity`, `energy` (`0..100`), `extra_json` (stores `{"last_schedule_slot": "..."}`), `updated_at` (monotonic ms; used for optimistic locking). |
| `relationships` | `(account_id, target_user_id)` | `affinity` (`0..100`, default 50), `trust` (`0..100`, default 50), `dynamic_tag`, `private_notes`, `updated_at` (monotonic ms; optimistic locking). |
| `rooms` | `room_id` | `is_direct`, `is_control_room`, `is_muted`, `consecutive_ai_turns`, `last_message_at`, `last_summarized_at`, `scene_context_json` (`ooc_directive`, `ooc_updated_at`, `ooc_history[<=3]`). |
| `messages` | `event_id` | `room_id`, `sender_id`, `sender_name`, `sender_type` (`human\|ai\|ooc`), `content`, `reply_to_id`, `created_at` (ms). Index: `(room_id, created_at DESC)`. |
| `memories` | `id` (AUTOINCREMENT) | `account_id`, `scope` (`shared\|dm`), `source_room_id`, `mem_type` (`episode\|user_fact\|promise`), `content`, `importance` (`1..10`), `due_at` (ms\|NULL), `target_user_id`, `status` (`active\|triggered\|expired`), `triggered_at`, `dedup_key`, `created_at`. |
| `memories_fts` | `FTS5` (`trigram`, external content `memories`) | Synced via `AFTER INSERT/DELETE/UPDATE` triggers (`memories_ai`, `memories_ad`, `memories_au`). |
| `memories_vec` | `vec0` (`memory_id`, `embedding float[dim] distance_metric=cosine`) | Dynamic virtual table; auto-rebuilt whenever `kv_meta['embedding_signature']` changes. |
| `lorebook_entries` | `id` (AUTOINCREMENT) | `world_scope` (`global\|<room_id>\|character:<account_id>`), `title`, `trigger_keys` (JSON string[]), `content`, `priority`, `enabled`, `constant`. |
| `lorebook_vec` | `vec0` (`lore_id`, `embedding float[dim] distance_metric=cosine`) | Rebuilt alongside `memories_vec`; refreshed on every `reload_personas()`. |
| `kv_meta` | `key` | Stores `embedding_signature` (`openai:<model>:<dim>` or `local-hash:256`) and `embedding_dim`. |
| `room_participants` | `(room_id, user_id)` | `role` (`ai\|human\|unknown`), `last_seen_at`. Used for L2 fan-out, cross-room bridge, and DM lookup. |
| `proactive_logs` | `id` (AUTOINCREMENT) | `account_id`, `room_id`, `target_user_id`, `trigger_type` (`promise_due\|idle_bubble`), `memory_id`, `local_date` (`YYYY-MM-DD`), `sent_event_id`, `created_at`. |
| `llm_usage_logs` | `id` (AUTOINCREMENT) | One row per LLM/embedding call: `created_at` (ms), `local_date` (`YYYY-MM-DD` in `AIMEE_TIMEZONE`), `call_type` (see `aimee/llm/usage.py::KNOWN_CALL_TYPES`), `endpoint_kind` (`chat\|embeddings`), `account_id`, `room_id`, `event_id`, `request_id`, `request_model`, `response_model`, `temperature`, `max_tokens`, `json_mode`, `success`, `http_status`, `finish_reason`, `attempts`, `elapsed_ms`, `tokens_per_sec`, `input_messages_count`, `input_chars`, `output_chars`, token columns (`prompt_tokens`, `completion_tokens`, `total_tokens`, `cached_tokens`, `cache_creation_tokens`, `cache_miss_tokens`, `cache_hit_rate`, `reasoning_tokens`, `visible_completion_tokens`), `prompt_breakdown_json`, `raw_usage_json`, `error_type`, `error_message`. **`NULL` vs `0`**: `NULL` means the provider never reported the field, while `0` is an explicitly reported zero (e.g. `cached_tokens = 0` is a real cache miss, whereas `NULL` rows are excluded from cache-hit denominators). Indexes: `idx_llm_usage_created ON llm_usage_logs(created_at DESC)`, `idx_llm_usage_date_type ON llm_usage_logs(local_date, call_type)`, `idx_llm_usage_account_time ON llm_usage_logs(account_id, created_at DESC)`, `idx_llm_usage_room_time ON llm_usage_logs(room_id, created_at DESC)`, `idx_llm_usage_model_time ON llm_usage_logs(request_model, created_at DESC)`. |

## 3. Configuration & File Format Contracts

### 3.1 Character Directory (`characters/<slug>/`)

- **Card**: `card.json` (preferred) or `card.png` (SillyTavern V3 `ccv3` / V2 `chara` `tEXt`/`iTXt` chunk).
  - Supports SillyTavern V1/V2/V3 fields (`name`, `nickname`, `description`, `personality`, `scenario`, `first_mes`, `mes_example`, `system_prompt`, `post_history_instructions`, `tags`, `character_book`, etc.) and `{{char}}`/`{{user}}`/`<BOT>`/`<USER>` macros.
  - AIMee extension block at `data.extensions.aimee`:
    - `account_id`: **Must be bare localpart** (e.g. `"@test-luna"`), resolved at runtime via `AIMEE_HOMESERVER_URL` hostname.
    - `pool_policy`: `"pinned" | "auto" | "disabled"`.
    - `aliases`: `string[]` (optional mention/command aliases).
    - `default_mood`, `default_location`, `default_activity`, `default_energy` (`0..100`).
    - `voice_id`: string (reserved).
- **Schedule (`schedule.yaml`)**: `account_id` (bare localpart), `timezone` (IANA, default `Asia/Shanghai`), `pool_policy`, `bubble_cooldown_minutes` (default 180), `proactive_probability` (`0.0..1.0`), optional `daily_proactive_limit`, `slots[]` (`name`, `start` `HH:MM`, `end` `HH:MM`, `presence`: `online|unavailable|offline`, `location`, `activity`, `energy`, `proactive_allowed`).
- **World Lorebook (`characters/world/lorebook.yaml`)**: `{version: 1, entries: [{world_scope, title, trigger_keys, priority, enabled, constant?, content}]}`.

### 3.2 Gateway Credentials File (`data/crypto_stores/accounts.json`, gitignored)

JSON object keyed by full MXID (`"@localpart:domain"`), produced by `engine/scripts/provision_accounts.py` and read by `gateway/src/matrix_client.rs::load_account_session`:
- Required by Gateway: `user_id`, `device_id`, `access_token`, `homeserver_url`.
- Optional: `password` (used **only** for one-time UIAA cross-signing bootstrap, never login); extra metadata (`role`, `display_name`, `avatar_mxc`) ignored by Rust struct.

### 3.3 User-Facing Command & OOC Contracts

- **Control Room** (`AIMEE_CONTROL_ROOM_ID`, authorized human senders only, prefixes `/`, `//`, `!`; Chinese quotes normalized):
  - `!help`
  - `!inspect [@char | !room_id]` (no arg = engine & character overview; the overview and character panels now include today's usage digest)
  - `!state <@char> [mood=.. location=.. activity=.. energy=[+-]N affinity=[+-]N trust=[+-]N tag=.. notes=.. target=@user]`
  - `!reload [--reset-state]`
  - `!memories <@char> [query]` (alias `!mem`)
  - `!summarize [!room_id]`
  - `!usage [today|24h|7d|30d|all] [@char|!room_id]` (default window `today`; no target = all accounts/rooms) — aggregate calls, tokens, Chat-only cache hit rate, per-purpose/per-model breakdown (plus per-character for global scope), and Prompt composition.
  - `!usage recent [1-20] [@char|!room_id]` (default 5, clamped to 20) — per-call detail: status, `call_type`, model, tokens/cache/finish reason, elapsed/TPS, top-3 Prompt sections, and credential-redacted error text.
  - `!pause [on|off]` / `!resume`
  - `!wake <@char>`
- **OOC Director Syntax** (human senders in RP rooms):
  - Prefix `((instruction))` or `（（instruction））` with optional trailing IC text.
  - Clear keywords: `clear`, `reset`, `none`, `清除`, `重置`, `清空`, `取消`, `清除场景`.
  - Standalone OOC -> updates `rooms.scene_context_json`, resets `TurnGuard`, reacts `🎬`, no AI text reply.

### 3.4 Structured Logging (JSON stdout)

- `engine/aimee/logging_setup.py::JsonTraceFormatter` writes one JSON object per line: `timestamp`, `level`, `logger`, `message`, optional `event_id`/`cmd_id`, plus any `log_fields` mapping whose keys do not collide with reserved names or existing `event_id`/`cmd_id` values.
- Usage telemetry logs a `llm_usage` object (the `UsageRecord.to_log_dict()` projection) via `log_fields`: identifiers, models, token/cache/reasoning counters, latency/TPS, prompt-section character counts, and a truncated/credential-redacted error summary. It carries no API keys and no raw prompt or message text.

## 4. Environment Variables (`.env` / `.env.example`)

| Group | Variables (Defaults) | Notes |
|---|---|---|
| Shared IPC | `AIMEE_IPC_TOKEN`, `AIMEE_GATEWAY_HOST` (`127.0.0.1`), `AIMEE_GATEWAY_PORT` (`8765`), `AIMEE_GATEWAY_WS_URL` (`ws://127.0.0.1:8765/ws`) | Must share exact `AIMEE_IPC_TOKEN` between processes. |
| Gateway | `AIMEE_HOMESERVER_URL`, `AIMEE_POOL_MAX_HOT` (`10`, clamped `1..10`), `AIMEE_DEDUP_WINDOW_MS` (`150`), `AIMEE_CRYPTO_STORES_DIR`, `AIMEE_MEDIA_TMP_DIR`, `AIMEE_CREDENTIALS_PATH`, `AIMEE_BOOT_ACCOUNTS` (CSV MXIDs), `RUST_LOG` (`warn,aimee_gateway=debug`) | `AIMEE_BOOT_ACCOUNTS` auto-wake as `Pinned`. |
| Provisioning | `AIMEE_TUWUNEL_REG_TOKEN` | Used only by `engine/scripts/provision_accounts.py`. |
| Engine Core | `AIMEE_CHARACTERS_DIR`, `AIMEE_DB_PATH`, `AIMEE_CONTROL_ROOM_ID`, `AIMEE_HUMAN_USER_IDS` (CSV MXIDs), `AIMEE_USER_DISPLAY_NAMES` (`@uid=Name,...`), `AIMEE_TIMEZONE` (`Asia/Shanghai`), `AIMEE_LOG_LEVEL` (`INFO`), `AIMEE_USAGE_RETENTION_DAYS` (`0`) | Relative paths resolve against repo root (`REPO_ROOT`). `AIMEE_USAGE_RETENTION_DAYS = 0` retains `llm_usage_logs` forever; a positive integer enables startup pruning plus once-per-local-day pruning inside `WakeGateLoop`. |
| Context & Director | `AIMEE_L1_HISTORY_LIMIT` (`60`), `AIMEE_L1_MAX_TURNS` (`30`), `AIMEE_GROUP_DEBOUNCE_MS` (`2200`), `AIMEE_GROUP_FOLLOWUP_GAP_S` (`1.5`), `AIMEE_MAX_AI_TURNS` (`2`), `AIMEE_ARBITER_MAX_TOKENS` (`800`) | |
| Memory & Lore | `AIMEE_IDLE_SUMMARY_MINUTES` (`30`), `AIMEE_MEMORY_TOP_K` (`5`), `AIMEE_LOREBOOK_TOP_K` (`5`), `AIMEE_LOREBOOK_MAX_CHARS` (`1200`) | |
| Life-Loop | `AIMEE_LIFELOOP_TICK_SECONDS` (`60`), `AIMEE_WAKE_GATE_MIN_MINUTES` (`15`), `AIMEE_WAKE_GATE_MAX_MINUTES` (`30`), `AIMEE_DAILY_PROACTIVE_LIMIT` (`3`), `AIMEE_PROACTIVE_MIN_IDLE_MINUTES` (`60`), `AIMEE_SCHEDULE_PROTECT_MINUTES` (`30`) | |
| LLM / Embedding / TTS | `AIMEE_LLM_BASE_URL`, `AIMEE_LLM_API_KEY`, `AIMEE_CHAT_MODEL`, `AIMEE_ARBITER_MODEL`, `AIMEE_STATE_MODEL`, `AIMEE_EMBEDDING_MODEL`, `AIMEE_EMBEDDING_BASE_URL`, `AIMEE_EMBEDDING_API_KEY`, `AIMEE_EMBEDDING_DIM` (`0`), `AIMEE_TTS_ENDPOINT` (unused) | Fallbacks: `arbiter -> state -> chat`; `state -> arbiter -> chat`; `embedding_base_url/api_key -> llm_*`. |
