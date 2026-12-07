# AIMee System Architecture

> Tier-1 context doc. Load when changing cross-module boundaries, data flows, concurrency, or deployment topology.

## 1. High-Level Topology

AIMee is a **dual-process Matrix roleplay (RP) system** with strict process and storage isolation:

- **`gateway/` (`aimee-gateway`, Rust / Tokio / Axum / `matrix-sdk`)**: Owns Matrix client-server protocol, `vodozemac` E2EE, per-account SQLite Crypto Stores, hot/cold client pool (`<= 10` hot), 150ms multi-account `event_id` deduplication, and local WebSocket IPC server.
- **`engine/` (`aimee-engine`, Python 3.14 / `uv` / `aiosqlite` / `httpx`)**: Owns Control Room ops, OOC director parsing, Stage-1/2 group arbitration, TurnGuard, persona loading/identity sanitization, async state reflection, SQLite (`WAL` + `FTS5` + `sqlite-vec`) L1/L2 memory & lorebook, humanized actuation, and zero-cost Life-Loop.
- **`characters/`**: Hot-reloadable character cards (`card.json` / `card.png`), schedules (`schedule.yaml`), avatars, and shared world `lorebook.yaml`.
- **`data/`**: Runtime persistent volumes (gitignored except `.gitkeep`):
  - `data/crypto_stores/`: Owned exclusively by Rust (`accounts.json` + per-account SQLite crypto stores).
  - `data/aimee.db`: Owned exclusively by Python (SQLite WAL + FTS5 + `sqlite-vec`).
  - `data/media_tmp/`: Shared media staging directory (currently reserved for future voice/image E2EE transfer).

```mermaid
flowchart LR
    subgraph Matrix["Matrix Homeserver (Tuwunel)"]
        HS["Client-Server API / Sync / E2EE"]
    end

    subgraph GW["gateway/ (Rust: aimee-gateway)"]
        MC["matrix_client.rs\nMatrixClientHandle\n(vodozemac + SQLite Store)"]
        PM["pool.rs\nPoolManager\n(Hot <= 10 / Cold LRU)"]
        DD["dedup.rs\nDedupAggregator\n(150ms window + 10k FIFO)"]
        MB["media.rs\nMediaBridge"]
        IPC_S["ipc.rs\nAxum /ws + /health"]
    end

    subgraph ENG["engine/ (Python 3.14: aimee-engine)"]
        IPC_C["ipc_client.py\nGatewayIpcClient"]
        MAIN["main.py\nAimeeEngine"]
        ADMIN["admin/\nControlRoomHandler"]
        DIR["director/\nArbiter / TurnGuard / OOC"]
        PER["persona/\nLoader / Identity / StateMachine"]
        MEM["memory/\nDatabase / Embedder / Lorebook / Summarizer"]
        LLM["llm/client.py\nOpenAICompatibleLLMClient"]
        ACT["actuation/\nActuationPipeline"]
        LIFE["life_loop/\nWakeGateLoop / Schedule"]
    end

    HS <-->|"Sync / Send (E2EE)"| MC
    PM --> MC
    MC --> DD --> IPC_S
    IPC_S <-->|"Local WS JSON\nBearer Token"| IPC_C
    IPC_S --> PM
    IPC_S --> MB

    IPC_C <--> MAIN
    MAIN --> ADMIN
    MAIN --> DIR
    MAIN --> PER
    MAIN --> MEM
    MAIN --> LLM
    MAIN --> ACT --> IPC_C
    LIFE --> MEM
    LIFE --> IPC_C
    LIFE --> MAIN
    PER --> MEM
    PER --> LLM
    DIR --> LLM
```

## 2. Hard Process & Module Boundaries

| Boundary | Owner | Forbidden |
|---|---|---|
| Matrix protocol, E2EE (`vodozemac`), `MatrixSession`, Olm/Megolm keys | `gateway/` | Python `engine/` must never touch crypto stores or call Matrix sync/send directly (except one-off `engine/scripts/provision_accounts.py` for registration/profile sync). |
| Prompting, RP state, SQLite `aimee.db`, LLM/Embedding HTTP calls | `engine/` | Rust `gateway/` must remain stateless wrt RP logic and never access `aimee.db` or call LLMs. |
| Session lifecycle | `gateway/src/matrix_client.rs` | Never re-login with password on restart; always restore persisted `MatrixSession` from `accounts.json`. |
| Gateway Rust compilation | Dev host (WSL2) / GitHub Actions | Never run `cargo build --features matrix` on a 4C4G VPS (`gateway/build.rs` panics on Linux `< 5500 MB` RAM). |

## 3. Core Data Flows

### 3.1 Inbound Message -> Reply Flow

1. **Matrix Sync & Decrypt** (`gateway/src/matrix_client.rs`): Each hot `MatrixClientHandle` receives `OriginalSyncRoomMessageEvent`, ignores self-sent events and non-joined rooms, extracts `mentions` (`m.mentions` + `matrix.to/#/` HTML links) and `reply_to_event_id`, computes `is_direct = room.is_direct() && active_members_count <= 2`, and pushes `DecryptedMessagePart` to `DedupAggregator`.
2. **150ms Deduplication** (`gateway/src/dedup.rs`): Collapses duplicate `event_id` arrivals across N hot accounts into one `RoomMessageEvent` with aggregated `visible_to`, merged `mentions`, best non-fallback `display_name`, and `is_direct = false` whenever `visible_to.len() > 1`. Emits via WS IPC and caches `event_id` in a 10,000-entry FIFO set.
3. **Engine Ingress & Pre-Routing** (`engine/aimee/main.py::AimeeEngine.on_room_message`):
   - Updates `IdentityMapper` observed display names and marks `visible_to` accounts hot in DB.
   - `ensure_room()` upserts `rooms` row.
   - **Branch A — Control Room** (`room_id == AIMEE_CONTROL_ROOM_ID`): Always active even when `paused`. Ignores admin/character senders and unauthorized non-human senders; dispatches to `ControlRoomHandler` and replies via `@aimee-admin:<server>` (fallback `visible_to[0]`).
   - **Branch B — Global Pause**: Drops non-control messages if `self.paused`.
   - Upserts `room_participants`.
   - **Echo Guard**: Drops AI-sender messages matching `_own_sent_set` or currently in `_active_ai_senders` (prevents multi-account Matrix sync echo storms).
   - **Branch C — OOC Directive** (`((...))` / `（（...））` from humans): Parses via `parse_ooc()`, records `sender_type='ooc'`, patches `rooms.scene_context_json`, resets `TurnGuard`. If no trailing IC text, sends `🎬` reaction and returns; otherwise continues with `ooc.trailing_text`.
4. **Persistence, Cold Wake & Burst Coalescing**:
   - Persists message in `messages` (`record_message()`). On human input, resets `consecutive_ai_turns = 0`, increments `_room_human_seq[room_id]`, and buffers explicit mentions into `_room_burst_mentions`.
   - Sends `pool.wake` for mentioned characters not in `visible_to`.
   - In group chats for human input, sleeps `group_debounce_ms` (default 2200ms); drops if `_room_human_seq` advanced (coalesced into latest message).
5. **Serialized Director Arbitration** (`_room_director_locks[room_id]`):
   - Re-checks `_room_human_seq` and `TurnGuard.can_ai_respond()` (`is_muted` or `consecutive_ai_turns >= max_consecutive_ai_turns`).
   - **Stage-1 Arbitration** (`DirectorArbiter.arbitrate`):
     - DM -> deterministic `reply` to `candidates[0]` (`reply_to = None`).
     - Explicit `@mention` -> deterministic `reply` to `explicit[0]` (and `followup_account = explicit[1]` if `remaining_ai_turns >= 2`).
     - Group open floor -> fast LLM JSON call returning `ignore | react | reply`.
   - `ignore` -> stop; `react` -> send `room.send_reaction` and stop; `reply` -> execute primary reply.
6. **Context Assembly & Humanized Actuation** (`AimeeEngine._execute_character_reply`):
   - Reads `character_states`, `relationships`, L1 `messages` (sanitized via `IdentityMapper`), hybrid Lorebook (`match_lorebook_entries`), hybrid L2 memories (`search_memories_hybrid`, scopes `["shared","dm"]` for DM else `["shared"]`), active promises, 2h cross-room unsummarized snippets (`get_recent_cross_room_snippets`), and OOC directive.
   - Sends early `room.read` in group rooms before LLM latency.
   - Calls `OpenAICompatibleLLMClient.generate_reply()`.
   - Calls `ActuationPipeline.send_humanized_reply()`: splits `||`/newlines -> `read_delay` -> `room.read` -> per-bubble `room.typing(true)` -> sleep `clamp(len*70ms, 800..8000ms)` -> `room.send_text(wait_ack=True)` -> bubble gap -> `finally room.typing(false)`.
   - Persists sent AI bubbles to `messages`, increments `TurnGuard` + DB `consecutive_ai_turns`, and spawns non-blocking `PersonaStateMachine.schedule_post_reply_refresh()`.
7. **Stage-2 Post-Primary Followup** (Group rooms only):
   - Runs only if not paused, `TurnGuard` allows another turn, and `_room_human_seq` unchanged.
   - If Stage-1 had explicit dual `@mention` (`decision.followup_account`), sleeps `group_followup_gap_s` (1.5s) and triggers followup reply.
   - Otherwise calls `DirectorArbiter.arbitrate_followup()` with the primary's actual just-sent bubbles; can choose `ignore` (preferred default), `react`, or `reply` (max 2 bubbles).

### 3.2 Background Life-Loop Flow (`WakeGateLoop`, 60s tick)

Runs concurrently with `GatewayIpcClient.run_forever()` in `engine/aimee/main.py::run_async()`:

1. Skips tick if `paused`.
2. **Idle L2 Summarization** (`IdleSummarizer.scan_and_summarize_once`): Finds non-control rooms with `last_message_at > last_summarized_at` and idle `>= 30 min`; extracts `episode`, `user_fact`, `promise` via LLM JSON; batch-embeds and fans out to participating AI accounts; updates `last_summarized_at`.
3. **Schedule & Presence Sync** (`sync_schedules_and_presence_once`): Resolves active slot (supports midnight wrap-around); updates `character_states` on slot change if not protected by `schedule_protect_minutes` (30m); pushes `account.presence` on change or every 15m (Gateway skips waking already-cold accounts for `offline`).
4. **Due Promises Check** (`evaluate_due_promises`): Pure SQL check for `mem_type='promise' AND status='active' AND due_at <= now`. Expires promises stale `> 24h`; enforces daily cap and unmuted target DM (fallback `source_room_id`).
5. **Idle Bubble Gate** (`evaluate_idle_bubbles`, every 15–30 min): Pure-code zero-LLM gate checking slot `proactive_allowed` + `online` + daily cap + cooldown + unmuted DM idle `60m..14d` + probability roll; fires at most 1 idle bubble per check.
6. **Proactive Execution** (`AimeeEngine.execute_proactive_trigger`): Acquires `_room_director_locks[room_id]`, calls `llm.generate_proactive_message()`, delivers via `ActuationPipeline` (max 2 bubbles, no read receipt), records messages, marks promise `triggered`, and logs to `proactive_logs`.

### 3.3 Startup & Reconnect Flow

- **Gateway boot**: Loads env -> ensures dirs -> auto-wakes `AIMEE_BOOT_ACCOUNTS` as `PoolPolicy::Pinned` -> serves `/health` and `/ws`. On new WS client connect, cancels previous connection (`active_conn_cancel`) so `inbound_rx` transfers cleanly without losing queued events.
- **Engine boot**: `db.connect()` (WAL + `sqlite-vec` + migrations) -> `embedder.initialize()` (probes remote `/embeddings` or falls back to `LocalHashEmbedder(256)`) -> `db.ensure_vector_tables()` -> seeds `IdentityMapper` from DB -> `reload_personas()` (syncs characters + lorebook + `lorebook_vec`) -> backfills missing `memories_vec`.
- **IPC `on_connect`**: Wakes `@aimee-admin:<server>` (if `AIMEE_CONTROL_ROOM_ID` set) and all `pool_policy == "pinned"` characters -> forces one schedule/presence sync.

## 4. Deployment Topology

- **Local Dev**: `docker-compose.yml` or direct `cargo run` (stub mode by default) + `uv run aimee-engine`.
- **Production (4C4G VPS)**: `docker-compose.yml` + `docker-compose.prod.yml` (`gateway` uses prebuilt `aimee-gateway:latest` image from `gateway/Dockerfile.prebuilt`, `mem_limit: 512m`; `engine` `mem_limit: 1024m`). Prebuilt Linux `x86_64` binary built offline via `scripts/build-gateway.ps1 -Matrix` (WSL Ubuntu-24.04) or `.github/workflows/gateway-release.yml`, uploaded via `scripts/deploy-gateway.ps1`.
