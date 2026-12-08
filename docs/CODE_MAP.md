# AIMee Code Map

> Tier-1 context doc. Fast index of files, key symbols, responsibilities, and task-to-file routing.

## 1. Quick Task -> File Locator

| Task / Symptom | Primary Files | Module Doc |
|---|---|---|
| IPC JSON schema / new WS command | `gateway/src/ipc.rs`, `engine/aimee/protocol.py`, `engine/aimee/ipc_client.py` | [gateway.md](modules/gateway.md), [CONTRACTS.md](CONTRACTS.md) |
| Matrix E2EE, session restore, cross-signing, sync, send/react/presence | `gateway/src/matrix_client.rs` | [gateway.md](modules/gateway.md) |
| Hot/cold pool eviction, boot accounts, dedup window | `gateway/src/pool.rs`, `gateway/src/dedup.rs`, `gateway/src/main.rs` | [gateway.md](modules/gateway.md) |
| Message routing, debounce, echo suppression, Stage-2 orchestration | `engine/aimee/main.py` | [engine-core.md](modules/engine-core.md) |
| Group arbiter decisions, `@mention` detection, speaker fairness, quoting | `engine/aimee/director/arbiter.py`, `engine/aimee/director/turn_guard.py` | [director-and-llm.md](modules/director-and-llm.md) |
| `((OOC))` scene instructions | `engine/aimee/director/ooc.py`, `engine/aimee/main.py` | [director-and-llm.md](modules/director-and-llm.md) |
| RP system prompt, L1 turn merging, LLM HTTP client / JSON parsing | `engine/aimee/llm/client.py` | [director-and-llm.md](modules/director-and-llm.md) |
| Typing delay, bubble splitting (`\|\|`), read receipts | `engine/aimee/actuation/pipeline.py`, `engine/aimee/actuation/voice.py` | [engine-core.md](modules/engine-core.md) |
| Control Room commands (`!inspect`, `!state`, `!reload`, etc.) | `engine/aimee/admin/control_room.py`, `engine/aimee/main.py` | [engine-core.md](modules/engine-core.md) |
| LLM/Embedding usage telemetry, cache hit metrics, Prompt breakdown, `!usage` | `engine/aimee/llm/usage.py`, `engine/aimee/llm/client.py`, `engine/aimee/memory/db.py`, `engine/aimee/main.py`, `engine/aimee/admin/control_room.py` | [director-and-llm.md](modules/director-and-llm.md), [memory-and-lorebook.md](modules/memory-and-lorebook.md) |
| Character cards (V2/V3/PNG), macros, `IdentityMapper`, ref resolution | `engine/aimee/persona/loader.py`, `engine/aimee/persona/identity.py` | [persona-and-lifeloop.md](modules/persona-and-lifeloop.md) |
| Async mood/energy/relationship updates & fast-track promises | `engine/aimee/persona/state_machine.py` | [persona-and-lifeloop.md](modules/persona-and-lifeloop.md) |
| Schedules, presence sync, wake gate, proactive DM | `engine/aimee/life_loop/schedule.py`, `engine/aimee/life_loop/wake_gate.py` | [persona-and-lifeloop.md](modules/persona-and-lifeloop.md) |
| SQLite tables, migrations, FTS5/vec hybrid search, cross-room bridge | `engine/aimee/memory/db.py`, `engine/aimee/memory/embeddings.py` | [memory-and-lorebook.md](modules/memory-and-lorebook.md) |
| Dynamic lorebook matching & vector sync | `engine/aimee/memory/lorebook.py` | [memory-and-lorebook.md](modules/memory-and-lorebook.md) |
| 30m idle L2 summarization & promise dedup | `engine/aimee/memory/summarizer.py` | [memory-and-lorebook.md](modules/memory-and-lorebook.md) |
| Env vars & fallback model resolution | `engine/aimee/config.py`, `gateway/src/main.rs`, `.env.example` | [CONTRACTS.md](CONTRACTS.md) |
| Tuwunel batch account registration & avatar/profile sync | `engine/scripts/provision_accounts.py` | [engine-core.md](modules/engine-core.md) |
| Offline Rust builds, VPS deploy, Docker, CI | `scripts/build-gateway.*`, `scripts/deploy-gateway.ps1`, `docker-compose*.yml`, `.github/workflows/gateway-release.yml` | [gateway.md](modules/gateway.md) |

## 2. Rust Gateway (`gateway/`)

| File | Key Symbols | Responsibility |
|---|---|---|
| `gateway/Cargo.toml` | feature `matrix` (optional `matrix-sdk = 0.20`) | Crate deps; default builds stub mode, `--features matrix` enables full E2EE + bundled SQLite. |
| `gateway/build.rs` | `parse_mem_total_kb` | Build-time OOM guard: panics on Linux with `< 5500 MB` RAM when `--features matrix` is enabled (override: `AIMEE_ALLOW_LOW_MEM_BUILD=1`). |
| `gateway/src/main.rs` | `GatewayConfig`, `main`, `init_logging` | Env parsing, dir init, `AIMEE_BOOT_ACCOUNTS` pinned auto-wake, Axum router (`/health`, `/ws`), JSON tracing. |
| `gateway/src/ipc.rs` | `InboundEnvelope`, `OutboundAction`, `GatewayState`, `health_handler`, `ws_handler`, `dispatch_command`, `with_hot_client` | Bearer-authenticated WS server, single-active-engine handoff (`active_conn_cancel`), command dispatch + `cmd.ack`, auto-wake on hot-client miss (skips cold `offline` presence). |
| `gateway/src/pool.rs` | `PoolPolicy`, `PoolState`, `AccountEntry`, `PoolManager` | Hot/cold client pool (`max_hot` clamped `1..=10`), LRU eviction of `Auto` accounts skipping `Pinned`, `Disabled` rejection, per-account store dir sanitization. |
| `gateway/src/dedup.rs` | `DecryptedMessagePart`, `DedupAggregator`, `EmittedCache` | 150ms sliding-window dedup across hot accounts; merges `visible_to`/`mentions`/`reply_to`/best `display_name`; forces `is_direct = false` on multi-account observation; 10k FIFO emitted cache. |
| `gateway/src/matrix_client.rs` | `AccountSession`, `EncryptionPolicy`, `MatrixClientHandle`, `load_account_session`, `extract_matrix_to_mentions`, `ensure_cross_signing_bootstrapped` | Restores persisted `MatrixSession` (no password login), TOFU permissive E2EE, one-time UIAA cross-signing bootstrap, invite auto-join, `sync_once(0)` + background sync loop, Matrix send/read/typing/react/redact/presence; stub voice/image. |
| `gateway/src/media.rs` | `VoicePayload`, `MediaBridge` | Validates voice payload path for shared `data/media_tmp/` bridge. |

## 3. Python Engine (`engine/aimee/`)

| File | Key Symbols | Responsibility |
|---|---|---|
| `engine/aimee/config.py` | `Settings`, `REPO_ROOT` | Pydantic settings from `.env`; resolves relative paths against `REPO_ROOT`; exposes `effective_*_model`, `human_id_set`, `parsed_user_display_names`. |
| `engine/aimee/protocol.py` | `RoomMessageEvent`, `CmdAckEvent`, `OutboundCommand`, 11 `*Cmd` models | Mirror of Rust IPC schema; generates `cmd_<12hex>` IDs. |
| `engine/aimee/ipc_client.py` | `GatewayIpcClient` | Auto-reconnecting WS client (exponential backoff 1s..30s), `send_command(wait_ack)`, `on_connect` hook, `event_id`/`cmd_id` contextvars propagation. |
| `engine/aimee/logging_setup.py` | `event_id_var`, `cmd_id_var`, `JsonTraceFormatter`, `configure_logging` | Structured JSON stdout logs with cross-process correlation IDs; optional `log_fields` dict extras (used for the `llm_usage` object). |
| `engine/aimee/main.py` | `AimeeEngine`, `run_async`, `cli`, `_on_usage_record`, `usage_report_cmd` | Central orchestrator: startup/shutdown, usage recorder wiring + retention prune, persona reload, Control Room actions, `on_room_message` pipeline, `_execute_character_reply`, `execute_proactive_trigger`, burst/echo/lock management, `!usage` report formatting. |
| `engine/aimee/admin/control_room.py` | `ControlActions`, `CommandResult`, `ControlRoomHandler` | Parses `/`, `//`, `!` admin commands (`help`, `inspect`, `state`, `reload`, `memories`/`mem`, `summarize`, `usage`, `pause`, `resume`, `wake`). |
| `engine/aimee/director/arbiter.py` | `ArbiterResult`, `CandidateBrief`, `DirectorArbiter`, `detect_explicit_mentions`, `build_arbiter_messages`, `build_followup_arbiter_messages` | DM shortcut, deterministic explicit `@mention` routing, Stage-1 & Stage-2 LLM JSON arbitration, speaker-fairness summary, optional-quote suppression. |
| `engine/aimee/director/turn_guard.py` | `TurnDecision`, `TurnGuard` | Hard per-room consecutive AI turn cap (default 2) + mute check; synced with `rooms.consecutive_ai_turns`. |
| `engine/aimee/director/ooc.py` | `OocDirective`, `parse_ooc`, `build_scene_context_patch` | Parses `((...))` / `（（...））` directives (standalone or prefixed), clear keywords, rolling 3-item `ooc_history`. |
| `engine/aimee/persona/loader.py` | `ScheduleSlot`, `CharacterSchedule`, `LorebookItem`, `LoadedCharacter`, `PersonaLoader`, `extract_png_card_payload`, `expand_card_macros` | Hot-reloads SillyTavern V2/V3 JSON & PNG (`ccv3`/`chara`) cards, bare `@localpart` -> `@localpart:<server>` resolution, `schedule.yaml`, `world/lorebook.yaml`, embedded `character_book`. |
| `engine/aimee/persona/identity.py` | `IdentityMapper`, `resolve_character_ref` | Maps `@user:domain` / bare `@localpart` to nicknames before LLM/L2; resolves Control Room shorthands (`@luna`, Element mention pills). |
| `engine/aimee/persona/state_machine.py` | `PromiseDraft`, `StateReflectionOutput`, `PersonaStateMachine`, `build_reflection_messages` | Non-blocking per-account serialized post-reply reflection; clamps deltas (`energy ±10`, `affinity ±8`, `trust ±6`); optimistic concurrency against manual `/state`; fast-track promise capture. |
| `engine/aimee/llm/client.py` | `OpenAICompatibleLLMClient`, `build_chat_messages`, `build_chat_messages_with_breakdown`, `format_current_time_cn`, `format_timestamp_cn`, `_merge_l1_turns`, `_extract_json_object`, `_emit_usage` | OpenAI-compatible `/chat/completions` client (`httpx`), RP prompt builder with per-section character breakdown (persona, state, relationship, lore, memories, promises, cross-room bridge, OOC, format rules), proactive prompt builder, JSON mode with 400 fallback & 2-try parse retry, `on_usage` telemetry emission and API-key-redacted errors. |
| `engine/aimee/llm/usage.py` | `UsageContext`, `usage_context`, `get_usage_context`, `UsageMetrics`, `extract_usage_metrics`, `UsageRecord`, `UsageRecorder`, `KNOWN_CALL_TYPES`, `build_basic_prompt_breakdown`, `extract_request_id`, `compute_tokens_per_sec`, `local_date_from_ms` | Shared usage-telemetry primitives: contextvar attribution (`call_type`/account/room/event), normalized multi-provider token/cache/reasoning extraction, per-call `UsageRecord` with JSON log projection, request-id capture, TPS and local-date helpers. |
| `engine/aimee/actuation/pipeline.py` | `split_bubbles`, `ActuationPipeline` | Splits `\|\|` and newlines into capped bubbles (merges overflow without text loss); per-room lock; humanized read delay, typing duration (`70ms/char`, `800..8000ms`), bubble gap, guaranteed typing-off cleanup. |
| `engine/aimee/actuation/voice.py` | `VoiceArtifact`, `synthesize_voice_ogg` | Placeholder (`NotImplementedError`) for future TTS + ffmpeg Ogg/Opus + MSC3245 waveform. |
| `engine/aimee/memory/db.py` | `SCHEMA_SQL`, `Database`, `_extract_search_terms`, `record_llm_usage`, `get_usage_summary`, `list_recent_llm_usage`, `prune_llm_usage_before` | Single-file SQLite WAL store; additive migrations; CRUD for core tables (incl. `llm_usage_logs`) + 2 dynamic `vec0` tables; FTS5 trigram + CJK 2-char LIKE fallback; cosine KNN + RRF hybrid ranking; cross-room bridge; proactive logs; usage aggregation (Chat-only cache rate, prompt composition) and retention pruning. |
| `engine/aimee/memory/embeddings.py` | `Embedder`, `LocalHashEmbedder`, `OpenAIEmbeddingClient`, `EmbeddingProvider`, `serialize_float32` | Dual-mode embeddings: OpenAI `/embeddings` when configured & reachable, deterministic 256-d signed-hash CJK/Latin fallback otherwise; prevents mixing vector spaces; remote client emits `UsageRecord`s (`on_usage`) while local hash embedder records nothing. |
| `engine/aimee/memory/lorebook.py` | `sync_lorebook_vectors`, `match_lorebook_entries` | Scoped (`global`, room, `character:<id>`) hybrid constant + keyword + `lorebook_vec` semantic recall with count and character-budget truncation. |
| `engine/aimee/memory/summarizer.py` | `IdleSummarizer`, `SummaryExtractionOutput`, `parse_due_at_ms`, `make_promise_dedup_key`, `_is_duplicate_promise`, `get_zoneinfo` | 30m idle room compressor -> `episode`, `user_fact`, `promise` fanned out to participating AIs; ±30m fuzzy promise dedup; MXID sanitization. |
| `engine/aimee/life_loop/schedule.py` | `PresenceStatus`, `resolve_active_slot`, `normalize_presence`, `get_local_date_str`, `should_refresh_state_for_slot` | Schedule slot resolution (midnight wrap-around) and 30m RP/manual-edit protection check. |
| `engine/aimee/life_loop/wake_gate.py` | `ProactiveTrigger`, `WakeGateLoop` | 60s life-loop orchestrating idle summarization, schedule/presence sync, due-promise SQL checks, once-per-local-day usage retention pruning (`AIMEE_USAGE_RETENTION_DAYS`), and 15–30m zero-cost idle-bubble gating. |

## 4. Characters, Scripts, Infra & Tests

| Path | Role |
|---|---|
| `characters/test-luna/`, `characters/test-kai/` | Sample V2 character cards (`card.json`, bare `@localpart`), `schedule.yaml`, `avatar.png`. |
| `characters/world/lorebook.yaml` | Global worldbook entries loaded on startup/`!reload`. |
| `engine/scripts/provision_accounts.py` | Batch Tuwunel UIAA registration (`m.login.registration_token`), deterministic badge PNG generation, displayname/avatar sync, writes `accounts.json`. |
| `scripts/build-gateway.ps1`, `scripts/build-gateway.sh` | Offline Linux `x86_64` Release builder (WSL2 ext4 staging or Docker; `--matrix`, `--offline`, `--vendor`, `--bootstrap-rust`); outputs `dist/linux-x86_64/`. |
| `scripts/deploy-gateway.ps1` | Uploads prebuilt binary (+ SHA256 & `ldd` check) or Docker image tar to VPS; never invokes `cargo` remotely. |
| `docker-compose.yml`, `docker-compose.prod.yml`, `gateway/Dockerfile*`, `engine/Dockerfile` | Local dev and 4C4G VPS production containers. |
| `.github/workflows/gateway-release.yml` | CI `cargo test --locked` + Ubuntu 24.04 `x86_64` release build artifact upload. |
| `engine/tests/test_skeleton.py` | Phase 1 skeleton tests (Python 3.14, loader, IPC roundtrip, schema, actuation, DM E2E). |
| `engine/tests/test_phase2_rp_kernel.py` | Phase 2 tests (WAL/CRUD, V2/V3/PNG loader, IdentityMapper, prompt builder, JSON extraction, StateMachine, Control Room, 55-turn E2E). |
| `engine/tests/test_phase3_group_director.py` | Phase 3 tests (OOC, Stage-1/2 arbiter, TurnGuard, echo suppression, burst coalescing, human interruption, speaker fairness). |
| `engine/tests/test_phase4_memory_lore_lifeloop.py` | Phase 4 tests (hybrid FTS5+vec & model-switch reindex, dual-channel lorebook, 30m summarizer, midnight schedule/presence sync, wake gate, cross-scene promise -> proactive DM E2E). |
| `engine/tests/test_usage_telemetry.py` | Usage telemetry tests (37): multi-provider metric/cache extraction (incl. strict `NULL` vs `0`), prompt-breakdown parity and section counts, LLM/embedding client telemetry with retry accounting and log/error redaction, SQLite `llm_usage_logs` legacy migration + aggregation/recent/pruning, Control Room `!usage`/`!inspect` reports and argument handling, full-chain `usage_context` attribution (chat/group/proactive/arbiter/state/summary), and once-per-local-day WakeGate retention pruning. |
