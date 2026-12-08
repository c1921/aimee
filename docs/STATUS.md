# AIMee Development Status & Known Gaps

> Tier-1 context doc. Reflects verified codebase state as of commit `ca92d41` (2026-12-08). Keep updated after each milestone or feature change.

## 1. Current Milestone Summary

Phases 1–4 are implemented and covered by automated unit + end-to-end tests:
- **Python test suite**: 71 tests across 5 files (`test_skeleton.py`, `test_phase2_rp_kernel.py`, `test_phase3_group_director.py`, `test_phase4_memory_lore_lifeloop.py`, `test_usage_telemetry.py`).
- **Rust test suite**: 9 unit tests in `gateway/src/` (`dedup`, `ipc`, `matrix_client`, `pool`) running in default stub mode.
- **Post-Phase-4 observability**: LLM/Embedding usage telemetry, SQLite `llm_usage_logs` persistence, structured `llm_usage` JSON logs, and Control Room `!usage` reporting are implemented.

## 2. Feature Matrix (Code-Verified)

| Domain | Status | Verified Capabilities |
|---|---|---|
| **Gateway Core & E2EE** | Implemented | `matrix-sdk 0.20` (`--features matrix`), `MatrixSession` restore, SQLite Crypto Store, TOFU permissive E2EE, one-time UIAA cross-signing bootstrap, invite auto-join, `sync_once(0)` + sync loop, `send_text` (+ `reply_to`), `send_reaction`, `send_read_receipt`, `set_typing`, `redact`, `set_presence` (graceful homeserver fallback). |
| **Gateway Pool & Dedup** | Implemented | Hot/cold pool (`<= 10`), `Pinned`/`Auto`/`Disabled` policies, LRU eviction, 150ms sliding-window dedup (`visible_to` merge, forced group flag, 10k FIFO cache), WS reconnect handoff. |
| **RP Kernel & Personas** | Implemented | SillyTavern V2/V3 JSON & PNG (`ccv3`/`chara`) hot-reload, macro expansion, `IdentityMapper` MXID sanitization, async `PersonaStateMachine` (clamped deltas, optimistic concurrency, fast-track promise extraction), `ActuationPipeline` (`\|\|` & newline bubble split, read delay, typing duration). |
| **Control Room Ops** | Implemented | `!help`, `!inspect`, `!state` (read + absolute/`+-` delta updates), `!reload [--reset-state]`, `!memories`/`!mem` (list + hybrid search), `!summarize [!room_id]`, `!pause [on\|off]`, `!resume`, `!wake`. |
| **Group Director** | Implemented | Deterministic DM & `@mention` routing, Stage-1 & Stage-2 post-primary LLM arbitration (`ignore`/`react`/`reply`), speaker fairness hint, optional quote suppression, `TurnGuard` (`max_consecutive_ai_turns = 2`), `((OOC))` scene binding (`🎬` ack), 2.2s human burst coalescing, human interruption cancellation, AI echo suppression. |
| **Memory, Lore & Life-Loop** | Implemented | SQLite WAL + FTS5 trigram (+ CJK 2-char LIKE fallback) + `sqlite-vec` cosine + RRF hybrid search, `EmbeddingProvider` (OpenAI remote + `LocalHashEmbedder` fallback + auto-rebuild on signature change), dual-channel scoped lorebook with char budget, 30m `IdleSummarizer` with cross-character fan-out & ±30m promise dedup, 2h cross-room unsummarized bridge, `WakeGateLoop` (schedule/presence sync, 30m override protection, due-promise & zero-cost idle-bubble proactive DM). |
| **LLM Usage & Cost Observability** | Implemented | Every chat, proactive, arbiter, state-reflection, idle-summary, and remote-embedding call emits a normalized `UsageRecord` (`aimee/llm/usage.py`): standardized `call_type`, multi-provider token/cache/reasoning extraction with `NULL` vs `0` semantics, prompt-section character breakdown, request id, latency/TPS. Records persist to SQLite `llm_usage_logs` (5 indexes) and log as structured `llm_usage` JSON; Control Room exposes `!usage [today\|24h\|7d\|30d\|all]`, `!usage recent [1-20]`, and today-usage digests in `!inspect`; `AIMEE_USAGE_RETENTION_DAYS` enables startup + daily WakeGate pruning. |
| **Offline Build & Provisioning** | Implemented | WSL2/Docker offline release scripts (`scripts/build-gateway.*`), VPS deploy script (`scripts/deploy-gateway.ps1`), GitHub Actions release workflow, `engine/scripts/provision_accounts.py` (Tuwunel UIAA + avatar sync). |

## 3. Stubbed / Unimplemented Items (Do Not Assume Working)

1. **Voice & Image Sending (Gateway + Engine)**:
   - `gateway/src/matrix_client.rs::send_voice` and `send_image` are stubs returning synthetic `$voice_*` / `$img_*` IDs even with `--features matrix`.
   - `engine/aimee/actuation/voice.py::synthesize_voice_ogg` raises `NotImplementedError`.
   - `AIMEE_TTS_ENDPOINT` is parsed in `config.py` and listed in `.env.example`, but not yet wired to any TTS client.
2. **Inbound Media Decryption / Vision**:
   - `gateway/src/matrix_client.rs` always emits `media_local_path: None` for inbound `image`/`audio`/`video`/`file` messages; `data/media_tmp/` download/decryption is not yet implemented.
3. **Room Mute Control Command**:
   - `rooms.is_muted` is enforced in `TurnGuard`, `WakeGateLoop`, and `execute_proactive_trigger`, but there is currently no `!mute` / `!unmute` command in `ControlRoomHandler`.
4. **Unused Gateway Actions**:
   - `pool.sleep`, `room.join`, and `room.redact` are implemented in Gateway and `engine/aimee/protocol.py`, but not currently invoked by `AimeeEngine` runtime flows (invites auto-join inside Gateway; cold eviction is handled by Gateway LRU).
5. **Gateway Tests Under `--features matrix`**:
   - Current unit tests in `gateway/src/` run under default (stub) features; `[UNCERTAIN]` whether all unit tests compile/pass unchanged with `cargo test --features matrix` (not executed locally on Windows host).

## 4. Operational Notes & Constraints

- **Private live environment details** (SSH host, remote paths, live rooms, deployed characters) belong exclusively in gitignored `AGENTS.local.md` (read before server/ops tasks; never commit).
- **Engine Docker `ffmpeg`**: `engine/Dockerfile` skips `ffmpeg` by default (`ARG INSTALL_FFMPEG=0`); enable only when voice actuation is implemented.
- **Presence on Tuwunel / Homeservers**: `set_presence` gracefully swallows `M_UNRECOGNIZED` / `404` / `405` / `501` if a homeserver disables Matrix presence.
