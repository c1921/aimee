# Module: Rust Gateway (`gateway/`)

> Tier-2 on-demand doc. Load when modifying Matrix E2EE, session handling, hot/cold pool, 150ms dedup, IPC server, or offline Rust build/deploy scripts.

## 1. Scope & Files

- `gateway/src/main.rs` — `GatewayConfig`, logging (`tracing_subscriber` JSON), boot auto-wake, Axum HTTP/WS server.
- `gateway/src/ipc.rs` — `GatewayState`, `InboundEnvelope`, `OutboundAction`, `/health`, `/ws`, `dispatch_command`, `with_hot_client`.
- `gateway/src/pool.rs` — `PoolManager`, `PoolPolicy` (`Pinned | Auto | Disabled`), `PoolState` (`Hot | Cold`), LRU eviction.
- `gateway/src/dedup.rs` — `DedupAggregator`, `DecryptedMessagePart`, `EmittedCache` (10k FIFO).
- `gateway/src/matrix_client.rs` — `MatrixClientHandle`, `AccountSession`, `EncryptionPolicy`, `extract_matrix_to_mentions`, `ensure_cross_signing_bootstrapped`.
- `gateway/src/media.rs` — `MediaBridge`, `VoicePayload` (path validation for `data/media_tmp/`).
- `gateway/build.rs` — Linux low-memory OOM build guard (`< 5500 MB` RAM with `--features matrix`).
- `scripts/build-gateway.ps1`, `scripts/build-gateway.sh`, `scripts/deploy-gateway.ps1`, `gateway/Dockerfile*`, `.github/workflows/gateway-release.yml`.

## 2. Feature Compilation Modes

- **Default (stub mode, `cargo test` / `cargo run`)**: No `matrix-sdk` compiled. `MatrixClientHandle` logs actions and returns synthetic `$local_*` / `$react_*` IDs; does not require `accounts.json`.
- **Production (`--features matrix`)**: Enables `matrix-sdk = 0.20` (`e2e-encryption`, `sqlite`, `bundled-sqlite`, `automatic-room-key-forwarding`). Requires valid `AccountSession` in `AIMEE_CREDENTIALS_PATH`.

## 3. Key Invariants & Behavior

1. **Session Restore Only (`matrix_client.rs`)**:
   - `restore_or_init()` requires a persisted `AccountSession` (`user_id`, `device_id`, `access_token`, `homeserver_url`) from `accounts.json` and calls `client.matrix_auth().restore_session(...)`. Password login is forbidden.
   - `ensure_cross_signing_bootstrapped()` runs once on restore; uses optional `session.password` **only** if homeserver demands UIAA password for cross-signing keys.
   - Per-account crypto store path: `<AIMEE_CRYPTO_STORES_DIR>/<sanitized_localpart>` (`sanitize_account_dir`).
   - Invites: Auto-joins `StrippedRoomMemberEvent` (`MembershipState::Invite`) with exponential retry (`1s..16s`, 5 attempts), plus joins pending `invited_rooms()` after initial `sync_once(timeout=0)`.
   - Sync loop: Runs `sync_once(timeout=0)` first to absorb pre-startup history immediately, then spawns background `client.sync(settings)` retrying every 3s on error.
2. **Hot/Cold Pool (`pool.rs`)**:
   - `max_hot` is hard-clamped to `1..=10`.
   - `AIMEE_BOOT_ACCOUNTS` are registered as `PoolPolicy::Pinned` and auto-woken at startup.
   - Unregistered accounts waking via IPC default to `PoolPolicy::Auto` and enter `lru_auto`.
   - When at capacity, `wake()` evicts the oldest `Auto` account (`stop_sync()` -> `Cold`). Fails if all hot accounts are `Pinned`.
   - `with_hot_client()` calls `pool.touch(account_id)` and auto-wakes cold accounts before executing room commands.
   - **Exception**: `AccountPresence` with `status == "offline"` skips waking if the account is already cold (`get_hot_client().is_none()`).
3. **150ms Dedup & Group Detection (`dedup.rs`, `matrix_client.rs`)**:
   - `matrix_client` ignores non-joined rooms and self-sent events (`own == ev.sender`), extracts mentions from both `m.mentions` and `matrix.to/#/` HTML links (URL-decoding `%40`/`%3A`), and sets `is_direct = room.is_direct() && active_members_count <= 2`.
   - `DedupAggregator::ingest()` drops `event_id` already in `EmittedCache` (FIFO cap 10,000).
   - For pending `event_id`, merges `visible_to` (deduped), `mentions` (deduped), `reply_to_event_id`, prefers non-fallback `display_name` (not empty / raw MXID / bare localpart), and forces `is_direct = false` if `!part.is_direct || visible_to.len() > 1`.
   - Flushes after `window` (`AIMEE_DEDUP_WINDOW_MS`, default 150ms) to `inbound_tx`.
4. **WS Reconnect Handoff (`ipc.rs`)**:
   - Single `inbound_rx` channel shared across WS lifetimes (`Mutex<Option<Receiver>>`).
   - New `/ws` connection triggers `active_conn_cancel` on the previous connection, waits up to `20 * 50ms = 1s` to acquire `inbound_rx`, and returns it to `GatewayState` on disconnect.
5. **Stubbed Actions**:
   - `send_voice` and `send_image` return synthetic IDs even under `--features matrix`.
   - Inbound `media_local_path` is always `None`.

## 4. Build, Test & Deploy Commands

- Local unit tests (stub mode): `cd gateway && cargo test`
- Offline Linux `x86_64` Release build (Windows + WSL Ubuntu-24.04): `.\scripts\build-gateway.ps1 -Matrix` (stages sources into WSL ext4 `~/.cache/aimee-gateway-src` to avoid 9P I/O bottleneck; outputs `dist/linux-x86_64/aimee-gateway`, `.sha256`, `.tar.gz`, `build-manifest.json`).
- Deploy prebuilt artifact to VPS: `.\scripts\deploy-gateway.ps1 -HostName your-vps-host [-Mode binary|docker-image] [-DryRun]`.
