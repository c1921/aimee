# Module: Engine Core, Control Room & Actuation

> Tier-2 on-demand doc. Load when modifying `AimeeEngine` lifecycle, message routing, burst/echo guards, Control Room commands, actuation pacing, IPC client, logging, or account provisioning.

## 1. Scope & Files

- `engine/aimee/main.py` — `AimeeEngine`, `run_async`, `cli`.
- `engine/aimee/config.py` — `Settings` (Pydantic env config + relative path resolution).
- `engine/aimee/ipc_client.py` — `GatewayIpcClient` (auto-reconnect WS client + ack futures).
- `engine/aimee/protocol.py` — Pydantic IPC models mirroring `gateway/src/ipc.rs`.
- `engine/aimee/admin/control_room.py` — `ControlRoomHandler`, `ControlActions` protocol.
- `engine/aimee/actuation/pipeline.py` — `ActuationPipeline`, `split_bubbles`.
- `engine/aimee/actuation/voice.py` — `VoiceArtifact`, `synthesize_voice_ogg` (placeholder).
- `engine/aimee/logging_setup.py` — `JsonTraceFormatter`, `event_id_var`, `cmd_id_var`.
- `engine/scripts/provision_accounts.py` — Tuwunel UIAA account registration & profile/avatar sync.

## 2. `AimeeEngine` Lifecycle & Concurrency Model (`main.py`)

### Startup & Reconnect
1. `startup()`: `db.connect()` -> `embedder.initialize()` -> `db.ensure_vector_tables()` -> `identity_mapper.seed_observed()` -> `reload_personas()` -> `_backfill_memory_vectors(limit=500)`.
2. `run_async()`: Runs `ipc.run_forever()` and `wake_gate.run_forever()` via `asyncio.gather()`; always calls `shutdown()` (`wake_gate.stop()`, `ipc.stop()`, `state_machine.shutdown()`, `embedder.close()`, `llm.close()`, `db.close()`).
3. `on_ipc_connected()`: Clears `_hot_accounts`, sends `pool.wake(wait_ack=True)` for `@aimee-admin:<server>` (when `control_room_id` is set) and all `pinned` characters, marks them hot in DB, then calls `wake_gate.sync_schedules_and_presence_once(force_presence=True)`.

### Per-Room Safety & Concurrency Structures
- `_room_director_locks: dict[str, asyncio.Lock]`: Serializes arbitration + actuation per room (also acquired by `execute_proactive_trigger`).
- `_own_sent_set` / `_own_sent_order` (FIFO cap 500) + `_active_ai_senders: set[(room_id, account_id)]`: Drops Matrix sync echoes of AI bubbles observed by other hot accounts in the same group.
- `_room_human_seq: dict[str, int]`: Monotonic counter incremented on every human message (and standalone OOC). Used for:
  1. **Group burst coalescing**: Human group messages sleep `group_debounce_ms` (default 2200ms); superseded tasks exit early while mentions collected in `_room_burst_mentions[room_id]` are merged into the surviving turn.
  2. **Human interruption cancellation**: Checked before acquiring room lock, after explicit followup gap (`group_followup_gap_s = 1.5s`), and after Stage-2 LLM arbitration to abort pending followups cleanly.

### Inbound Message Dispatch Order (`on_room_message`)
1. Observe sender display name (`IdentityMapper.observe`) and mark `visible_to` accounts hot.
2. `db.ensure_room(room_id, is_direct, is_control_room)`.
3. **Control Room**: Ignore admin/character senders and non-whitelisted senders (`human_id_set`). Always processed even if `self.paused`. Replies via `@aimee-admin:<server>` (or `visible_to[0]`).
4. **Pause Check**: Return immediately if `self.paused`.
5. Upsert `room_participants` (sender + visible characters).
6. **AI Echo Check**: Drop if AI sender and (`_is_own_event` or `(room_id, sender)` in `_active_ai_senders`).
7. **OOC Parsing** (human senders only): Persist `sender_type='ooc'`, patch `rooms.scene_context_json`, reset `TurnGuard`. Standalone OOC reacts `🎬` and returns; prefixed OOC continues with `ooc.trailing_text`.
8. Record message in `messages`, reset `TurnGuard` on human input, buffer group mentions, wake cold mentioned characters (`pool.wake`), debounce human group bursts.
9. Under `_room_director_locks[room_id]`: check `TurnGuard` -> Stage-1 `arbiter.arbitrate()` -> execute `ignore | react | reply` -> if group reply succeeded and `TurnGuard` permits, run Stage-2 followup (explicit dual-mention shortcut or `arbiter.arbitrate_followup()`).

## 3. Control Room Commands (`admin/control_room.py`)

- Accepts `/`, `//`, and `!` prefixes (normalizes Chinese quotes via `shlex.split`).
- Commands: `help`, `inspect [@char|!room_id]`, `state <@char> [k=v ...]`, `reload [--reset-state]`, `memories`/`mem <@char> [query]`, `summarize [!room_id]`, `pause [on|off]`, `resume`, `wake <@char>`.
- Allowed `state` keys: `mood`, `location`, `activity`, `energy`, `affinity`, `trust`, `tag`/`dynamic_tag`, `notes`/`private_notes`, `target`/`user`. Numeric keys (`energy`, `affinity`, `trust`) accept absolute integers or `+N`/`-N` deltas.
- `reload` preserves evolved states/relationships unless `--reset-state` is passed; refreshes `characters`, `lorebook_entries`, and `lorebook_vec`.

## 4. Actuation Pipeline (`actuation/pipeline.py`)

- `split_bubbles(raw_text, max_bubbles=4)`: Splits on `||` or `\r?\n+`. Overflow parts beyond `max_bubbles` are merged into the final bubble with CJK-aware punctuation (`，` vs space) so no text is truncated.
  - Effective caps from `main.py`: DM = `4`, Group primary = `3`, Group followup = `2`, Proactive DM = `2`.
- `send_humanized_reply()`: Serialized by `ActuationPipeline._room_locks[room_id]`.
  1. Optional read delay (`1.5..4.0s` DM; `0.5..1.5s` group unless `skip_read_receipt=True` because early `room.read` was already sent) -> `room.read`.
  2. For each bubble: `room.typing(true, timeout_ms=typing_ms+1000)` -> sleep `clamp(len*70ms, 800..8000ms)` -> `room.send_text(reply_to if idx==0 else None, wait_ack=True)` -> inter-bubble gap (`0.8..1.6s`).
  3. `finally`: always sends `room.typing(false, timeout_ms=0)`.
- `actuation/voice.py`: Unimplemented placeholder (`synthesize_voice_ogg` raises `NotImplementedError`).

## 5. Account Provisioning (`engine/scripts/provision_accounts.py`)

- CLI: `cd engine && uv run python scripts/provision_accounts.py [--only ...] [--no-admin] [--sync-profile] [--dry-run]`.
- Discovers `@aimee-admin` + all characters via `PersonaLoader`, generates deterministic 128x128 badge PNGs if avatar missing, registers via Tuwunel UIAA (`m.login.registration_token` + `m.login.dummy`), uploads avatar & sets display name, and writes `data/crypto_stores/accounts.json` without printing secrets.
