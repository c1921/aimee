# Module: Persona System & Life-Loop

> Tier-2 on-demand doc. Load when modifying SillyTavern card loading, MXID identity sanitization, async state/relationship reflection, character schedules, presence sync, or proactive DM wake gating.

## 1. Scope & Files

- `engine/aimee/persona/loader.py` — `PersonaLoader`, `LoadedCharacter`, `CharacterSchedule`, `ScheduleSlot`, `LorebookItem`, `extract_png_card_payload`, `expand_card_macros`.
- `engine/aimee/persona/identity.py` — `IdentityMapper`, `resolve_character_ref`.
- `engine/aimee/persona/state_machine.py` — `PersonaStateMachine`, `StateReflectionOutput`, `PromiseDraft`, `build_reflection_messages`.
- `engine/aimee/life_loop/schedule.py` — `resolve_active_slot`, `normalize_presence`, `get_local_date_str`, `should_refresh_state_for_slot`.
- `engine/aimee/life_loop/wake_gate.py` — `WakeGateLoop`, `ProactiveTrigger`.

## 2. Persona Loading (`persona/loader.py`)

- Scans subdirectories under `AIMEE_CHARACTERS_DIR` (skipping `world/`). Looks for `card.json`, falling back to `card.png`.
- **PNG extraction (`extract_png_card_payload`)**: Reads `tEXt` or uncompressed `iTXt` PNG chunks; prefers V3 `ccv3` over V2 `chara`; base64-decodes JSON.
- **Account ID normalization**: Resolves bare `@localpart` or `{server_name}` template using `AIMEE_HOMESERVER_URL` hostname (`@test-luna` -> `@test-luna:<server>`). Account ID priority: `extensions.aimee.account_id` -> `schedule.yaml` `account_id` -> `@<subdir_name>`.
- **Preferred name**: `LoadedCharacter.chat_name` returns V3 `nickname` if non-empty, else `display_name`.
- **Embedded lorebook**: `_parse_character_book()` extracts `data.character_book.entries` (list or dict) with scope `character:<account_id>` and supports SillyTavern `constant: true` entries.
- **Macros**: `expand_card_macros()` replaces `{{char}}`/`<BOT>` and `{{user}}`/`<USER>` (case-insensitive).

## 3. Identity Sanitization & Reference Resolution (`persona/identity.py`)

- **`IdentityMapper`** lookup priority (`resolve_name`):
  1. Static overrides (`AIMEE_USER_DISPLAY_NAMES`, exact MXID -> localpart)
  2. Loaded characters (exact MXID)
  3. Observed Matrix display names (exact MXID; seeded from DB `messages` on startup and updated per inbound event; ignores display names that look like raw MXIDs)
  4. Loaded characters (localpart / slug / aliases)
  5. Observed localpart -> fallback -> extracted localpart -> `"对方"`.
- `sanitize_text()` / `sanitize_messages()`: Replaces full `@user:domain` MXIDs and known bare `@localpart` mentions while avoiding email addresses via negative lookbehind `(?<![A-Za-z0-9._%+-])`.
- **`resolve_character_ref()`**: Resolves Control Room targets in 4 tiers: exact `account_id` -> single explicit Matrix `mentions` pill -> exact localpart/slug/display_name/chat_name/alias -> unambiguous segment/suffix match (e.g. `@luna` -> `@test-luna:...`). Returns actionable error text on ambiguity or miss.

## 4. Async State Machine (`persona/state_machine.py`)

- Triggered non-blockingly after every AI reply via `schedule_post_reply_refresh()`; serialized per character with `_account_locks[account_id]`.
- Uses `effective_state_model` (`AIMEE_STATE_MODEL -> ARBITER -> CHAT`), `temperature=0.25`, `max_tokens=800`.
- **Delta Clamping**:
  - `energy_delta`: `[-10, +10]`
  - `affinity_delta`: `[-8, +8]`
  - `trust_delta`: `[-6, +6]`
  - Text caps: `mood/location/activity/dynamic_tag <= 60 chars`, `private_notes <= 120 chars`.
- **Optimistic Concurrency**: Captures `expected_state_ts` and `expected_rel_ts` before LLM call; DB update aborts cleanly if concurrent `!state` modified the row in the meantime.
- **Fast-Track Promise Capture**: If `new_promise` is returned, parses `due_at_iso` via `parse_due_at_ms()`, deduplicates against existing promises within ±30m (`_is_duplicate_promise`), embeds content, and inserts immediately into `memories` (`mem_type='promise'`, `scope='shared'`) without waiting 30m for `IdleSummarizer`.

## 5. Schedule & Zero-Cost Wake Gate (`life_loop/`)

### Schedule Resolution (`schedule.py`)
- `resolve_active_slot()` converts `now` into `schedule.timezone` (default `Asia/Shanghai`) and matches `start..end` slots, including midnight wrap-around (`start > end`, e.g. `19:00..02:30`).
- `should_refresh_state_for_slot()` returns `True` only when `extra_json['last_schedule_slot'] != slot.name` AND `(now_ms - updated_at) >= schedule_protect_ms` (default 30 min), preventing schedules from clobbering active RP or recent `!state` edits.

### `WakeGateLoop` (`wake_gate.py`, 60s tick)
1. Skips tick when `is_paused()`.
2. Calls `summarizer.scan_and_summarize_once()`.
3. Calls `sync_schedules_and_presence_once()`:
   - Updates `character_states` on eligible slot transition and records `extra_json['last_schedule_slot']`.
   - Sends `account.presence` on status change, forced connect sync, or every 15 min (`_PRESENCE_REFRESH_MS`).
4. **`evaluate_due_promises()`** (every tick, pure SQL):
   - Fetches active promises with `due_at <= now_ms`.
   - Marks promises overdue `> 24h` (`_STALE_PROMISE_MS`) as `expired`.
   - Checks daily cap (`schedule.daily_proactive_limit` or `AIMEE_DAILY_PROACTIVE_LIMIT = 3`, max 1 trigger per character per tick).
   - Routes to character's DM with `target_user_id` (`db.find_direct_room`), falling back to `source_room_id`; skips muted rooms.
5. **`evaluate_idle_bubbles()`** (random interval `15..30 min`, pure Python/SQL):
   - Shuffles characters and returns at most **1** `idle_bubble` trigger per check.
   - All 5 gates must pass before any LLM call:
     1. Active slot exists with `proactive_allowed == true` and `presence == "online"`.
     2. `proactive_logs` count today `< daily_limit`.
     3. Elapsed time since `get_last_proactive_at()` `>= schedule.bubble_cooldown_minutes`.
     4. Unmuted DM room exists with `last_message_at` idle between `proactive_min_idle_minutes` (60m) and 14 days (`_MAX_IDLE_DM_AGE_MS`).
     5. `rng.random() < schedule.proactive_probability`.
