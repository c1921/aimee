# Module: Group Director & LLM Client

> Tier-2 on-demand doc. Load when modifying group arbitration prompts/rules, `@mention` resolution, TurnGuard limits, OOC directives, RP system prompt assembly, L1 history merging, or OpenAI-compatible HTTP calls.

## 1. Scope & Files

- `engine/aimee/director/arbiter.py` — `DirectorArbiter`, `ArbiterResult`, `CandidateBrief`, `detect_explicit_mentions`, `build_arbiter_messages`, `build_followup_arbiter_messages`.
- `engine/aimee/director/turn_guard.py` — `TurnGuard`, `TurnDecision`.
- `engine/aimee/director/ooc.py` — `OocDirective`, `parse_ooc`, `build_scene_context_patch`.
- `engine/aimee/llm/client.py` — `OpenAICompatibleLLMClient`, `build_chat_messages`, `build_chat_messages_with_breakdown`, `_merge_l1_turns`, `_extract_json_object`, `format_current_time_cn`, `format_timestamp_cn`.
- `engine/aimee/llm/usage.py` — `UsageContext`, `usage_context`, `get_usage_context`, `UsageMetrics`, `extract_usage_metrics`, `UsageRecord`, `UsageRecorder`, `KNOWN_CALL_TYPES`, `build_basic_prompt_breakdown`, `extract_request_id`, `compute_tokens_per_sec`, `local_date_from_ms`.

## 2. Two-Stage Director Arbitration (`director/arbiter.py`)

### Stage 1: `DirectorArbiter.arbitrate()`
1. Empty `candidates` or `remaining_ai_turns <= 0` -> `ignore`.
2. **DM shortcut (`is_direct=True`)**: Returns `reply` to `candidates[0]` with `reply_to_event_id=None` (no LLM call).
3. **Explicit `@mention` shortcut**: `detect_explicit_mentions()` combines Matrix `m.mentions` pills and regex `@` tokens resolved against candidate MXIDs/localparts/display names/aliases/segments.
   - Returns deterministic `reply` with `primary_account = explicit[0]`, `followup_account = explicit[1]` (if `len >= 2` and `remaining_ai_turns >= 2`), `reply_to_event_id = trigger_event_id`.
4. **Group Open-Floor LLM Call**: Uses `effective_arbiter_model` (`AIMEE_ARBITER_MODEL -> STATE -> CHAT`), `temperature=0.2`, `max_tokens=AIMEE_ARBITER_MAX_TOKENS` (800).
   - Prompt includes: room ID, local time anchor, OOC `scene_context`, recent AI speaker fairness summary (`_summarize_recent_ai_turns` flags streaks `>= 2` to discourage domination), candidate briefs (`account_id`, name, personality summary, mood, activity, energy, tags), and up to 15 numbered non-OOC messages (`[1]..[N]`).
   - Output JSON: `{"decision": "ignore|react|reply", "primary_account": ..., "reaction_emoji": ..., "reply_to_msg_index": int|null, "reason": ...}`.
   - **Optional Quote Suppression**: In Stage-1 `reply`, if the LLM picks the latest message (`max_idx`) and `trailing_human_count <= 1`, `reply_to_event_id` is suppressed to `None` to avoid redundant quote clutter.
   - `react` requires a validated non-ASCII emoji (`_sanitize_reaction_emoji`, `<= 12 chars`); invalid emoji degrades to `ignore`.
   - The Stage-1 call runs inside `usage_context(call_type="arbiter_stage1", room_id=..., event_id=trigger_event_id)`, attributing the usage row to the triggering room/event.

### Stage 2: `DirectorArbiter.arbitrate_followup()`
- Invoked by `AimeeEngine` **after** primary character's actual bubbles are sent and saved to DB (unless Stage-1 already set explicit dual-mention `followup_account`).
- Evaluates only remaining candidates (`!= primary_account`) against the updated 15-message history containing primary's real reply.
- Prompt defaults strongly toward `ignore`; allows `react` or brief `reply` (1–2 bubbles) anchored onto `default_target_event_id` (primary's last bubble) or chosen `reply_to_msg_index`.
- The Stage-2 call runs inside `usage_context(call_type="arbiter_stage2", room_id=..., event_id=default_target_event_id)`.

## 3. TurnGuard & OOC (`turn_guard.py`, `ooc.py`)

- **`TurnGuard`**:
  - Hard cap `max_consecutive_ai_turns` (default `2`, from `AIMEE_MAX_AI_TURNS`).
  - Synced with `rooms.consecutive_ai_turns` before every decision; reset to `0` on any human message or OOC directive; incremented after each successful AI primary or followup reply.
  - Blocks immediately if `rooms.is_muted` is truthy.
- **`parse_ooc()` / `build_scene_context_patch()`**:
  - Matches leading `((...))` or full-width `（（...））` with optional trailing IC text.
  - Clear keywords (`clear`, `reset`, `none`, `清除`, `重置`, `清空`, `取消`, `清除场景`) wipe `ooc_directive` and `ooc_history`.
  - Keeps rolling `ooc_history` (`MAX_OOC_HISTORY = 3`) inside `rooms.scene_context_json`.

## 4. Prompt Construction & LLM Client (`llm/client.py`)

### `build_chat_messages()` System Prompt Assembly Order
1. Character identity (`chat_name`), `description`, `personality`, `scenario`, `system_prompt` (all macro-expanded via `expand_card_macros`).
2. Local time anchor (`format_current_time_cn`) + live state (`mood`, `location`, `activity`, `energy`).
3. Relationship to active speaker (affinity/trust numeric + qualitative Chinese descriptors, `dynamic_tag`, `private_notes`; strictly forbidden from revealing numbers).
4. Matched Lorebook entries (`lore_hits`).
5. Recalled L2 memories (`memories`, tagged as `对方印象`/`过往约定`/`私聊回忆`/`跨场景回忆`).
6. Active promises (`active_promises` with formatted due timestamps).
7. Recent cross-room unsummarized snippets (`cross_room_snippets`, 2h window).
8. Group-chat rules (if `not is_direct`): present members, brevity, `focus_quote` anchor, `is_followup` cue.
9. `mes_example`, `post_history_instructions`.
10. **Highest-priority OOC objective scene reality block** (when `ooc_directive` non-empty).
11. Chat output rules (`_build_format_rules`: `||` bubble counts by DM/group/followup, no name prefix, no `*action*`/`(action)`, no Markdown).

### Prompt Breakdown (`build_chat_messages_with_breakdown()`)
- Returns `(messages, breakdown)`; `build_chat_messages()` delegates to it and discards the breakdown, so the two builders are character-for-character identical.
- The `sections` map totals characters for 11 base system sections — `persona_core`, `state_time`, `relationship`, `lorebook`, `memories`, `promises`, `cross_room`, `group_rules`, `examples_and_post`, `ooc`, `format_rules` — plus `proactive_directive` when a proactive instruction is appended.
- `counts` records `lorebook`, `memories`, `promises`, `cross_room`, `history_turns`, `history_raw_msgs`; L1 history is measured separately as `history_chars`, with `system_chars` and `total_chars` alongside.
- Consumed by `UsageRecord.prompt_breakdown`; `Database.get_usage_summary()` averages up to 500 of the most recent chat/proactive samples into `prompt_composition` (section averages/shares, `history`, average item counts).

### L1 Turn Merging (`_merge_l1_turns`)
- Drops `sender_type == "ooc"` messages.
- Consecutive bubbles from the character (`sender_id == character.account_id`) merge into one `assistant` turn joined by `||`.
- Other senders merge into `user` turns as `Sender: content` (or `Sender（回复 QSender「snippet」）: content` when `reply_to_id` resolves within the L1 window).
- Trimmed to last `max_turns` (`AIMEE_L1_MAX_TURNS = 30`; `16` for proactive DM).

### HTTP Client & JSON Resilience (`OpenAICompatibleLLMClient`)
- Endpoint: `<base_url>/chat/completions` (avoids duplicating suffix if already present); `httpx.AsyncClient(timeout=45.0)`.
- `generate_reply()`: `temperature=0.85`, `max_tokens=400`, `json_mode=False`.
- `generate_proactive_message()`: appends user directive for `promise_due` or `idle_bubble`, `max_tokens=260`.
- `complete_json()`: Sends `response_format={"type": "json_object"}`; if provider returns HTTP `400`, automatically strips `response_format` and retries plain. Runs up to 2 attempts if `_extract_json_object()` (handles raw JSON, fenced ```` ```json ````, or `{...}` slice) fails to parse.

### Usage Emission (`OpenAICompatibleLLMClient`)
- Constructor takes `on_usage: UsageRecorder | None` and `timezone`; `AimeeEngine` wires `on_usage=self._on_usage_record` and `timezone=settings.timezone`.
- `_post_completion()` resolves `call_type`, `account_id`, `room_id`, and `event_id` from explicit arguments first, then `get_usage_context()`, defaulting an unknown call type to `llm_other`. `generate_reply()` passes `chat_dm` / `chat_followup` / `chat_group`; `generate_proactive_message()` passes `proactive_promise` / `proactive_idle`; `complete_json()` inherits whatever the caller's context provides (`arbiter_stage1/2`, `state_reflection`, `idle_summary`).
- On success it emits one `UsageRecord` for that request, with `attempts` reflecting the internal retry loop (1 or 2), plus provider usage, request id (JSON `id`, then `x-request-id` / `x-tt-logid` / `openai-request-id` headers), finish reason, latency, and TPS.
- On exhaustion it emits one failure record with the last HTTP status/attempt count, `error_type`, and an `error_message` truncated to 300 chars with the configured API key replaced by `***`, then re-raises the exception.
- `_emit_usage()` logs `record.format_log_summary()` at INFO (success) or WARNING (failure) using `extra={"log_fields": {"llm_usage": record.to_log_dict()}}`, then awaits the recorder; recorder exceptions are logged and swallowed so telemetry can never break a reply.
- Billing accuracy: each `_post_completion()` invocation emits exactly one record. Internal transport/JSON-mode retries are captured by its `attempts` field, while `complete_json()` re-invokes `_post_completion()` after a JSON-parse failure, so that retry appears as a second usage row rather than being folded into one aggregated "logical call".

## 5. Usage Telemetry Primitives (`llm/usage.py`)

### Context Attribution
- `UsageContext(call_type, account_id, room_id, event_id)` travels in a `contextvars.ContextVar`; `usage_context(...)` nests overrides (only non-`None` fields replace the current values) and resets on exit.
- `get_usage_context()` falls back to `logging_setup.event_id_var` when no event id is set, keeping log and usage correlation consistent.

### Standardized `call_type` Catalog (`KNOWN_CALL_TYPES`)
- Chat: `chat_dm`, `chat_group`, `chat_followup`.
- Proactive: `proactive_promise`, `proactive_idle`.
- Background governance/memory: `arbiter_stage1`, `arbiter_stage2`, `state_reflection`, `idle_summary`.
- Remote embeddings: `embedding_probe`, `embedding_lorebook`, `embedding_memory`, `embedding`.
- Fallback: `llm_other`.

### `extract_usage_metrics()` Multi-Provider Rules
- Prompt/completion prefer `prompt_tokens`/`completion_tokens`, falling back to `input_tokens`/`output_tokens`; `total_tokens` falls back to prompt + completion.
- Cached tokens priority: `prompt_tokens_details.cached_tokens` -> `input_tokens_details.cached_tokens` -> `prompt_cache_hit_tokens` -> `cache_read_input_tokens`. Cache-creation priority: details `cache_creation_tokens`/`cache_write_tokens` -> `cache_creation_input_tokens`. Cache misses use `prompt_cache_miss_tokens`, else `prompt_tokens - cached_tokens`.
- Reasoning tokens priority: `completion_tokens_details.reasoning_tokens` -> `output_tokens_details.reasoning_tokens` -> top-level `reasoning_tokens`; `visible_completion_tokens = completion_tokens - reasoning_tokens` (floored at 0).
- `cache_hit_rate = min(1.0, cached_tokens / prompt_tokens)` when prompt tokens `> 0`.
- **`NULL` vs `0` semantics**: values are coerced to non-negative ints, but missing/unparsable fields stay `None` (`NULL` in SQLite) and negative values clamp to `0`; a reported `0` (e.g. `cached_tokens = 0`) is a real zero, not missing data.

### `UsageRecord`
- Snapshot of one call: timing (`created_at`, `local_date`, `elapsed_ms`, `tokens_per_sec`), attribution (`call_type`, `endpoint_kind`, account/room/event/request ids), request shape (`request_model`, `response_model`, `temperature`, `max_tokens`, `json_mode`, `input_messages_count`, `input_chars`, `output_chars`, `attempts`), outcome (`success`, `http_status`, `finish_reason`, `error_type`, `error_message`), and the metric/breakdown fields above.
- `to_log_dict()` produces the JSON-safe `llm_usage` log object; `format_log_summary()` produces the one-line INFO/WARNING text.
- Helpers: `local_date_from_ms()` (`YYYY-MM-DD`, UTC+8 fallback if the zone is unknown), `extract_request_id()`, `build_basic_prompt_breakdown()` (role character counts for non-RP prompts), `compute_tokens_per_sec()`.
