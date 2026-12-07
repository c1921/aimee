# Module: Group Director & LLM Client

> Tier-2 on-demand doc. Load when modifying group arbitration prompts/rules, `@mention` resolution, TurnGuard limits, OOC directives, RP system prompt assembly, L1 history merging, or OpenAI-compatible HTTP calls.

## 1. Scope & Files

- `engine/aimee/director/arbiter.py` — `DirectorArbiter`, `ArbiterResult`, `CandidateBrief`, `detect_explicit_mentions`, `build_arbiter_messages`, `build_followup_arbiter_messages`.
- `engine/aimee/director/turn_guard.py` — `TurnGuard`, `TurnDecision`.
- `engine/aimee/director/ooc.py` — `OocDirective`, `parse_ooc`, `build_scene_context_patch`.
- `engine/aimee/llm/client.py` — `OpenAICompatibleLLMClient`, `build_chat_messages`, `_merge_l1_turns`, `_extract_json_object`, `format_current_time_cn`, `format_timestamp_cn`.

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

### Stage 2: `DirectorArbiter.arbitrate_followup()`
- Invoked by `AimeeEngine` **after** primary character's actual bubbles are sent and saved to DB (unless Stage-1 already set explicit dual-mention `followup_account`).
- Evaluates only remaining candidates (`!= primary_account`) against the updated 15-message history containing primary's real reply.
- Prompt defaults strongly toward `ignore`; allows `react` or brief `reply` (1–2 bubbles) anchored onto `default_target_event_id` (primary's last bubble) or chosen `reply_to_msg_index`.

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
