from __future__ import annotations

import logging
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from aimee.llm.client import OpenAICompatibleLLMClient
from aimee.llm.usage import usage_context

logger = logging.getLogger(__name__)

# Matches explicit @mentions in plain text (supports MXIDs, ASCII localparts, and CJK nicknames)
_TEXT_AT_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])@([A-Za-z0-9._=/+-]+(?::[A-Za-z0-9.-]+(?::\d+)?)?|[\u4e00-\u9fffA-Za-z0-9_-]{1,24})"
)

_ARBITER_SYSTEM_PROMPT = (
    "你是多角色沉浸式加密群聊的【第一阶段导演仲裁器（只负责发第一个麦）】。\n"
    "你需要综合最近群聊记录、房间场景设定、最近发言分布和在场角色的性格/心情/状态，"
    "在极短时间内输出一个严格合法的 JSON 决策对象，决定此刻是否由某 1 位角色回应、仅吃瓜点赞，或保持沉默。\n"
    "（不需要提前安排接力角色：主讲说完后，系统会根据主讲真实说出的内容再决定其他人要不要接力或点赞。）\n\n"
    "【决策类型】\n"
    "1. `ignore`（保持沉默）：\n"
    "   - 无关闲聊、人类在自言自语或纯过渡敷衍语（如“嗯”“等下”“我去倒杯水”“哈哈行”）；\n"
    "   - 人类之间在聊与在场角色无关的事，插嘴会显得突兀；\n"
    "   - 话题已自然结束，没有继续接话的必要。\n"
    "2. `react`（吃瓜点赞 / 轻量微交互）：\n"
    "   - 人类发了没有明确提问的日常小倒霉、自嘲、玩梗、小喜讯或随口吐槽（如“奶茶碰翻了”“刚抽到卡”“笑死”），"
    "更适合用轻量反应代替长篇刷屏时，**优先**选 1 位最贴合的角色回一个 Unicode 表情（如 😂、😱、👀、👍、🔥、🎉、🍿、❤️、😮），"
    "并用 `reply_to_msg_index` 指向对应消息编号。\n"
    "3. `reply`（角色发言）：\n"
    "   - 群里抛出提问、邀约、情绪倾诉、角色擅长的话题，或受房间导演场景推动需要接话时；\n"
    "   - `primary_account`：只选最贴合性格/专长/当前状态的 1 位主讲角色（绝不抢话）；\n"
    "   - **轮换防霸屏**：参考【最近发言分布】，若某角色已经连续主讲 2 轮及以上且最新消息未点名他，"
    "优先换另一位在场角色主讲，避免同一人包场刷屏；\n"
    "   - `reply_to_msg_index`（按需引用）：**顺着最后一条消息自然接话时直接填 `null`**。"
    "仅当需要回溯更早消息、或人类连发多条需精准指向其中某一条时才填对应整数编号（1..N）。\n\n"
    "【输出格式（只输出 JSON，禁止 Markdown 代码块或额外解释）】\n"
    '{"decision": "ignore" | "react" | "reply", '
    '"primary_account": "候选角色 account_id 或 null", '
    '"reaction_emoji": "单个表情符号或 null", '
    '"reply_to_msg_index": 整数或null, '
    '"reason": "一句简短中文理由"}'
)

_FOLLOWUP_ARBITER_SYSTEM_PROMPT = (
    "你是多角色沉浸式加密群聊的【第二阶段接力仲裁器】。\n"
    "刚刚群里的主讲角色已经发完言。请你**仅根据主讲刚刚真实说出的内容**、房间场景以及其余在场角色的性格/状态，"
    "决定其他在场角色中是否有人要顺势接力、点一个表情，或者直接结束本轮。\n\n"
    "【决策类型】\n"
    "1. `ignore`（收手结束，**默认优先选项**）：\n"
    "   - 主讲已经把话说完整、回答清楚或收住话题，其他人再插话会显得刷屏或画蛇添足时，直接选 `ignore`。\n"
    "2. `react`（轻量点表情，不刷文字）：\n"
    "   - 主讲刚说了好笑的吐槽、靠谱的建议或值得附和的话，但不需要再发文字气泡时，"
    "选 1 位其余在场角色给主讲对应气泡点一个 Unicode 表情（如 👍、😂、👀、🔥、🙄、😮、❤️）。\n"
    "3. `reply`（顺势简短接力，1–2 条极短气泡）：\n"
    "   - **若主讲刚刚说的内容直接点名、喊话或调侃了另一位在场角色，很适合由被点名角色简短回应或点表情**；\n"
    "   - 或者主讲刚抛出的提议/观点留有很强的性格反差接梗、吐槽或补刀空间（不要每轮都硬接，保持自然克制）；\n"
    "   - `primary_account` 填写本次接力的角色 `account_id`；\n"
    "   - `reply_to_msg_index` 指向最值得回应/点赞的那条具体气泡编号（1..N，通常是主讲刚发出的某条气泡）。\n\n"
    "【输出格式（只输出 JSON，禁止 Markdown 代码块或额外解释）】\n"
    '{"decision": "ignore" | "react" | "reply", '
    '"primary_account": "接力候选角色 account_id 或 null", '
    '"reaction_emoji": "单个表情符号或 null", '
    '"reply_to_msg_index": 整数或null, '
    '"reason": "一句简短中文理由"}'
)


class ArbiterResult(BaseModel):
    decision: Literal["ignore", "react", "reply"]
    primary_account: str | None = None
    followup_account: str | None = None
    reaction_emoji: str | None = None
    reply_to_event_id: str | None = None
    reason: str = ""


class CandidateBrief(BaseModel):
    account_id: str
    display_name: str
    personality_summary: str = ""
    mood: str = ""
    location: str = ""
    activity: str = ""
    energy: int = 80
    tags: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)


def _localpart(account_id: str) -> str:
    return account_id.strip().lstrip("@").split(":", 1)[0].lower()


def _resolve_candidate_account(raw: Any, candidates: list[CandidateBrief]) -> str | None:
    """Resolves a raw account_id / display_name / alias / shorthand to an exact candidate account_id."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"null", "none", "n/a", "无"}:
        return None

    low = cleaned.lower()
    bare = cleaned.lstrip("@").strip().lower()
    bare_local = bare.split(":", 1)[0]

    # 1. Exact account_id
    for cand in candidates:
        if cand.account_id.lower() == low:
            return cand.account_id

    # 2. Exact localpart / display_name / alias
    exact: list[str] = []
    for cand in candidates:
        cand_local = _localpart(cand.account_id)
        names = {
            cand_local,
            cand.display_name.strip().lower(),
            *(a.lstrip("@").strip().lower() for a in cand.aliases),
        }
        if bare in names or bare_local in names or low in names:
            exact.append(cand.account_id)
    if len(exact) == 1:
        return exact[0]

    # 3. Unambiguous segment / suffix match (e.g. "luna" -> "@test-luna:...")
    fuzzy: list[str] = []
    for cand in candidates:
        cand_local = _localpart(cand.account_id)
        segments = re.split(r"[-_.\s()]+", f"{cand_local} {cand.display_name.lower()}")
        if bare_local in segments or cand_local.endswith((f"-{bare_local}", f"_{bare_local}")):
            fuzzy.append(cand.account_id)
    if len(fuzzy) == 1:
        return fuzzy[0]

    return None


def detect_explicit_mentions(
    body: str,
    protocol_mentions: list[str],
    candidates: list[CandidateBrief],
) -> list[str]:
    """Combines Matrix `m.mentions` pills and `@`-prefixed text mentions filtered to present candidates."""
    matched: list[str] = []
    cand_by_lower = {c.account_id.lower(): c.account_id for c in candidates}

    for raw_m in protocol_mentions:
        exact = cand_by_lower.get(raw_m.strip().lower())
        if exact and exact not in matched:
            matched.append(exact)

    if body:
        for match in _TEXT_AT_MENTION_RE.finditer(body):
            token = match.group(1).strip()
            resolved = _resolve_candidate_account(token, candidates)
            if resolved and resolved not in matched:
                matched.append(resolved)

    return matched


def _sanitize_reaction_emoji(raw: Any) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 12:
        return None
    # Reject ASCII prose/null tokens masquerading as emoji
    if re.fullmatch(r"[A-Za-z0-9_.\-\s]+", cleaned):
        return None
    if any(ch.isspace() for ch in cleaned):
        cleaned = cleaned.split()[0]
    return cleaned if cleaned and len(cleaned) <= 12 else None


def _summarize_recent_ai_turns(
    non_ooc: list[dict[str, Any]],
    candidates: list[CandidateBrief],
) -> str:
    """Summarizes recent AI speaking turns across candidates to discourage single-bot domination."""
    if len(candidates) < 2:
        return ""
    cand_names = {c.account_id: c.display_name for c in candidates}
    ai_turns: list[str] = []
    prev_sender_id = ""
    for msg in non_ooc:
        sid = str(msg.get("sender_id") or "").strip()
        sender_type = str(msg.get("sender_type") or "")
        # Consecutive bubbles from the same AI without any intervening message count as 1 turn
        if sender_type == "ai" and sid in cand_names and sid != prev_sender_id:
            ai_turns.append(sid)
        prev_sender_id = sid
    if not ai_turns:
        return ""

    last_sid = ai_turns[-1]
    streak = 0
    for sid in reversed(ai_turns):
        if sid == last_sid:
            streak += 1
        else:
            break

    counts = {cid: ai_turns.count(cid) for cid in cand_names}
    parts = [f"最近 {len(ai_turns)} 轮 AI 发言："]
    parts.append("、".join(f"{cand_names[cid]} {cnt} 轮" for cid, cnt in counts.items()))
    if streak >= 2:
        others = [name for cid, name in cand_names.items() if cid != last_sid]
        parts.append(
            f"；其中 {cand_names[last_sid]} 已连续主讲 {streak} 轮，非点名时优先考虑由 {'/'.join(others)} 接话或接力。"
        )
    return "".join(parts)


def build_arbiter_messages(
    *,
    room_id: str,
    recent_messages: list[dict[str, Any]],
    candidates: list[CandidateBrief],
    scene_context: str = "",
    remaining_ai_turns: int = 2,
    current_time_str: str = "",
) -> tuple[list[dict[str, str]], dict[int, str]]:
    """Builds compact arbiter prompt messages and a 1-based index -> event_id lookup table."""
    non_ooc = [
        m for m in recent_messages if str(m.get("sender_type") or "human") != "ooc"
    ][-15:]

    idx_to_event_id: dict[int, str] = {}
    history_lines: list[str] = []
    for idx, msg in enumerate(non_ooc, start=1):
        ev_id = str(msg.get("event_id") or "").strip()
        if ev_id:
            idx_to_event_id[idx] = ev_id
        sender = str(msg.get("sender_name") or msg.get("sender") or "成员").strip()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        history_lines.append(f"[{idx}] {sender}: {content}")

    cand_lines: list[str] = []
    for cand in candidates:
        parts = [f"- account_id={cand.account_id} | 名称={cand.display_name}"]
        if cand.personality_summary:
            parts.append(f"性格={cand.personality_summary}")
        if cand.mood:
            parts.append(f"心情={cand.mood}")
        if cand.activity:
            parts.append(f"状态={cand.activity}")
        parts.append(f"精力={cand.energy}/100")
        if cand.tags:
            parts.append(f"标签={','.join(cand.tags[:5])}")
        cand_lines.append(" | ".join(parts))

    _ = remaining_ai_turns
    sections = [
        f"【房间】{room_id}（人机混合群聊）",
    ]
    if current_time_str.strip():
        sections.append(f"【当前时间】{current_time_str.strip()}")
    if scene_context.strip():
        sections.append(f"【当前房间场景/导演设定】\n{scene_context.strip()}")
    speaker_summary = _summarize_recent_ai_turns(non_ooc, candidates)
    if speaker_summary:
        sections.append(f"【最近发言分布】\n{speaker_summary}")
    sections.append("【在场候选角色】\n" + "\n".join(cand_lines))
    sections.append(
        "【最近群聊记录（按时间顺序，最多 15 条）】\n"
        + ("\n".join(history_lines) if history_lines else "（暂无记录）")
    )
    sections.append("请针对最新群聊动态输出决策 JSON：")

    messages = [
        {"role": "system", "content": _ARBITER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
    return messages, idx_to_event_id


def build_followup_arbiter_messages(
    *,
    room_id: str,
    primary_speaker_name: str,
    recent_messages: list[dict[str, Any]],
    candidates: list[CandidateBrief],
    scene_context: str = "",
    current_time_str: str = "",
) -> tuple[list[dict[str, str]], dict[int, str]]:
    """Builds Stage-2 followup arbiter messages based on what the primary speaker actually said."""
    non_ooc = [
        m for m in recent_messages if str(m.get("sender_type") or "human") != "ooc"
    ][-15:]

    idx_to_event_id: dict[int, str] = {}
    history_lines: list[str] = []
    for idx, msg in enumerate(non_ooc, start=1):
        ev_id = str(msg.get("event_id") or "").strip()
        if ev_id:
            idx_to_event_id[idx] = ev_id
        sender = str(msg.get("sender_name") or msg.get("sender") or "成员").strip()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        history_lines.append(f"[{idx}] {sender}: {content}")

    cand_lines: list[str] = []
    for cand in candidates:
        parts = [f"- account_id={cand.account_id} | 名称={cand.display_name}"]
        if cand.personality_summary:
            parts.append(f"性格={cand.personality_summary}")
        if cand.mood:
            parts.append(f"心情={cand.mood}")
        if cand.activity:
            parts.append(f"状态={cand.activity}")
        parts.append(f"精力={cand.energy}/100")
        if cand.tags:
            parts.append(f"标签={','.join(cand.tags[:5])}")
        cand_lines.append(" | ".join(parts))

    sections = [
        f"【房间】{room_id}（人机混合群聊 · 接力判定）",
        f"【刚刚发言的主讲角色】{primary_speaker_name}",
    ]
    if current_time_str.strip():
        sections.insert(1, f"【当前时间】{current_time_str.strip()}")
    if scene_context.strip():
        sections.append(f"【当前房间场景/导演设定】\n{scene_context.strip()}")
    sections.append("【可参与接力的其他在场角色】\n" + "\n".join(cand_lines))
    sections.append(
        "【最近群聊记录（含主讲刚发出的真实气泡，按时间顺序最多 15 条）】\n"
        + ("\n".join(history_lines) if history_lines else "（暂无记录）")
    )
    sections.append("请根据主讲刚刚真实说出的内容，输出接力决策 JSON（多数情况选 ignore 即可）：")

    messages = [
        {"role": "system", "content": _FOLLOWUP_ARBITER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
    return messages, idx_to_event_id


class DirectorArbiter:
    """Lightweight model central arbiter (ignore / react / reply + optional followup)."""

    def __init__(
        self,
        *,
        llm: OpenAICompatibleLLMClient | None = None,
        arbiter_model: str = "",
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> None:
        self.llm = llm
        self.arbiter_model = arbiter_model.strip()
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def arbitrate(
        self,
        *,
        room_id: str,
        is_direct: bool,
        mentions: list[str],
        recent_messages: list[dict[str, Any]],
        candidates: list[CandidateBrief],
        trigger_event_id: str | None = None,
        trigger_body: str = "",
        scene_context: str = "",
        remaining_ai_turns: int = 2,
        current_time_str: str = "",
    ) -> ArbiterResult:
        if not candidates:
            return ArbiterResult(decision="ignore", reason="no visible candidates")

        if remaining_ai_turns <= 0:
            return ArbiterResult(decision="ignore", reason="no remaining ai turns")

        # 1. 1-on-1 DM always routes directly to the visible character (no quote clutter)
        if is_direct:
            return ArbiterResult(
                decision="reply",
                primary_account=candidates[0].account_id,
                reply_to_event_id=None,
                reason="direct message",
            )

        # 2. Explicit @mention priority in group chat (deterministic, prevents hijacking)
        explicit = detect_explicit_mentions(trigger_body, mentions, candidates)
        if explicit:
            primary = explicit[0]
            followup = explicit[1] if (len(explicit) >= 2 and remaining_ai_turns >= 2) else None
            return ArbiterResult(
                decision="reply",
                primary_account=primary,
                followup_account=followup,
                reply_to_event_id=trigger_event_id,
                reason="explicitly mentioned",
            )

        # 3. Group chat arbitration via configured fast small LLM
        if self.llm is None or not self.llm.is_configured_for(self.arbiter_model):
            return ArbiterResult(
                decision="ignore",
                reason="arbiter LLM not configured; defaulting to ignore in group room",
            )

        prompt_messages, idx_to_event_id = build_arbiter_messages(
            room_id=room_id,
            recent_messages=recent_messages,
            candidates=candidates,
            scene_context=scene_context,
            remaining_ai_turns=remaining_ai_turns,
            current_time_str=current_time_str,
        )

        try:
            with usage_context(
                call_type="arbiter_stage1",
                room_id=room_id,
                event_id=trigger_event_id or "",
            ):
                raw = await self.llm.complete_json(
                    prompt_messages,
                    model=self.arbiter_model or None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
        except (RuntimeError, httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            logger.warning("arbiter LLM call failed for room=%s: %s", room_id, exc)
            return ArbiterResult(decision="ignore", reason=f"arbiter LLM error: {exc}")

        # Count consecutive trailing human messages to decide whether quoting the last message is disambiguating
        trailing_human_count = 0
        for msg in reversed(
            [m for m in recent_messages if str(m.get("sender_type") or "human") != "ooc"][-15:]
        ):
            if str(msg.get("sender_type") or "human") == "human":
                trailing_human_count += 1
            else:
                break

        return self._parse_llm_decision(
            raw,
            candidates=candidates,
            idx_to_event_id=idx_to_event_id,
            trigger_event_id=trigger_event_id,
            trailing_human_count=trailing_human_count,
            is_followup_stage=False,
        )

    async def arbitrate_followup(
        self,
        *,
        room_id: str,
        primary_speaker_name: str,
        recent_messages: list[dict[str, Any]],
        candidates: list[CandidateBrief],
        default_target_event_id: str | None = None,
        scene_context: str = "",
        current_time_str: str = "",
    ) -> ArbiterResult:
        """Stage-2 post-primary arbitration: decides whether another character reacts, replies, or stops."""
        if not candidates:
            return ArbiterResult(decision="ignore", reason="no remaining candidates for followup")

        if self.llm is None or not self.llm.is_configured_for(self.arbiter_model):
            return ArbiterResult(
                decision="ignore",
                reason="arbiter LLM not configured; skipping followup",
            )

        prompt_messages, idx_to_event_id = build_followup_arbiter_messages(
            room_id=room_id,
            primary_speaker_name=primary_speaker_name,
            recent_messages=recent_messages,
            candidates=candidates,
            scene_context=scene_context,
            current_time_str=current_time_str,
        )

        try:
            with usage_context(
                call_type="arbiter_stage2",
                room_id=room_id,
                event_id=default_target_event_id or "",
            ):
                raw = await self.llm.complete_json(
                    prompt_messages,
                    model=self.arbiter_model or None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
        except (RuntimeError, httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            logger.warning("followup arbiter LLM call failed for room=%s: %s", room_id, exc)
            return ArbiterResult(decision="ignore", reason=f"followup arbiter LLM error: {exc}")

        return self._parse_llm_decision(
            raw,
            candidates=candidates,
            idx_to_event_id=idx_to_event_id,
            trigger_event_id=default_target_event_id,
            trailing_human_count=0,
            is_followup_stage=True,
        )

    def _parse_llm_decision(
        self,
        raw: dict[str, Any],
        *,
        candidates: list[CandidateBrief],
        idx_to_event_id: dict[int, str],
        trigger_event_id: str | None,
        trailing_human_count: int = 1,
        is_followup_stage: bool = False,
    ) -> ArbiterResult:
        decision_str = str(raw.get("decision") or "ignore").strip().lower()
        reason = str(raw.get("reason") or "").strip()[:160]

        if decision_str not in {"ignore", "react", "reply"}:
            return ArbiterResult(decision="ignore", reason=f"invalid arbiter decision: {decision_str}")

        if decision_str == "ignore":
            return ArbiterResult(decision="ignore", reason=reason or "arbiter chose ignore")

        primary = _resolve_candidate_account(raw.get("primary_account"), candidates)
        if primary is None:
            return ArbiterResult(
                decision="ignore",
                reason=f"invalid primary_account in arbiter output ({raw.get('primary_account')})",
            )

        # Resolve target event_id from 1-based message index.
        # - For `react`, a target event_id is mandatory (falls back to trigger_event_id).
        # - For Stage-2 followup `reply`, default to primary's last bubble (trigger_event_id)
        #   so the followup clearly anchors onto what the primary character just said.
        # - For Stage-1 `reply`, suppress redundant quotes on a single immediately-preceding message
        #   (only quote earlier messages or disambiguate multi-message human bursts).
        target_event_id: str | None = (
            trigger_event_id if (decision_str == "react" or is_followup_stage) else None
        )
        max_idx = max(idx_to_event_id) if idx_to_event_id else 0
        raw_idx = raw.get("reply_to_msg_index")
        if raw_idx is not None:
            try:
                parsed_idx = int(raw_idx)
                if parsed_idx in idx_to_event_id:
                    is_redundant_latest_quote = (
                        not is_followup_stage
                        and decision_str == "reply"
                        and parsed_idx == max_idx
                        and trailing_human_count <= 1
                    )
                    if not is_redundant_latest_quote:
                        target_event_id = idx_to_event_id[parsed_idx]
            except (TypeError, ValueError):
                pass

        if decision_str == "react":
            emoji = _sanitize_reaction_emoji(raw.get("reaction_emoji"))
            if not emoji:
                return ArbiterResult(
                    decision="ignore",
                    reason="arbiter chose react without a valid emoji",
                )
            return ArbiterResult(
                decision="react",
                primary_account=primary,
                reaction_emoji=emoji,
                reply_to_event_id=target_event_id,
                reason=reason or "arbiter chose react",
            )

        return ArbiterResult(
            decision="reply",
            primary_account=primary,
            followup_account=None,
            reply_to_event_id=target_event_id,
            reason=reason or "arbiter chose reply",
        )
