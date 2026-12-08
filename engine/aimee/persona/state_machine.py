from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any

import aiosqlite
import httpx
from pydantic import BaseModel, ValidationError, field_validator

from aimee.llm.client import OpenAICompatibleLLMClient
from aimee.llm.usage import usage_context
from aimee.memory.db import Database
from aimee.memory.embeddings import Embedder
from aimee.memory.summarizer import (
    _is_duplicate_promise,
    get_zoneinfo,
    make_promise_dedup_key,
    parse_due_at_ms,
)
from aimee.persona.loader import LoadedCharacter

logger = logging.getLogger(__name__)

MAX_ENERGY_DELTA = 10
MAX_AFFINITY_DELTA = 8
MAX_TRUST_DELTA = 6
MAX_SHORT_TEXT_LEN = 60
MAX_NOTES_LEN = 120

_REFLECTION_SYSTEM_PROMPT = (
    "你是角色扮演引擎的后台隐式状态分析器。根据角色人设、当前状态、当前关系以及刚刚发生的对话，"
    "输出一个严格合法的 JSON 对象，静默演化该角色的真实内心状态与对发言者的关系。\n"
    "要求：\n"
    "1. 只输出 JSON，不要包含解释性文字或 Markdown。\n"
    "2. 数值变化必须克制平滑：\n"
    "   - 日常普通寒暄、约局或轻松闲聊：affinity_delta 与 trust_delta 多数应为 0 或 +1（不要每句话都 +2/+3，保持缓慢真实增长）。\n"
    "   - 明显关心、夸奖、共鸣、帮大忙、或者明显冷落/失礼/冒犯：才给 ±2~±5。\n"
    "   - 重大情感转折或冲突：最高 ±8（trust 最高 ±6）。\n"
    "   - energy_delta 反映疲劳/振奋（范围 -10~+10，日常聊几句可为 -2~+2）。\n"
    "3. location 仅在对话明确提到移动或切换地点时修改，否则设为 null 保持不变。\n"
    "4. mood 和 activity 用自然简短的中文短语表达（<=20字）；若无明显变化可设为 null。\n"
    "5. dynamic_tag 用 2~10 字概括当前关系氛围（如“拌嘴损友”“深夜聊得来的朋友”）；无变化设为 null。\n"
    "6. private_notes 用一句话记录角色此刻对发言者最真实的内心印象或小记（<=60字）；无更新设为 null。\n"
    "7. new_promise：仅当本轮对话刚刚达成了带明确时间点的约定/提醒（如「明晚8点吃关东煮」「10分钟后私信叫我」），"
    "才输出对象 {\"content\": string, \"due_at_iso\": ISO-8601带时区时间字符串, \"importance\": 7~10}；没有明确约定则必须为 null。\n"
    "JSON 字段：\n"
    '{"mood": string|null, "location": string|null, "activity": string|null, '
    '"energy_delta": int, "affinity_delta": int, "trust_delta": int, '
    '"dynamic_tag": string|null, "private_notes": string|null, '
    '"new_promise": {"content": string, "due_at_iso": string|null, "importance": int}|null, '
    '"reason": string}'
)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _coerce_optional_str(value: Any, max_len: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "n/a", "不变"}:
        return None
    return text[:max_len]


def _coerce_int(value: Any) -> int:
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return round(value)
    text = str(value).strip()
    if not text:
        return 0
    try:
        return round(float(text))
    except ValueError:
        return 0


class PromiseDraft(BaseModel):
    content: str
    due_at_iso: str | None = None
    importance: int = 8

    @field_validator("content", mode="before")
    @classmethod
    def _clean_content(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()[:140]

    @field_validator("due_at_iso", mode="before")
    @classmethod
    def _clean_due(cls, value: Any) -> str | None:
        if value is None:
            return None
        s = str(value).strip()
        return None if not s or s.lower() in {"null", "none", "n/a"} else s

    @field_validator("importance", mode="before")
    @classmethod
    def _clean_imp(cls, value: Any) -> int:
        return _clamp(_coerce_int(value) or 8, 1, 10)


class StateReflectionOutput(BaseModel):
    mood: str | None = None
    location: str | None = None
    activity: str | None = None
    energy_delta: int = 0
    affinity_delta: int = 0
    trust_delta: int = 0
    dynamic_tag: str | None = None
    private_notes: str | None = None
    new_promise: PromiseDraft | None = None
    reason: str = ""

    @field_validator("new_promise", mode="before")
    @classmethod
    def _clean_promise(cls, value: Any) -> Any:
        if value is None or value == "" or value == {}:
            return None
        if isinstance(value, dict) and not str(value.get("content") or "").strip():
            return None
        return value

    @field_validator("mood", "location", "activity", "dynamic_tag", mode="before")
    @classmethod
    def _clean_short(cls, value: Any) -> str | None:
        return _coerce_optional_str(value, MAX_SHORT_TEXT_LEN)

    @field_validator("private_notes", mode="before")
    @classmethod
    def _clean_notes(cls, value: Any) -> str | None:
        return _coerce_optional_str(value, MAX_NOTES_LEN)

    @field_validator("energy_delta", "affinity_delta", "trust_delta", mode="before")
    @classmethod
    def _clean_int(cls, value: Any) -> int:
        return _coerce_int(value)

    @field_validator("reason", mode="before")
    @classmethod
    def _clean_reason(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()[:120]


def build_reflection_messages(
    *,
    character: LoadedCharacter,
    current_state: dict[str, Any],
    current_relationship: dict[str, Any] | None,
    speaker_name: str,
    recent_messages: list[dict[str, Any]],
    reply_text: str,
    current_iso_time: str = "",
) -> list[dict[str, str]]:
    rel_affinity = int(current_relationship["affinity"]) if current_relationship else 50
    rel_trust = int(current_relationship["trust"]) if current_relationship else 50
    rel_tag = str(current_relationship["dynamic_tag"]) if current_relationship else ""
    rel_notes = str(current_relationship["private_notes"]) if current_relationship else ""

    excerpt_lines: list[str] = []
    for msg in recent_messages[-8:]:
        if msg.get("sender_type") == "ooc":
            continue
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        sender = str(msg.get("sender_name") or "对方").strip()
        excerpt_lines.append(f"{sender}: {content}")

    time_line = f"【当前精确时间】{current_iso_time}\n" if current_iso_time else ""
    user_prompt = (
        f"【角色】{character.chat_name}\n"
        f"{time_line}"
        f"【性格摘要】{character.personality or character.description[:120]}\n"
        f"【当前状态】mood={current_state['mood']} | location={current_state['location']} | "
        f"activity={current_state['activity']} | energy={current_state['energy']}/100\n"
        f"【当前对 {speaker_name} 的关系】affinity={rel_affinity}/100 | trust={rel_trust}/100 | "
        f"dynamic_tag={rel_tag or '无'} | private_notes={rel_notes or '无'}\n\n"
        f"【最近对话（已替换为真实昵称）】\n"
        + ("\n".join(excerpt_lines) if excerpt_lines else "（无更多历史）")
        + f"\n\n【{character.chat_name} 刚刚发出的回复】\n{reply_text}\n\n"
        "请输出本轮互动后的状态更新 JSON："
    )
    return [
        {"role": "system", "content": _REFLECTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


class PersonaStateMachine:
    """Async silent updater for character mood/location/activity/energy and relationships."""

    def __init__(
        self,
        *,
        db: Database | None = None,
        llm: OpenAICompatibleLLMClient | None = None,
        embedder: Embedder | None = None,
        state_model: str = "",
        timezone: str = "Asia/Shanghai",
    ) -> None:
        self.db = db
        self.llm = llm
        self.embedder = embedder
        self.state_model = state_model.strip()
        self.timezone = timezone
        self._tasks: set[asyncio.Task[bool]] = set()
        self._account_locks: dict[str, asyncio.Lock] = {}

    def _get_account_lock(self, account_id: str) -> asyncio.Lock:
        lock = self._account_locks.get(account_id)
        if lock is None:
            lock = asyncio.Lock()
            self._account_locks[account_id] = lock
        return lock

    def schedule_post_reply_refresh(
        self,
        *,
        character: LoadedCharacter,
        room_id: str,
        speaker_id: str,
        speaker_name: str,
        recent_messages: list[dict[str, Any]],
        reply_text: str,
    ) -> asyncio.Task[bool] | None:
        """Spawns a non-blocking background coroutine to silently update state and relationship."""
        if self.db is None or self.llm is None:
            logger.debug("state machine skipped (db or llm not wired)")
            return None
        if not self.llm.is_configured_for(self.state_model):
            logger.debug(
                "state machine skipped for %s (state model not configured)",
                character.account_id,
            )
            return None

        task = asyncio.create_task(
            self._safe_run_reflection(
                character=character,
                room_id=room_id,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                recent_messages=list(recent_messages),
                reply_text=reply_text,
            ),
            name=f"state-refresh:{character.slug}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _safe_run_reflection(
        self,
        *,
        character: LoadedCharacter,
        room_id: str,
        speaker_id: str,
        speaker_name: str,
        recent_messages: list[dict[str, Any]],
        reply_text: str,
    ) -> bool:
        try:
            return await self.run_reflection_once(
                character=character,
                room_id=room_id,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                recent_messages=recent_messages,
                reply_text=reply_text,
            )
        except asyncio.CancelledError:
            raise
        except (
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
            httpx.HTTPError,
            aiosqlite.Error,
            ValidationError,
        ) as exc:
            logger.warning(
                "background state refresh failed for account=%s room=%s: %s",
                character.account_id,
                room_id,
                exc,
            )
            return False

    async def run_reflection_once(
        self,
        *,
        character: LoadedCharacter,
        room_id: str,
        speaker_id: str,
        speaker_name: str,
        recent_messages: list[dict[str, Any]],
        reply_text: str,
    ) -> bool:
        if self.db is None or self.llm is None:
            return False

        async with self._get_account_lock(character.account_id):
            current_state = await self.db.get_character_state(character.account_id)
            if current_state is None:
                logger.warning("no character_state row found for %s", character.account_id)
                return False

            expected_state_ts = int(current_state["updated_at"])
            track_rel = bool(speaker_id and speaker_id != character.account_id)
            current_rel = (
                await self.db.get_relationship(character.account_id, speaker_id)
                if track_rel
                else None
            )
            expected_rel_ts = int(current_rel["updated_at"]) if current_rel else 0

            tz = get_zoneinfo(self.timezone)
            current_iso_time = datetime.now(tz).isoformat(timespec="seconds")

            messages = build_reflection_messages(
                character=character,
                current_state=current_state,
                current_relationship=current_rel,
                speaker_name=speaker_name or "对方",
                recent_messages=recent_messages,
                reply_text=reply_text,
                current_iso_time=current_iso_time,
            )

            try:
                with usage_context(
                    call_type="state_reflection",
                    account_id=character.account_id,
                    room_id=room_id,
                ):
                    raw_json = await self.llm.complete_json(
                        messages,
                        model=self.state_model or None,
                        temperature=0.25,
                        max_tokens=800,
                    )
            except (RuntimeError, httpx.HTTPError, ValueError, KeyError) as exc:
                logger.warning(
                    "state reflection LLM call failed for %s: %s",
                    character.account_id,
                    exc,
                )
                return False

            parsed = StateReflectionOutput.model_validate(raw_json)
            energy_delta = _clamp(parsed.energy_delta, -MAX_ENERGY_DELTA, MAX_ENERGY_DELTA)
            affinity_delta = _clamp(parsed.affinity_delta, -MAX_AFFINITY_DELTA, MAX_AFFINITY_DELTA)
            trust_delta = _clamp(parsed.trust_delta, -MAX_TRUST_DELTA, MAX_TRUST_DELTA)

            state_updated = False
            if (
                parsed.mood is not None
                or parsed.location is not None
                or parsed.activity is not None
                or energy_delta != 0
            ):
                state_updated, updated_state = await self.db.update_character_state(
                    character.account_id,
                    mood=parsed.mood,
                    location=parsed.location,
                    activity=parsed.activity,
                    energy_delta=energy_delta if energy_delta != 0 else None,
                    expected_updated_at=expected_state_ts,
                )
                if not state_updated:
                    logger.info(
                        "skipped stale background state update for %s (modified concurrently)",
                        character.account_id,
                    )
                elif updated_state is not None:
                    logger.info(
                        "state updated account=%s room=%s mood=%s location=%s activity=%s energy=%s reason=%s",
                        character.account_id,
                        room_id,
                        updated_state["mood"],
                        updated_state["location"],
                        updated_state["activity"],
                        updated_state["energy"],
                        parsed.reason,
                    )

            rel_updated = False
            if track_rel and (
                current_rel is None
                or affinity_delta != 0
                or trust_delta != 0
                or parsed.dynamic_tag is not None
                or parsed.private_notes is not None
            ):
                rel_updated, updated_rel = await self.db.apply_relationship_delta(
                    character.account_id,
                    speaker_id,
                    affinity_delta=affinity_delta,
                    trust_delta=trust_delta,
                    dynamic_tag=parsed.dynamic_tag,
                    private_notes=parsed.private_notes,
                    expected_updated_at=expected_rel_ts,
                )
                if not rel_updated:
                    logger.info(
                        "skipped stale background relationship update for %s -> %s (modified concurrently)",
                        character.account_id,
                        speaker_id,
                    )
                else:
                    logger.info(
                        "relationship updated account=%s target=%s affinity=%s(%+d) trust=%s(%+d) tag=%s",
                        character.account_id,
                        speaker_id,
                        updated_rel["affinity"],
                        affinity_delta,
                        updated_rel["trust"],
                        trust_delta,
                        updated_rel["dynamic_tag"],
                    )

            promise_saved = False
            if parsed.new_promise is not None and parsed.new_promise.content:
                due_ms = parse_due_at_ms(parsed.new_promise.due_at_iso, self.timezone)
                target_uid = speaker_id if track_rel else ""
                existing_proms = await self.db.list_memories(
                    character.account_id,
                    mem_type="promise",
                    limit=20,
                )
                if not _is_duplicate_promise(
                    existing_promises=existing_proms,
                    content=parsed.new_promise.content,
                    due_at_ms=due_ms,
                    target_user_id=target_uid,
                ):
                    with usage_context(
                        call_type="embedding_memory",
                        account_id=character.account_id,
                        room_id=room_id,
                    ):
                        vec = (
                            await self.embedder.embed_text(parsed.new_promise.content)
                            if self.embedder is not None
                            else None
                        )
                    dedup_key = make_promise_dedup_key(
                        parsed.new_promise.content,
                        due_ms,
                        target_uid,
                    )
                    await self.db.insert_memory(
                        account_id=character.account_id,
                        scope="shared",
                        source_room_id=room_id,
                        mem_type="promise",
                        content=parsed.new_promise.content,
                        importance=parsed.new_promise.importance,
                        due_at=due_ms,
                        target_user_id=target_uid,
                        dedup_key=dedup_key,
                        embedding=vec,
                    )
                    promise_saved = True
                    logger.info(
                        "captured fast-track promise account=%s room=%s due_at=%s content=%s",
                        character.account_id,
                        room_id,
                        parsed.new_promise.due_at_iso,
                        parsed.new_promise.content[:40],
                    )

            return state_updated or rel_updated or promise_saved

    async def drain(self, timeout: float = 5.0) -> None:
        """Waits for all currently scheduled background state updates to finish."""
        if not self._tasks:
            return
        pending = list(self._tasks)
        await asyncio.wait(pending, timeout=timeout)

    async def shutdown(self) -> None:
        if not self._tasks:
            return
        pending = list(self._tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
