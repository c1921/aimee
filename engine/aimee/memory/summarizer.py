from __future__ import annotations

import hashlib
import logging
import re
import time
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiosqlite
import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from aimee.llm.client import OpenAICompatibleLLMClient
from aimee.llm.usage import usage_context
from aimee.memory.db import Database
from aimee.memory.embeddings import Embedder
from aimee.persona.identity import IdentityMapper
from aimee.persona.loader import LoadedCharacter

logger = logging.getLogger(__name__)

_NORM_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
_RAW_MATRIX_ID_RE = re.compile(r"@[A-Za-z0-9._=\-/]+:[A-Za-z0-9.\-:\[\]]+")

_SUMMARY_SYSTEM_PROMPT = (
    "你是角色扮演引擎的长期记忆压缩器。请把下面一段已经冷场结束的对话压缩成结构化 JSON 长期记忆。\n"
    "要求：\n"
    "1. 只输出严格合法的 JSON 对象，不要输出 Markdown 或额外说明。\n"
    "2. 严禁出现任何 Matrix ID（例如 @xxx:domain），一律使用自然称呼/昵称。\n"
    "3. episode_summary：用 1~3 句简练客观的中文概括本段对话发生了什么关键事件、情绪走向或共同决定（<=140字）；"
    "若纯属无意义寒暄且没有任何值得记住的信息，可设为空字符串。\n"
    "4. user_facts：提取关于人类用户的稳定事实、偏好、雷点或近况（每条 <=60字，没有则返回 []）。\n"
    "5. promises：提取对话中达成的明确约定、邀约或提醒事项（特别是带时间点的约定）。\n"
    "   - due_at_iso：根据对话给出的【参考当前时间】推算精确 ISO-8601 时间（带时区偏移，例如 2026-12-07T20:00:00+08:00）；"
    "如果只说了大致约定没有明确时间点，设为 null。\n"
    "   - target_user_name：约定对象（通常是人类昵称）。\n"
    "   - involved_characters：参与或承接该约定的角色名列表（为空则默认在场角色）。\n"
    "JSON 结构：\n"
    '{"episode_summary": string, "importance": int(1-10), '
    '"user_facts": [{"content": string, "importance": int}], '
    '"promises": [{"content": string, "due_at_iso": string|null, '
    '"target_user_name": string, "involved_characters": [string], "importance": int}]}'
)


def get_zoneinfo(timezone_name: str) -> tzinfo:
    name = (timezone_name or "").strip() or "Asia/Shanghai"
    if name.upper() in {"UTC", "GMT", "ETC/UTC"}:
        return UTC
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return timezone(timedelta(hours=8))


def parse_due_at_ms(due_at_iso: str | None, timezone_name: str = "Asia/Shanghai") -> int | None:
    """Parses an ISO-8601 timestamp string into UTC epoch milliseconds."""
    if not due_at_iso:
        return None
    raw = str(due_at_iso).strip()
    if not raw or raw.lower() in {"null", "none", "n/a"}:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=get_zoneinfo(timezone_name))
    return int(dt.timestamp() * 1000)


def normalize_memory_fingerprint(text: str) -> str:
    return "".join(_NORM_RE.findall((text or "").lower()))


def make_promise_dedup_key(
    content: str,
    due_at_ms: int | None,
    target_user_id: str = "",
) -> str:
    norm = normalize_memory_fingerprint(content)[:32]
    bucket = str(int(due_at_ms) // (15 * 60 * 1000)) if due_at_ms is not None else "nodue"
    seed = f"{target_user_id}|{bucket}|{norm}".encode()
    digest = hashlib.blake2b(seed, digest_size=8).hexdigest()
    return f"promise:{bucket}:{digest}"


def _is_duplicate_promise(
    *,
    existing_promises: list[dict[str, Any]],
    content: str,
    due_at_ms: int | None,
    target_user_id: str,
    window_ms: int = 30 * 60 * 1000,
) -> bool:
    """Detects paraphrased duplicates of the same appointment within ±30 min."""
    norm_new = normalize_memory_fingerprint(content)
    new_chars = set(norm_new)
    for row in existing_promises:
        existing_target = str(row.get("target_user_id") or "")
        if target_user_id and existing_target and existing_target != target_user_id:
            continue
        existing_due = row.get("due_at")
        if due_at_ms is not None and existing_due is not None:
            if abs(int(existing_due) - int(due_at_ms)) <= window_ms:
                norm_old = normalize_memory_fingerprint(str(row.get("content") or ""))
                if not norm_old or norm_old == norm_new:
                    return True
                overlap = len(new_chars & set(norm_old))
                if overlap >= 2:
                    return True
        elif due_at_ms is None and existing_due is None:
            norm_old = normalize_memory_fingerprint(str(row.get("content") or ""))
            if norm_old and norm_old == norm_new:
                return True
    return False


class ExtractedFact(BaseModel):
    content: str
    importance: int = 6

    @field_validator("content", mode="before")
    @classmethod
    def _clean_content(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()[:120]

    @field_validator("importance", mode="before")
    @classmethod
    def _clean_imp(cls, value: Any) -> int:
        try:
            return max(1, min(10, round(float(value))))
        except (TypeError, ValueError):
            return 6


class ExtractedPromise(BaseModel):
    content: str
    due_at_iso: str | None = None
    target_user_name: str = ""
    involved_characters: list[str] = Field(default_factory=list)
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

    @field_validator("target_user_name", mode="before")
    @classmethod
    def _clean_target(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()[:40]

    @field_validator("involved_characters", mode="before")
    @classmethod
    def _clean_chars(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        return []

    @field_validator("importance", mode="before")
    @classmethod
    def _clean_imp(cls, value: Any) -> int:
        try:
            return max(1, min(10, round(float(value))))
        except (TypeError, ValueError):
            return 8


class SummaryExtractionOutput(BaseModel):
    episode_summary: str = ""
    importance: int = 5
    user_facts: list[ExtractedFact] = Field(default_factory=list)
    promises: list[ExtractedPromise] = Field(default_factory=list)

    @field_validator("episode_summary", mode="before")
    @classmethod
    def _clean_episode(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()[:240]

    @field_validator("importance", mode="before")
    @classmethod
    def _clean_imp(cls, value: Any) -> int:
        try:
            return max(1, min(10, round(float(value))))
        except (TypeError, ValueError):
            return 5


class IdleSummarizer:
    """Compresses idle rooms (>30 min inactivity) into L2 cross-scene memories."""

    def __init__(
        self,
        db: Database,
        idle_threshold_ms: int = 30 * 60 * 1000,
        *,
        llm: OpenAICompatibleLLMClient | None = None,
        embedder: Embedder | None = None,
        identity_mapper: IdentityMapper | None = None,
        characters: dict[str, LoadedCharacter] | None = None,
        summary_model: str = "",
        timezone: str = "Asia/Shanghai",
    ) -> None:
        self.db = db
        self.idle_threshold_ms = idle_threshold_ms
        self.llm = llm
        self.embedder = embedder
        self.identity_mapper = identity_mapper
        self.characters: dict[str, LoadedCharacter] = characters if characters is not None else {}
        self.summary_model = summary_model.strip()
        self.timezone = timezone

    def _sanitize(self, text: str) -> str:
        if self.identity_mapper is not None:
            return self.identity_mapper.sanitize_text(text)
        return _RAW_MATRIX_ID_RE.sub("对方", text)

    def _display_name_for(self, user_id: str, fallback: str = "") -> str:
        if self.identity_mapper is not None:
            return self.identity_mapper.resolve_name(user_id, fallback=fallback)
        if user_id in self.characters:
            return self.characters[user_id].chat_name
        return fallback or user_id

    def _resolve_character_ids(
        self,
        names: list[str],
        participating_ai_ids: list[str],
    ) -> list[str]:
        if not names:
            return list(participating_ai_ids)
        matched: list[str] = []
        for raw_name in names:
            needle = raw_name.strip().lower()
            if not needle:
                continue
            for acc_id in participating_ai_ids:
                char = self.characters.get(acc_id)
                if char is None:
                    continue
                candidates = {
                    char.chat_name.lower(),
                    char.display_name.lower(),
                    char.slug.lower(),
                    *(a.lower() for a in char.aliases),
                }
                if (
                    needle in candidates
                    or any(needle in c or c in needle for c in candidates if c)
                ) and acc_id not in matched:
                    matched.append(acc_id)
        return matched or list(participating_ai_ids)

    def _resolve_human_target(
        self,
        target_name: str,
        participating_human_ids: list[str],
    ) -> str:
        if not participating_human_ids:
            return ""
        if len(participating_human_ids) == 1:
            return participating_human_ids[0]
        needle = target_name.strip().lower()
        if needle:
            for uid in participating_human_ids:
                dname = self._display_name_for(uid).lower()
                if needle == dname or needle in dname or dname in needle:
                    return uid
        return participating_human_ids[0]

    async def scan_and_summarize_once(
        self,
        now_ms: int | None = None,
        *,
        force_room_id: str | None = None,
    ) -> int:
        now_val = int(now_ms if now_ms is not None else time.time() * 1000)
        rooms = await self.db.list_idle_rooms_for_summary(
            now_val,
            self.idle_threshold_ms,
            force_room_id=force_room_id,
        )
        if not rooms:
            return 0

        summarized_rooms = 0
        for room in rooms:
            try:
                written = await self.summarize_room(room, now_ms=now_val)
                if written >= 0:
                    summarized_rooms += 1
            except (
                aiosqlite.Error,
                httpx.HTTPError,
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                OSError,
            ) as exc:
                logger.warning(
                    "failed to summarize idle room %s: %s",
                    room.get("room_id"),
                    exc,
                )
        return summarized_rooms

    async def summarize_room(
        self,
        room: dict[str, Any],
        *,
        now_ms: int | None = None,
    ) -> int:
        room_id = str(room["room_id"])
        is_direct = bool(room.get("is_direct"))
        last_summarized_at = int(room.get("last_summarized_at") or 0)

        raw_messages = await self.db.get_unsummarized_messages(
            room_id,
            last_summarized_at,
            limit=80,
        )
        if not raw_messages:
            return -1

        last_msg_ts = max(int(m["created_at"]) for m in raw_messages)
        rp_messages = [
            m
            for m in raw_messages
            if m.get("sender_type") != "ooc" and str(m.get("content") or "").strip()
        ]
        if len(rp_messages) < 2:
            await self.db.mark_room_summarized(room_id, last_msg_ts)
            return 0

        if self.llm is None or not self.llm.is_configured_for(self.summary_model):
            logger.debug(
                "skipping L2 summarization for room %s (LLM not configured)",
                room_id,
            )
            return -1

        participants = await self.db.get_room_participants(room_id)
        participating_ai_ids = [
            str(p["user_id"])
            for p in participants
            if p.get("role") == "ai" and str(p["user_id"]) in self.characters
        ]
        if not participating_ai_ids:
            for msg in rp_messages:
                sid = str(msg.get("sender_id") or "")
                if sid in self.characters and sid not in participating_ai_ids:
                    participating_ai_ids.append(sid)
        if not participating_ai_ids:
            await self.db.mark_room_summarized(room_id, last_msg_ts)
            return 0

        participating_human_ids: list[str] = [
            str(p["user_id"])
            for p in participants
            if p.get("role") == "human"
        ]
        for msg in rp_messages:
            if msg.get("sender_type") == "human":
                sid = str(msg.get("sender_id") or "")
                if sid and sid not in participating_human_ids:
                    participating_human_ids.append(sid)

        tz = get_zoneinfo(self.timezone)
        ref_ts_ms = int(now_ms if now_ms is not None else last_msg_ts)
        ref_dt = datetime.fromtimestamp(ref_ts_ms / 1000.0, tz=tz)
        last_msg_dt = datetime.fromtimestamp(last_msg_ts / 1000.0, tz=tz)

        ai_names = [self._display_name_for(aid) for aid in participating_ai_ids]
        human_names = [self._display_name_for(hid) for hid in participating_human_ids]

        transcript_lines: list[str] = []
        for msg in rp_messages:
            ts_str = datetime.fromtimestamp(int(msg["created_at"]) / 1000.0, tz=tz).strftime("%H:%M")
            sender_name = self._display_name_for(
                str(msg.get("sender_id") or ""),
                fallback=str(msg.get("sender_name") or "对方"),
            )
            clean_content = self._sanitize(str(msg.get("content") or "").strip())
            if clean_content:
                transcript_lines.append(f"[{ts_str}] {sender_name}: {clean_content}")

        scene_label = "私聊" if is_direct else "群聊"
        user_prompt = (
            f"【场景类型】{scene_label}\n"
            f"【在场角色】{', '.join(ai_names)}\n"
            f"【在场人类】{', '.join(human_names) if human_names else '对方'}\n"
            f"【最后一条消息时间】{last_msg_dt.isoformat(timespec='seconds')}\n"
            f"【参考当前时间】{ref_dt.isoformat(timespec='seconds')}\n\n"
            f"【待压缩对话记录】\n" + "\n".join(transcript_lines)
        )

        try:
            with usage_context(call_type="idle_summary", room_id=room_id):
                raw_json = await self.llm.complete_json(
                    [
                        {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    model=self.summary_model or None,
                    temperature=0.2,
                    max_tokens=2400,
                )
            extracted = SummaryExtractionOutput.model_validate(raw_json)
        except (RuntimeError, httpx.HTTPError, ValueError, KeyError, ValidationError) as exc:
            logger.warning("idle summary LLM extraction failed for room %s: %s", room_id, exc)
            return -1

        # Prepare texts to batch-embed
        embed_inputs: list[str] = []
        episode_text = self._sanitize(extracted.episode_summary).strip()
        if episode_text:
            embed_inputs.append(episode_text)

        clean_facts: list[tuple[str, int]] = []
        for fact in extracted.user_facts:
            fc = self._sanitize(fact.content).strip()
            if fc:
                clean_facts.append((fc, fact.importance))
                embed_inputs.append(fc)

        clean_promises: list[tuple[str, int | None, str, list[str], int]] = []
        for prom in extracted.promises:
            pc = self._sanitize(prom.content).strip()
            if not pc:
                continue
            due_ms = parse_due_at_ms(prom.due_at_iso, self.timezone)
            target_uid = self._resolve_human_target(prom.target_user_name, participating_human_ids)
            target_ais = self._resolve_character_ids(prom.involved_characters, participating_ai_ids)
            clean_promises.append((pc, due_ms, target_uid, target_ais, prom.importance))
            embed_inputs.append(pc)

        vec_map: dict[str, list[float] | None] = {}
        if self.embedder is not None and embed_inputs:
            unique_texts = list(dict.fromkeys(embed_inputs))
            with usage_context(call_type="embedding_memory", room_id=room_id):
                vectors = await self.embedder.embed_texts(unique_texts)
            vec_map = dict(zip(unique_texts, vectors, strict=True))

        written_count = 0
        episode_scope = "dm" if is_direct else "shared"

        if episode_text:
            ep_dedup = f"ep:{room_id}:{last_msg_ts}"
            for acc_id in participating_ai_ids:
                await self.db.insert_memory(
                    account_id=acc_id,
                    scope=episode_scope,
                    source_room_id=room_id,
                    mem_type="episode",
                    content=episode_text,
                    importance=extracted.importance,
                    dedup_key=ep_dedup,
                    created_at=last_msg_ts,
                    embedding=vec_map.get(episode_text),
                )
                written_count += 1

        for fact_text, fact_imp in clean_facts:
            norm_fact = normalize_memory_fingerprint(fact_text)[:36]
            fact_hash = hashlib.blake2b(norm_fact.encode("utf-8"), digest_size=8).hexdigest()
            fact_dedup = f"fact:{fact_hash}"
            target_uid = participating_human_ids[0] if participating_human_ids else ""
            for acc_id in participating_ai_ids:
                await self.db.insert_memory(
                    account_id=acc_id,
                    scope="shared",
                    source_room_id=room_id,
                    mem_type="user_fact",
                    content=fact_text,
                    importance=fact_imp,
                    target_user_id=target_uid,
                    dedup_key=fact_dedup,
                    created_at=last_msg_ts,
                    embedding=vec_map.get(fact_text),
                )
                written_count += 1

        for prom_text, due_ms, target_uid, target_ais, prom_imp in clean_promises:
            dedup_key = make_promise_dedup_key(prom_text, due_ms, target_uid)
            for acc_id in target_ais:
                existing_proms = await self.db.list_memories(
                    acc_id,
                    mem_type="promise",
                    limit=20,
                )
                if _is_duplicate_promise(
                    existing_promises=existing_proms,
                    content=prom_text,
                    due_at_ms=due_ms,
                    target_user_id=target_uid,
                ):
                    continue
                await self.db.insert_memory(
                    account_id=acc_id,
                    scope="shared",
                    source_room_id=room_id,
                    mem_type="promise",
                    content=prom_text,
                    importance=prom_imp,
                    due_at=due_ms,
                    target_user_id=target_uid,
                    dedup_key=dedup_key,
                    created_at=last_msg_ts,
                    embedding=vec_map.get(prom_text),
                )
                written_count += 1

        await self.db.mark_room_summarized(room_id, last_msg_ts)
        logger.info(
            "summarized idle room %s (%d msgs -> %d memory rows across %d characters)",
            room_id,
            len(rp_messages),
            written_count,
            len(participating_ai_ids),
        )
        return written_count
