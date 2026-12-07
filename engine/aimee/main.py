from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from aimee.actuation.pipeline import ActuationPipeline
from aimee.admin.control_room import ControlRoomHandler
from aimee.config import Settings
from aimee.director.arbiter import CandidateBrief, DirectorArbiter, detect_explicit_mentions
from aimee.director.ooc import build_scene_context_patch, parse_ooc
from aimee.director.turn_guard import TurnGuard
from aimee.ipc_client import GatewayIpcClient
from aimee.life_loop.schedule import (
    get_local_date_str,
    normalize_presence,
    resolve_active_slot,
)
from aimee.life_loop.wake_gate import ProactiveTrigger, WakeGateLoop
from aimee.llm.client import (
    OpenAICompatibleLLMClient,
    format_current_time_cn,
    format_timestamp_cn,
)
from aimee.logging_setup import configure_logging
from aimee.memory.db import Database
from aimee.memory.embeddings import EmbeddingProvider
from aimee.memory.lorebook import match_lorebook_entries, sync_lorebook_vectors
from aimee.memory.summarizer import IdleSummarizer
from aimee.persona.identity import IdentityMapper, resolve_character_ref
from aimee.persona.loader import LoadedCharacter, PersonaLoader
from aimee.persona.state_machine import PersonaStateMachine
from aimee.protocol import (
    PoolWakeCmd,
    RoomMessageEvent,
    RoomReadCmd,
    RoomSendReactionCmd,
    RoomSendTextCmd,
)

logger = logging.getLogger(__name__)


def _format_ts(ts_ms: int | None) -> str:
    if not ts_ms:
        return "从未"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).astimezone()
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _parse_int_update(raw: str, current: int) -> int:
    text = raw.strip()
    if text.startswith(("+", "-")):
        return current + int(text)
    return int(text)


class AimeeEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings.db_path)
        self.server_name = urlparse(settings.homeserver_url).hostname or "matrix.example.com"
        self.admin_account_id = f"@aimee-admin:{self.server_name}"
        self.loader = PersonaLoader(settings.characters_dir, server_name=self.server_name)
        self.identity_mapper = IdentityMapper(
            server_name=self.server_name,
            static_overrides=settings.parsed_user_display_names,
        )
        self.characters: dict[str, LoadedCharacter] = {}
        self._hot_accounts: set[str] = set()
        self.control_handler = ControlRoomHandler()
        self.turn_guard = TurnGuard(max_consecutive_ai_turns=settings.max_consecutive_ai_turns)
        self.paused = False

        self.llm = OpenAICompatibleLLMClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.chat_model,
        )
        self.embedder = EmbeddingProvider(
            base_url=settings.effective_embedding_base_url,
            api_key=settings.effective_embedding_api_key,
            model=settings.embedding_model,
            requested_dim=settings.embedding_dim,
        )
        self.arbiter = DirectorArbiter(
            llm=self.llm,
            arbiter_model=settings.effective_arbiter_model,
            max_tokens=settings.arbiter_max_tokens,
        )
        self.state_machine = PersonaStateMachine(
            db=self.db,
            llm=self.llm,
            embedder=self.embedder,
            state_model=settings.effective_state_model,
            timezone=settings.timezone,
        )

        # Multi-account group chat safety & burst coalescing state
        self._own_sent_order: deque[str] = deque()
        self._own_sent_set: set[str] = set()
        self._active_ai_senders: set[tuple[str, str]] = set()
        self._room_human_seq: dict[str, int] = {}
        self._room_burst_mentions: dict[str, list[str]] = {}
        self._room_director_locks: dict[str, asyncio.Lock] = {}

        self.ipc = GatewayIpcClient(
            ws_url=settings.gateway_ws_url,
            token=settings.ipc_token,
            on_message=self.on_room_message,
            on_connect=self.on_ipc_connected,
        )
        self.actuation = ActuationPipeline(self.ipc)
        self.summarizer = IdleSummarizer(
            self.db,
            idle_threshold_ms=settings.idle_summary_minutes * 60 * 1000,
            llm=self.llm,
            embedder=self.embedder,
            identity_mapper=self.identity_mapper,
            characters=self.characters,
            summary_model=settings.effective_state_model,
            timezone=settings.timezone,
        )
        self.wake_gate = WakeGateLoop(
            self.characters,
            self.summarizer,
            interval_seconds=float(settings.lifeloop_tick_seconds),
            db=self.db,
            ipc=self.ipc,
            on_proactive_trigger=self.execute_proactive_trigger,
            is_paused=lambda: self.paused,
            wake_gate_min_minutes=settings.wake_gate_min_minutes,
            wake_gate_max_minutes=settings.wake_gate_max_minutes,
            daily_proactive_limit=settings.daily_proactive_limit,
            proactive_min_idle_minutes=settings.proactive_min_idle_minutes,
            schedule_protect_minutes=settings.schedule_protect_minutes,
            default_timezone=settings.timezone,
        )

    async def startup(self) -> None:
        await self.db.connect()
        await self.embedder.initialize()
        await self.db.ensure_vector_tables(self.embedder.signature, self.embedder.dim)
        known_names = await self.db.get_known_sender_names()
        self.identity_mapper.seed_observed(known_names)
        await self.reload_personas()
        await self._backfill_memory_vectors()

    async def _backfill_memory_vectors(self) -> int:
        if not self.db.vec_enabled:
            return 0
        missing = await self.db.list_memories_without_vectors(limit=500)
        if not missing:
            return 0
        texts = [str(row["content"]) for row in missing]
        vectors = await self.embedder.embed_texts(texts)
        written = 0
        for row, vec in zip(missing, vectors, strict=True):
            if vec is not None and await self.db.upsert_memory_embedding(int(row["id"]), vec):
                written += 1
        if written:
            logger.info(
                "backfilled %d/%d memory vectors (signature=%s)",
                written,
                len(missing),
                self.embedder.signature,
            )
        return written

    async def shutdown(self) -> None:
        self.wake_gate.stop()
        self.ipc.stop()
        await self.state_machine.shutdown()
        await self.embedder.close()
        await self.llm.close()
        await self.db.close()

    async def _mark_character_hot(self, account_id: str) -> None:
        if account_id not in self.characters or account_id in self._hot_accounts:
            return
        await self.db.set_character_pool_state(account_id, "hot")
        self._hot_accounts.add(account_id)

    async def on_ipc_connected(self) -> None:
        """Ensure admin (when control room is configured) and pinned characters are awake in the gateway hot pool."""
        self._hot_accounts.clear()
        wake_targets: list[str] = []
        if self.settings.control_room_id.strip():
            wake_targets.append(self.admin_account_id)
        for acc_id, char in self.characters.items():
            if char.pool_policy == "pinned" and acc_id not in wake_targets:
                wake_targets.append(acc_id)

        for acc_id in wake_targets:
            try:
                ack = await self.ipc.send_command(PoolWakeCmd(account_id=acc_id), wait_ack=True)
                ok = bool(ack and ack.ok)
                if ok:
                    await self._mark_character_hot(acc_id)
                logger.info(
                    "synced account %s wake ok=%s",
                    acc_id,
                    ok,
                )
            except (RuntimeError, TimeoutError, OSError) as exc:
                logger.warning("failed to wake account %s on connect: %s", acc_id, exc)

        await self.wake_gate.sync_schedules_and_presence_once(force_presence=True)

    async def _reload_personas_internal(
        self,
        *,
        reset_state: bool = False,
    ) -> tuple[int, int, list[str]]:
        loaded, errors = self.loader.load_all_characters_with_errors()
        if loaded or not errors:
            self.characters.clear()
            self.characters.update(loaded)
        self.identity_mapper.sync_characters(self.characters)

        for char in self.characters.values():
            await self.db.upsert_character(char)
            if reset_state:
                await self.db.reset_character_state(char)
        await self.db.sync_enabled_characters(set(self.characters.keys()))

        lore = self.loader.load_all_lorebook_entries(self.characters)
        await self.db.sync_lorebook(lore)
        await sync_lorebook_vectors(self.db, self.embedder)
        logger.info(
            "loaded %d character(s), %d lorebook entries (errors=%d, reset_state=%s)",
            len(self.characters),
            len(lore),
            len(errors),
            reset_state,
        )
        return len(self.characters), len(lore), errors

    async def reload_personas(self, *, reset_state: bool = False) -> int:
        count, _, _ = await self._reload_personas_internal(reset_state=reset_state)
        return count

    async def reload_personas_report(self, *, reset_state: bool = False) -> str:
        count, lore_count, errors = await self._reload_personas_internal(reset_state=reset_state)
        char_list = (
            ", ".join(f"{c.chat_name} ({c.account_id})" for c in self.characters.values()) or "无"
        )
        lines = [
            f"热重载完成：已加载 {count} 个角色，{lore_count} 条世界书词条。",
            f"当前角色：{char_list}",
            "角色动态状态已重置为卡片默认值。" if reset_state else "已保留现有情绪与关系值，新卡片设定下一轮立即生效。",
        ]
        if errors:
            lines.append("以下角色卡加载失败（已跳过）：\n- " + "\n- ".join(errors))
        return "\n".join(lines)

    async def inspect_overview(self) -> str:
        status = "PAUSED（已暂停）" if self.paused else "RUNNING（运行中）"
        lines = [
            f"AIMee 引擎状态：{status}",
            f"数据库：{self.db.db_path.name} (journal_mode={self.db.journal_mode or 'unknown'})",
            (
                f"主对话模型：{self.settings.chat_model or '未配置'} | "
                f"仲裁模型：{self.settings.effective_arbiter_model or '未配置'} | "
                f"状态模型：{self.settings.effective_state_model or '未配置'}"
            ),
            f"已加载角色（{len(self.characters)}）：",
        ]
        for char in self.characters.values():
            state = await self.db.get_character_state(char.account_id)
            mood = state["mood"] if state else char.default_mood
            energy = state["energy"] if state else char.default_energy
            lines.append(
                f"• {char.chat_name} ({char.account_id}) — 心情：{mood}｜精力：{energy}/100｜策略：{char.pool_policy}"
            )
        return "\n".join(lines)

    async def _format_character_inspect(self, char: LoadedCharacter) -> str:
        db_char = await self.db.get_character(char.account_id)
        state = await self.db.get_character_state(char.account_id)
        rels = await self.db.list_relationships(char.account_id)
        ai_msg_count = await self.db.count_character_messages(char.account_id)
        mem_count = await self.db.count_memories(char.account_id)
        active_promises = await self.db.get_active_promises(char.account_id, limit=5)

        tz_name = (
            char.schedule.timezone
            if char.schedule is not None and char.schedule.timezone.strip()
            else self.settings.timezone
        )
        local_date = get_local_date_str(tz_name)
        proactive_today = await self.db.count_proactive_today(char.account_id, local_date)
        daily_limit = (
            char.schedule.daily_proactive_limit
            if char.schedule is not None and char.schedule.daily_proactive_limit is not None
            else self.settings.daily_proactive_limit
        )
        active_slot = resolve_active_slot(char.schedule)
        slot_summary = (
            f"{active_slot.name} ({active_slot.start}-{active_slot.end}, "
            f"presence={normalize_presence(active_slot.presence)}, "
            f"proactive={'允许' if active_slot.proactive_allowed else '静默'})"
            if active_slot is not None
            else "未配置日程"
        )

        lines = [
            f"【角色面板】{char.chat_name} ({char.account_id})",
            f"卡片：{char.card_path.name} ({char.spec} v{char.spec_version}) | 策略：{char.pool_policy} | 池状态：{db_char['pool_state'] if db_char else 'unknown'}",
            f"引擎：{'已暂停' if self.paused else '运行中'} | 累计回复气泡：{ai_msg_count} | L2 记忆数：{mem_count} | 今日主动冒泡：{proactive_today}/{daily_limit}",
            f"【生活节律】当前时段：{slot_summary}",
        ]
        if state:
            lines.append(
                f"【当前状态】心情：{state['mood']} | 地点：{state['location']} | "
                f"活动：{state['activity']} | 精力：{state['energy']}/100"
            )
            lines.append(f"状态更新时间：{_format_ts(int(state['updated_at']))}")
        else:
            lines.append("【当前状态】暂无记录")

        if active_promises:
            lines.append("【待履约事项】")
            for prom in active_promises:
                due_str = format_timestamp_cn(prom.get("due_at"), tz_name) or "无精确时间"
                lines.append(f"• [{due_str}] {prom['content']}")

        if rels:
            lines.append("【关系面板】")
            for rel in rels:
                target_uid = str(rel["target_user_id"])
                target_name = self.identity_mapper.resolve_name(target_uid)
                tag = str(rel["dynamic_tag"] or "无")
                notes = str(rel["private_notes"] or "无")
                lines.append(
                    f"• {target_name} ({target_uid})：好感 {rel['affinity']}/100｜信任 {rel['trust']}/100｜标签：{tag}｜备注：{notes}"
                )
        else:
            lines.append("【关系面板】暂无互动关系记录")

        return "\n".join(lines)

    async def inspect_target(self, target: str, *, mentions: list[str] | None = None) -> str:
        if target.strip().startswith("!"):
            room = await self.db.get_room(target.strip())
            if room is None:
                return f"未找到房间记录：{target}"
            msg_count = await self.db.count_room_messages(target.strip())
            payload = dict(room)
            payload["message_count"] = msg_count
            return json.dumps(payload, ensure_ascii=False, indent=2)

        char, err = resolve_character_ref(target, self.characters, mentions=mentions)
        if err or char is None:
            return err or f"未找到角色：{target}"
        return await self._format_character_inspect(char)

    async def inspect_room(self, room_id: str) -> str:
        return await self.inspect_target(room_id)

    async def get_state(self, account_id: str) -> str:
        return await self.get_character_state_report(account_id)

    async def get_character_state_report(
        self,
        target: str,
        *,
        mentions: list[str] | None = None,
    ) -> str:
        char, err = resolve_character_ref(target, self.characters, mentions=mentions)
        if err or char is None:
            return err or f"未找到角色：{target}"
        return await self._format_character_inspect(char)

    def _resolve_target_user_id(self, raw_target: str | None, sender_id: str) -> str:
        if raw_target and raw_target.strip():
            candidate = raw_target.strip()
            if candidate.startswith("@") and ":" in candidate:
                return candidate
            char, _ = resolve_character_ref(candidate, self.characters)
            if char is not None:
                return char.account_id
            bare = candidate.lstrip("@")
            return f"@{bare}:{self.server_name}"
        if sender_id.strip():
            return sender_id.strip()
        if self.settings.human_id_set:
            return next(iter(sorted(self.settings.human_id_set)))
        return f"@you:{self.server_name}"

    async def update_character_state_cmd(
        self,
        target: str,
        updates: dict[str, str],
        *,
        sender_id: str = "",
        mentions: list[str] | None = None,
    ) -> str:
        char, err = resolve_character_ref(target, self.characters, mentions=mentions)
        if err or char is None:
            return err or f"未找到角色：{target}"

        changes: list[str] = []

        # 1. character_states fields
        state_keys = {"mood", "location", "activity", "energy"}
        if any(k in updates for k in state_keys):
            cur_state = await self.db.get_character_state(char.account_id)
            if cur_state is None:
                await self.db.upsert_character(char)
                cur_state = await self.db.get_character_state(char.account_id)
            assert cur_state is not None

            new_energy: int | None = None
            if "energy" in updates:
                try:
                    new_energy = _parse_int_update(updates["energy"], int(cur_state["energy"]))
                except ValueError:
                    return f"energy 必须是整数或 +/- 增量，收到：{updates['energy']}"

            _, updated_state = await self.db.update_character_state(
                char.account_id,
                mood=updates.get("mood"),
                location=updates.get("location"),
                activity=updates.get("activity"),
                energy=new_energy,
            )
            assert updated_state is not None
            for field in ("mood", "location", "activity", "energy"):
                if field in updates:
                    changes.append(f"{field}: {cur_state[field]} -> {updated_state[field]}")

        # 2. relationships fields
        rel_keys = {"affinity", "trust", "tag", "dynamic_tag", "notes", "private_notes"}
        if any(k in updates for k in rel_keys):
            target_uid = self._resolve_target_user_id(
                updates.get("target") or updates.get("user"),
                sender_id,
            )
            cur_rel = await self.db.get_relationship(char.account_id, target_uid)
            cur_affinity = int(cur_rel["affinity"]) if cur_rel else 50
            cur_trust = int(cur_rel["trust"]) if cur_rel else 50

            new_affinity: int | None = None
            if "affinity" in updates:
                try:
                    new_affinity = _parse_int_update(updates["affinity"], cur_affinity)
                except ValueError:
                    return f"affinity 必须是整数或 +/- 增量，收到：{updates['affinity']}"

            new_trust: int | None = None
            if "trust" in updates:
                try:
                    new_trust = _parse_int_update(updates["trust"], cur_trust)
                except ValueError:
                    return f"trust 必须是整数或 +/- 增量，收到：{updates['trust']}"

            new_tag = updates.get("dynamic_tag") if "dynamic_tag" in updates else updates.get("tag")
            new_notes = (
                updates.get("private_notes") if "private_notes" in updates else updates.get("notes")
            )

            updated_rel = await self.db.upsert_relationship(
                char.account_id,
                target_uid,
                affinity=new_affinity,
                trust=new_trust,
                dynamic_tag=new_tag,
                private_notes=new_notes,
            )
            target_name = self.identity_mapper.resolve_name(target_uid)
            if "affinity" in updates:
                changes.append(f"affinity({target_name}): {cur_affinity} -> {updated_rel['affinity']}")
            if "trust" in updates:
                changes.append(f"trust({target_name}): {cur_trust} -> {updated_rel['trust']}")
            if new_tag is not None:
                changes.append(f"tag({target_name}): {updated_rel['dynamic_tag'] or '空'}")
            if new_notes is not None:
                changes.append(f"notes({target_name}): {updated_rel['private_notes'] or '空'}")

        if not changes:
            return "未提供可更新的状态或关系字段。"
        return f"已更新 {char.chat_name} 状态（下一轮立即生效）：\n• " + "\n• ".join(changes)

    async def wake_account(self, target: str, *, mentions: list[str] | None = None) -> str:
        char, _ = resolve_character_ref(target, self.characters, mentions=mentions)
        account_id = char.account_id if char is not None else target
        ack = await self.ipc.send_command(PoolWakeCmd(account_id=account_id), wait_ack=True)
        if ack and ack.ok:
            await self._mark_character_hot(account_id)
            return f"Woke {account_id}."
        return f"Failed to wake {account_id}: {ack.error if ack else 'no ack'}"

    async def set_paused(self, paused: bool) -> str:
        self.paused = paused
        return "Engine paused." if paused else "Engine resumed."

    async def inspect_memories_cmd(
        self,
        target: str,
        query: str = "",
        *,
        mentions: list[str] | None = None,
    ) -> str:
        char, err = resolve_character_ref(target, self.characters, mentions=mentions)
        if err or char is None:
            return err or f"未找到角色：{target}"

        tz_name = (
            char.schedule.timezone
            if char.schedule is not None and char.schedule.timezone.strip()
            else self.settings.timezone
        )
        cleaned_query = query.strip()
        if cleaned_query:
            q_vec = await self.embedder.embed_text(cleaned_query)
            hits = await self.db.search_memories_hybrid(
                char.account_id,
                cleaned_query,
                query_embedding=q_vec,
                limit=8,
            )
            if not hits:
                return f"【记忆检索】{char.chat_name} 未命中与「{cleaned_query}」相关的 L2 记忆。"
            lines = [
                f"【记忆检索】{char.chat_name} | 查询：{cleaned_query} | 向量：{self.embedder.signature}"
            ]
            for item in hits:
                score = item.get("hybrid_score", 0.0)
                due_hint = (
                    f" due={format_timestamp_cn(item.get('due_at'), tz_name)}"
                    if item.get("due_at")
                    else ""
                )
                lines.append(
                    f"• [{item['mem_type']}/{item['scope']} imp={item['importance']} score={score:.4f}{due_hint}] {item['content']}"
                )
            return "\n".join(lines)

        recent = await self.db.list_memories(char.account_id, limit=12)
        if not recent:
            return f"【L2 记忆库】{char.chat_name} 暂无长期记忆记录。"
        lines = [f"【L2 记忆库】{char.chat_name}（最近 {len(recent)} 条，向量：{self.embedder.signature}）"]
        for item in recent:
            due_hint = (
                f" due={format_timestamp_cn(item.get('due_at'), tz_name)}"
                if item.get("due_at")
                else ""
            )
            status_hint = f" status={item['status']}" if item.get("mem_type") == "promise" else ""
            lines.append(
                f"• #{item['id']} [{item['mem_type']}/{item['scope']} imp={item['importance']}{status_hint}{due_hint}] {item['content']}"
            )
        return "\n".join(lines)

    async def summarize_now_cmd(self, room_id: str | None = None) -> str:
        if room_id:
            count = await self.summarizer.scan_and_summarize_once(force_room_id=room_id)
            return f"已完成房间 {room_id} 的 L2 记忆归档检查（处理房间数：{count}）。"
        count = await self.summarizer.scan_and_summarize_once()
        return f"已完成冷场房间 L2 记忆归档扫描（本次归档房间数：{count}）。"

    def _pick_control_reply_account(self, visible_to: list[str]) -> str | None:
        if not visible_to:
            return None
        if self.admin_account_id in visible_to:
            return self.admin_account_id
        return visible_to[0]

    def _get_room_director_lock(self, room_id: str) -> asyncio.Lock:
        lock = self._room_director_locks.get(room_id)
        if lock is None:
            lock = asyncio.Lock()
            self._room_director_locks[room_id] = lock
        return lock

    def _remember_own_event(self, event_id: str) -> None:
        if not event_id or event_id in self._own_sent_set:
            return
        self._own_sent_set.add(event_id)
        self._own_sent_order.append(event_id)
        while len(self._own_sent_order) > 500:
            oldest = self._own_sent_order.popleft()
            self._own_sent_set.discard(oldest)

    def _is_own_event(self, event_id: str) -> bool:
        return event_id in self._own_sent_set

    async def _build_candidates(
        self,
        visible_to: list[str],
        *,
        exclude_account_id: str = "",
    ) -> list[CandidateBrief]:
        candidates: list[CandidateBrief] = []
        for acc_id in visible_to:
            char = self.characters.get(acc_id)
            if not char or acc_id == exclude_account_id:
                continue
            state = await self.db.get_character_state(acc_id)
            summary_src = char.personality.strip() or char.description.strip()
            if char.personality.strip() and char.description.strip():
                summary_src = f"{char.personality.strip()}（{char.description.strip()[:45]}）"
            candidates.append(
                CandidateBrief(
                    account_id=acc_id,
                    display_name=char.chat_name,
                    personality_summary=summary_src[:90],
                    mood=str(state["mood"]) if state else char.default_mood,
                    location=str(state["location"]) if state else char.default_location,
                    activity=str(state["activity"]) if state else char.default_activity,
                    energy=int(state["energy"]) if state else char.default_energy,
                    tags=char.tags,
                    aliases=char.aliases,
                )
            )
        return candidates

    def _collect_present_members(
        self,
        *,
        sender_display_name: str,
        visible_to: list[str],
    ) -> list[str]:
        members: list[str] = []
        if sender_display_name.strip():
            members.append(sender_display_name.strip())
        for acc_id in visible_to:
            char = self.characters.get(acc_id)
            if char and char.chat_name not in members:
                members.append(char.chat_name)
        return members

    async def _execute_character_reply(
        self,
        *,
        char: LoadedCharacter,
        room: dict[str, Any],
        room_id: str,
        is_direct: bool,
        trigger_event_id: str,
        trigger_body: str,
        reply_to_event_id: str | None,
        speaker_id: str,
        speaker_name: str,
        present_members: list[str],
        is_followup: bool = False,
        min_timestamp_ms: int = 0,
    ) -> list[tuple[str, str]]:
        sanitized_trigger_body = self.identity_mapper.sanitize_text(trigger_body)
        state = await self.db.get_character_state(char.account_id)
        relationship = await self.db.get_relationship(char.account_id, speaker_id)
        raw_history = await self.db.get_recent_messages(
            room_id,
            limit=self.settings.l1_history_limit,
        )
        sanitized_history = self.identity_mapper.sanitize_messages(raw_history)

        recent_non_ooc_texts = [
            str(m.get("content") or "").strip()
            for m in sanitized_history[-4:]
            if m.get("sender_type") != "ooc" and str(m.get("content") or "").strip()
        ]
        recent_context = "\n".join(recent_non_ooc_texts[-3:])

        lore_hits = await match_lorebook_entries(
            self.db,
            sanitized_trigger_body,
            recent_context=recent_context,
            embedder=self.embedder,
            scope=room_id,
            character_id=char.account_id,
            limit=self.settings.lorebook_top_k,
            max_chars=self.settings.lorebook_max_chars,
        )
        logger.debug("matched %d lorebook entries for reply (%s)", len(lore_hits), char.account_id)

        mem_query = sanitized_trigger_body or recent_context
        mem_query_vec = (
            await self.embedder.embed_text(f"{sanitized_trigger_body}\n{recent_context}".strip()[:400])
            if mem_query
            else None
        )
        mem_scopes = ["shared", "dm"] if is_direct else ["shared"]
        recalled_memories = await self.db.search_memories_hybrid(
            char.account_id,
            mem_query,
            query_embedding=mem_query_vec,
            limit=self.settings.memory_top_k,
            scopes=mem_scopes,
        )
        active_promises = await self.db.get_active_promises(
            char.account_id,
            target_user_id=speaker_id if is_direct else None,
            limit=5,
        )
        active_promise_ids = {int(p["id"]) for p in active_promises}
        recalled_memories = [
            m for m in recalled_memories if int(m["id"]) not in active_promise_ids
        ]

        bridge_since_ms = int(time.time() * 1000) - 2 * 3600 * 1000
        raw_cross_snippets = await self.db.get_recent_cross_room_snippets(
            char.account_id,
            exclude_room_id=room_id,
            since_ms=bridge_since_ms,
            limit=6,
        )
        cross_room_snippets = self.identity_mapper.sanitize_messages(raw_cross_snippets)

        scene_ctx = json.loads(room.get("scene_context_json") or "{}")
        ooc_directive = self.identity_mapper.sanitize_text(
            str(scene_ctx.get("ooc_directive") or "")
        )

        focus_quote = ""
        if not is_direct and reply_to_event_id:
            for msg in reversed(sanitized_history):
                if str(msg.get("event_id") or "") == reply_to_event_id:
                    q_sender = str(msg.get("sender_name") or "对方").strip()
                    q_content = str(msg.get("content") or "").strip()
                    if q_content:
                        snippet = q_content if len(q_content) <= 40 else f"{q_content[:39]}…"
                        focus_quote = f"{q_sender}: {snippet}"
                    break

        # Send early m.read in group rooms right after arbitration so users get faster feedback
        early_read_sent = False
        if not is_direct and trigger_event_id:
            try:
                await self.ipc.send_command(
                    RoomReadCmd(
                        account_id=char.account_id,
                        room_id=room_id,
                        event_id=trigger_event_id,
                    )
                )
                early_read_sent = True
            except (RuntimeError, TimeoutError, OSError) as exc:
                logger.debug("early m.read failed for %s in %s: %s", char.account_id, room_id, exc)

        current_time_str = format_current_time_cn(self.settings.timezone)
        try:
            raw_reply = await self.llm.generate_reply(
                character=char,
                state=state,
                recent_messages=sanitized_history,
                lore_hits=lore_hits,
                memories=recalled_memories,
                active_promises=active_promises,
                cross_room_snippets=cross_room_snippets,
                ooc_directive=ooc_directive,
                relationship=relationship,
                active_speaker_name=speaker_name,
                max_turns=self.settings.l1_max_turns,
                is_direct=is_direct,
                present_members=None if is_direct else present_members,
                is_followup=is_followup,
                current_time_str=current_time_str,
                focus_quote=focus_quote,
                timezone_name=self.settings.timezone,
            )
        except (RuntimeError, httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            logger.error("LLM reply generation failed for %s: %s", char.account_id, exc)
            return []

        active_key = (room_id, char.account_id)
        self._active_ai_senders.add(active_key)
        base_lo, base_hi = self.actuation.read_delay_range
        group_read_range = None if is_direct else (min(0.5, base_lo), min(1.5, base_hi))
        group_max_bubbles = None if is_direct else (2 if is_followup else 3)
        try:
            sent_bubbles = await self.actuation.send_humanized_reply(
                account_id=char.account_id,
                room_id=room_id,
                trigger_event_id=trigger_event_id,
                raw_reply=raw_reply,
                reply_to_event_id=reply_to_event_id,
                read_delay_range=group_read_range,
                skip_read_receipt=early_read_sent,
                max_bubbles=group_max_bubbles,
            )
            for sent_event_id, _ in sent_bubbles:
                self._remember_own_event(sent_event_id)
        finally:
            self._active_ai_senders.discard(active_key)

        if sent_bubbles:
            now_ms = max(int(time.time() * 1000), min_timestamp_ms + 1)
            for idx, (sent_event_id, bubble_text) in enumerate(sent_bubbles):
                await self.db.record_message(
                    event_id=sent_event_id,
                    room_id=room_id,
                    sender_id=char.account_id,
                    sender_name=char.chat_name,
                    sender_type="ai",
                    content=bubble_text,
                    reply_to_id=reply_to_event_id if idx == 0 else None,
                    created_at=now_ms + idx,
                )
            await self.db.touch_character_active(char.account_id)

            full_reply_text = "||".join(bubble_text for _, bubble_text in sent_bubbles)
            self.state_machine.schedule_post_reply_refresh(
                character=char,
                room_id=room_id,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                recent_messages=sanitized_history,
                reply_text=full_reply_text,
            )

        return sent_bubbles

    async def execute_proactive_trigger(self, trigger: ProactiveTrigger) -> bool:
        """Executes a gated proactive DM (due promise reminder or idle bubble)."""
        if self.paused or not self.llm.is_configured:
            return False
        char = self.characters.get(trigger.account_id)
        if char is None:
            return False

        async with self._get_room_director_lock(trigger.room_id):
            room = await self.db.get_room(trigger.room_id)
            if room is not None and int(room.get("is_muted") or 0) == 1:
                return False

            promise_id: int | None = None
            promise_content = ""
            promise_due_str = ""
            tz_name = (
                char.schedule.timezone
                if char.schedule is not None and char.schedule.timezone.strip()
                else self.settings.timezone
            )
            if trigger.kind == "promise_due" and trigger.memory is not None:
                promise_id = int(trigger.memory["id"])
                active_list = await self.db.get_active_promises(char.account_id, limit=20)
                if not any(int(p["id"]) == promise_id for p in active_list):
                    return False
                promise_content = self.identity_mapper.sanitize_text(
                    str(trigger.memory.get("content") or "")
                )
                promise_due_str = format_timestamp_cn(trigger.memory.get("due_at"), tz_name)

            state = await self.db.get_character_state(char.account_id)
            target_uid = trigger.target_user_id
            if not target_uid and self.settings.human_id_set:
                target_uid = next(iter(sorted(self.settings.human_id_set)))
            relationship = (
                await self.db.get_relationship(char.account_id, target_uid) if target_uid else None
            )
            speaker_name = (
                self.identity_mapper.resolve_name(target_uid) if target_uid else "对方"
            )

            raw_history = await self.db.get_recent_messages(trigger.room_id, limit=20)
            sanitized_history = self.identity_mapper.sanitize_messages(raw_history)

            query_seed = (
                promise_content
                or (
                    f"{state['location']} {state['activity']}"
                    if state
                    else f"{char.default_location} {char.default_activity}"
                )
            )
            q_vec = await self.embedder.embed_text(query_seed) if query_seed else None
            recalled_memories = await self.db.search_memories_hybrid(
                char.account_id,
                query_seed,
                query_embedding=q_vec,
                limit=self.settings.memory_top_k,
                scopes=["shared", "dm"],
            )
            lore_hits = await match_lorebook_entries(
                self.db,
                query_seed,
                embedder=self.embedder,
                scope=trigger.room_id,
                character_id=char.account_id,
                limit=self.settings.lorebook_top_k,
                max_chars=self.settings.lorebook_max_chars,
            )
            active_promises = await self.db.get_active_promises(
                char.account_id,
                target_user_id=target_uid or None,
                limit=5,
            )

            current_time_str = format_current_time_cn(tz_name)
            try:
                raw_reply = await self.llm.generate_proactive_message(
                    character=char,
                    state=state,
                    recent_messages=sanitized_history,
                    trigger_kind=trigger.kind,
                    promise_content=promise_content,
                    promise_due_str=promise_due_str,
                    lore_hits=lore_hits,
                    memories=recalled_memories,
                    active_promises=active_promises,
                    relationship=relationship,
                    active_speaker_name=speaker_name,
                    current_time_str=current_time_str,
                    timezone_name=tz_name,
                )
            except (RuntimeError, httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                logger.error(
                    "proactive LLM generation failed for %s (%s): %s",
                    char.account_id,
                    trigger.kind,
                    exc,
                )
                return False

            active_key = (trigger.room_id, char.account_id)
            self._active_ai_senders.add(active_key)
            try:
                sent_bubbles = await self.actuation.send_humanized_reply(
                    account_id=char.account_id,
                    room_id=trigger.room_id,
                    trigger_event_id="",
                    raw_reply=raw_reply,
                    reply_to_event_id=None,
                    skip_read_receipt=True,
                    max_bubbles=2,
                )
                for sent_event_id, _ in sent_bubbles:
                    self._remember_own_event(sent_event_id)
            finally:
                self._active_ai_senders.discard(active_key)

            if not sent_bubbles:
                return False

            now_ms = int(time.time() * 1000)
            for idx, (sent_event_id, bubble_text) in enumerate(sent_bubbles):
                await self.db.record_message(
                    event_id=sent_event_id,
                    room_id=trigger.room_id,
                    sender_id=char.account_id,
                    sender_name=char.chat_name,
                    sender_type="ai",
                    content=bubble_text,
                    reply_to_id=None,
                    created_at=now_ms + idx,
                )
            await self.db.touch_character_active(char.account_id)
            if promise_id is not None:
                await self.db.mark_promise_status(
                    promise_id,
                    "triggered",
                    triggered_at_ms=now_ms,
                )
            await self.db.record_proactive_log(
                account_id=char.account_id,
                room_id=trigger.room_id,
                target_user_id=target_uid,
                trigger_type=trigger.kind,
                local_date=trigger.local_date,
                memory_id=promise_id,
                sent_event_id=sent_bubbles[0][0],
                created_at=now_ms,
            )
            logger.info(
                "sent proactive %s from %s to room=%s (%d bubble(s))",
                trigger.kind,
                char.account_id,
                trigger.room_id,
                len(sent_bubbles),
            )
            return True

    async def on_room_message(self, event: RoomMessageEvent) -> None:
        # Continuously learn latest human/character display names for @user_id sanitization.
        self.identity_mapper.observe(event.sender.user_id, event.sender.display_name)
        for visible_acc in event.visible_to:
            await self._mark_character_hot(visible_acc)

        is_control = bool(
            self.settings.control_room_id and event.room_id == self.settings.control_room_id
        )
        room = await self.db.ensure_room(
            event.room_id,
            is_direct=event.is_direct,
            is_control_room=is_control,
        )

        # 1. Control Room commands (always responsive, even when paused)
        if is_control:
            if (
                event.sender.user_id == self.admin_account_id
                or event.sender.user_id in self.characters
            ):
                return
            if (
                self.settings.human_id_set
                and event.sender.user_id not in self.settings.human_id_set
            ):
                logger.warning(
                    "ignoring control room message from unauthorized sender=%s",
                    event.sender.user_id,
                )
                return

            res = await self.control_handler.handle(
                event.body,
                self,
                sender_id=event.sender.user_id,
                mentions=event.mentions,
            )
            reply_account = self._pick_control_reply_account(event.visible_to)
            if res.handled and res.reply_text and reply_account:
                await self.ipc.send_command(
                    RoomSendTextCmd(
                        account_id=reply_account,
                        room_id=event.room_id,
                        text=res.reply_text,
                        reply_to=event.event_id,
                    )
                )
            return

        if self.paused:
            logger.debug("ignoring message while paused")
            return

        is_ai_sender = (
            event.sender.user_id in self.characters
            or event.sender.user_id == self.admin_account_id
        )

        # Track room membership for cross-scene L2 fan-out & proactive DM lookup.
        participant_pairs: list[tuple[str, str]] = [
            (event.sender.user_id, "ai" if is_ai_sender else "human")
        ]
        for visible_acc in event.visible_to:
            if visible_acc in self.characters:
                participant_pairs.append((visible_acc, "ai"))
        await self.db.upsert_room_participants(
            event.room_id,
            participant_pairs,
            seen_at_ms=event.timestamp_ms,
        )

        # 2. Suppress Matrix sync echoes of our own AI bubbles arriving via other hot accounts
        if is_ai_sender and (
            self._is_own_event(event.event_id)
            or (event.room_id, event.sender.user_id) in self._active_ai_senders
        ):
            logger.debug(
                "ignoring echoed own AI bubble event=%s sender=%s",
                event.event_id,
                event.sender.user_id,
            )
            return

        sender_display_name = self.identity_mapper.resolve_name(
            event.sender.user_id,
            fallback=event.sender.display_name,
        )
        effective_body = event.body

        # 3. OOC ((...)) director instruction (human senders only)
        if not is_ai_sender:
            ooc = parse_ooc(event.body)
            if ooc.is_ooc:
                existing_ctx = json.loads(room.get("scene_context_json") or "{}")
                patch = build_scene_context_patch(
                    ooc,
                    existing_ctx,
                    now_ms=event.timestamp_ms,
                )
                ooc_event_id = f"{event.event_id}#ooc" if ooc.trailing_text else event.event_id
                await self.db.record_message(
                    event_id=ooc_event_id,
                    room_id=event.room_id,
                    sender_id=event.sender.user_id,
                    sender_name=sender_display_name,
                    sender_type="ooc",
                    content=ooc.instruction or "[clear]",
                    reply_to_id=event.reply_to_event_id,
                    created_at=event.timestamp_ms,
                )
                await self.db.update_scene_context(event.room_id, patch)
                reset_turns = self.turn_guard.on_human_message(event.room_id)
                await self.db.set_consecutive_ai_turns(event.room_id, reset_turns)

                if not ooc.trailing_text:
                    # Option A: silent scene update + subtle clapperboard ack reaction
                    self._room_human_seq[event.room_id] = (
                        self._room_human_seq.get(event.room_id, 0) + 1
                    )
                    ack_acc = next(
                        (acc for acc in event.visible_to if acc in self.characters),
                        None,
                    )
                    if ack_acc:
                        try:
                            await self.ipc.send_command(
                                RoomSendReactionCmd(
                                    account_id=ack_acc,
                                    room_id=event.room_id,
                                    event_id=event.event_id,
                                    emoji="🎬",
                                )
                            )
                        except (RuntimeError, TimeoutError, OSError) as exc:
                            logger.debug("failed to send OOC ack reaction: %s", exc)
                    return

                effective_body = ooc.trailing_text

        # 4. Record normal message & reset turn guard on human input
        sender_type = "ai" if is_ai_sender else "human"
        await self.db.record_message(
            event_id=event.event_id,
            room_id=event.room_id,
            sender_id=event.sender.user_id,
            sender_name=sender_display_name,
            sender_type=sender_type,
            content=effective_body,
            reply_to_id=event.reply_to_event_id,
            created_at=event.timestamp_ms,
        )

        if not is_ai_sender:
            consecutive_turns = self.turn_guard.on_human_message(event.room_id)
            await self.db.set_consecutive_ai_turns(event.room_id, consecutive_turns)
            my_seq = self._room_human_seq.get(event.room_id, 0) + 1
            self._room_human_seq[event.room_id] = my_seq
            if not event.is_direct:
                burst_cands = await self._build_candidates(event.visible_to)
                detected = detect_explicit_mentions(effective_body, event.mentions, burst_cands)
                if detected:
                    buf = self._room_burst_mentions.setdefault(event.room_id, [])
                    for acc in detected:
                        if acc not in buf:
                            buf.append(acc)
        else:
            my_seq = self._room_human_seq.get(event.room_id, 0)
            self.turn_guard.sync_room(event.room_id, int(room["consecutive_ai_turns"]))

        # 5. Wake mentioned cold characters if needed
        for mentioned in event.mentions:
            if mentioned in self.characters and mentioned not in event.visible_to:
                await self.ipc.send_command(PoolWakeCmd(account_id=mentioned))

        # 6. Group burst debounce: coalesce rapid-fire human messages into one arbitration turn
        if not event.is_direct and not is_ai_sender and self.settings.group_debounce_ms > 0:
            await asyncio.sleep(self.settings.group_debounce_ms / 1000.0)
            if self._room_human_seq.get(event.room_id, 0) != my_seq:
                logger.debug(
                    "coalesced superseded burst message event=%s room=%s",
                    event.event_id,
                    event.room_id,
                )
                return

        # 7. Per-room serialized director arbitration + actuation
        async with self._get_room_director_lock(event.room_id):
            if not is_ai_sender and self._room_human_seq.get(event.room_id, 0) != my_seq:
                logger.debug(
                    "skipping stale message event=%s after newer human input in room=%s",
                    event.event_id,
                    event.room_id,
                )
                return

            fresh_room = await self.db.get_room(event.room_id) or room
            consecutive_turns = self.turn_guard.sync_room(
                event.room_id,
                int(fresh_room["consecutive_ai_turns"]),
            )
            guard = self.turn_guard.can_ai_respond(
                is_muted=bool(fresh_room["is_muted"]),
                consecutive_ai_turns=consecutive_turns,
            )
            if not guard.allowed:
                logger.info("turn_guard blocked response in room=%s: %s", event.room_id, guard.reason)
                return

            candidates = await self._build_candidates(
                event.visible_to,
                exclude_account_id=event.sender.user_id,
            )
            buffered_mentions = self._room_burst_mentions.pop(event.room_id, [])
            merged_mentions: list[str] = list(buffered_mentions)
            for m in event.mentions:
                if m not in merged_mentions:
                    merged_mentions.append(m)

            recent_raw = await self.db.get_recent_messages(event.room_id, limit=25)
            recent_non_ooc = [m for m in recent_raw if m.get("sender_type") != "ooc"][-15:]
            sanitized_recent_for_arbiter = self.identity_mapper.sanitize_messages(recent_non_ooc)

            scene_ctx = json.loads(fresh_room.get("scene_context_json") or "{}")
            ooc_directive = self.identity_mapper.sanitize_text(
                str(scene_ctx.get("ooc_directive") or "")
            )
            remaining_turns = self.turn_guard.remaining_turns(consecutive_turns)

            decision = await self.arbiter.arbitrate(
                room_id=event.room_id,
                is_direct=event.is_direct,
                mentions=merged_mentions,
                recent_messages=sanitized_recent_for_arbiter,
                candidates=candidates,
                trigger_event_id=event.event_id,
                trigger_body=effective_body,
                scene_context=ooc_directive,
                remaining_ai_turns=remaining_turns,
                current_time_str=format_current_time_cn(self.settings.timezone),
            )
            logger.info(
                "arbiter room=%s decision=%s primary=%s followup=%s emoji=%s reason=%s",
                event.room_id,
                decision.decision,
                decision.primary_account,
                decision.followup_account,
                decision.reaction_emoji,
                decision.reason,
            )

            if decision.decision == "ignore":
                return

            if decision.decision == "react" and decision.primary_account and decision.reaction_emoji:
                await self.ipc.send_command(
                    RoomSendReactionCmd(
                        account_id=decision.primary_account,
                        room_id=event.room_id,
                        event_id=decision.reply_to_event_id or event.event_id,
                        emoji=decision.reaction_emoji,
                    )
                )
                return

            if decision.decision == "reply" and decision.primary_account:
                primary_char = self.characters.get(decision.primary_account)
                if not primary_char:
                    logger.warning(
                        "primary_account %s not found in loaded characters",
                        decision.primary_account,
                    )
                    return

                present_members = self._collect_present_members(
                    sender_display_name=sender_display_name,
                    visible_to=event.visible_to,
                )
                primary_reply_to = None if event.is_direct else decision.reply_to_event_id

                sent_primary = await self._execute_character_reply(
                    char=primary_char,
                    room=fresh_room,
                    room_id=event.room_id,
                    is_direct=event.is_direct,
                    trigger_event_id=event.event_id,
                    trigger_body=effective_body,
                    reply_to_event_id=primary_reply_to,
                    speaker_id=event.sender.user_id,
                    speaker_name=sender_display_name,
                    present_members=present_members,
                    is_followup=False,
                    min_timestamp_ms=event.timestamp_ms,
                )
                if not sent_primary:
                    return

                consecutive_turns = self.turn_guard.on_ai_turn(event.room_id, consecutive_turns)
                await self.db.set_consecutive_ai_turns(event.room_id, consecutive_turns)

                # Stage 2: Post-primary followup arbitration based on primary's actual speech
                # (or explicit dual @mention shortcut) under hard TurnGuard limit
                can_followup = (
                    not event.is_direct
                    and not self.paused
                    and self.turn_guard.can_ai_respond(
                        is_muted=bool(fresh_room["is_muted"]),
                        consecutive_ai_turns=consecutive_turns,
                    ).allowed
                    and self._room_human_seq.get(event.room_id, 0) == my_seq
                )
                if not can_followup:
                    return

                primary_last_event_id = sent_primary[-1][0]
                followup_id: str | None = None
                followup_reply_to: str | None = primary_last_event_id

                if (
                    decision.followup_account
                    and decision.followup_account != primary_char.account_id
                    and decision.followup_account in self.characters
                ):
                    if self.settings.group_followup_gap_s > 0:
                        await asyncio.sleep(self.settings.group_followup_gap_s)
                    if self.paused or self._room_human_seq.get(event.room_id, 0) != my_seq:
                        logger.debug(
                            "cancelled explicit followup %s due to human interruption or pause in room=%s",
                            decision.followup_account,
                            event.room_id,
                        )
                        return
                    followup_id = decision.followup_account
                else:
                    remaining_candidates = [
                        c for c in candidates if c.account_id != primary_char.account_id
                    ]
                    if not remaining_candidates:
                        return

                    post_raw = await self.db.get_recent_messages(event.room_id, limit=25)
                    post_non_ooc = [m for m in post_raw if m.get("sender_type") != "ooc"][-15:]
                    sanitized_post = self.identity_mapper.sanitize_messages(post_non_ooc)

                    followup_decision = await self.arbiter.arbitrate_followup(
                        room_id=event.room_id,
                        primary_speaker_name=primary_char.chat_name,
                        recent_messages=sanitized_post,
                        candidates=remaining_candidates,
                        default_target_event_id=primary_last_event_id,
                        scene_context=ooc_directive,
                        current_time_str=format_current_time_cn(self.settings.timezone),
                    )
                    logger.info(
                        "arbiter_followup room=%s after=%s decision=%s target=%s emoji=%s reason=%s",
                        event.room_id,
                        primary_char.account_id,
                        followup_decision.decision,
                        followup_decision.primary_account,
                        followup_decision.reaction_emoji,
                        followup_decision.reason,
                    )

                    if self.paused or self._room_human_seq.get(event.room_id, 0) != my_seq:
                        logger.debug(
                            "cancelled stage-2 followup in room=%s due to human interruption or pause",
                            event.room_id,
                        )
                        return

                    if followup_decision.decision == "ignore":
                        return

                    if (
                        followup_decision.decision == "react"
                        and followup_decision.primary_account
                        and followup_decision.reaction_emoji
                    ):
                        await self.ipc.send_command(
                            RoomSendReactionCmd(
                                account_id=followup_decision.primary_account,
                                room_id=event.room_id,
                                event_id=followup_decision.reply_to_event_id or primary_last_event_id,
                                emoji=followup_decision.reaction_emoji,
                            )
                        )
                        return

                    if (
                        followup_decision.decision == "reply"
                        and followup_decision.primary_account
                        and followup_decision.primary_account != primary_char.account_id
                        and followup_decision.primary_account in self.characters
                    ):
                        followup_id = followup_decision.primary_account
                        followup_reply_to = (
                            followup_decision.reply_to_event_id or primary_last_event_id
                        )

                if followup_id:
                    followup_char = self.characters[followup_id]
                    primary_full_text = " ".join(text for _, text in sent_primary)
                    sent_followup = await self._execute_character_reply(
                        char=followup_char,
                        room=fresh_room,
                        room_id=event.room_id,
                        is_direct=False,
                        trigger_event_id=followup_reply_to or primary_last_event_id,
                        trigger_body=f"{effective_body}\n{primary_full_text}",
                        reply_to_event_id=followup_reply_to,
                        speaker_id=event.sender.user_id,
                        speaker_name=sender_display_name,
                        present_members=present_members,
                        is_followup=True,
                        min_timestamp_ms=event.timestamp_ms + len(sent_primary) + 1,
                    )
                    if sent_followup:
                        consecutive_turns = self.turn_guard.on_ai_turn(
                            event.room_id,
                            consecutive_turns,
                        )
                        await self.db.set_consecutive_ai_turns(event.room_id, consecutive_turns)


async def run_async() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    engine = AimeeEngine(settings)
    await engine.startup()
    try:
        await asyncio.gather(
            engine.ipc.run_forever(),
            engine.wake_gate.run_forever(),
        )
    finally:
        await engine.shutdown()


def cli() -> None:
    try:
        asyncio.run(run_async())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    cli()
