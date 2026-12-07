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
from aimee.life_loop.wake_gate import WakeGateLoop
from aimee.llm.client import OpenAICompatibleLLMClient, format_current_time_cn
from aimee.logging_setup import configure_logging
from aimee.memory.db import Database
from aimee.memory.lorebook import match_lorebook_entries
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
        self.arbiter = DirectorArbiter(
            llm=self.llm,
            arbiter_model=settings.effective_arbiter_model,
            max_tokens=settings.arbiter_max_tokens,
        )
        self.state_machine = PersonaStateMachine(
            db=self.db,
            llm=self.llm,
            state_model=settings.effective_state_model,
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
        self.summarizer = IdleSummarizer(self.db)
        self.wake_gate = WakeGateLoop(self.characters, self.summarizer)

    async def startup(self) -> None:
        await self.db.connect()
        known_names = await self.db.get_known_sender_names()
        self.identity_mapper.seed_observed(known_names)
        await self.reload_personas()

    async def shutdown(self) -> None:
        self.wake_gate.stop()
        self.ipc.stop()
        await self.state_machine.shutdown()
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

        lines = [
            f"【角色面板】{char.chat_name} ({char.account_id})",
            f"卡片：{char.card_path.name} ({char.spec} v{char.spec_version}) | 策略：{char.pool_policy} | 池状态：{db_char['pool_state'] if db_char else 'unknown'}",
            f"引擎：{'已暂停' if self.paused else '运行中'} | 累计回复气泡：{ai_msg_count}",
        ]
        if state:
            lines.append(
                f"【当前状态】心情：{state['mood']} | 地点：{state['location']} | "
                f"活动：{state['activity']} | 精力：{state['energy']}/100"
            )
            lines.append(f"状态更新时间：{_format_ts(int(state['updated_at']))}")
        else:
            lines.append("【当前状态】暂无记录")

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
        lore_hits = await match_lorebook_entries(
            self.db,
            sanitized_trigger_body,
            scope=room_id,
            character_id=char.account_id,
        )
        logger.debug("matched %d lorebook entries for reply (%s)", len(lore_hits), char.account_id)

        state = await self.db.get_character_state(char.account_id)
        relationship = await self.db.get_relationship(char.account_id, speaker_id)
        raw_history = await self.db.get_recent_messages(
            room_id,
            limit=self.settings.l1_history_limit,
        )
        sanitized_history = self.identity_mapper.sanitize_messages(raw_history)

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
                ooc_directive=ooc_directive,
                relationship=relationship,
                active_speaker_name=speaker_name,
                max_turns=self.settings.l1_max_turns,
                is_direct=is_direct,
                present_members=None if is_direct else present_members,
                is_followup=is_followup,
                current_time_str=current_time_str,
                focus_quote=focus_quote,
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
