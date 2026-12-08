from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from aimee.ipc_client import GatewayIpcClient
from aimee.life_loop.schedule import (
    PresenceStatus,
    get_local_date_str,
    normalize_presence,
    resolve_active_slot,
    should_refresh_state_for_slot,
)
from aimee.memory.db import Database
from aimee.memory.summarizer import IdleSummarizer
from aimee.persona.loader import LoadedCharacter
from aimee.protocol import AccountPresenceCmd

logger = logging.getLogger(__name__)

_PRESENCE_REFRESH_MS = 15 * 60 * 1000
_STALE_PROMISE_MS = 24 * 3600 * 1000
_MAX_IDLE_DM_AGE_MS = 14 * 24 * 3600 * 1000


@dataclass(slots=True)
class ProactiveTrigger:
    kind: Literal["promise_due", "idle_bubble"]
    account_id: str
    room_id: str
    target_user_id: str
    local_date: str
    memory: dict[str, Any] | None = None
    slot_name: str = ""


class WakeGateLoop:
    """Zero-cost schedule gate, presence sync, and low-frequency proactive bubbling."""

    def __init__(
        self,
        characters: dict[str, LoadedCharacter],
        summarizer: IdleSummarizer,
        interval_seconds: float = 60.0,
        *,
        db: Database | None = None,
        ipc: GatewayIpcClient | None = None,
        on_proactive_trigger: Callable[[ProactiveTrigger], Awaitable[bool]] | None = None,
        is_paused: Callable[[], bool] | None = None,
        wake_gate_min_minutes: int = 15,
        wake_gate_max_minutes: int = 30,
        daily_proactive_limit: int = 3,
        proactive_min_idle_minutes: int = 60,
        schedule_protect_minutes: int = 30,
        default_timezone: str = "Asia/Shanghai",
        usage_retention_days: int = 0,
        rng: random.Random | None = None,
    ) -> None:
        self.characters = characters
        self.summarizer = summarizer
        self.interval_seconds = max(1.0, float(interval_seconds))
        self.db = db if db is not None else summarizer.db
        self.ipc = ipc
        self.on_proactive_trigger = on_proactive_trigger
        self._is_paused = is_paused
        self.wake_gate_min_minutes = max(1, int(wake_gate_min_minutes))
        self.wake_gate_max_minutes = max(self.wake_gate_min_minutes, int(wake_gate_max_minutes))
        self.daily_proactive_limit = max(0, int(daily_proactive_limit))
        self.proactive_min_idle_minutes = max(1, int(proactive_min_idle_minutes))
        self.schedule_protect_ms = max(0, int(schedule_protect_minutes)) * 60 * 1000
        self.default_timezone = default_timezone
        self.usage_retention_days = max(0, int(usage_retention_days))
        self._last_usage_prune_date: str = ""
        self._rng = rng if rng is not None else random.Random()
        self._stop = asyncio.Event()
        self._last_presence_sent: dict[str, tuple[PresenceStatus, int]] = {}
        self._next_bubble_check_ms: int = 0

    def stop(self) -> None:
        self._stop.set()

    def _effective_daily_limit(self, char: LoadedCharacter) -> int:
        if char.schedule is not None and char.schedule.daily_proactive_limit is not None:
            return max(0, int(char.schedule.daily_proactive_limit))
        return self.daily_proactive_limit

    def _char_timezone(self, char: LoadedCharacter) -> str:
        if char.schedule is not None and char.schedule.timezone.strip():
            return char.schedule.timezone.strip()
        return self.default_timezone

    def _schedule_next_bubble_check(self, now_ms: int) -> None:
        delta_minutes = self._rng.randint(self.wake_gate_min_minutes, self.wake_gate_max_minutes)
        self._next_bubble_check_ms = now_ms + delta_minutes * 60 * 1000

    async def sync_schedules_and_presence_once(
        self,
        now: datetime | None = None,
        *,
        force_presence: bool = False,
    ) -> dict[str, PresenceStatus]:
        """Synchronizes Matrix presence and refreshes schedule location/activity on slot changes."""
        now_dt = now if now is not None else datetime.now(UTC)
        now_ms = int(now_dt.timestamp() * 1000)
        synced: dict[str, PresenceStatus] = {}

        for account_id, char in list(self.characters.items()):
            if char.schedule is None:
                continue
            slot = resolve_active_slot(char.schedule, now_dt)
            if slot is None:
                continue

            if self.db is not None:
                state = await self.db.get_character_state(account_id)
                if should_refresh_state_for_slot(state, slot, now_ms, self.schedule_protect_ms):
                    await self.db.update_character_state(
                        account_id,
                        location=slot.location or None,
                        activity=slot.activity or None,
                        energy=slot.energy,
                        extra_patch={"last_schedule_slot": slot.name},
                    )
                    logger.info(
                        "schedule slot transition account=%s slot=%s location=%s activity=%s energy=%d",
                        account_id,
                        slot.name,
                        slot.location,
                        slot.activity,
                        slot.energy,
                    )

            desired = normalize_presence(slot.presence)
            prev = self._last_presence_sent.get(account_id)
            should_send = (
                force_presence
                or prev is None
                or prev[0] != desired
                or (now_ms - prev[1]) >= _PRESENCE_REFRESH_MS
            )
            if should_send and self.ipc is not None and getattr(self.ipc, "is_connected", True):
                try:
                    await self.ipc.send_command(
                        AccountPresenceCmd(account_id=account_id, status=desired)
                    )
                    self._last_presence_sent[account_id] = (desired, now_ms)
                    synced[account_id] = desired
                except (RuntimeError, TimeoutError, OSError) as exc:
                    logger.warning("presence sync failed for %s -> %s: %s", account_id, desired, exc)
            elif should_send and self.ipc is None:
                # Allow pure unit tests without IPC to record evaluated presence.
                self._last_presence_sent[account_id] = (desired, now_ms)
                synced[account_id] = desired

        return synced

    async def evaluate_due_promises(
        self,
        now: datetime | None = None,
    ) -> list[ProactiveTrigger]:
        """Pure-code SQL check for active promises whose `due_at` has arrived."""
        if self.db is None:
            return []
        now_dt = now if now is not None else datetime.now(UTC)
        now_ms = int(now_dt.timestamp() * 1000)

        due_rows = await self.db.get_due_promises(now_ms, limit=20)
        triggers: list[ProactiveTrigger] = []
        claimed_accounts: set[str] = set()

        for row in due_rows:
            mem_id = int(row["id"])
            due_at = int(row["due_at"])
            account_id = str(row["account_id"])

            if now_ms - due_at > _STALE_PROMISE_MS:
                await self.db.mark_promise_status(mem_id, "expired")
                logger.info("marked stale promise #%d (%s) as expired", mem_id, account_id)
                continue

            char = self.characters.get(account_id)
            if char is None or account_id in claimed_accounts:
                continue

            local_date = get_local_date_str(self._char_timezone(char), now_dt)
            daily_limit = self._effective_daily_limit(char)
            if daily_limit > 0:
                sent_today = await self.db.count_proactive_today(account_id, local_date)
                if sent_today >= daily_limit:
                    logger.debug(
                        "skipping due promise #%d for %s (daily limit %d reached)",
                        mem_id,
                        account_id,
                        daily_limit,
                    )
                    continue
            else:
                continue

            target_user_id = str(row.get("target_user_id") or "")
            room_id = await self.db.find_direct_room(account_id, target_user_id or None)
            if not room_id:
                room_id = str(row.get("source_room_id") or "")
            if not room_id:
                continue

            room_info = await self.db.get_room(room_id)
            if room_info is not None and int(room_info.get("is_muted") or 0) == 1:
                continue

            claimed_accounts.add(account_id)
            triggers.append(
                ProactiveTrigger(
                    kind="promise_due",
                    account_id=account_id,
                    room_id=room_id,
                    target_user_id=target_user_id,
                    local_date=local_date,
                    memory=row,
                )
            )

        return triggers

    async def evaluate_idle_bubbles(
        self,
        now: datetime | None = None,
    ) -> list[ProactiveTrigger]:
        """Pure-code zero-cost gate for casual proactive DM bubbling (runs every 15-30m)."""
        if self.db is None:
            return []
        now_dt = now if now is not None else datetime.now(UTC)
        now_ms = int(now_dt.timestamp() * 1000)
        min_idle_ms = self.proactive_min_idle_minutes * 60 * 1000

        account_ids = list(self.characters.keys())
        self._rng.shuffle(account_ids)

        for account_id in account_ids:
            char = self.characters[account_id]
            schedule = char.schedule
            if schedule is None:
                continue

            # Rule 1: active slot must allow proactive bubbling & character must be online
            slot = resolve_active_slot(schedule, now_dt)
            if slot is None or not slot.proactive_allowed:
                continue
            if normalize_presence(slot.presence) != "online":
                continue

            # Rule 2: daily proactive cap
            local_date = get_local_date_str(self._char_timezone(char), now_dt)
            daily_limit = self._effective_daily_limit(char)
            if daily_limit <= 0:
                continue
            sent_today = await self.db.count_proactive_today(account_id, local_date)
            if sent_today >= daily_limit:
                continue

            # Rule 3: per-character bubble cooldown
            cooldown_ms = max(1, int(schedule.bubble_cooldown_minutes)) * 60 * 1000
            last_proactive_at = await self.db.get_last_proactive_at(account_id)
            if last_proactive_at > 0 and (now_ms - last_proactive_at) < cooldown_ms:
                continue

            # Rule 4: find an idle, unmuted DM room with the human
            dm_rooms = await self.db.list_character_direct_rooms(account_id)
            chosen_room: dict[str, Any] | None = None
            for dm in dm_rooms:
                if int(dm.get("is_muted") or 0) == 1:
                    continue
                last_msg_at = int(dm.get("last_message_at") or 0)
                if last_msg_at <= 0:
                    continue
                gap_ms = now_ms - last_msg_at
                if min_idle_ms <= gap_ms <= _MAX_IDLE_DM_AGE_MS:
                    chosen_room = dm
                    break
            if chosen_room is None:
                continue

            # Rule 5: low-frequency probability roll
            prob = max(0.0, min(1.0, float(schedule.proactive_probability)))
            if prob <= 0.0 or self._rng.random() >= prob:
                continue

            return [
                ProactiveTrigger(
                    kind="idle_bubble",
                    account_id=account_id,
                    room_id=str(chosen_room["room_id"]),
                    target_user_id=str(chosen_room.get("target_user_id") or ""),
                    local_date=local_date,
                    memory=None,
                    slot_name=slot.name,
                )
            ]

        return []

    async def run_once(
        self,
        now: datetime | None = None,
        *,
        force_bubble_check: bool = False,
    ) -> int:
        if self._is_paused is not None and self._is_paused():
            return 0

        now_dt = now if now is not None else datetime.now(UTC)
        now_ms = int(now_dt.timestamp() * 1000)

        if self.usage_retention_days > 0 and self.db is not None:
            today_str = get_local_date_str(self.default_timezone, now_dt)
            if today_str != self._last_usage_prune_date:
                self._last_usage_prune_date = today_str
                cutoff_ms = now_ms - self.usage_retention_days * 86_400_000
                if hasattr(self.db, "prune_llm_usage_before"):
                    # Best-effort retention pruning: never let it break the wake-gate tick.
                    try:
                        deleted = await self.db.prune_llm_usage_before(cutoff_ms)
                        if deleted > 0:
                            logger.info(
                                "pruned %d llm usage rows older than %d days (cutoff_ms=%d)",
                                deleted,
                                self.usage_retention_days,
                                cutoff_ms,
                            )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("failed to prune llm usage rows: %s", exc)

        await self.summarizer.scan_and_summarize_once(now_ms=now_ms)
        await self.sync_schedules_and_presence_once(now=now_dt)

        triggers = await self.evaluate_due_promises(now=now_dt)
        claimed_accounts = {t.account_id for t in triggers}

        if self._next_bubble_check_ms == 0:
            self._schedule_next_bubble_check(now_ms)

        if force_bubble_check or now_ms >= self._next_bubble_check_ms:
            self._schedule_next_bubble_check(now_ms)
            idle_triggers = await self.evaluate_idle_bubbles(now=now_dt)
            for item in idle_triggers:
                if item.account_id not in claimed_accounts:
                    triggers.append(item)
                    claimed_accounts.add(item.account_id)

        fired = 0
        if self.on_proactive_trigger is not None:
            for trigger in triggers:
                try:
                    ok = await self.on_proactive_trigger(trigger)
                    if ok:
                        fired += 1
                except Exception:
                    logger.exception(
                        "proactive trigger failed (kind=%s account=%s room=%s)",
                        trigger.kind,
                        trigger.account_id,
                        trigger.room_id,
                    )
        return fired

    async def run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("error in WakeGateLoop tick")

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                continue
