from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Literal

from aimee.memory.summarizer import get_zoneinfo
from aimee.persona.loader import CharacterSchedule, ScheduleSlot

PresenceStatus = Literal["online", "unavailable", "offline"]


def _parse_hhmm(value: str) -> int:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid HH:MM schedule time: {value!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if hour == 24 and minute == 0:
        return 24 * 60
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"out-of-range HH:MM schedule time: {value!r}")
    return hour * 60 + minute


def normalize_presence(raw: str | None) -> PresenceStatus:
    val = (raw or "").strip().lower()
    if val == "unavailable":
        return "unavailable"
    if val == "offline":
        return "offline"
    return "online"


def resolve_active_slot(
    schedule: CharacterSchedule | None,
    now: datetime | None = None,
) -> ScheduleSlot | None:
    """Resolves the active schedule slot for `now`, handling midnight wrap-around (e.g. 19:00-02:30)."""
    if schedule is None or not schedule.slots:
        return None
    tz = get_zoneinfo(schedule.timezone)
    if now is None:
        local_dt = datetime.now(tz)
    elif now.tzinfo is None:
        local_dt = now.replace(tzinfo=UTC).astimezone(tz)
    else:
        local_dt = now.astimezone(tz)

    cur_min = local_dt.hour * 60 + local_dt.minute
    for slot in schedule.slots:
        try:
            start_min = _parse_hhmm(slot.start)
            end_min = _parse_hhmm(slot.end)
        except ValueError:
            continue

        if start_min == end_min:
            return slot
        if start_min < end_min:
            if start_min <= cur_min < end_min:
                return slot
        else:
            # Overnight slot wrapping past midnight (e.g. 19:00 -> 02:30)
            if cur_min >= start_min or cur_min < end_min:
                return slot
    return None


def get_local_date_str(
    timezone_name: str,
    now: datetime | None = None,
) -> str:
    tz = get_zoneinfo(timezone_name)
    if now is None:
        local_dt = datetime.now(tz)
    elif now.tzinfo is None:
        local_dt = now.replace(tzinfo=UTC).astimezone(tz)
    else:
        local_dt = now.astimezone(tz)
    return local_dt.strftime("%Y-%m-%d")


def should_refresh_state_for_slot(
    state: dict[str, Any] | None,
    slot: ScheduleSlot,
    now_ms: int,
    protect_ms: int,
) -> bool:
    """Returns True when a slot transition should update character location/activity/energy.

    Protects recent active RP or manual `/state` edits within `protect_ms`.
    """
    if state is None:
        return False

    extra: dict[str, Any] = {}
    raw_extra = state.get("extra_json")
    if isinstance(raw_extra, str) and raw_extra.strip():
        try:
            parsed = json.loads(raw_extra)
            if isinstance(parsed, dict):
                extra = parsed
        except json.JSONDecodeError:
            extra = {}

    if extra.get("last_schedule_slot") == slot.name:
        return False

    updated_at = int(state.get("updated_at") or 0)
    return not (protect_ms > 0 and updated_at > 0 and (now_ms - updated_at) < protect_ms)
