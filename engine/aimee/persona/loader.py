from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ScheduleSlot(BaseModel):
    name: str
    start: str
    end: str
    presence: str = "online"
    location: str = ""
    activity: str = ""
    energy: int = 80
    proactive_allowed: bool = False


class CharacterSchedule(BaseModel):
    account_id: str
    timezone: str = "Asia/Shanghai"
    pool_policy: str = "auto"
    bubble_cooldown_minutes: int = 180
    proactive_probability: float = 0.1
    slots: list[ScheduleSlot] = Field(default_factory=list)


class LoadedCharacter(BaseModel):
    slug: str
    account_id: str
    display_name: str
    card_path: Path
    avatar_path: Path | None = None
    pool_policy: str = "auto"
    description: str = ""
    personality: str = ""
    scenario: str = ""
    first_mes: str = ""
    mes_example: str = ""
    system_prompt: str = ""
    tags: list[str] = Field(default_factory=list)
    default_mood: str = "平静"
    default_location: str = "房间"
    default_activity: str = "发呆"
    schedule: CharacterSchedule | None = None


class LorebookItem(BaseModel):
    world_scope: str = "global"
    title: str
    trigger_keys: list[str] = Field(default_factory=list)
    content: str
    priority: int = 10
    enabled: bool = True


class PersonaLoader:
    """Hot-reloads SillyTavern V2/V3 character cards, schedules, and world lorebook."""

    def __init__(self, characters_dir: Path, server_name: str = "matrix.example.com") -> None:
        self.characters_dir = characters_dir
        self.server_name = server_name.strip() or "matrix.example.com"

    def _normalize_account_id(self, raw_id: str) -> str:
        resolved = raw_id.replace("{server_name}", self.server_name).strip()
        if not resolved.startswith("@"):
            resolved = f"@{resolved}"
        if ":" not in resolved:
            resolved = f"{resolved}:{self.server_name}"
        return resolved

    def load_all_characters(self) -> dict[str, LoadedCharacter]:
        result: dict[str, LoadedCharacter] = {}
        if not self.characters_dir.exists():
            logger.warning("characters_dir does not exist: %s", self.characters_dir)
            return result

        for subdir in sorted(self.characters_dir.iterdir()):
            if not subdir.is_dir() or subdir.name == "world":
                continue
            card_path = subdir / "card.json"
            if not card_path.exists():
                continue

            char = self._load_character_dir(subdir, card_path)
            result[char.account_id] = char
        return result

    def _load_character_dir(self, subdir: Path, card_path: Path) -> LoadedCharacter:
        raw: dict[str, Any] = json.loads(card_path.read_text(encoding="utf-8"))
        data = raw.get("data", raw)
        aimee_ext = data.get("extensions", {}).get("aimee", {})

        schedule: CharacterSchedule | None = None
        schedule_path = subdir / "schedule.yaml"
        if schedule_path.exists():
            sched_raw = yaml.safe_load(schedule_path.read_text(encoding="utf-8")) or {}
            schedule = CharacterSchedule.model_validate(sched_raw)

        raw_account_id = (
            aimee_ext.get("account_id")
            or (schedule.account_id if schedule else None)
            or f"@{subdir.name}"
        )
        account_id = self._normalize_account_id(str(raw_account_id))
        if schedule is not None:
            schedule.account_id = account_id
        pool_policy = aimee_ext.get("pool_policy") or (
            schedule.pool_policy if schedule else "auto"
        )

        avatar_path: Path | None = None
        for candidate in ("avatar.png", "avatar.jpg", "avatar.webp"):
            p = subdir / candidate
            if p.exists():
                avatar_path = p
                break

        return LoadedCharacter(
            slug=subdir.name,
            account_id=account_id,
            display_name=data.get("name", subdir.name),
            card_path=card_path,
            avatar_path=avatar_path,
            pool_policy=pool_policy,
            description=data.get("description", ""),
            personality=data.get("personality", ""),
            scenario=data.get("scenario", ""),
            first_mes=data.get("first_mes", ""),
            mes_example=data.get("mes_example", ""),
            system_prompt=data.get("system_prompt", ""),
            tags=list(data.get("tags", [])),
            default_mood=aimee_ext.get("default_mood", "平静"),
            default_location=aimee_ext.get("default_location", "家里"),
            default_activity=aimee_ext.get("default_activity", "休息"),
            schedule=schedule,
        )

    def load_world_lorebook(self) -> list[LorebookItem]:
        lore_path = self.characters_dir / "world" / "lorebook.yaml"
        if not lore_path.exists():
            return []
        raw = yaml.safe_load(lore_path.read_text(encoding="utf-8")) or {}
        entries = raw.get("entries", [])
        return [LorebookItem.model_validate(item) for item in entries]
