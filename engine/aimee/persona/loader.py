from __future__ import annotations

import base64
import json
import logging
import re
import struct
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHAR_MACRO_RE = re.compile(r"\{\{\s*char\s*\}\}|<BOT>", re.IGNORECASE)
_USER_MACRO_RE = re.compile(r"\{\{\s*user\s*\}\}|<USER>", re.IGNORECASE)


def expand_card_macros(text: str, *, char_name: str, user_name: str = "对方") -> str:
    """Replaces SillyTavern `{{char}}`/`{{user}}` (and `<BOT>`/`<USER>`) macros."""
    if not text:
        return ""
    resolved = _CHAR_MACRO_RE.sub(char_name, text)
    return _USER_MACRO_RE.sub(user_name, resolved)


def extract_png_card_payload(png_path: Path) -> dict[str, Any]:
    """Extracts SillyTavern V3 (`ccv3`) or V2 (`chara`) base64 JSON payload from a PNG file."""
    raw = png_path.read_bytes()
    if not raw.startswith(_PNG_SIGNATURE):
        raise ValueError(f"{png_path} is not a valid PNG file")

    pos = len(_PNG_SIGNATURE)
    chunks: dict[str, str] = {}
    while pos + 8 <= len(raw):
        length, chunk_type = struct.unpack(">I4s", raw[pos : pos + 8])
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(raw):
            break
        chunk_data = raw[data_start:data_end]
        pos = data_end + 4

        if chunk_type == b"tEXt" and b"\x00" in chunk_data:
            key_bytes, val_bytes = chunk_data.split(b"\x00", 1)
            key = key_bytes.decode("latin-1", errors="ignore").strip().lower()
            if key in {"ccv3", "chara"}:
                chunks[key] = val_bytes.decode("latin-1", errors="ignore").strip()
        elif chunk_type == b"iTXt":
            parts = chunk_data.split(b"\x00", 5)
            if len(parts) >= 6:
                key = parts[0].decode("latin-1", errors="ignore").strip().lower()
                compression_flag = parts[1][:1]
                if key in {"ccv3", "chara"} and compression_flag in {b"", b"\x00"}:
                    chunks[key] = parts[5].decode("utf-8", errors="ignore").strip()
        elif chunk_type == b"IEND":
            break

    encoded = chunks.get("ccv3") or chunks.get("chara")
    if not encoded:
        raise ValueError(f"{png_path} does not contain a ccv3 or chara PNG metadata chunk")

    decoded = base64.b64decode(encoded).decode("utf-8")
    payload = json.loads(decoded)
    if not isinstance(payload, dict):
        raise TypeError(f"{png_path} card metadata did not decode to a JSON object")
    return payload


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
    daily_proactive_limit: int | None = None
    slots: list[ScheduleSlot] = Field(default_factory=list)


class LorebookItem(BaseModel):
    world_scope: str = "global"
    title: str
    trigger_keys: list[str] = Field(default_factory=list)
    content: str
    priority: int = 10
    enabled: bool = True
    constant: bool = False


class LoadedCharacter(BaseModel):
    slug: str
    account_id: str
    display_name: str
    card_path: Path
    avatar_path: Path | None = None
    spec: str = "chara_card_v2"
    spec_version: str = "2.0"
    nickname: str = ""
    pool_policy: str = "auto"
    description: str = ""
    personality: str = ""
    scenario: str = ""
    first_mes: str = ""
    mes_example: str = ""
    system_prompt: str = ""
    post_history_instructions: str = ""
    creator_notes: str = ""
    alternate_greetings: list[str] = Field(default_factory=list)
    group_only_greetings: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    default_mood: str = "平静"
    default_location: str = "房间"
    default_activity: str = "发呆"
    default_energy: int = 80
    character_book_entries: list[LorebookItem] = Field(default_factory=list)
    schedule: CharacterSchedule | None = None

    @property
    def chat_name(self) -> str:
        """Preferred in-dialogue name (V3 nickname if set, otherwise display_name)."""
        return self.nickname.strip() or self.display_name


def _parse_character_book(book: Any, *, scope: str) -> list[LorebookItem]:
    if not isinstance(book, dict):
        return []
    raw_entries = book.get("entries")
    if isinstance(raw_entries, dict):
        entries_iter = list(raw_entries.values())
    elif isinstance(raw_entries, list):
        entries_iter = raw_entries
    else:
        return []

    parsed: list[LorebookItem] = []
    for idx, entry in enumerate(entries_iter):
        if not isinstance(entry, dict):
            continue
        content = str(entry.get("content") or "").strip()
        if not content:
            continue

        raw_keys = entry.get("keys")
        keys: list[str] = []
        if isinstance(raw_keys, list):
            keys = [str(k).strip() for k in raw_keys if str(k).strip()]
        elif isinstance(raw_keys, str):
            keys = [k.strip() for k in raw_keys.split(",") if k.strip()]

        constant = bool(entry.get("constant", False))
        if not keys and not constant:
            continue

        title = (
            str(entry.get("name") or "").strip()
            or str(entry.get("comment") or "").strip()
            or f"entry-{idx + 1}"
        )
        priority_val = entry.get("priority")
        if priority_val is None:
            priority_val = entry.get("insertion_order", 10)
        try:
            priority = int(priority_val)
        except (TypeError, ValueError):
            priority = 10

        enabled = bool(entry.get("enabled", True))
        parsed.append(
            LorebookItem(
                world_scope=scope,
                title=title,
                trigger_keys=keys,
                content=content,
                priority=priority,
                enabled=enabled,
                constant=constant,
            )
        )
    return parsed


class PersonaLoader:
    """Hot-reloads SillyTavern V2/V3 character cards (JSON or PNG), schedules, and lorebooks."""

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

    def load_all_characters_with_errors(self) -> tuple[dict[str, LoadedCharacter], list[str]]:
        result: dict[str, LoadedCharacter] = {}
        errors: list[str] = []
        if not self.characters_dir.exists():
            logger.warning("characters_dir does not exist: %s", self.characters_dir)
            return result, errors

        for subdir in sorted(self.characters_dir.iterdir()):
            if not subdir.is_dir() or subdir.name == "world":
                continue

            card_path = subdir / "card.json"
            if not card_path.exists():
                png_card = subdir / "card.png"
                if png_card.exists():
                    card_path = png_card
                else:
                    continue

            try:
                char = self._load_character_dir(subdir, card_path)
                result[char.account_id] = char
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
                msg = f"{subdir.name}: {exc}"
                logger.error("failed to load character %s: %s", subdir.name, exc)
                errors.append(msg)

        return result, errors

    def load_all_characters(self) -> dict[str, LoadedCharacter]:
        loaded, _ = self.load_all_characters_with_errors()
        return loaded

    def _load_character_dir(self, subdir: Path, card_path: Path) -> LoadedCharacter:
        if card_path.suffix.lower() == ".png":
            raw = extract_png_card_payload(card_path)
        else:
            raw = json.loads(card_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError(f"{card_path} must contain a JSON object")

        spec = str(raw.get("spec") or ("chara_card_v2" if "data" in raw else "chara_card_v1"))
        spec_version = str(raw.get("spec_version") or ("3.0" if spec == "chara_card_v3" else "2.0"))
        data = raw.get("data") if isinstance(raw.get("data"), dict) else raw

        extensions = data.get("extensions") if isinstance(data.get("extensions"), dict) else {}
        aimee_ext = extensions.get("aimee") if isinstance(extensions.get("aimee"), dict) else {}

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
        pool_policy = str(
            aimee_ext.get("pool_policy") or (schedule.pool_policy if schedule else "auto")
        )

        avatar_path: Path | None = None
        for candidate in ("avatar.png", "avatar.jpg", "avatar.webp"):
            p = subdir / candidate
            if p.exists():
                avatar_path = p
                break
        if avatar_path is None and card_path.suffix.lower() == ".png":
            avatar_path = card_path

        aliases_raw = aimee_ext.get("aliases", [])
        aliases = (
            [str(a).strip() for a in aliases_raw if str(a).strip()]
            if isinstance(aliases_raw, list)
            else []
        )

        try:
            default_energy = max(0, min(100, int(aimee_ext.get("default_energy", 80))))
        except (TypeError, ValueError):
            default_energy = 80

        alt_greetings_raw = data.get("alternate_greetings", [])
        alt_greetings = (
            [str(g) for g in alt_greetings_raw if isinstance(g, str) and g.strip()]
            if isinstance(alt_greetings_raw, list)
            else []
        )
        group_greetings_raw = data.get("group_only_greetings", [])
        group_greetings = (
            [str(g) for g in group_greetings_raw if isinstance(g, str) and g.strip()]
            if isinstance(group_greetings_raw, list)
            else []
        )
        tags_raw = data.get("tags", [])
        tags = (
            [str(t).strip() for t in tags_raw if str(t).strip()]
            if isinstance(tags_raw, list)
            else []
        )

        char_book_entries = _parse_character_book(
            data.get("character_book"),
            scope=f"character:{account_id}",
        )

        return LoadedCharacter(
            slug=subdir.name,
            account_id=account_id,
            display_name=str(data.get("name") or subdir.name),
            card_path=card_path,
            avatar_path=avatar_path,
            spec=spec,
            spec_version=spec_version,
            nickname=str(data.get("nickname") or ""),
            pool_policy=pool_policy,
            description=str(data.get("description") or ""),
            personality=str(data.get("personality") or ""),
            scenario=str(data.get("scenario") or ""),
            first_mes=str(data.get("first_mes") or ""),
            mes_example=str(data.get("mes_example") or ""),
            system_prompt=str(data.get("system_prompt") or ""),
            post_history_instructions=str(data.get("post_history_instructions") or ""),
            creator_notes=str(data.get("creator_notes") or ""),
            alternate_greetings=alt_greetings,
            group_only_greetings=group_greetings,
            tags=tags,
            aliases=aliases,
            default_mood=str(aimee_ext.get("default_mood") or "平静"),
            default_location=str(aimee_ext.get("default_location") or "家里"),
            default_activity=str(aimee_ext.get("default_activity") or "休息"),
            default_energy=default_energy,
            character_book_entries=char_book_entries,
            schedule=schedule,
        )

    def load_world_lorebook(self) -> list[LorebookItem]:
        lore_path = self.characters_dir / "world" / "lorebook.yaml"
        if not lore_path.exists():
            return []
        raw = yaml.safe_load(lore_path.read_text(encoding="utf-8")) or {}
        entries = raw.get("entries", [])
        return [LorebookItem.model_validate(item) for item in entries]

    def load_all_lorebook_entries(
        self,
        characters: dict[str, LoadedCharacter],
    ) -> list[LorebookItem]:
        entries = list(self.load_world_lorebook())
        for char in characters.values():
            entries.extend(char.character_book_entries)
        return entries
