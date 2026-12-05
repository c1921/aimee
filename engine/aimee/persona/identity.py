from __future__ import annotations

import re
from typing import Any

from aimee.persona.loader import LoadedCharacter

# Matches full Matrix user IDs like @test-luna:matrix.example.com (not preceded by email chars)
_FULL_MXID_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([A-Za-z0-9._=/+-]+):([A-Za-z0-9.-]+(?::\d+)?)")
# Matches bare @localpart mentions when not followed by `:domain`
_BARE_MENTION_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([A-Za-z0-9._=/+-]+)(?![A-Za-z0-9._=/+-]*:)")


def _extract_localpart(user_id: str) -> str:
    cleaned = user_id.strip().removeprefix("@")
    if ":" in cleaned:
        cleaned = cleaned.split(":", 1)[0]
    return cleaned


def _looks_like_mxid(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("@") and ":" in stripped


class IdentityMapper:
    """Maps Matrix `@user_id` identifiers to real nicknames and sanitizes L1 dialogue streams."""

    def __init__(
        self,
        *,
        server_name: str = "matrix.example.com",
        static_overrides: dict[str, str] | None = None,
    ) -> None:
        self.server_name = server_name.strip() or "matrix.example.com"
        self._static_exact: dict[str, str] = {}
        self._static_local: dict[str, str] = {}
        self._character_exact: dict[str, str] = {}
        self._character_local: dict[str, str] = {}
        self._observed_exact: dict[str, str] = {}
        self._observed_local: dict[str, str] = {}

        if static_overrides:
            for uid, nickname in static_overrides.items():
                name = nickname.strip()
                if not name:
                    continue
                norm_uid = self._normalize_uid(uid)
                self._static_exact[norm_uid.lower()] = name
                local = _extract_localpart(norm_uid).lower()
                if local:
                    self._static_local[local] = name

    def _normalize_uid(self, raw_uid: str) -> str:
        uid = raw_uid.strip()
        if not uid.startswith("@"):
            uid = f"@{uid}"
        if ":" not in uid:
            uid = f"{uid}:{self.server_name}"
        return uid

    def sync_characters(self, characters: dict[str, LoadedCharacter]) -> None:
        self._character_exact.clear()
        self._character_local.clear()
        for char in characters.values():
            name = char.chat_name
            self._character_exact[char.account_id.lower()] = name
            local = _extract_localpart(char.account_id).lower()
            if local:
                self._character_local[local] = name
            slug = char.slug.strip().lower()
            if slug and slug not in self._character_local:
                self._character_local[slug] = name
            for alias in char.aliases:
                al = alias.lstrip("@").strip().lower()
                if al and al not in self._character_local:
                    self._character_local[al] = name

    def seed_observed(self, mapping: dict[str, str]) -> None:
        for uid, name in mapping.items():
            self.observe(uid, name)

    def observe(self, user_id: str, display_name: str | None) -> None:
        uid = user_id.strip()
        if not uid:
            return
        name = (display_name or "").strip()
        if not name or _looks_like_mxid(name):
            return
        self._observed_exact[uid.lower()] = name
        local = _extract_localpart(uid).lower()
        if local and local not in self._character_local:
            self._observed_local[local] = name

    def resolve_name(self, user_id: str, fallback: str | None = None) -> str:
        uid = user_id.strip()
        uid_low = uid.lower()
        local_low = _extract_localpart(uid).lower()

        if uid_low in self._static_exact:
            return self._static_exact[uid_low]
        if local_low in self._static_local:
            return self._static_local[local_low]
        if uid_low in self._character_exact:
            return self._character_exact[uid_low]
        if uid_low in self._observed_exact:
            return self._observed_exact[uid_low]
        if local_low in self._character_local:
            return self._character_local[local_low]
        if local_low in self._observed_local:
            return self._observed_local[local_low]

        fb = (fallback or "").strip()
        if fb and not _looks_like_mxid(fb):
            return fb

        return _extract_localpart(uid) or "对方"

    def _lookup_bare_localpart(self, localpart: str) -> str | None:
        low = localpart.strip().lower()
        if not low:
            return None
        if low in self._static_local:
            return self._static_local[low]
        if low in self._character_local:
            return self._character_local[low]
        if low in self._observed_local:
            return self._observed_local[low]
        return None

    def sanitize_text(self, text: str) -> str:
        """Replaces raw Matrix `@user:server` IDs and known `@localpart` mentions with nicknames."""
        if not text:
            return ""

        def _replace_full(match: re.Match[str]) -> str:
            mxid = match.group(0)
            return self.resolve_name(mxid)

        def _replace_bare(match: re.Match[str]) -> str:
            local = match.group(1)
            resolved = self._lookup_bare_localpart(local)
            if resolved is not None:
                return resolved
            return match.group(0)

        replaced = _FULL_MXID_RE.sub(_replace_full, text)
        return _BARE_MENTION_RE.sub(_replace_bare, replaced)

    def sanitize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Returns copies of L1 messages with all sender names and text mentions mapped to nicknames."""
        sanitized: list[dict[str, Any]] = []
        for msg in messages:
            copy = dict(msg)
            sender_id = str(copy.get("sender_id") or "")
            raw_sender_name = str(copy.get("sender_name") or "")
            if sender_id:
                copy["sender_name"] = self.resolve_name(sender_id, fallback=raw_sender_name)
            elif raw_sender_name:
                copy["sender_name"] = self.sanitize_text(raw_sender_name)
            copy["content"] = self.sanitize_text(str(copy.get("content") or ""))
            sanitized.append(copy)
        return sanitized


def resolve_character_ref(
    token: str,
    characters: dict[str, LoadedCharacter],
    *,
    mentions: list[str] | None = None,
) -> tuple[LoadedCharacter | None, str | None]:
    """Resolves a user-supplied character reference like `@luna`, `test-luna`, or full MXID."""
    cleaned = token.strip()
    if not cleaned:
        return None, "请指定角色名或账号 ID。"

    low = cleaned.lower()
    bare = cleaned.lstrip("@").strip().lower()
    bare_local = bare.split(":", 1)[0]

    # 1. Exact account_id match
    for char in characters.values():
        if char.account_id.lower() == low:
            return char, None

    # 2. Exact match against explicit Matrix mentions (handles Element X pill display-name text)
    if mentions:
        mentioned_chars = [characters[m] for m in mentions if m in characters]
        if len(mentioned_chars) == 1:
            return mentioned_chars[0], None

    # 3. Exact localpart / slug / display_name / nickname / alias match
    exact_matches: list[LoadedCharacter] = []
    for char in characters.values():
        char_local = _extract_localpart(char.account_id).lower()
        aliases_low = {a.lstrip("@").strip().lower() for a in char.aliases}
        names_low = {
            char_local,
            char.slug.lower(),
            char.display_name.lower(),
            char.chat_name.lower(),
            *aliases_low,
        }
        if bare in names_low or bare_local in names_low or low in names_low:
            exact_matches.append(char)

    if len(exact_matches) == 1:
        return exact_matches[0], None
    if len(exact_matches) > 1:
        opts = ", ".join(f"{c.display_name} ({c.account_id})" for c in exact_matches)
        return None, f"匹配到多个角色，请使用更精确的账号 ID：{opts}"

    # 4. Unambiguous suffix/segment match (e.g. `@luna` -> `@test-luna`)
    fuzzy_matches: list[LoadedCharacter] = []
    for char in characters.values():
        char_local = _extract_localpart(char.account_id).lower()
        segments = re.split(r"[-_.\s()]+", f"{char_local} {char.slug.lower()} {char.display_name.lower()}")
        if bare_local in segments or char_local.endswith((f"-{bare_local}", f"_{bare_local}")):
            fuzzy_matches.append(char)

    if len(fuzzy_matches) == 1:
        return fuzzy_matches[0], None
    if len(fuzzy_matches) > 1:
        opts = ", ".join(f"{c.display_name} ({c.account_id})" for c in fuzzy_matches)
        return None, f"简称 `{token}` 匹配到多个角色，请指定完整 ID：{opts}"

    available = ", ".join(f"{c.display_name} ({c.account_id})" for c in characters.values()) or "无"
    return None, f"未找到角色 `{token}`。当前已加载：{available}"
