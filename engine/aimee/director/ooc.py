from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

# Matches `((...))` or full-width `（（...））` at the start of a message, with optional trailing IC text.
_OOC_PREFIX_PATTERN = re.compile(
    r"^\s*(?:\(\((.+?)\)\)|（（(.+?)））)(?:\s*(.*))?$",
    re.DOTALL,
)

_CLEAR_KEYWORDS = {
    "clear",
    "reset",
    "none",
    "清除",
    "重置",
    "清空",
    "取消",
    "清除场景",
}

MAX_OOC_HISTORY = 3


@dataclass(slots=True)
class OocDirective:
    is_ooc: bool
    instruction: str = ""
    trailing_text: str = ""
    clear: bool = False


def parse_ooc(body: str) -> OocDirective:
    """Detects `((...))` / `（（...））` out-of-character director/stage instructions.

    Supports both standalone directives (`((突然停电了))`) and prefix directives
    followed by in-character dialogue (`((突然停电了)) 哎怎么黑了？`).
    """
    stripped = body.strip()
    match = _OOC_PREFIX_PATTERN.match(stripped)
    if not match:
        return OocDirective(is_ooc=False)

    raw_instruction = (match.group(1) if match.group(1) is not None else match.group(2)) or ""
    instruction = raw_instruction.strip()
    if not instruction:
        return OocDirective(is_ooc=False)

    trailing_text = (match.group(3) or "").strip()
    is_clear = instruction.lower() in _CLEAR_KEYWORDS
    return OocDirective(
        is_ooc=True,
        instruction="" if is_clear else instruction,
        trailing_text=trailing_text,
        clear=is_clear,
    )


def build_scene_context_patch(
    directive: OocDirective,
    existing_scene_context: dict[str, Any] | None = None,
    *,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Builds a clean `rooms.scene_context_json` patch from a parsed OOC directive."""
    ts = now_ms if now_ms is not None else int(time.time() * 1000)
    if directive.clear:
        return {
            "ooc_directive": "",
            "ooc_updated_at": ts,
            "ooc_history": [],
        }

    existing = existing_scene_context or {}
    raw_history = existing.get("ooc_history")
    history: list[str] = (
        [str(item).strip() for item in raw_history if str(item).strip()]
        if isinstance(raw_history, list)
        else []
    )
    if directive.instruction and (not history or history[-1] != directive.instruction):
        history.append(directive.instruction)
    if len(history) > MAX_OOC_HISTORY:
        history = history[-MAX_OOC_HISTORY:]

    return {
        "ooc_directive": directive.instruction,
        "ooc_updated_at": ts,
        "ooc_history": history,
    }
