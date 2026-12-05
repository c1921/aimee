from __future__ import annotations

import re
from dataclasses import dataclass

_OOC_PATTERN = re.compile(r"^\(\((.+)\)\)$", re.DOTALL)


@dataclass(slots=True)
class OocDirective:
    is_ooc: bool
    instruction: str = ""


def parse_ooc(body: str) -> OocDirective:
    """Detects `((...))` out-of-character director/stage notes."""
    stripped = body.strip()
    match = _OOC_PATTERN.match(stripped)
    if not match:
        return OocDirective(is_ooc=False)
    return OocDirective(is_ooc=True, instruction=match.group(1).strip())
