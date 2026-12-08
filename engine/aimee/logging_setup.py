from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

event_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("event_id", default=None)
cmd_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("cmd_id", default=None)

_RESERVED_LOG_FIELDS: frozenset[str] = frozenset(
    {"timestamp", "level", "logger", "message", "exc_info"}
)


class JsonTraceFormatter(logging.Formatter):
    """Structured JSON formatter carrying event_id, cmd_id, and optional structured fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        ev_id = getattr(record, "event_id", None) or event_id_var.get()
        c_id = getattr(record, "cmd_id", None) or cmd_id_var.get()
        if ev_id:
            payload["event_id"] = ev_id
        if c_id:
            payload["cmd_id"] = c_id
        extra_fields = getattr(record, "log_fields", None)
        if isinstance(extra_fields, dict):
            for key, value in extra_fields.items():
                if key in _RESERVED_LOG_FIELDS:
                    continue
                if key in ("event_id", "cmd_id") and key in payload:
                    continue
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonTraceFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())
