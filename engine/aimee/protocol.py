from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class SenderInfo(BaseModel):
    user_id: str
    display_name: str


class RoomMessageEvent(BaseModel):
    type: Literal["room.message"] = "room.message"
    event_id: str
    room_id: str
    is_direct: bool
    visible_to: list[str]
    sender: SenderInfo
    mentions: list[str] = Field(default_factory=list)
    reply_to_event_id: str | None = None
    msg_type: str = "text"
    body: str
    media_local_path: str | None = None
    timestamp_ms: int


class CmdAckEvent(BaseModel):
    type: Literal["cmd.ack"] = "cmd.ack"
    cmd_id: str
    action: str
    ok: bool
    event_id: str | None = None
    error: str | None = None


def new_cmd_id() -> str:
    return f"cmd_{uuid4().hex[:12]}"


class OutboundCommand(BaseModel):
    cmd_id: str = Field(default_factory=new_cmd_id)
    action: str


class PoolWakeCmd(OutboundCommand):
    action: Literal["pool.wake"] = "pool.wake"
    account_id: str


class PoolSleepCmd(OutboundCommand):
    action: Literal["pool.sleep"] = "pool.sleep"
    account_id: str


class RoomJoinCmd(OutboundCommand):
    action: Literal["room.join"] = "room.join"
    account_id: str
    room_id: str


class RoomReadCmd(OutboundCommand):
    action: Literal["room.read"] = "room.read"
    account_id: str
    room_id: str
    event_id: str


class RoomTypingCmd(OutboundCommand):
    action: Literal["room.typing"] = "room.typing"
    account_id: str
    room_id: str
    typing: bool
    timeout_ms: int | None = None


class RoomSendTextCmd(OutboundCommand):
    action: Literal["room.send_text"] = "room.send_text"
    account_id: str
    room_id: str
    text: str
    reply_to: str | None = None


class RoomSendReactionCmd(OutboundCommand):
    action: Literal["room.send_reaction"] = "room.send_reaction"
    account_id: str
    room_id: str
    event_id: str
    emoji: str


class RoomSendVoiceCmd(OutboundCommand):
    action: Literal["room.send_voice"] = "room.send_voice"
    account_id: str
    room_id: str
    ogg_path: str
    duration_ms: int
    waveform: list[int] = Field(default_factory=list)


class RoomSendImageCmd(OutboundCommand):
    action: Literal["room.send_image"] = "room.send_image"
    account_id: str
    room_id: str
    file_path: str
    mime: str


class RoomRedactCmd(OutboundCommand):
    action: Literal["room.redact"] = "room.redact"
    account_id: str
    room_id: str
    event_id: str


class AccountPresenceCmd(OutboundCommand):
    action: Literal["account.presence"] = "account.presence"
    account_id: str
    status: Literal["online", "unavailable", "offline"]
