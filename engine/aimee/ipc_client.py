from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import WebSocketException

from aimee.logging_setup import cmd_id_var, event_id_var
from aimee.protocol import CmdAckEvent, OutboundCommand, RoomMessageEvent

logger = logging.getLogger(__name__)

MessageHandler = Callable[[RoomMessageEvent], Awaitable[None]]
ConnectHandler = Callable[[], Awaitable[None]]


class GatewayIpcClient:
    """Auto-reconnecting local WebSocket client to aimee-gateway."""

    def __init__(
        self,
        ws_url: str,
        token: str,
        on_message: MessageHandler,
        on_connect: ConnectHandler | None = None,
    ) -> None:
        self.ws_url = ws_url
        self.token = token
        self.on_message = on_message
        self.on_connect = on_connect
        self._ws: ClientConnection | None = None
        self._pending_acks: dict[str, asyncio.Future[CmdAckEvent]] = {}
        self._stop_event = asyncio.Event()

    @property
    def is_connected(self) -> bool:
        return self._ws is not None

    async def send_command(
        self,
        cmd: OutboundCommand,
        wait_ack: bool = False,
        timeout: float = 10.0,
    ) -> CmdAckEvent | None:
        if self._ws is None:
            raise RuntimeError("IPC WebSocket is not connected")

        tok = cmd_id_var.set(cmd.cmd_id)
        try:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[CmdAckEvent] | None = None
            if wait_ack:
                fut = loop.create_future()
                self._pending_acks[cmd.cmd_id] = fut

            await self._ws.send(cmd.model_dump_json())
            logger.debug("sent outbound command action=%s", cmd.action)

            if fut is not None:
                return await asyncio.wait_for(fut, timeout=timeout)
            return None
        finally:
            self._pending_acks.pop(cmd.cmd_id, None)
            cmd_id_var.reset(tok)

    async def run_forever(self) -> None:
        backoff = 1.0
        headers = {"Authorization": f"Bearer {self.token}"}
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(self.ws_url, additional_headers=headers) as ws:
                    self._ws = ws
                    backoff = 1.0
                    logger.info("connected to aimee-gateway IPC at %s", self.ws_url)
                    if self.on_connect is not None:
                        asyncio.create_task(self._run_on_connect())
                    await self._recv_loop(ws)
            except asyncio.CancelledError:
                raise
            except (OSError, TimeoutError, WebSocketException) as exc:
                logger.warning("IPC connection lost (%s); reconnecting in %.1fs", exc, backoff)
                self._ws = None
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)

    def stop(self) -> None:
        self._stop_event.set()

    async def _recv_loop(self, ws: ClientConnection) -> None:
        async for raw in ws:
            data: dict[str, Any] = json.loads(raw)
            msg_type = data.get("type")
            if msg_type == "cmd.ack":
                ack = CmdAckEvent.model_validate(data)
                fut = self._pending_acks.get(ack.cmd_id)
                if fut and not fut.done():
                    fut.set_result(ack)
            elif msg_type == "room.message":
                event = RoomMessageEvent.model_validate(data)
                tok = event_id_var.set(event.event_id)
                try:
                    asyncio.create_task(self._dispatch_message(event))
                finally:
                    event_id_var.reset(tok)
            else:
                logger.warning("unknown inbound envelope type=%s", msg_type)

    async def _run_on_connect(self) -> None:
        assert self.on_connect is not None
        try:
            await self.on_connect()
        except Exception:
            logger.exception("on_connect hook failed")

    async def _dispatch_message(self, event: RoomMessageEvent) -> None:
        tok = event_id_var.set(event.event_id)
        try:
            await self.on_message(event)
        except Exception:
            logger.exception("unhandled error processing room.message")
        finally:
            event_id_var.reset(tok)
