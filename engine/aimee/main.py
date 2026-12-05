from __future__ import annotations

import asyncio
import json
import logging
import time
from urllib.parse import urlparse

import httpx

from aimee.actuation.pipeline import ActuationPipeline
from aimee.admin.control_room import ControlRoomHandler
from aimee.config import Settings
from aimee.director.arbiter import CandidateBrief, DirectorArbiter
from aimee.director.ooc import parse_ooc
from aimee.director.turn_guard import TurnGuard
from aimee.ipc_client import GatewayIpcClient
from aimee.life_loop.wake_gate import WakeGateLoop
from aimee.llm.client import OpenAICompatibleLLMClient
from aimee.logging_setup import configure_logging
from aimee.memory.db import Database
from aimee.memory.lorebook import match_lorebook_entries
from aimee.memory.summarizer import IdleSummarizer
from aimee.persona.loader import LoadedCharacter, PersonaLoader
from aimee.persona.state_machine import PersonaStateMachine
from aimee.protocol import PoolWakeCmd, RoomMessageEvent, RoomSendReactionCmd, RoomSendTextCmd

logger = logging.getLogger(__name__)


class AimeeEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings.db_path)
        server_name = urlparse(settings.homeserver_url).hostname or "matrix.example.com"
        self.loader = PersonaLoader(settings.characters_dir, server_name=server_name)
        self.characters: dict[str, LoadedCharacter] = {}
        self.control_handler = ControlRoomHandler()
        self.turn_guard = TurnGuard(max_consecutive_ai_turns=2)
        self.arbiter = DirectorArbiter()
        self.state_machine = PersonaStateMachine()
        self.paused = False

        self.llm = OpenAICompatibleLLMClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.chat_model,
        )

        self.ipc = GatewayIpcClient(
            ws_url=settings.gateway_ws_url,
            token=settings.ipc_token,
            on_message=self.on_room_message,
            on_connect=self.on_ipc_connected,
        )
        self.actuation = ActuationPipeline(self.ipc)
        self.summarizer = IdleSummarizer(self.db)
        self.wake_gate = WakeGateLoop(self.characters, self.summarizer)

    async def startup(self) -> None:
        await self.db.connect()
        await self.reload_personas()

    async def shutdown(self) -> None:
        self.wake_gate.stop()
        self.ipc.stop()
        await self.llm.close()
        await self.db.close()

    async def on_ipc_connected(self) -> None:
        """Ensure pinned characters are awake in the gateway hot pool after (re)connect."""
        for acc_id, char in self.characters.items():
            if char.pool_policy == "pinned":
                try:
                    ack = await self.ipc.send_command(PoolWakeCmd(account_id=acc_id), wait_ack=True)
                    logger.info("synced pinned account %s wake ok=%s", acc_id, ack.ok if ack else False)
                except (RuntimeError, TimeoutError, OSError) as exc:
                    logger.warning("failed to wake pinned account %s on connect: %s", acc_id, exc)

    async def reload_personas(self) -> int:
        loaded = self.loader.load_all_characters()
        self.characters.clear()
        self.characters.update(loaded)
        for char in loaded.values():
            await self.db.upsert_character(char)
        lore = self.loader.load_world_lorebook()
        await self.db.sync_lorebook(lore)
        logger.info("loaded %d character(s) and %d lorebook entries", len(loaded), len(lore))
        return len(loaded)

    async def inspect_room(self, room_id: str) -> str:
        room = await self.db.ensure_room(room_id, is_direct=False)
        return json.dumps(room, ensure_ascii=False, indent=2)

    async def get_state(self, account_id: str) -> str:
        state = await self.db.get_character_state(account_id)
        return json.dumps(state or {"error": "not found"}, ensure_ascii=False, indent=2)

    async def wake_account(self, account_id: str) -> str:
        ack = await self.ipc.send_command(PoolWakeCmd(account_id=account_id), wait_ack=True)
        if ack and ack.ok:
            return f"Woke {account_id}."
        return f"Failed to wake {account_id}: {ack.error if ack else 'no ack'}"

    async def set_paused(self, paused: bool) -> str:
        self.paused = paused
        return "Engine paused." if paused else "Engine resumed."

    async def on_room_message(self, event: RoomMessageEvent) -> None:
        is_control = bool(self.settings.control_room_id and event.room_id == self.settings.control_room_id)
        room = await self.db.ensure_room(event.room_id, is_direct=event.is_direct, is_control_room=is_control)

        # 1. Control Room commands
        if is_control:
            res = await self.control_handler.handle(event.body, self)
            if res.handled and res.reply_text and event.visible_to:
                await self.ipc.send_command(
                    RoomSendTextCmd(
                        account_id=event.visible_to[0],
                        room_id=event.room_id,
                        text=res.reply_text,
                        reply_to=event.event_id,
                    )
                )
            return

        if self.paused:
            logger.debug("ignoring message while paused")
            return

        # 2. OOC ((...)) director instruction
        ooc = parse_ooc(event.body)
        if ooc.is_ooc:
            await self.db.record_message(
                event_id=event.event_id,
                room_id=event.room_id,
                sender_id=event.sender.user_id,
                sender_name=event.sender.display_name,
                sender_type="ooc",
                content=ooc.instruction,
                reply_to_id=event.reply_to_event_id,
                created_at=event.timestamp_ms,
            )
            await self.db.update_scene_context(event.room_id, {"ooc_directive": ooc.instruction})
            return

        # 3. Record normal message & reset turn guard on human input
        is_ai_sender = event.sender.user_id in self.characters
        sender_type = "ai" if is_ai_sender else "human"
        await self.db.record_message(
            event_id=event.event_id,
            room_id=event.room_id,
            sender_id=event.sender.user_id,
            sender_name=event.sender.display_name,
            sender_type=sender_type,
            content=event.body,
            reply_to_id=event.reply_to_event_id,
            created_at=event.timestamp_ms,
        )

        consecutive_turns = int(room["consecutive_ai_turns"])
        if not is_ai_sender:
            consecutive_turns = self.turn_guard.next_count_on_human()
            await self.db.set_consecutive_ai_turns(event.room_id, consecutive_turns)

        # 4. Wake mentioned cold characters if needed
        for mentioned in event.mentions:
            if mentioned in self.characters and mentioned not in event.visible_to:
                await self.ipc.send_command(PoolWakeCmd(account_id=mentioned))

        # 5. Director turn guard + central arbitration
        guard = self.turn_guard.can_ai_respond(
            is_muted=bool(room["is_muted"]),
            consecutive_ai_turns=consecutive_turns,
        )
        if not guard.allowed:
            logger.info("turn_guard blocked response: %s", guard.reason)
            return

        candidates: list[CandidateBrief] = []
        for acc_id in event.visible_to:
            char = self.characters.get(acc_id)
            if not char or acc_id == event.sender.user_id:
                continue
            state = await self.db.get_character_state(acc_id)
            candidates.append(
                CandidateBrief(
                    account_id=acc_id,
                    display_name=char.display_name,
                    mood=state["mood"] if state else char.default_mood,
                    energy=int(state["energy"]) if state else 80,
                    tags=char.tags,
                )
            )

        recent = await self.db.get_recent_messages(event.room_id, limit=15)
        decision = await self.arbiter.arbitrate(
            room_id=event.room_id,
            is_direct=event.is_direct,
            mentions=event.mentions,
            recent_messages=[{"sender": m["sender_name"], "content": m["content"]} for m in recent],
            candidates=candidates,
        )

        if decision.decision == "ignore":
            return

        if decision.decision == "react" and decision.primary_account and decision.reaction_emoji:
            await self.ipc.send_command(
                RoomSendReactionCmd(
                    account_id=decision.primary_account,
                    room_id=event.room_id,
                    event_id=event.event_id,
                    emoji=decision.reaction_emoji,
                )
            )
            return

        if decision.decision == "reply" and decision.primary_account:
            char = self.characters.get(decision.primary_account)
            if not char:
                logger.warning("primary_account %s not found in loaded characters", decision.primary_account)
                return

            lore_hits = await match_lorebook_entries(self.db, event.body, scope=event.room_id)
            logger.debug("matched %d lorebook entries for reply", len(lore_hits))

            state = await self.db.get_character_state(char.account_id)
            history = await self.db.get_recent_messages(event.room_id, limit=20)
            scene_ctx = json.loads(room.get("scene_context_json") or "{}")
            ooc_directive = str(scene_ctx.get("ooc_directive") or "")

            try:
                raw_reply = await self.llm.generate_reply(
                    character=char,
                    state=state,
                    recent_messages=history,
                    lore_hits=lore_hits,
                    ooc_directive=ooc_directive,
                )
            except (RuntimeError, httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                logger.error("LLM reply generation failed for %s: %s", char.account_id, exc)
                return

            sent_bubbles = await self.actuation.send_humanized_reply(
                account_id=char.account_id,
                room_id=event.room_id,
                trigger_event_id=event.event_id,
                raw_reply=raw_reply,
                reply_to_event_id=None if event.is_direct else event.event_id,
            )

            if sent_bubbles:
                now_ms = int(time.time() * 1000)
                for idx, (sent_event_id, bubble_text) in enumerate(sent_bubbles):
                    await self.db.record_message(
                        event_id=sent_event_id,
                        room_id=event.room_id,
                        sender_id=char.account_id,
                        sender_name=char.display_name,
                        sender_type="ai",
                        content=bubble_text,
                        reply_to_id=event.event_id if (not event.is_direct and idx == 0) else None,
                        created_at=now_ms + idx,
                    )
                next_turns = self.turn_guard.next_count_on_ai(consecutive_turns)
                await self.db.set_consecutive_ai_turns(event.room_id, next_turns)


async def run_async() -> None:
    settings = Settings()
    configure_logging(settings.log_level)
    engine = AimeeEngine(settings)
    await engine.startup()
    try:
        await asyncio.gather(
            engine.ipc.run_forever(),
            engine.wake_gate.run_forever(),
        )
    finally:
        await engine.shutdown()


def cli() -> None:
    try:
        asyncio.run(run_async())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    cli()
