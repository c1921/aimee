from __future__ import annotations

import asyncio
import logging

from aimee.memory.summarizer import IdleSummarizer
from aimee.persona.loader import LoadedCharacter

logger = logging.getLogger(__name__)


class WakeGateLoop:
    """Zero-cost schedule gate, presence sync, and low-frequency proactive bubbling."""

    def __init__(
        self,
        characters: dict[str, LoadedCharacter],
        summarizer: IdleSummarizer,
        interval_seconds: float = 60.0,
    ) -> None:
        self.characters = characters
        self.summarizer = summarizer
        self.interval_seconds = interval_seconds
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                await self.summarizer.scan_and_summarize_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("error in WakeGateLoop tick")

            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                continue
