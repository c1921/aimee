from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class VoiceArtifact:
    ogg_path: Path
    duration_ms: int
    waveform: list[int]


async def synthesize_voice_ogg(text: str, output_path: Path, voice_id: str = "") -> VoiceArtifact:
    """Placeholder for TTS + ffmpeg ogg/opus conversion + MSC3245 waveform extraction."""
    _ = (text, voice_id)
    raise NotImplementedError("TTS endpoint integration is not configured in skeleton")
