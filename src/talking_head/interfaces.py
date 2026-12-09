"""Core plugin boundaries decoupling conversation engines, turn detection, vision, memory, and renderers."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Protocol

from talking_head.orchestrator.vad import VADEvent
from talking_head.protocol import Persona, TurnMetrics
from talking_head.renderer.base import AvatarBackend  # re-exported as part of the 4 boundaries

__all__ = [
    "AvatarBackend",
    "ConversationEngine",
    "MemoryStore",
    "PassThroughVisionObserver",
    "TurnDetector",
    "VisionDecision",
    "VisionObserver",
]


class TurnDetector(Protocol):
    """Boundary 1: Streaming audio framing & end-of-turn / barge-in detection."""

    @property
    def is_speaking(self) -> bool: ...

    def reset(self) -> None: ...

    def push_pcm16(
        self, pcm16: bytes, *, speaking_playback: bool = False
    ) -> list[VADEvent]: ...


class VisionDecision:
    """Result returned by VisionObserver.inspect_turn(...) before an LLM call."""

    def __init__(
        self,
        *,
        attach_image_b64: str | None = None,
        attach_video_frames_b64: list[str] | None = None,
        attach_video_fps: float = 2.0,
        visual_summary: str = "",
        reason: str = "",
        media_tier: str = "none",
        cues: list[str] | dict[str, Any] | None = None,
    ) -> None:
        self.attach_image_b64 = attach_image_b64
        self.attach_video_frames_b64 = list(attach_video_frames_b64) if attach_video_frames_b64 else None
        self.attach_video_fps = float(attach_video_fps)
        self.visual_summary = visual_summary
        self.reason = reason
        self.media_tier = media_tier
        if isinstance(cues, dict):
            self.cues: list[str] = [str(k) for k, v in cues.items() if v]
        elif cues:
            self.cues = [str(c).strip() for c in cues if str(c).strip()]
        else:
            self.cues = []


class VisionObserver(Protocol):
    """Boundary 2: Decides when/how webcam frames attach or trigger proactive turns."""

    async def inspect_turn(
        self,
        *,
        latest_jpeg_b64: str | None,
        vision_enabled: bool,
        mode: str = "smart",
    ) -> VisionDecision: ...


class PassThroughVisionObserver:
    """Wave 1 default VisionObserver: attaches latest frame verbatim when vision is enabled."""

    async def inspect_turn(
        self,
        *,
        latest_jpeg_b64: str | None,
        vision_enabled: bool,
        mode: str = "smart",
    ) -> VisionDecision:
        if vision_enabled and latest_jpeg_b64:
            return VisionDecision(attach_image_b64=latest_jpeg_b64, reason="passthrough")
        return VisionDecision(attach_image_b64=None, reason="disabled_or_empty")


class MemoryStore(Protocol):
    """Boundary 3: Per-character / per-profile memory recall and updates."""

    def list_memories(
        self, character_id: str, *, profile_id: str = "family", active_only: bool = True
    ) -> list[dict[str, Any]]: ...

    def add_memory(
        self,
        character_id: str,
        *,
        fact_text: str,
        profile_id: str = "family",
        category: str = "fact",
        pinned: bool = False,
        source_session_id: str | None = None,
        source_turn_id: str | None = None,
    ) -> dict[str, Any]: ...


class ConversationEngine(Protocol):
    """Boundary 4: Orchestrates user speech/text into avatar audio/frames (Cascade vs Full-Duplex)."""

    @property
    def is_busy(self) -> bool: ...

    def set_persona(self, persona: Persona) -> None: ...

    def clear_history(self) -> None: ...

    async def start_audio_turn(self, pcm16: bytes, *, sample_rate: int = 16000) -> str: ...

    async def start_text_turn(self, text: str) -> str: ...

    async def abort_active_turn(self, reason: str = "barge_in", *, notify: bool = True) -> None: ...

    async def wait_active_turn(self) -> TurnMetrics | None: ...
