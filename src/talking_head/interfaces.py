"""Core plugin boundary contracts for vision decision making and avatar rendering."""

from __future__ import annotations

from typing import Any, Protocol

from talking_head.renderer.base import AvatarBackend  # re-exported boundary

__all__ = [
    "AvatarBackend",
    "VisionDecision",
    "VisionObserver",
]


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
        media_meta: dict[str, Any] | None = None,
    ) -> None:
        self.attach_image_b64 = attach_image_b64
        self.attach_video_frames_b64 = list(attach_video_frames_b64) if attach_video_frames_b64 else None
        self.attach_video_fps = float(attach_video_fps)
        self.visual_summary = visual_summary
        self.reason = reason
        self.media_tier = media_tier
        self.media_meta: dict[str, Any] | None = dict(media_meta) if media_meta else None
        if isinstance(cues, dict):
            self.cues: list[str] = [str(k) for k, v in cues.items() if v]
        elif cues:
            self.cues = [str(c).strip() for c in cues if str(c).strip()]
        else:
            self.cues = []


class VisionObserver(Protocol):
    """Boundary: Decides when/how webcam frames attach or trigger proactive turns."""

    async def inspect_turn(
        self,
        *,
        latest_jpeg_b64: str | None,
        detail_jpeg_b64: str | None = None,
        vision_enabled: bool,
        mode: str = "smart",
        user_text: str = "",
        allow_video: bool = False,
        force_detail: bool = False,
        geometry: Any = None,
        ambient_max_tokens: int = 128,
        detail_max_tokens: int = 260,
        video_burst_fps: float = 2.0,
    ) -> VisionDecision: ...
