"""Abstract avatar renderer interface shared by mock and SoulX-FlashHead."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from talking_head.config import RendererConfig
from talking_head.protocol import RenderedFrameEvent, RenderedIdleClipEvent


def query_cuda_vram_mb() -> float | None:
    """Return allocated CUDA VRAM in MiB if PyTorch + CUDA is active, else None."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    except Exception:
        return None
    return None


class AvatarBackend(ABC):
    name: str = "base"

    @abstractmethod
    async def warmup(self) -> None:
        """Load weights / pre-encode reference portrait or idle loop."""

    @abstractmethod
    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> str | None:
        """Swap active reference portrait, persona, or X-Ray debug overlay at runtime.

        Backends that support multiple concurrent poses return the resolved ``pose_key``
        when portrait/persona state changes (or ``None`` when unchanged).
        """

    @abstractmethod
    async def render_idle_frame(
        self, frame_index: int, *, pose_key: str | None = None
    ) -> RenderedFrameEvent:
        """Generate one idle breathing/blinking frame when nobody is speaking."""

    @abstractmethod
    def render_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
        is_final: bool = False,
        pose_key: str | None = None,
    ) -> AsyncIterator[RenderedFrameEvent]:
        """Turn one streaming PCM16 audio slice into synchronized video frames.

        When `is_final=True` (possibly with empty `pcm16`), flush any buffered
        trailing audio so chunk-windowed neural renderers emit the tail cleanly.
        """

    async def abort(self, turn_id: str, *, pose_key: str | None = None) -> None:
        """Flush any queued work for an interrupted turn."""
        return None

    def get_idle_clip(self, *, pose_key: str | None = None) -> RenderedIdleClipEvent | None:
        """Return pre-baked idle animation clip for the requested/active portrait."""
        return None

    async def step_idle_bake(self, *, pose_key: str | None = None) -> RenderedIdleClipEvent | None:
        """Pre-bake one incremental idle chunk when idle; returns clip when finished."""
        return None

    def pin_pose_key(self, pose_key: str) -> None:
        """Pin a pose key so LRU eviction does not discard an in-use session portrait."""
        return None

    def unpin_pose_key(self, pose_key: str) -> None:
        """Release a pin held by a session on ``pose_key``."""
        return None

    def default_pose_key(self) -> str | None:
        """Pose of the renderer's own startup portrait, if it has one.

        A connection that has not named its own portrait is drawn with this, never with the
        pose another connection configured last.
        """
        return None

    async def aclose(self) -> None:
        return None


def create_renderer_backend(config: RendererConfig) -> AvatarBackend:
    if config.backend == "mock":
        from talking_head.renderer.mock_backend import MockAvatarBackend

        return MockAvatarBackend(
            target_fps=config.target_fps,
            jpeg_quality=config.jpeg_quality,
            show_inpaint_box=config.show_inpaint_box,
        )
    if config.backend == "flashhead_lite":
        from talking_head.renderer.flashhead_backend import FlashHeadLiteBackend

        return FlashHeadLiteBackend(config)
    if config.backend == "musetalk":
        raise ValueError(
            'Renderer backend "musetalk" has been retired. '
            'Set [renderer] backend = "flashhead_lite" (or "mock") in your config.'
        )
    raise ValueError(f"Unknown renderer backend: {config.backend!r}")
