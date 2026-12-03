"""Abstract avatar renderer interface shared by mock, MuseTalk 1.5, and SoulX-FlashHead."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from talking_head.config import RendererConfig
from talking_head.protocol import RenderedFrameEvent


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
        self, *, portrait_b64: str | None = None, persona_id: str | None = None
    ) -> None:
        """Swap active reference portrait or persona at runtime."""

    @abstractmethod
    async def render_idle_frame(self, frame_index: int) -> RenderedFrameEvent:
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
    ) -> AsyncIterator[RenderedFrameEvent]:
        """Turn one streaming PCM16 audio slice into synchronized video frames."""

    async def abort(self, turn_id: str) -> None:
        """Flush any queued work for an interrupted turn."""
        return None

    async def aclose(self) -> None:
        return None


def create_renderer_backend(config: RendererConfig) -> AvatarBackend:
    if config.backend == "mock":
        from talking_head.renderer.mock_backend import MockAvatarBackend

        return MockAvatarBackend(target_fps=config.target_fps, jpeg_quality=config.jpeg_quality)
    if config.backend == "musetalk":
        from talking_head.renderer.musetalk_backend import MuseTalkBackend

        return MuseTalkBackend(config)
    if config.backend == "flashhead_lite":
        from talking_head.renderer.flashhead_backend import FlashHeadLiteBackend

        return FlashHeadLiteBackend(config)
    raise ValueError(f"Unknown renderer backend: {config.backend!r}")
