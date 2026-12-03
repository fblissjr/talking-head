"""RTX 4090 MuseTalk 1.5 backend (idle video loop + real-time lower-face lip-sync).

Design intent:
- Best option on a single 24 GB RTX 4090 when you want crisp 1080p upper-body /
  hand gestures (pre-generated once offline with Wan 2.2 / LTX-Video, or recorded).
- Fails loudly at warmup() if CUDA, musetalk_repo_dir, or musetalk_idle_video is
  missing (zero silent fallback).
"""

from __future__ import annotations

import asyncio
import base64
import io
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
from PIL import Image

from talking_head.config import RendererConfig
from talking_head.protocol import RenderedFrameEvent
from talking_head.renderer.base import AvatarBackend, query_cuda_vram_mb


class MuseTalkBackend(AvatarBackend):
    name = "musetalk"

    def __init__(self, config: RendererConfig) -> None:
        self._cfg = config
        self._aborted: set[str] = set()
        self._idle_frames: list[np.ndarray] = []
        self._cursor: int = 0
        self._avatar_engine: Any = None

    async def warmup(self) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "MuseTalk backend requires CUDA PyTorch + opencv-python-headless. "
                "Install with `uv sync --extra renderer-cuda` plus a CUDA torch wheel."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("MuseTalk backend requires an NVIDIA CUDA GPU (RTX 4090 recommended).")

        repo_dir = Path(self._cfg.musetalk_repo_dir)
        idle_video = Path(self._cfg.musetalk_idle_video)
        if not self._cfg.musetalk_repo_dir or not repo_dir.exists():
            raise RuntimeError(
                "Set [renderer].musetalk_repo_dir to a local clone of "
                "https://github.com/TMElyralab/MuseTalk (v1.5 weights downloaded)."
            )
        if not self._cfg.musetalk_idle_video or not idle_video.exists():
            raise RuntimeError(
                "Set [renderer].musetalk_idle_video to a 5-15s idle portrait loop MP4."
            )

        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        # Preload ping-pong idle video frames into RAM for seamless looping
        cap = cv2.VideoCapture(str(idle_video))
        frames: list[np.ndarray] = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            raise RuntimeError(f"Could not decode frames from {idle_video}")
        self._idle_frames = frames + frames[-2:0:-1]

        # Import MuseTalk 1.5's real-time Avatar wrapper if present in repo_dir
        try:
            from musetalk.utils.utils import load_all_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Could not import musetalk from {repo_dir}. "
                "Verify MuseTalk 1.5 dependencies & checkpoints are installed in that repo."
            ) from exc

        self._avatar_engine = await asyncio.to_thread(load_all_model)

    async def configure(
        self, *, portrait_b64: str | None = None, persona_id: str | None = None
    ) -> None:
        # MuseTalk operates on pre-prepared idle video loops; portrait uploads are ignored here.
        return None

    async def abort(self, turn_id: str) -> None:
        self._aborted.add(turn_id)

    def _encode_rgb(self, rgb: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=self._cfg.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    async def render_idle_frame(self, frame_index: int) -> RenderedFrameEvent:
        t0 = time.perf_counter()
        rgb = self._idle_frames[self._cursor % len(self._idle_frames)]
        self._cursor += 1
        jpeg_b64 = self._encode_rgb(rgb)
        render_ms = (time.perf_counter() - t0) * 1000.0
        return RenderedFrameEvent(
            turn_id="idle",
            chunk_index=0,
            frame_index=frame_index,
            jpeg_b64=jpeg_b64,
            render_ms=round(render_ms, 2),
            fps=float(self._cfg.target_fps),
            vram_mb=query_cuda_vram_mb(),
            backend=self.name,
            is_idle=True,
            is_chunk_final=True,
        )

    async def render_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
    ) -> AsyncIterator[RenderedFrameEvent]:
        """Run MuseTalk 1.5 U-Net + VAE lip inpainting over the incoming PCM16 audio slice.

        Note: MuseTalk expects 16 kHz whisper-tiny audio features; resample PCM16 -> 16 kHz,
        run batch U-Net/VAE over the N frames matching this chunk duration, and emit synced
        (frame_jpeg, pcm_slice) events.
        """
        raise NotImplementedError(
            "MuseTalk 1.5 U-Net/VAE chunk inference hook: wire your local MuseTalk 1.5 "
            "realtime_inference Avatar.inference() step here once checkpoints are downloaded "
            "on your RTX 4090 box. See docs/ARCHITECTURE.md#musetalk-15-setup."
        )
        yield  # pragma: no cover
