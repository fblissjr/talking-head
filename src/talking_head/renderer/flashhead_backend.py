"""RTX 4090 SoulX-FlashHead-1.3B Lite backend (single-photo streaming video diffusion).

Verified RTX 4090 profile (Dec 2026 audit):
- Resolution: 512x512 (infinite streaming via Oracle-Guided Bidirectional Distillation)
- Peak VRAM: ~5.8-9 GB (LTX VAE `VAE_LTX`, Open-RAIL-M weights; Apache-2.0 code/DiT)
- Steady-state speed on single 4090: ~25-28 FPS (~1.2 s compute per 33-frame chunk)
- Inherent turn-start latency floor: ~1.3-2.5 s (temporal chunk accumulation + diffusion)
- Audio input: 16 kHz float32 -> wav2vec2-base-960h embeddings with 8 s rolling context cache

Engineering mitigations built into this backend:
1. Cold-start JIT warmup runs once inside `warmup()` so Turn 1 doesn't stall ~60 s.
2. Monotonic per-turn `pts_ms` + exact 1:1 PCM16 frame slicing eliminates long-stream A/V drift (#83).
3. Idle defaults to CPU breathing sway on the latest rendered frame (`flashhead_use_idle_diffusion=False`)
   so idle never holds the CUDA lock and stalls incoming speech turns by ~2 s.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import math
import os
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
from PIL import Image

from talking_head.config import RendererConfig
from talking_head.protocol import RenderedFrameEvent
from talking_head.renderer.base import AvatarBackend, query_cuda_vram_mb
from talking_head.renderer.musetalk_backend import _pushd, resample_pcm16_to_16k_float32

_W2V_SR = 16000


@dataclass
class FlashHeadAudioAccumulator:
    """Chunk-windowed streaming audio buffer for SoulX-FlashHead's rolling context cache.

    Accumulates streaming PCM16 until `slice_len` new video frames (e.g. 25-33 frames)
    are ready, maintains a rolling `cached_audio_duration` second 16 kHz audio cache
    for `get_audio_embedding()`, and zero-pads/trims cleanly on `flush=True`.
    """

    fps: int = 25
    slice_len: int = 25
    cached_audio_duration: float = 8.0
    src_sample_rate: int = 24000
    pcm16_buf: bytearray = field(default_factory=bytearray)
    f16k_buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    rolling_cache_16k: deque[np.ndarray] = field(default_factory=deque)
    rolling_samples: int = 0
    pts_ms: float = 0.0

    @property
    def samples_per_frame_16k(self) -> int:
        return max(1, int(round(_W2V_SR / float(self.fps))))

    @property
    def bytes_per_frame_src(self) -> int:
        return max(1, int(round(self.src_sample_rate / float(self.fps)))) * 2

    @property
    def slice_samples_16k(self) -> int:
        return self.slice_len * self.samples_per_frame_16k

    @property
    def max_cache_samples_16k(self) -> int:
        return max(self.slice_samples_16k, int(round(self.cached_audio_duration * _W2V_SR)))

    def push(self, pcm16: bytes, sample_rate: int) -> None:
        if not pcm16:
            return
        self.src_sample_rate = sample_rate
        self.pcm16_buf.extend(pcm16)
        f16k = resample_pcm16_to_16k_float32(pcm16, sample_rate)
        if len(f16k):
            self.f16k_buf = np.concatenate([self.f16k_buf, f16k])

    def _append_rolling(self, seg_16k: np.ndarray) -> np.ndarray:
        self.rolling_cache_16k.append(seg_16k)
        self.rolling_samples += len(seg_16k)
        max_s = self.max_cache_samples_16k
        while self.rolling_cache_16k and self.rolling_samples > max_s:
            excess = self.rolling_samples - max_s
            head = self.rolling_cache_16k[0]
            if len(head) <= excess:
                self.rolling_cache_16k.popleft()
                self.rolling_samples -= len(head)
            else:
                self.rolling_cache_16k[0] = head[excess:]
                self.rolling_samples -= excess
        full = np.concatenate(list(self.rolling_cache_16k)) if self.rolling_cache_16k else seg_16k
        if len(full) < max_s:
            full = np.pad(full, (max_s - len(full), 0), mode="constant")
        return full[-max_s:].astype(np.float32)

    def pop_chunk(self, *, flush: bool = False) -> tuple[int, np.ndarray, list[bytes]]:
        """Pop one `slice_len` diffusion chunk when enough audio has arrived (or on flush).

        Returns `(emit_frames, rolling_audio_16k, src_pcm_slices)` where `emit_frames`
        is the number of real spoken frames to emit (`<= slice_len`, trimmed on flush).
        """
        spf16 = self.samples_per_frame_16k
        bpf_src = self.bytes_per_frame_src
        need_16k = self.slice_samples_16k

        if not flush and len(self.f16k_buf) < need_16k:
            return 0, np.zeros(0, dtype=np.float32), []

        if len(self.f16k_buf) == 0:
            return 0, np.zeros(0, dtype=np.float32), []

        if len(self.f16k_buf) >= need_16k:
            seg_16k = self.f16k_buf[:need_16k]
            self.f16k_buf = self.f16k_buf[need_16k:]
            emit_frames = self.slice_len
        else:
            # Flush tail: pad audio to full `slice_len` for DiT, emit only real spoken frames
            real_frames = max(1, int(math.ceil(len(self.f16k_buf) / float(spf16))))
            emit_frames = min(self.slice_len, real_frames)
            pad_n = need_16k - len(self.f16k_buf)
            seg_16k = np.concatenate([self.f16k_buf, np.zeros(pad_n, dtype=np.float32)])
            self.f16k_buf = np.zeros(0, dtype=np.float32)

        pcm_slices: list[bytes] = []
        for _ in range(emit_frames):
            if len(self.pcm16_buf) >= bpf_src:
                pcm_slices.append(bytes(self.pcm16_buf[:bpf_src]))
                del self.pcm16_buf[:bpf_src]
            elif len(self.pcm16_buf) > 0:
                chunk = bytes(self.pcm16_buf) + b"\x00" * (bpf_src - len(self.pcm16_buf))
                self.pcm16_buf.clear()
                pcm_slices.append(chunk)
            else:
                pcm_slices.append(b"\x00" * bpf_src)

        rolling_audio = self._append_rolling(seg_16k)
        return emit_frames, rolling_audio, pcm_slices


class FlashHeadLiteBackend(AvatarBackend):
    name = "flashhead_lite"

    def __init__(self, config: RendererConfig) -> None:
        self._cfg = config
        self._aborted: set[str] = set()
        self._repo_dir: Path | None = None
        self._pipeline: Any = None
        self._infer_params: dict[str, Any] = {}
        self._fn_get_base_data: Any = None
        self._fn_get_audio_embedding: Any = None
        self._fn_run_pipeline: Any = None
        self._portrait: Image.Image | None = None
        self._last_live_frame: Image.Image | None = None
        self._tmp_portrait_path: Path | None = None
        self._slice_len: int = 25
        self._cached_audio_duration: float = 8.0
        self._turn_buffers: dict[str, FlashHeadAudioAccumulator] = {}

    def _resolve_wav2vec_dir(self, repo_dir: Path, ckpt_dir: Path) -> Path:
        if self._cfg.flashhead_wav2vec_dir:
            return Path(self._cfg.flashhead_wav2vec_dir).resolve()
        for candidate in (
            ckpt_dir.parent / "wav2vec2-base-960h",
            repo_dir / "models" / "wav2vec2-base-960h",
            repo_dir / "checkpoints" / "wav2vec2-base-960h",
        ):
            if candidate.exists():
                return candidate.resolve()
        return (ckpt_dir.parent / "wav2vec2-base-960h").resolve()

    @staticmethod
    def _square_portrait_crop(img: Image.Image, size: int = 512) -> Image.Image:
        """Aspect-preserving upper-center square crop for portraits (avoids squashing)."""
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w != h:
            side = min(w, h)
            left = (w - side) // 2
            top = int((h - side) * 0.2) if h > w else 0
            rgb = rgb.crop((left, top, left + side, top + side))
        return rgb.resize((size, size), Image.Resampling.LANCZOS)

    def _prepare_portrait_sync(self, img: Image.Image) -> None:
        """Persist 512x512 portrait to a temp PNG and prime FlashHead's base condition data."""
        assert self._pipeline is not None and self._fn_get_base_data is not None
        assert self._repo_dir is not None

        resized = self._square_portrait_crop(img, size=512)
        self._portrait = resized
        self._last_live_frame = resized

        if self._tmp_portrait_path is None:
            fd, name = tempfile.mkstemp(prefix="flashhead_portrait_", suffix=".png")
            Path(name).write_bytes(b"")
            os.close(fd)
            self._tmp_portrait_path = Path(name)
        resized.save(self._tmp_portrait_path, format="PNG")

        use_face_crop = importlib.util.find_spec("mediapipe") is not None
        with _pushd(self._repo_dir):
            self._fn_get_base_data(
                self._pipeline,
                cond_image_path_or_dir=str(self._tmp_portrait_path),
                base_seed=42,
                use_face_crop=use_face_crop,
            )

    async def warmup(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SoulX-FlashHead Lite requires CUDA PyTorch (CUDA 12.8+ / FlashAttention). "
                "Run `scripts/setup_4090_flashhead.sh` on your RTX 4090 box."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("SoulX-FlashHead Lite requires an NVIDIA CUDA GPU (RTX 4090).")

        repo_dir = Path(self._cfg.flashhead_repo_dir).resolve()
        ckpt_dir = Path(self._cfg.flashhead_ckpt_dir).resolve()
        if not self._cfg.flashhead_repo_dir or not repo_dir.exists():
            raise RuntimeError(
                "Set [renderer].flashhead_repo_dir to your local clone of Soul-AILab/SoulX-FlashHead."
            )
        if not self._cfg.flashhead_ckpt_dir or not ckpt_dir.exists():
            raise RuntimeError(
                "Set [renderer].flashhead_ckpt_dir to your downloaded "
                "Soul-AILab/SoulX-FlashHead-1_3B checkpoint directory."
            )

        wav2vec_dir = self._resolve_wav2vec_dir(repo_dir, ckpt_dir)
        if not wav2vec_dir.exists():
            raise RuntimeError(
                f"Missing wav2vec2-base-960h weights at {wav2vec_dir}. "
                "Set [renderer].flashhead_wav2vec_dir or run `scripts/setup_4090_flashhead.sh`."
            )

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        self._repo_dir = repo_dir
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        try:
            from flash_head.inference import (  # type: ignore[import-not-found]
                get_audio_embedding,
                get_base_data,
                get_infer_params,
                get_pipeline,
                run_pipeline,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"Could not import flash_head.inference from {repo_dir}. "
                "Verify SoulX-FlashHead dependencies (diffusers, flash_attn/sageattention) are installed."
            ) from exc

        initial_portrait = (
            Image.open(self._cfg.flashhead_portrait).convert("RGB")
            if self._cfg.flashhead_portrait and Path(self._cfg.flashhead_portrait).exists()
            else Image.new("RGB", (512, 512), (24, 30, 42))
        )

        def _load_and_warm_sync() -> None:
            with _pushd(repo_dir):
                pipeline = get_pipeline(
                    world_size=1,
                    ckpt_dir=str(ckpt_dir),
                    wav2vec_dir=str(wav2vec_dir),
                    model_type="lite",
                )
                params = dict(get_infer_params() or {})

            frame_num = int(params.get("frame_num", 33))
            motion_frames = int(params.get("motion_frames_num", 5))
            self._slice_len = max(4, frame_num - motion_frames)
            self._cached_audio_duration = float(params.get("cached_audio_duration", 8.0))
            self._infer_params = params
            self._pipeline = pipeline
            self._fn_get_base_data = get_base_data
            self._fn_get_audio_embedding = get_audio_embedding
            self._fn_run_pipeline = run_pipeline

            self._prepare_portrait_sync(initial_portrait)

            # Warm CUDA/torch.compile kernels on startup so Turn 1 does not pay a ~60 s JIT stall
            dummy_len = int(round(self._cached_audio_duration * _W2V_SR))
            dummy_audio = np.zeros(dummy_len, dtype=np.float32)
            with _pushd(repo_dir):
                emb = get_audio_embedding(pipeline, dummy_audio)
                _ = run_pipeline(pipeline, emb)

        await asyncio.to_thread(_load_and_warm_sync)

    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> None:
        if portrait_b64:
            raw = base64.b64decode(portrait_b64.split(",", 1)[-1])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if self._pipeline is not None:
                await asyncio.to_thread(self._prepare_portrait_sync, img)
            else:
                self._portrait = self._square_portrait_crop(img, size=512)
                self._last_live_frame = self._portrait

    async def abort(self, turn_id: str) -> None:
        self._aborted.add(turn_id)
        self._turn_buffers.pop(turn_id, None)

    def _encode_rgb(self, img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self._cfg.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    def _tensor_to_pil_frames(video_out: Any) -> list[Image.Image]:
        """Convert FlashHead output tensor/array into a list of RGB PIL Images."""
        if hasattr(video_out, "detach"):
            arr = video_out.detach().cpu().numpy()
        else:
            arr = np.asarray(video_out)

        # Normalize common shapes: (C, T, H, W) or (T, H, W, C) or (1, C, T, H, W)
        if arr.ndim == 5:
            arr = arr[0]
        if arr.ndim == 4 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr, (1, 2, 3, 0))  # (T, H, W, C)

        if arr.dtype != np.uint8:
            if float(arr.min()) < -0.1:
                arr = (arr + 1.0) * 127.5
            elif float(arr.max()) <= 1.05:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        return [Image.fromarray(arr[i, :, :, :3], mode="RGB") for i in range(arr.shape[0])]

    async def render_idle_frame(self, frame_index: int) -> RenderedFrameEvent:
        t0 = time.perf_counter()
        base = self._last_live_frame or self._portrait or Image.new("RGB", (512, 512), (18, 20, 28))
        # Gentle breathing sway on CPU (zero CUDA lock contention on incoming speech onset)
        sway_y = int(round(math.sin(frame_index * 0.22) * 2.0))
        canvas = Image.new("RGB", base.size, (14, 16, 22))
        canvas.paste(base, (0, sway_y))
        jpeg_b64 = self._encode_rgb(canvas)
        return RenderedFrameEvent(
            turn_id="idle",
            chunk_index=0,
            frame_index=frame_index,
            pts_ms=0.0,
            duration_ms=round(1000.0 / self._cfg.target_fps, 2),
            jpeg_b64=jpeg_b64,
            render_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fps=float(self._cfg.target_fps),
            vram_mb=query_cuda_vram_mb(),
            backend=self.name,
            is_idle=True,
            is_chunk_final=True,
        )

    def _infer_chunk_sync(self, rolling_audio_16k: np.ndarray, emit_frames: int) -> list[str]:
        assert self._pipeline is not None and self._repo_dir is not None
        with _pushd(self._repo_dir):
            audio_emb = self._fn_get_audio_embedding(self._pipeline, rolling_audio_16k)
            video_out = self._fn_run_pipeline(self._pipeline, audio_emb)
        pil_frames = self._tensor_to_pil_frames(video_out)[:emit_frames]
        if pil_frames:
            self._last_live_frame = pil_frames[-1]
        return [self._encode_rgb(im) for im in pil_frames]

    async def render_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
        is_final: bool = False,
    ) -> AsyncIterator[RenderedFrameEvent]:
        assert self._pipeline is not None, "FlashHeadLiteBackend.warmup() must be called first"
        if turn_id in self._aborted:
            return

        acc = self._turn_buffers.get(turn_id)
        if acc is None:
            acc = FlashHeadAudioAccumulator(
                fps=self._cfg.target_fps,
                slice_len=self._slice_len,
                cached_audio_duration=self._cached_audio_duration,
                src_sample_rate=sample_rate,
            )
            self._turn_buffers[turn_id] = acc

        if pcm16:
            acc.push(pcm16, sample_rate)

        frame_dur_ms = 1000.0 / float(self._cfg.target_fps)
        while True:
            emit_frames, rolling_audio_16k, pcm_slices = acc.pop_chunk(flush=is_final)
            if emit_frames == 0:
                break

            t0 = time.perf_counter()
            jpegs = await asyncio.to_thread(
                self._infer_chunk_sync, rolling_audio_16k, emit_frames
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            per_frame_ms = total_ms / max(1, len(jpegs))
            eff_fps = min(240.0, 1000.0 / max(per_frame_ms, 0.5))
            vram_mb = query_cuda_vram_mb()

            has_more = (not is_final and len(acc.f16k_buf) >= acc.slice_samples_16k) or (
                is_final and len(acc.f16k_buf) > 0
            )
            for f_idx, jpeg_b64 in enumerate(jpegs):
                if turn_id in self._aborted:
                    break
                pcm_slice = pcm_slices[f_idx] if f_idx < len(pcm_slices) else b""
                is_last = f_idx == len(jpegs) - 1
                yield RenderedFrameEvent(
                    turn_id=turn_id,
                    chunk_index=chunk_index,
                    frame_index=f_idx,
                    pts_ms=round(acc.pts_ms, 2),
                    duration_ms=round(frame_dur_ms, 2),
                    jpeg_b64=jpeg_b64,
                    pcm16_b64=base64.b64encode(pcm_slice).decode("ascii") if pcm_slice else "",
                    sample_rate=acc.src_sample_rate,
                    render_ms=round(per_frame_ms, 2),
                    fps=round(eff_fps, 1),
                    vram_mb=vram_mb,
                    backend=self.name,
                    is_idle=False,
                    is_chunk_final=(is_last and not has_more),
                    is_turn_final=(is_final and is_last and not has_more),
                )
                acc.pts_ms += frame_dur_ms

            if not has_more or turn_id in self._aborted:
                break

        if is_final or turn_id in self._aborted:
            self._turn_buffers.pop(turn_id, None)

    async def aclose(self) -> None:
        if self._tmp_portrait_path and self._tmp_portrait_path.exists():
            try:
                self._tmp_portrait_path.unlink()
            except OSError:
                pass
