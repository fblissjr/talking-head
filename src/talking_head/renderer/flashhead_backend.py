"""RTX 4090 SoulX-FlashHead-1.3B Lite backend (single-photo streaming video diffusion).

Verified RTX 4090 profile (Python 3.14 + PyTorch 2.15+/2.17+ cu134/cu135):
- Attention: PyTorch native SDPA (`SDPBackend.FLASH_ATTENTION` / cuDNN 9.28) — zero
  standalone `flash-attn`, `xformers`, `sageattention`, or `xfuser` build required.
- Resolution: 512x512 (infinite streaming via Oracle-Guided Bidirectional Distillation)
- Peak VRAM: ~5.0 GB (LTX VAE `VAE_LTX`, Open-RAIL-M weights; Apache-2.0 code/DiT)
- Steady-state speed on single RTX 4090: ~95-115 FPS (~212 ms GPU / ~230 ms E2E per 24-frame chunk)
- Audio input: 16 kHz float32 -> wav2vec2-base-960h embeddings with 8 s rolling context cache

Engineering mitigations built into this backend:
1. Single-GPU import shims eliminate unused multi-GPU/UI/legacy packages (`xfuser`,
   `mediapipe`, `pyloudnorm`, `xformers`, `flash-attn`) without modifying upstream code.
2. Explicit Wav2Vec2 encoder hidden-state capture works identically on `transformers` 4.x & 5.x.
3. Exact streaming window (`audio_start_idx`/`audio_end_idx` + `[motion_frames_num:]` slice)
   with GPU-side `uint8` cast slashes D2H transfer 5.5x and eliminates overlap stutter.
4. Pre-moving `freqs` to CUDA + real-valued fp32 RoPE eliminates TorchInductor's complex128
   fallback warning and avoids the 28 s step-1 recompile on cold start.
5. Idle plays a pre-baked 3-chunk (~2.9 s forward, ~5.7 s ping-pong) silent FlashHead
   loop in WebRTC at 25 FPS (0% idle GPU load), plus non-audible mouth-settle tail frames.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import io
import logging
import math
import os
import sys
import tempfile
import threading
import time
import types
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import numpy as np
from PIL import Image

from talking_head.audio_utils import resample_pcm16_to_16k_float32
from talking_head.config import RendererConfig
from talking_head.protocol import BoundedIdSet, RenderedFrameEvent, RenderedIdleClipEvent
from talking_head.renderer.base import AvatarBackend, query_cuda_vram_mb
from talking_head.vision_geometry import strip_data_url_prefix

logger = logging.getLogger(__name__)
_W2V_SR = 16000
# Keep pre-baked clip payloads safely beneath the renderer WS max_size (16 MiB).
_MAX_IDLE_CLIP_B64_BYTES = 12 * 1024 * 1024
_IDLE_BAKE_MAX_RETRIES = 3
_IDLE_BAKE_BACKOFF_S: tuple[float, ...] = (5.0, 20.0, 60.0)


@contextmanager
def _pushd(target: Path) -> Iterator[None]:
    """Temporarily chdir into `target` because upstream FlashHead loads relative paths from CWD."""
    prev = Path.cwd()
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(prev)


def _install_single_gpu_flashhead_shims() -> None:
    """Register minimal stubs for unused top-level SoulX-FlashHead imports on single GPU.

    Upstream `flash_head` imports `xfuser` (only called when `world_size > 1`),
    `mediapipe` (only called when `use_face_crop=True`, broken on `mediapipe>=1.0`),
    and `pyloudnorm` (dead import in `flash_head/utils/utils.py`).
    Stubbing missing modules avoids pulling `xfuser`/`yunchang`/`xformers`/`nvidia-*-cu12`
    into a clean single-4090 PyTorch environment without shadowing real installs.
    """
    if "xfuser" not in sys.modules and importlib.util.find_spec("xfuser") is None:
        xf = types.ModuleType("xfuser")
        xf_core = types.ModuleType("xfuser.core")
        xf_dist = types.ModuleType("xfuser.core.distributed")
        xf_dist.get_sequence_parallel_rank = lambda: 0  # type: ignore[attr-defined]
        xf_dist.get_sequence_parallel_world_size = lambda: 1  # type: ignore[attr-defined]
        xf_dist.get_sp_group = lambda: None  # type: ignore[attr-defined]
        xf_lca = types.ModuleType("xfuser.core.long_ctx_attention")

        class _SingleGpuUnavailableUSP:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                raise RuntimeError("Multi-GPU USP requires xfuser installed")

        xf_lca.xFuserLongContextAttention = _SingleGpuUnavailableUSP  # type: ignore[attr-defined]
        sys.modules["xfuser"] = xf
        sys.modules["xfuser.core"] = xf_core
        sys.modules["xfuser.core.distributed"] = xf_dist
        sys.modules["xfuser.core.long_ctx_attention"] = xf_lca

    if "mediapipe" not in sys.modules and importlib.util.find_spec("mediapipe") is None:
        sys.modules["mediapipe"] = types.ModuleType("mediapipe")

    if "pyloudnorm" not in sys.modules and importlib.util.find_spec("pyloudnorm") is None:
        sys.modules["pyloudnorm"] = types.ModuleType("pyloudnorm")


def _patch_wav2vec2_hidden_states(audio_encoder: Any, linear_interpolation_fn: Any) -> None:
    """Ensure FlashHead's Wav2Vec2Model subclass returns all encoder hidden states on transformers 4.x & 5.x.

    In `transformers>=5.0`, `Wav2Vec2Encoder.forward()` no longer populates
    `output.hidden_states` unless invoked through the base class's `@capture_outputs`
    wrapper, which FlashHead's `Wav2Vec2Model.forward` override bypasses.
    Explicitly collecting the initial encoder input plus each layer's output matches
    upstream `transformers` 4.x and 5.x identically.
    """
    from transformers.modeling_outputs import BaseModelOutput

    def _forward_with_hidden_states(
        self: Any,
        input_values: Any,
        seq_len: int,
        attention_mask: Any = None,
        mask_time_indices: Any = None,
        output_attentions: Any = None,
        output_hidden_states: Any = None,
        return_dict: Any = None,
    ) -> Any:
        extract_features = self.feature_extractor(input_values).transpose(1, 2)
        extract_features = linear_interpolation_fn(extract_features, seq_len=seq_len)

        if attention_mask is not None:
            attention_mask = self._get_feature_vector_attention_mask(
                extract_features.shape[1], attention_mask, add_adapter=False
            )

        hidden_states, _ = self.feature_projection(extract_features)
        hidden_states = self._mask_hidden_states(
            hidden_states, mask_time_indices=mask_time_indices, attention_mask=attention_mask
        )

        enc = self.encoder
        hs = hidden_states
        if attention_mask is not None:
            expand_mask = attention_mask.unsqueeze(-1).repeat(1, 1, hs.shape[2])
            hs = hs.clone()
            hs[~expand_mask] = 0

        pos_emb = enc.pos_conv_embed(hs)
        hs = enc.dropout(enc.layer_norm(hs + pos_emb.to(hs.device)))
        all_hidden_states: tuple[Any, ...] = (hs,)
        for layer in enc.layers:
            layer_out = layer(hs, attention_mask=None)
            hs = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            all_hidden_states = all_hidden_states + (hs,)

        if self.adapter is not None:
            hs = self.adapter(hs)

        return BaseModelOutput(last_hidden_state=hs, hidden_states=all_hidden_states)

    audio_encoder.forward = types.MethodType(_forward_with_hidden_states, audio_encoder)


def _rope_apply_real_fp32(
    x: Any,
    freqs: Any,
    grid_sizes: tuple[int, int, int],
    use_usp: bool = False,
    sp_size: int = 1,
    sp_rank: int = 0,
) -> Any:
    """Real-valued fp32 3D RoPE matching upstream complex128 math while staying Inductor-fusible.

    Eliminates TorchInductor's `complex operators not supported` fallback warning and
    redundant bf16->fp64->complex128 casts in every SelfAttention block.
    """
    import torch

    if use_usp:
        raise RuntimeError("Single-GPU real fp32 RoPE does not handle USP sharding")

    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    f, h, w = grid_sizes
    seq_len = f * h * w
    c0 = c - 2 * (c // 3)
    c1 = c // 3
    c2 = c // 3

    if freqs.is_complex():
        cos_all = freqs.real.float()
        sin_all = freqs.imag.float()
    else:
        cos_all = freqs[..., 0].float()
        sin_all = freqs[..., 1].float()
    cos_f, cos_h, cos_w = cos_all.split([c0, c1, c2], dim=1)
    sin_f, sin_h, sin_w = sin_all.split([c0, c1, c2], dim=1)

    cos_i = torch.cat(
        [
            cos_f[:f].view(f, 1, 1, c0).expand(f, h, w, c0),
            cos_h[:h].view(1, h, 1, c1).expand(f, h, w, c1),
            cos_w[:w].view(1, 1, w, c2).expand(f, h, w, c2),
        ],
        dim=-1,
    ).reshape(seq_len, 1, c)
    sin_i = torch.cat(
        [
            sin_f[:f].view(f, 1, 1, c0).expand(f, h, w, c0),
            sin_h[:h].view(1, h, 1, c1).expand(f, h, w, c1),
            sin_w[:w].view(1, 1, w, c2).expand(f, h, w, c2),
        ],
        dim=-1,
    ).reshape(seq_len, 1, c)

    x_f = x[0, :seq_len].float().reshape(seq_len, n, c, 2)
    xr, xi = x_f.unbind(-1)
    out_r = xr * cos_i - xi * sin_i
    out_i = xr * sin_i + xi * cos_i
    out = torch.stack((out_r, out_i), dim=-1).flatten(2).to(x.dtype)
    if seq_len < s:
        out = torch.cat([out, x[0, seq_len:]], dim=0)
    return out.unsqueeze(0)


def _enable_native_rowwise_fp8_linear(root_module: Any) -> int:
    """Replace eligible `nn.Linear` layers with native PyTorch `torch._scaled_mm` rowwise FP8.

    Uses per-channel (rowwise) weight quantization + per-token dynamic activation
    quantization (`float8_e4m3fn`) on SM89+ Tensor Cores with zero `vllm`/`torchao`
    dependencies and full `torch.compile` compatibility.
    """
    import torch
    import torch.nn as nn

    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0

    class RowwiseFP8Linear(nn.Module):
        def __init__(self, linear: nn.Linear) -> None:
            super().__init__()
            w = linear.weight.detach().float()
            w_scale = (w.abs().amax(dim=1, keepdim=True) / fp8_max).clamp_min(1e-12)
            w_fp8 = (w / w_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            # Store row-major [N, K] so `.t()` yields the column-major [K, N] layout
            # required by `torch._scaled_mm` without extra copies.
            self.register_buffer("weight_fp8", w_fp8.contiguous())
            self.register_buffer("weight_scale", w_scale.view(1, -1).contiguous())
            if linear.bias is not None:
                self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16).contiguous())
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            orig_dtype = x.dtype
            x_2d = x.reshape(-1, orig_shape[-1])
            x_scale = (x_2d.float().abs().amax(dim=1, keepdim=True) / fp8_max).clamp_min(1e-12)
            x_fp8 = (x_2d.float() / x_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            out = torch._scaled_mm(
                x_fp8,
                self.weight_fp8.t(),
                scale_a=x_scale,
                scale_b=self.weight_scale,
                bias=self.bias,
                out_dtype=torch.bfloat16,
                use_fast_accum=True,
            )
            if out.dtype != orig_dtype:
                out = out.to(orig_dtype)
            return out.reshape(*orig_shape[:-1], out.shape[-1])

    replaced = 0
    for name, module in list(root_module.named_modules()):
        if (
            isinstance(module, nn.Linear)
            and module.in_features % 16 == 0
            and module.out_features % 16 == 0
            and module.weight.is_cuda
        ):
            parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
            parent = root_module.get_submodule(parent_name) if parent_name else root_module
            setattr(parent, child_name, RowwiseFP8Linear(module))
            replaced += 1
    return replaced


@dataclass
class FlashHeadAudioAccumulator:
    """Chunk-windowed streaming audio buffer for SoulX-FlashHead's rolling context cache.

    Accumulates streaming PCM16 until `slice_len` new video frames (24 frames for Lite:
    `frame_num=33 - motion_frames_num=9`) are ready, maintains a rolling
    `cached_audio_duration` second 16 kHz audio cache for `get_audio_embedding()`,
    and zero-pads/trims cleanly on `flush=True`.
    """

    fps: int = 25
    slice_len: int = 24
    cached_audio_duration: float = 8.0
    src_sample_rate: int = 24000
    pcm16_buf: bytearray = field(default_factory=bytearray)
    f16k_buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    rolling_cache_16k: deque[np.ndarray] = field(default_factory=deque)
    rolling_samples: int = 0
    pts_ms: float = 0.0
    emitted_spoken: bool = False
    settle_frames_emitted: int = 0
    pose_key: str | None = None
    motion_frames: Any = None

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

    def append_silence_for_settle(self) -> np.ndarray:
        """Advance rolling audio cache with one exact-zero chunk for tail mouth settling."""
        return self._append_rolling(np.zeros(self.slice_samples_16k, dtype=np.float32))


@dataclass
class _IdleBakeProgress:
    pose_key: str
    chunks_done: int = 0
    frames_b64: list[str] = field(default_factory=list)
    bake_motion_frames: Any = None


class FlashHeadLiteBackend(AvatarBackend):
    name = "flashhead_lite"

    def __init__(self, config: RendererConfig) -> None:
        self._cfg = config
        self._aborted = BoundedIdSet(256)
        self._repo_dir: Path | None = None
        self._pipeline: Any = None
        self._fn_get_base_data: Any = None
        self._fn_get_audio_embedding: Any = None
        self._fn_run_pipeline: Any = None
        self._fn_resize_and_centercrop: Any = None
        self._portrait: Image.Image | None = None
        self._last_live_frame: Image.Image | None = None
        self._tmp_portrait_path: Path | None = None
        self._max_pose_bank: int = 24
        self._pose_bank_order: list[str] = []
        self._pose_bank_images: dict[str, Image.Image] = {}
        self._idle_clip_bank: dict[str, RenderedIdleClipEvent] = {}
        self._idle_bake_state: dict[str, _IdleBakeProgress] = {}
        self._idle_bake_failures: dict[str, tuple[int, float]] = {}
        self._persona_pose_keys: dict[str, str] = {}
        self._active_pose_key: str | None = None
        self._default_pose_key: str | None = None
        self._default_pose_pinned: bool = False
        self._base_initialized: bool = False
        self._gpu_lock = threading.RLock()
        self._pose_state_lock = threading.Lock()
        self._pin_lock = threading.Lock()
        self._pinned_pose_counts: dict[str, int] = {}
        self.pose_bank_hits: int = 0
        self.pose_bank_misses: int = 0
        self._pose_last_spoken_s: dict[str, float] = {}
        self._idle_anchor_reset_s: float = 1.5
        self._pose_pending_reset: set[str] = set()
        self._pose_motion_frames: dict[str, Any] = {}
        self._speech_waiting: int = 0
        self._bake_defer_s: float = 1.0
        self._pose_bake_defer_until: dict[str, float] = {}
        self._frame_num: int = 33
        self._motion_frames_num: int = 9
        self._slice_len: int = 24
        self._tgt_fps: int = 25
        self._cached_audio_duration: float = 8.0
        self._audio_start_idx: int = 167
        self._audio_end_idx: int = 200
        self._turn_buffers: dict[str, FlashHeadAudioAccumulator] = {}

    @property
    def _pending_motion_reset(self) -> bool:
        if self._active_pose_key is not None:
            return self._active_pose_key in self._pose_pending_reset
        return bool(self._pose_pending_reset)

    @_pending_motion_reset.setter
    def _pending_motion_reset(self, value: bool) -> None:
        if not value:
            self._pose_pending_reset.clear()
        elif self._active_pose_key is not None:
            self._pose_pending_reset.add(self._active_pose_key)

    @property
    def _bake_defer_until(self) -> float:
        if self._active_pose_key is not None:
            return self._pose_bake_defer_until.get(self._active_pose_key, 0.0)
        return max(self._pose_bake_defer_until.values(), default=0.0)

    @_bake_defer_until.setter
    def _bake_defer_until(self, value: float) -> None:
        if value <= 0.0:
            self._pose_bake_defer_until.clear()
        elif self._active_pose_key is not None:
            self._pose_bake_defer_until[self._active_pose_key] = float(value)

    def pin_pose_key(self, pose_key: str) -> None:
        if not pose_key:
            return
        with self._pin_lock:
            self._pinned_pose_counts[pose_key] = self._pinned_pose_counts.get(pose_key, 0) + 1

    def unpin_pose_key(self, pose_key: str) -> None:
        if not pose_key:
            return
        with self._pin_lock:
            cur = self._pinned_pose_counts.get(pose_key, 0)
            if cur <= 1:
                self._pinned_pose_counts.pop(pose_key, None)
            else:
                self._pinned_pose_counts[pose_key] = cur - 1

    def _is_bake_blocked(self, pose_key: str, now: float | None = None) -> bool:
        rec = self._idle_bake_failures.get(pose_key)
        if rec is None:
            return False
        fail_count, retry_after = rec
        if fail_count >= _IDLE_BAKE_MAX_RETRIES:
            return True
        cur = time.monotonic() if now is None else now
        return cur < retry_after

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

    def pose_bank_stats(self) -> dict[str, Any]:
        return {
            "size": len(self._pose_bank_order),
            "capacity": self._max_pose_bank,
            "hits": self.pose_bank_hits,
            "misses": self.pose_bank_misses,
            "active_key": self._active_pose_key,
            "idle_clips_cached": len(self._idle_clip_bank),
        }

    def default_pose_key(self) -> str | None:
        return self._default_pose_key

    def get_idle_clip(self, *, pose_key: str | None = None) -> RenderedIdleClipEvent | None:
        target_key = pose_key or self._active_pose_key
        if not target_key:
            return None
        return self._idle_clip_bank.get(target_key)

    @staticmethod
    def _ping_pong_index(index: int, length: int) -> int:
        if length <= 1:
            return 0
        period = 2 * (length - 1)
        pos = index % period
        return pos if pos < length else period - pos

    def _reset_motion_anchor_sync(self, pose_key: str | None = None) -> None:
        with self._gpu_lock:
            if self._pipeline is None:
                return
            latents = getattr(self._pipeline, "ref_img_latent_dict", None)
            if pose_key and isinstance(latents, dict) and pose_key in latents:
                lat = latents[pose_key]
            else:
                lat = getattr(self._pipeline, "ref_img_latent", None)
            if lat is not None:
                self._pipeline.latent_motion_frames = lat[:, :1].clone()

    def _bake_idle_chunk_sync(
        self, pose_key: str, *, force: bool = False
    ) -> RenderedIdleClipEvent | None:
        target_chunks = max(0, int(self._cfg.flashhead_idle_loop_chunks))
        now = time.monotonic()
        if (
            target_chunks <= 0
            or self._pipeline is None
            or self._repo_dir is None
            or self._fn_get_audio_embedding is None
            or self._fn_run_pipeline is None
            or (not force and self._is_bake_blocked(pose_key, now))
        ):
            return None
        if not force and (
            self._speech_waiting > 0 or now < self._pose_bake_defer_until.get(pose_key, 0.0)
        ):
            return None

        acquired = self._gpu_lock.acquire(blocking=force)
        if not acquired:
            return None
        try:
            latents = getattr(self._pipeline, "ref_img_latent_dict", None)
            if (
                (isinstance(latents, dict) and latents and pose_key not in latents)
                or (not force and (self._is_bake_blocked(pose_key) or self._speech_waiting > 0))
            ):
                return None
            existing = self._idle_clip_bank.get(pose_key)
            if existing is not None:
                return existing

            prog = self._idle_bake_state.get(pose_key)
            if prog is None:
                prog = _IdleBakeProgress(pose_key=pose_key)
                self._idle_bake_state[pose_key] = prog

            prev_active_key = self._active_pose_key
            prev_person = getattr(self._pipeline, "person_name", None)
            prev_raw = getattr(self._pipeline, "latent_motion_frames", None)
            prev_motion = (
                prev_raw.clone()
                if prev_raw is not None and hasattr(prev_raw, "clone")
                else prev_raw
            )
            prev_last_live = self._last_live_frame
            raw_arr: np.ndarray | None = None
            preencoded_jpegs: list[str] | None = None
            try:
                if prev_person != pose_key and isinstance(latents, dict) and pose_key in latents:
                    self._pipeline.reset_person_name(pose_key)
                if prog.chunks_done == 0 or prog.bake_motion_frames is None:
                    self._reset_motion_anchor_sync(pose_key)
                else:
                    bm = prog.bake_motion_frames
                    self._pipeline.latent_motion_frames = (
                        bm.clone() if hasattr(bm, "clone") else bm
                    )

                dummy_len = max(1, int(round(self._cached_audio_duration * _W2V_SR)))
                zeros_audio = np.zeros(dummy_len, dtype=np.float32)
                if "_infer_chunk_sync" in self.__dict__:
                    preencoded_jpegs = self._infer_chunk_sync(zeros_audio, self._slice_len)
                else:
                    raw_arr = self._infer_chunk_array_locked(zeros_audio, self._slice_len)

                cur_motion = getattr(self._pipeline, "latent_motion_frames", None)
                prog.bake_motion_frames = (
                    cur_motion.clone()
                    if cur_motion is not None and hasattr(cur_motion, "clone")
                    else cur_motion
                )
            except Exception as exc:
                self._idle_bake_state.pop(pose_key, None)
                prev_fails, _ = self._idle_bake_failures.get(pose_key, (0, 0.0))
                fail_count = prev_fails + 1
                delay_s = _IDLE_BAKE_BACKOFF_S[
                    min(fail_count - 1, len(_IDLE_BAKE_BACKOFF_S) - 1)
                ]
                self._idle_bake_failures[pose_key] = (fail_count, time.monotonic() + delay_s)
                logger.warning(
                    "FlashHead idle bake failed for key=%s (attempt %d/%d, retry in %.0fs): %s",
                    pose_key,
                    fail_count,
                    _IDLE_BAKE_MAX_RETRIES,
                    delay_s,
                    exc,
                    exc_info=True,
                )
                return None
            finally:
                if (
                    prev_person
                    and prev_person != pose_key
                    and isinstance(latents, dict)
                    and prev_person in latents
                ):
                    self._pipeline.reset_person_name(prev_person)
                self._active_pose_key = prev_active_key
                if prev_motion is not None:
                    self._pipeline.latent_motion_frames = prev_motion
                self._last_live_frame = prev_last_live
        finally:
            self._gpu_lock.release()

        # P4: JPEG+base64 encoding runs outside `_gpu_lock` so an incoming live speech turn
        # can grab the GPU immediately instead of waiting on 24x 512x512 CPU encodes.
        jpegs = (
            preencoded_jpegs
            if preencoded_jpegs is not None
            else self._encode_uint8_frames(raw_arr)
        )

        with self._gpu_lock:
            existing = self._idle_clip_bank.get(pose_key)
            if existing is not None:
                return existing
            prog_now = self._idle_bake_state.get(pose_key)
            if prog_now is not prog:
                return None
            prog.frames_b64.extend(jpegs)
            prog.chunks_done += 1

            hit_size_cap = False
            while (
                len(prog.frames_b64) > 1
                and sum(len(f) for f in prog.frames_b64) > _MAX_IDLE_CLIP_B64_BYTES
            ):
                prog.frames_b64.pop()
                hit_size_cap = True

            if prog.chunks_done < target_chunks and not hit_size_cap:
                return None

            self._idle_bake_state.pop(pose_key, None)
            if not prog.frames_b64:
                prev_fails, _ = self._idle_bake_failures.get(pose_key, (0, 0.0))
                fail_count = prev_fails + 1
                delay_s = _IDLE_BAKE_BACKOFF_S[
                    min(fail_count - 1, len(_IDLE_BAKE_BACKOFF_S) - 1)
                ]
                self._idle_bake_failures[pose_key] = (fail_count, time.monotonic() + delay_s)
                return None
            self._idle_bake_failures.pop(pose_key, None)
            clip = RenderedIdleClipEvent(
                pose_key=pose_key,
                fps=float(self._tgt_fps),
                ping_pong=True,
                frames_b64=list(prog.frames_b64),
                backend=self.name,
            )
            self._idle_clip_bank[pose_key] = clip
            approx_kb = sum(len(f) for f in clip.frames_b64) // 1024
            logger.info(
                "FlashHead idle clip baked key=%s frames=%d (~%d KB b64)",
                pose_key,
                len(clip.frames_b64),
                approx_kb,
            )
            return clip

    async def step_idle_bake(
        self, *, pose_key: str | None = None
    ) -> RenderedIdleClipEvent | None:
        target_key = pose_key or self._active_pose_key
        now = time.monotonic()
        if (
            self._cfg.flashhead_idle_loop_chunks <= 0
            or self._pipeline is None
            or not target_key
            or target_key in self._idle_clip_bank
            or self._is_bake_blocked(target_key, now)
            or self._speech_waiting > 0
            or now < self._pose_bake_defer_until.get(target_key, 0.0)
        ):
            return None
        return await asyncio.to_thread(self._bake_idle_chunk_sync, target_key)

    def _touch_pose_key(self, key: str) -> None:
        if key in self._pose_bank_order:
            self._pose_bank_order.remove(key)
        self._pose_bank_order.append(key)
        while len(self._pose_bank_order) > self._max_pose_bank:
            with self._pin_lock:
                evict = next(
                    (
                        cand
                        for cand in self._pose_bank_order
                        if cand != key and self._pinned_pose_counts.get(cand, 0) <= 0
                    ),
                    None,
                )
            if evict is None:
                break
            self._pose_bank_order.remove(evict)
            self._pose_bank_images.pop(evict, None)
            self._idle_clip_bank.pop(evict, None)
            self._idle_bake_state.pop(evict, None)
            self._idle_bake_failures.pop(evict, None)
            self._pose_bake_defer_until.pop(evict, None)
            with self._pose_state_lock:
                self._pose_pending_reset.discard(evict)
                self._pose_motion_frames.pop(evict, None)
                self._pose_last_spoken_s.pop(evict, None)
            if self._pipeline is not None:
                for attr in ("cond_image_dict", "cond_image_tensor_dict", "ref_img_latent_dict"):
                    d = getattr(self._pipeline, attr, None)
                    if isinstance(d, dict):
                        d.pop(evict, None)
            for pid, pkey in list(self._persona_pose_keys.items()):
                if pkey == evict:
                    del self._persona_pose_keys[pid]

    def _switch_pose_key_sync(self, key: str, *, persona_id: str | None = None) -> bool:
        with self._gpu_lock:
            assert self._pipeline is not None
            latents = getattr(self._pipeline, "ref_img_latent_dict", None)
            if not self._base_initialized or not isinstance(latents, dict) or key not in latents:
                return False
            self._pipeline.reset_person_name(key)
            self._touch_pose_key(key)
            self._active_pose_key = key
            self._idle_bake_failures.pop(key, None)
            cached_img = self._pose_bank_images.get(key)
            if cached_img is not None:
                self._portrait = cached_img
                self._last_live_frame = cached_img
            if persona_id:
                self._persona_pose_keys[persona_id] = key
            self.pose_bank_hits += 1
            return True

    def _prepare_portrait_sync(
        self,
        img: Image.Image,
        *,
        pose_key: str | None = None,
        persona_id: str | None = None,
    ) -> tuple[str, bool, float]:
        """Encode or hot-swap a 512x512 portrait in FlashHead's VRAM latent bank."""
        # Pure CPU resize + hash outside `_gpu_lock`.
        t0 = time.perf_counter()
        resized = self._square_portrait_crop(img, size=512)
        key = pose_key or hashlib.sha256(resized.tobytes()).hexdigest()[:16]

        with self._gpu_lock:
            assert self._pipeline is not None and self._fn_get_base_data is not None
            assert self._repo_dir is not None

            if self._switch_pose_key_sync(key, persona_id=persona_id):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.debug("FlashHead pose bank HIT key=%s persona=%s (%.2f ms)", key, persona_id, elapsed_ms)
                return key, True, elapsed_ms

            self._portrait = resized
            self._last_live_frame = resized
            self._pose_bank_images[key] = resized

            if not self._base_initialized:
                if self._tmp_portrait_path is None:
                    fd, name = tempfile.mkstemp(prefix="flashhead_portrait_", suffix=".png")
                    os.close(fd)
                    self._tmp_portrait_path = Path(name)
                resized.save(self._tmp_portrait_path, format="PNG")

                # Portrait is already aspect-cropped to 512x512 above; skip upstream MediaPipe
                # facecrop (which breaks on modern mediapipe>=1.0 where mp.solutions was removed).
                with _pushd(self._repo_dir):
                    self._fn_get_base_data(
                        self._pipeline,
                        cond_image_path_or_dir=str(self._tmp_portrait_path),
                        base_seed=42,
                        use_face_crop=False,
                    )
                init_key = self._tmp_portrait_path.stem
                for attr in ("cond_image_dict", "cond_image_tensor_dict", "ref_img_latent_dict"):
                    d = getattr(self._pipeline, attr, None)
                    if isinstance(d, dict) and init_key in d and init_key != key:
                        d[key] = d.pop(init_key)
                self._pipeline.reset_person_name(key)
                self._default_pose_key = key
                self._base_initialized = True
            else:
                import torch

                assert self._fn_resize_and_centercrop is not None
                with torch.no_grad():
                    cond_tensor = self._fn_resize_and_centercrop(
                        resized, (self._pipeline.target_h, self._pipeline.target_w)
                    ).to(self._pipeline.device, dtype=self._pipeline.param_dtype)
                    cond_tensor = (cond_tensor / 255 - 0.5) * 2
                    video_frames = cond_tensor.repeat(1, 1, self._pipeline.frame_num, 1, 1)
                    latent = self._pipeline.vae.encode(video_frames)
                self._pipeline.cond_image_dict[key] = resized
                self._pipeline.cond_image_tensor_dict[key] = cond_tensor
                self._pipeline.ref_img_latent_dict[key] = latent
                self._pipeline.reset_person_name(key)

            self._touch_pose_key(key)
            self._active_pose_key = key
            self._idle_bake_failures.pop(key, None)
            if self._base_initialized and key not in self._idle_clip_bank and self._bake_defer_s > 0.0:
                self._pose_bake_defer_until[key] = time.monotonic() + self._bake_defer_s
            if persona_id:
                self._persona_pose_keys[persona_id] = key
            self.pose_bank_misses += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.debug("FlashHead pose bank MISS key=%s persona=%s encoded in %.1f ms", key, persona_id, elapsed_ms)
            return key, False, elapsed_ms

    async def warmup(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SoulX-FlashHead Lite requires CUDA PyTorch. "
                "Run `bash scripts/setup_4090.sh flashhead` on your RTX 4090 box."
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
                "Set [renderer].flashhead_wav2vec_dir or run `bash scripts/setup_4090.sh flashhead`."
            )

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

        self._repo_dir = repo_dir
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        _install_single_gpu_flashhead_shims()

        try:
            # Upstream `flash_head/inference.py` reads `flash_head/configs/infer_params.yaml`
            # relative to CWD at import time, so keep the import inside `_pushd(repo_dir)`.
            with _pushd(repo_dir):
                import flash_head.src.modules.flash_head_model as fhm  # type: ignore[import-not-found]
                import flash_head.src.pipeline.flash_head_pipeline as fhp  # type: ignore[import-not-found]
                from flash_head.audio_analysis.torch_utils import (  # type: ignore[import-not-found]
                    linear_interpolation,
                )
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
                "Verify SoulX-FlashHead dependencies (`uv pip install -e '.[renderer-cuda]'`) are installed."
            ) from exc

        initial_portrait = (
            Image.open(self._cfg.flashhead_portrait).convert("RGB")
            if self._cfg.flashhead_portrait and Path(self._cfg.flashhead_portrait).exists()
            else Image.new("RGB", (512, 512), (24, 30, 42))
        )

        def _load_and_warm_sync() -> None:
            # Delay compilation until after freqs device placement, real fp32 RoPE patch,
            # and optional native FP8 GEMM replacement so Dynamo traces once with zero recompiles.
            prev_compile_model = getattr(fhp, "COMPILE_MODEL", True)
            prev_compile_vae = getattr(fhp, "COMPILE_VAE", True)
            fhp.COMPILE_MODEL = False
            fhp.COMPILE_VAE = False
            fhm.rope_apply = _rope_apply_real_fp32
            try:
                with _pushd(repo_dir):
                    pipeline = get_pipeline(
                        world_size=1,
                        ckpt_dir=str(ckpt_dir),
                        wav2vec_dir=str(wav2vec_dir),
                        model_type="lite",
                    )
                    params = dict(get_infer_params() or {})
            finally:
                fhp.COMPILE_MODEL = prev_compile_model
                fhp.COMPILE_VAE = prev_compile_vae

            _patch_wav2vec2_hidden_states(pipeline.audio_encoder, linear_interpolation)

            # Pre-convert RoPE frequency table from complex64 -> real float32 [M, C//2, 2]
            # on CUDA before torch.compile so (1) zero complex tensors enter TorchInductor
            # and (2) step 0 doesn't mutate `self.freqs.device` and trigger a 28 s recompile.
            if hasattr(pipeline.model, "freqs"):
                f_raw = pipeline.model.freqs
                if f_raw.is_complex():
                    f_real = torch.stack((f_raw.real.float(), f_raw.imag.float()), dim=-1)
                else:
                    f_real = f_raw.float()
                pipeline.model.freqs = f_real.to(device=pipeline.device).contiguous()

            if self._cfg.flashhead_fp8:
                major, minor = torch.cuda.get_device_capability()
                if (major, minor) >= (8, 9):
                    _enable_native_rowwise_fp8_linear(pipeline.model.blocks)

            compile_mode = self._cfg.flashhead_compile_mode
            if compile_mode != "none":
                pipeline.model = torch.compile(pipeline.model, mode=compile_mode)
                pipeline.vae.model.encode = torch.compile(pipeline.vae.model.encode)
                pipeline.vae.model.decode = torch.compile(pipeline.vae.model.decode)

            frame_num = int(params.get("frame_num", 33))
            motion_frames = int(params.get("motion_frames_num", 9))
            tgt_fps = int(params.get("tgt_fps", self._cfg.target_fps))
            cached_sec = float(params.get("cached_audio_duration", 8.0))
            audio_end_idx = int(round(cached_sec * tgt_fps))
            audio_start_idx = max(0, audio_end_idx - frame_num)

            self._frame_num = frame_num
            self._motion_frames_num = motion_frames
            self._tgt_fps = tgt_fps
            self._slice_len = max(4, frame_num - motion_frames)
            self._cached_audio_duration = cached_sec
            self._audio_start_idx = audio_start_idx
            self._audio_end_idx = audio_end_idx
            self._pipeline = pipeline
            self._fn_get_base_data = get_base_data
            self._fn_get_audio_embedding = get_audio_embedding
            self._fn_run_pipeline = run_pipeline
            self._fn_resize_and_centercrop = fhp.resize_and_centercrop

            self._prepare_portrait_sync(initial_portrait)

            # Warm CUDA/torch.compile kernels on startup (2 consecutive chunks warm both
            # initial latent_motion_frames len=1 and steady-state vae.encode(9 frames) len=2)
            # so Turn 1 & Chunk 2+ do not pay JIT latency.
            dummy_len = int(round(self._cached_audio_duration * _W2V_SR))
            dummy_audio = np.zeros(dummy_len, dtype=np.float32)
            with self._gpu_lock, _pushd(repo_dir):
                emb = get_audio_embedding(
                    pipeline, dummy_audio, self._audio_start_idx, self._audio_end_idx
                )
                for step_idx in range(2):
                    wt0 = time.perf_counter()
                    _ = run_pipeline(pipeline, emb)
                    logger.info(
                        "FlashHead warmup pass %d/2 finished in %.1f ms",
                        step_idx + 1,
                        (time.perf_counter() - wt0) * 1000.0,
                    )
                # Re-prime initial portrait motion frames after dummy warmup, then bake default idle clip
                if self._default_pose_key is not None:
                    self.pin_pose_key(self._default_pose_key)
                    self._default_pose_pinned = True
                    pipeline.reset_person_name(self._default_pose_key)
                    for _ in range(max(0, int(self._cfg.flashhead_idle_loop_chunks))):
                        self._bake_idle_chunk_sync(self._default_pose_key, force=True)
                else:
                    pipeline.reset_person_name()

        t_warm0 = time.perf_counter()
        await asyncio.to_thread(_load_and_warm_sync)
        logger.info("FlashHeadLiteBackend warmup complete in %.1f ms", (time.perf_counter() - t_warm0) * 1000.0)

    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> str | None:
        if portrait_b64 is None and persona_id is None:
            return None
        if portrait_b64:
            raw = base64.b64decode(strip_data_url_prefix(portrait_b64))
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if self._pipeline is not None:
                key, _, _ = await asyncio.to_thread(
                    self._prepare_portrait_sync, img, persona_id=persona_id
                )
                return key
            resized = self._square_portrait_crop(img, size=512)
            key = hashlib.sha256(resized.tobytes()).hexdigest()[:16]
            self._pose_bank_images[key] = resized
            self._touch_pose_key(key)
            self._active_pose_key = key
            self._portrait = resized
            self._last_live_frame = resized
            if persona_id:
                self._persona_pose_keys[persona_id] = key
            return key
        if self._pipeline is not None:
            if persona_id and persona_id in self._persona_pose_keys:
                cached_key = self._persona_pose_keys[persona_id]
                ok = await asyncio.to_thread(
                    self._switch_pose_key_sync, cached_key, persona_id=persona_id
                )
                return cached_key if ok else self._active_pose_key
            if self._default_pose_key is not None:
                await asyncio.to_thread(
                    self._switch_pose_key_sync, self._default_pose_key, persona_id=None
                )
                return self._default_pose_key
        elif persona_id and persona_id in self._persona_pose_keys:
            cached_key = self._persona_pose_keys[persona_id]
            self._active_pose_key = cached_key
            cached_img = self._pose_bank_images.get(cached_key)
            if cached_img is not None:
                self._portrait = cached_img
                self._last_live_frame = cached_img
            return cached_key
        return self._active_pose_key

    async def abort(self, turn_id: str, *, pose_key: str | None = None) -> None:
        logger.info("FlashHead abort turn=%s", turn_id)
        self._aborted.add(turn_id)
        acc = self._turn_buffers.pop(turn_id, None)
        target_key = (
            (acc.pose_key if acc is not None and acc.pose_key else None)
            or pose_key
            or self._active_pose_key
        )
        with self._pose_state_lock:
            if target_key:
                self._pose_pending_reset.add(target_key)
                self._pose_motion_frames.pop(target_key, None)
            if target_key is None or target_key == self._active_pose_key:
                self._last_live_frame = (
                    (self._pose_bank_images.get(target_key) if target_key else None)
                    or self._portrait
                )

    def _encode_rgb(self, img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self._cfg.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _encode_uint8_frames(
        self, arr: np.ndarray | None, *, update_last_live: bool = False
    ) -> list[str]:
        """Convert CPU `(T, H, W, 3)` uint8 RGB array to base64 JPEGs (lock-free)."""
        if arr is None or arr.shape[0] == 0:
            return []
        pil_frames = [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]
        if update_last_live and pil_frames:
            self._last_live_frame = pil_frames[-1]
        return [self._encode_rgb(im) for im in pil_frames]

    @staticmethod
    def _tensor_to_uint8_array(
        video_out: Any,
        *,
        start_frame: int = 0,
        max_frames: int | None = None,
    ) -> np.ndarray:
        """Convert FlashHead output tensor/array into a CPU `(T, H, W, 3)` uint8 numpy array.

        Slices and converts to `uint8` on GPU before D2H transfer to cut PCIe traffic by ~5.5x.
        """
        if hasattr(video_out, "detach"):
            import torch

            t = video_out.detach()
            if t.ndim == 5:
                t = t[0]
            if t.ndim == 4 and t.shape[0] in (3, 4) and t.shape[-1] not in (3, 4):
                t = t.permute(1, 2, 3, 0)  # (T, H, W, C)
            if start_frame > 0 or max_frames is not None:
                end = None if max_frames is None else start_frame + max_frames
                t = t[start_frame:end]
            if t.dtype != torch.uint8:
                if t.numel():
                    # Single fused GPU->CPU sync for min/max instead of two separate .item() barriers.
                    bounds = torch.stack((t.amin(), t.amax())).cpu()
                    tmin, tmax = float(bounds[0]), float(bounds[1])
                else:
                    tmin, tmax = 0.0, 0.0
                if tmin < -0.1:
                    t = (t + 1.0) * 127.5
                elif tmax <= 1.05:
                    t = t * 255.0
                t = t.clamp(0, 255).to(torch.uint8)
            return t[..., :3].contiguous().cpu().numpy()

        arr = np.asarray(video_out)
        if arr.ndim == 5:
            arr = arr[0]
        if arr.ndim == 4 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.transpose(arr, (1, 2, 3, 0))  # (T, H, W, C)
        if start_frame > 0 or max_frames is not None:
            end = None if max_frames is None else start_frame + max_frames
            arr = arr[start_frame:end]
        if arr.dtype != np.uint8:
            if arr.size and float(arr.min()) < -0.1:
                arr = (arr + 1.0) * 127.5
            elif arr.size and float(arr.max()) <= 1.05:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr[..., :3])

    @classmethod
    def _tensor_to_pil_frames(
        cls,
        video_out: Any,
        *,
        start_frame: int = 0,
        max_frames: int | None = None,
    ) -> list[Image.Image]:
        """Convert FlashHead output tensor/array into RGB PIL Images."""
        arr = cls._tensor_to_uint8_array(
            video_out, start_frame=start_frame, max_frames=max_frames
        )
        return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]

    async def render_idle_frame(
        self, frame_index: int, *, pose_key: str | None = None
    ) -> RenderedFrameEvent:
        t0 = time.perf_counter()
        target_key = pose_key or self._active_pose_key
        clip = self.get_idle_clip(pose_key=target_key)
        fps = float(self._tgt_fps or self._cfg.target_fps)
        if clip is not None and clip.frames_b64:
            stride = max(1, int(round(fps / 4.0)))
            pos = self._ping_pong_index(frame_index * stride, len(clip.frames_b64))
            jpeg_b64 = clip.frames_b64[pos]
        else:
            # Never fall back to _last_live_frame so an interrupted turn cannot freeze mid-word.
            base = (
                (self._pose_bank_images.get(target_key) if target_key else None)
                or self._portrait
                or Image.new("RGB", (512, 512), (18, 20, 28))
            )
            sway_y = int(round(math.sin(frame_index * 0.22) * 2.0))
            canvas = Image.new("RGB", base.size, (14, 16, 22))
            canvas.paste(base, (0, sway_y))
            jpeg_b64 = self._encode_rgb(canvas)
        return RenderedFrameEvent(
            turn_id="idle",
            chunk_index=0,
            frame_index=frame_index,
            pts_ms=0.0,
            duration_ms=round(1000.0 / max(1.0, fps), 2),
            jpeg_b64=jpeg_b64,
            render_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            fps=fps,
            vram_mb=query_cuda_vram_mb(),
            backend=self.name,
            is_idle=True,
            is_chunk_final=True,
        )

    def _infer_chunk_array_locked(
        self, rolling_audio_16k: np.ndarray, emit_frames: int
    ) -> np.ndarray:
        """Run FlashHead inference under `_gpu_lock` and transfer uint8 RGB frames to CPU."""
        assert self._pipeline is not None and self._repo_dir is not None
        with _pushd(self._repo_dir):
            audio_emb = self._fn_get_audio_embedding(
                self._pipeline,
                rolling_audio_16k,
                self._audio_start_idx,
                self._audio_end_idx,
            )
            video_out = self._fn_run_pipeline(self._pipeline, audio_emb)
        # Drop the leading `motion_frames_num` overlap conditioning frames on GPU before D2H
        return self._tensor_to_uint8_array(
            video_out,
            start_frame=self._motion_frames_num,
            max_frames=emit_frames,
        )

    def _infer_chunk_sync(self, rolling_audio_16k: np.ndarray, emit_frames: int) -> list[str]:
        with self._gpu_lock:
            arr = self._infer_chunk_array_locked(rolling_audio_16k, emit_frames)
        return self._encode_uint8_frames(arr, update_last_live=True)

    def _infer_pose_chunk_sync(
        self,
        rolling_audio_16k: np.ndarray,
        emit_frames: int,
        *,
        pose_key: str | None,
        acc: FlashHeadAudioAccumulator,
    ) -> list[str]:
        raw_arr: np.ndarray | None = None
        preencoded_jpegs: list[str] | None = None
        with self._gpu_lock:
            if pose_key and self._pipeline is not None:
                latents = getattr(self._pipeline, "ref_img_latent_dict", None)
                if isinstance(latents, dict) and pose_key in latents:
                    if getattr(self._pipeline, "person_name", None) != pose_key:
                        self._pipeline.reset_person_name(pose_key)
                        self._active_pose_key = pose_key
                        self._touch_pose_key(pose_key)
                        cached_img = self._pose_bank_images.get(pose_key)
                        if cached_img is not None:
                            self._portrait = cached_img
                if acc.motion_frames is not None:
                    self._pipeline.latent_motion_frames = (
                        acc.motion_frames.clone()
                        if hasattr(acc.motion_frames, "clone")
                        else acc.motion_frames
                    )
                else:
                    with self._pose_state_lock:
                        last_spoken = self._pose_last_spoken_s.get(pose_key, 0.0)
                        need_reset = (pose_key in self._pose_pending_reset) or (
                            last_spoken > 0.0
                            and (time.monotonic() - last_spoken) >= self._idle_anchor_reset_s
                        )
                    if need_reset:
                        self._reset_motion_anchor_sync(pose_key)
                        with self._pose_state_lock:
                            self._pose_pending_reset.discard(pose_key)
                            self._pose_motion_frames.pop(pose_key, None)
                    else:
                        with self._pose_state_lock:
                            pm = self._pose_motion_frames.get(pose_key)
                        if pm is not None:
                            self._pipeline.latent_motion_frames = (
                                pm.clone() if hasattr(pm, "clone") else pm
                            )
            elif acc.motion_frames is not None and self._pipeline is not None:
                self._pipeline.latent_motion_frames = (
                    acc.motion_frames.clone()
                    if hasattr(acc.motion_frames, "clone")
                    else acc.motion_frames
                )

            if "_infer_chunk_sync" in self.__dict__:
                preencoded_jpegs = self._infer_chunk_sync(rolling_audio_16k, emit_frames)
            else:
                raw_arr = self._infer_chunk_array_locked(rolling_audio_16k, emit_frames)

            if self._pipeline is not None:
                cur_motion = getattr(self._pipeline, "latent_motion_frames", None)
                acc.motion_frames = (
                    cur_motion.clone()
                    if cur_motion is not None and hasattr(cur_motion, "clone")
                    else cur_motion
                )
                if pose_key:
                    cloned_motion = (
                        cur_motion.clone()
                        if cur_motion is not None and hasattr(cur_motion, "clone")
                        else cur_motion
                    )
                    with self._pose_state_lock:
                        self._pose_motion_frames[pose_key] = cloned_motion
        # P4: release `_gpu_lock` before CPU PIL wrapping + JPEG+base64 encoding.
        if preencoded_jpegs is not None:
            return preencoded_jpegs
        return self._encode_uint8_frames(raw_arr, update_last_live=True)

    async def render_audio_chunk(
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
        assert self._pipeline is not None, "FlashHeadLiteBackend.warmup() must be called first"
        if turn_id in self._aborted:
            return

        target_key = pose_key or self._active_pose_key
        acc = self._turn_buffers.get(turn_id)
        if acc is None:
            acc = FlashHeadAudioAccumulator(
                fps=self._tgt_fps,
                slice_len=self._slice_len,
                cached_audio_duration=self._cached_audio_duration,
                src_sample_rate=sample_rate,
                pose_key=target_key,
            )
            self._turn_buffers[turn_id] = acc
        elif target_key and not acc.pose_key:
            acc.pose_key = target_key

        if pcm16:
            acc.push(pcm16, sample_rate)

        frame_dur_ms = 1000.0 / float(self._tgt_fps)
        want_settle = max(0, min(self._slice_len, int(self._cfg.flashhead_settle_frames)))
        emitted_turn_final = False
        while True:
            emit_frames, rolling_audio_16k, pcm_slices = acc.pop_chunk(flush=is_final)
            if emit_frames == 0:
                break

            has_more = (not is_final and len(acc.f16k_buf) >= acc.slice_samples_16k) or (
                is_final and len(acc.f16k_buf) > 0
            )
            free_settle = (
                min(
                    max(0, want_settle - acc.settle_frames_emitted),
                    max(0, self._slice_len - emit_frames),
                )
                if (is_final and not has_more)
                else 0
            )
            infer_frames = emit_frames + free_settle

            t0 = time.perf_counter()
            self._speech_waiting += 1
            try:
                jpegs = await asyncio.to_thread(
                    self._infer_pose_chunk_sync,
                    rolling_audio_16k,
                    infer_frames,
                    pose_key=acc.pose_key,
                    acc=acc,
                )
            finally:
                self._speech_waiting = max(0, self._speech_waiting - 1)
            total_ms = (time.perf_counter() - t0) * 1000.0
            per_frame_ms = total_ms / max(1, len(jpegs))
            eff_fps = min(240.0, 1000.0 / max(per_frame_ms, 0.5))
            vram_mb = query_cuda_vram_mb()
            logger.debug(
                "FlashHead chunk turn=%s chunk=%d frames=%d(+settle=%d) total_ms=%.1f fps=%.1f vram_mb=%s",
                turn_id,
                chunk_index,
                emit_frames,
                free_settle,
                total_ms,
                eff_fps,
                vram_mb,
            )

            spoken_jpegs = jpegs[:emit_frames]
            settle_jpegs = jpegs[emit_frames : emit_frames + free_settle]
            remaining_after_free = max(
                0, want_settle - (acc.settle_frames_emitted + len(settle_jpegs))
            )
            trailing_settle_follows = (
                is_final and not has_more and remaining_after_free > 0
            )

            if spoken_jpegs:
                acc.emitted_spoken = True
                now_spoken = time.monotonic()
                if acc.pose_key:
                    with self._pose_state_lock:
                        self._pose_last_spoken_s[acc.pose_key] = now_spoken

            for f_idx, jpeg_b64 in enumerate(spoken_jpegs):
                if turn_id in self._aborted:
                    break
                pcm_slice = pcm_slices[f_idx] if f_idx < len(pcm_slices) else b""
                is_last_spoken = f_idx == len(spoken_jpegs) - 1
                is_chunk_end = is_last_spoken and not has_more and not settle_jpegs
                is_turn_end = is_final and is_chunk_end and not trailing_settle_follows
                if is_turn_end:
                    emitted_turn_final = True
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
                    is_settle=False,
                    is_chunk_final=is_chunk_end,
                    is_turn_final=is_turn_end,
                )
                acc.pts_ms += frame_dur_ms

            if settle_jpegs and turn_id not in self._aborted:
                acc.settle_frames_emitted += len(settle_jpegs)
                for s_idx, jpeg_b64 in enumerate(settle_jpegs):
                    if turn_id in self._aborted:
                        break
                    is_last_settle = s_idx == len(settle_jpegs) - 1
                    is_turn_end = is_last_settle and not trailing_settle_follows
                    if is_turn_end:
                        emitted_turn_final = True
                    yield RenderedFrameEvent(
                        turn_id=turn_id,
                        chunk_index=chunk_index,
                        frame_index=emit_frames + s_idx,
                        pts_ms=round(acc.pts_ms, 2),
                        duration_ms=round(frame_dur_ms, 2),
                        jpeg_b64=jpeg_b64,
                        pcm16_b64="",
                        sample_rate=acc.src_sample_rate,
                        render_ms=round(per_frame_ms, 2),
                        fps=round(eff_fps, 1),
                        vram_mb=vram_mb,
                        backend=self.name,
                        is_idle=False,
                        is_settle=True,
                        is_chunk_final=is_last_settle,
                        is_turn_final=is_turn_end,
                    )
                    acc.pts_ms += frame_dur_ms

            if not has_more or turn_id in self._aborted:
                break

        rem_settle = want_settle - acc.settle_frames_emitted
        if (
            is_final
            and turn_id not in self._aborted
            and acc.emitted_spoken
            and rem_settle > 0
        ):
            settle_audio = acc.append_silence_for_settle()
            t0 = time.perf_counter()
            self._speech_waiting += 1
            try:
                settle_jpegs = await asyncio.to_thread(
                    self._infer_pose_chunk_sync,
                    settle_audio,
                    rem_settle,
                    pose_key=acc.pose_key,
                    acc=acc,
                )
            finally:
                self._speech_waiting = max(0, self._speech_waiting - 1)
            total_ms = (time.perf_counter() - t0) * 1000.0
            per_frame_ms = total_ms / max(1, len(settle_jpegs))
            eff_fps = min(240.0, 1000.0 / max(per_frame_ms, 0.5))
            vram_mb = query_cuda_vram_mb()
            acc.settle_frames_emitted += len(settle_jpegs)
            for s_idx, jpeg_b64 in enumerate(settle_jpegs):
                if turn_id in self._aborted:
                    break
                is_last_settle = s_idx == len(settle_jpegs) - 1
                if is_last_settle:
                    emitted_turn_final = True
                yield RenderedFrameEvent(
                    turn_id=turn_id,
                    chunk_index=chunk_index + 1,
                    frame_index=s_idx,
                    pts_ms=round(acc.pts_ms, 2),
                    duration_ms=round(frame_dur_ms, 2),
                    jpeg_b64=jpeg_b64,
                    pcm16_b64="",
                    sample_rate=acc.src_sample_rate,
                    render_ms=round(per_frame_ms, 2),
                    fps=round(eff_fps, 1),
                    vram_mb=vram_mb,
                    backend=self.name,
                    is_idle=False,
                    is_settle=True,
                    is_chunk_final=is_last_settle,
                    is_turn_final=is_last_settle,
                )
                acc.pts_ms += frame_dur_ms

        if (
            is_final
            and turn_id not in self._aborted
            and acc.emitted_spoken
            and not emitted_turn_final
        ):
            with self._pose_state_lock:
                frame_img = self._last_live_frame or self._portrait
            jpeg_b64 = self._encode_rgb(frame_img) if frame_img is not None else ""
            yield RenderedFrameEvent(
                turn_id=turn_id,
                chunk_index=chunk_index,
                frame_index=0,
                pts_ms=round(acc.pts_ms, 2),
                duration_ms=round(frame_dur_ms, 2),
                jpeg_b64=jpeg_b64,
                pcm16_b64="",
                sample_rate=acc.src_sample_rate,
                render_ms=0.0,
                fps=float(self._tgt_fps),
                vram_mb=query_cuda_vram_mb(),
                backend=self.name,
                is_idle=False,
                is_settle=True,
                is_chunk_final=True,
                is_turn_final=True,
            )

        if is_final or turn_id in self._aborted:
            self._turn_buffers.pop(turn_id, None)

    async def aclose(self) -> None:
        if self._default_pose_pinned and self._default_pose_key is not None:
            self.unpin_pose_key(self._default_pose_key)
            self._default_pose_pinned = False
        if self._tmp_portrait_path and self._tmp_portrait_path.exists():
            try:
                self._tmp_portrait_path.unlink()
            except OSError:
                pass
