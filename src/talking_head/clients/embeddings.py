"""Shared multimodal EmbeddingGemma 2 service (`clients/embeddings.py`).

Provides one unified multimodal embedding contract across:
- **Local CUDA (`LocalCudaEmbeddingGemma2`)**: Runs `google/embeddinggemma-2` locally on the
  RTX 4090 (`torch.bfloat16`) with vision + text + optional `gemma4_audio` tower, executing
  `modules.json` pooling + dense projection heads in pure PyTorch.
- **Remote CoreAI ANE (`HeylookAneEmbeddingAdapter`)**: Calls heylook's non-evicting
  `coreai-ane` `POST /v1/embeddings` worker (never evicts the resident LLM), pinning
  `vision_tokens` when advertised (`0.996-0.999` parity with BF16) and supporting native
  sliding `audio_windows` / `video_windows`.
- **Primary-with-failover (`FailoverEmbedder`)**: Routes to local CUDA when available and
  fails over transparently to Mac ANE (or routes audio directly to ANE if local audio is off).

Prompt hygiene (EmbeddingGemma 2 / heylook v2.0.410+ contract):
- Apply `task:` `prompt_name` prefixes (`SearchQuery`, `Document`, `SentenceSimilarity`,
  `Classification`) to **text-only** items only.
- Always omit `prompt_name` on single-media and windowed media items (`image`, `audio`, `video`).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import time
import wave
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from PIL import Image, ImageOps

from talking_head.audio_utils import resample_pcm16_mono
from talking_head.vision_geometry import strip_data_url_prefix

logger = logging.getLogger(__name__)

_AUDIO_SR = 16000
_AUDIO_SSCP_PAD_SAMPLES = 640  # 40 ms at 16 kHz (matches Gemma4 SSCP stride & heylook-coreai-worker)
_LOCAL_AUDIO_MAX_SECONDS = 30.0
_LOCAL_AUDIO_MAX_SAMPLES = int(_LOCAL_AUDIO_MAX_SECONDS * _AUDIO_SR)  # 480_000 (750 * 640)
_LOCAL_TEXT_MAX_TOKENS = 8192
_VISUAL_PATCH_KEYS: tuple[tuple[str, str], ...] = (
    ("pixel_values", "image_position_ids"),
    ("pixel_values_videos", "video_position_ids"),
)
MIN_AUDIO_PROBE_SECONDS = 0.45  # Clips < ~0.4-0.5 s yield <10 soft tokens at 25 Hz and are noisy


def is_embed_cancelled_error(exc: BaseException) -> bool:
    """True for local task cancellation or heylook cooperative HTTP 409 cancellation."""
    return isinstance(exc, asyncio.CancelledError) or getattr(exc, "status_code", None) == 409

EmbeddingTask = Literal["query", "document", "similarity", "classification"]

# Ordered alias lists for dynamic resolution against each backend's advertised prompt map.
TASK_PROMPT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "query": ("SearchQuery", "Retrieval-query", "query", "Retrieval"),
    "document": ("Document", "Retrieval-document", "document"),
    "similarity": ("SentenceSimilarity", "STS", "PairClassification"),
    "classification": ("Classification", "MultilabelClassification"),
}


@dataclass(frozen=True)
class EmbeddingSpace:
    """Identifies the exact vector space of persisted embeddings so runtimes never mix."""

    model_id: str
    runtime: str
    dimensions: int


@dataclass(frozen=True)
class AudioWindowEmbedding:
    """One sliding-window audio embedding (`start_s..end_s`, L2-normalized)."""

    start_s: float
    end_s: float
    embedding: np.ndarray


@dataclass(frozen=True)
class VideoWindowEmbedding:
    """One sliding-window video embedding (`start_s..end_s`, L2-normalized)."""

    start_s: float
    end_s: float
    frame_times: tuple[float, ...]
    embedding: np.ndarray


def l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector or 2D row matrix into contiguous float32."""
    arr32 = np.asarray(arr, dtype=np.float32)
    if arr32.ndim == 1:
        norm = float(np.linalg.norm(arr32))
        return arr32 / max(norm, 1e-12)
    norms = np.linalg.norm(arr32, axis=-1, keepdims=True)
    return arr32 / np.maximum(norms, 1e-12)


def resolve_prompt_name(
    *,
    prompt_name: str | None = None,
    task: str | None = None,
    default_prompt: str = "",
    advertised: Iterable[str] | None = None,
) -> str:
    """Pick the best valid prompt name for `task` / `prompt_name` against `advertised`."""
    adv_set = {str(p) for p in advertised} if advertised else set()

    if prompt_name is not None:
        clean = str(prompt_name).strip()
        if not clean:
            return ""
        if not adv_set or clean in adv_set:
            return clean
        # If the caller passed an alias (e.g. "Retrieval-query" vs "SearchQuery"), map it.
        for aliases in TASK_PROMPT_CANDIDATES.values():
            if clean in aliases:
                for cand in aliases:
                    if cand in adv_set:
                        return cand
        return ""

    if task:
        aliases = TASK_PROMPT_CANDIDATES.get(str(task).strip().lower(), ())
        if aliases:
            if not adv_set:
                return aliases[0]
            for cand in aliases:
                if cand in adv_set:
                    return cand
            return ""

    clean_def = str(default_prompt or "").strip()
    if not clean_def:
        return ""
    if not adv_set or clean_def in adv_set:
        return clean_def
    for aliases in TASK_PROMPT_CANDIDATES.values():
        if clean_def in aliases:
            for cand in aliases:
                if cand in adv_set:
                    return cand
    return ""


def pad_audio_to_sscp_multiple(
    wav_f32: np.ndarray,
    *,
    multiple: int = _AUDIO_SSCP_PAD_SAMPLES,
    max_samples: int | None = _LOCAL_AUDIO_MAX_SAMPLES,
) -> np.ndarray:
    """Right-pad a 16 kHz mono float32 waveform to a `640`-sample (`40 ms`) multiple.

    Prevents ragged clips from dropping the trailing SSCP stride frame on local CUDA,
    matching `heylook-coreai-worker` and preserving BF16 <-> ANE audio parity.
    Rejects non-finite samples and caps length at `max_samples` (default 30 s = 480,000).
    """
    arr = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
    step = max(1, int(multiple))
    if arr.size == 0:
        return arr
    if not np.isfinite(arr).all():
        raise ValueError("Audio waveform contains non-finite samples")
    if max_samples is not None:
        cap = max(step, (int(max_samples) // step) * step)
        if arr.size > cap:
            arr = arr[:cap]
    rem = arr.size % step
    if rem == 0:
        return arr
    pad = step - rem
    return np.pad(arr, (0, pad), mode="constant", constant_values=0.0)


def decode_wav_to_16k_f32(wav_bytes: bytes) -> tuple[np.ndarray, float]:
    """Decode mono/stereo PCM16 RIFF WAV bytes into 16 kHz mono float32 in `[-1, 1]`."""
    if not wav_bytes:
        raise ValueError("Empty WAV payload")
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"Only 16-bit PCM WAV is supported (got {wf.getsampwidth() * 8}-bit)")
        channels = wf.getnchannels()
        sr = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())
    if not raw_frames:
        raise ValueError("WAV contains zero audio frames")
    pcm = np.frombuffer(raw_frames, dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype("<i2")
    if sr != _AUDIO_SR:
        pcm = resample_pcm16_mono(pcm.tobytes(), sr, _AUDIO_SR)
    wav_f32 = pcm.astype(np.float32) / 32768.0
    duration_s = float(len(wav_f32)) / float(_AUDIO_SR)
    return wav_f32, duration_s


def _decode_pil_rgb(jpeg_b64: str) -> Image.Image:
    raw = base64.b64decode(strip_data_url_prefix(jpeg_b64), validate=False)
    if not raw:
        raise ValueError("Empty image payload")
    with Image.open(io.BytesIO(raw)) as opened:
        upright = ImageOps.exif_transpose(opened)
        return upright.convert("RGB")


def trim_visual_padding(
    inputs: dict[str, Any], *, pooling_kernel_size: int = 3
) -> dict[str, Any]:
    """Drop trailing `(-1, -1)` sentinel patches from Gemma 4 image/video processor outputs.

    `Gemma4ImageProcessor` and `EmbeddingGemma2VideoProcessor` pad every frame to the max
    patch grid (`2520` at 280 soft tokens, `1260` at 140), leaving trailing `(-1, -1)` rows.
    On PyTorch CUDA, any trailing `False` in the ViT `attention_mask` forces a dense 4D mask
    that disables unmasked FlashAttention-2 SDPA across all 16 vision layers. Slicing to the
    longest valid patch count (aligned to `pooling_kernel_size ** 2`) unlocks unmasked SDPA
    and skips 6–14% wasted patch work with bit-identical pooled output.
    """
    if not isinstance(inputs, dict):
        return inputs
    try:
        import torch
    except Exception:
        return inputs
    k_sq = max(1, int(pooling_kernel_size)) ** 2
    for values_key, pos_key in _VISUAL_PATCH_KEYS:
        val = inputs.get(values_key)
        ids = inputs.get(pos_key)
        if (
            not isinstance(val, torch.Tensor)
            or not isinstance(ids, torch.Tensor)
            or ids.ndim not in (3, 4)
            or val.ndim != ids.ndim
            or val.shape[-2] != ids.shape[-2]
        ):
            continue
        valid_counts = (ids != -1).all(dim=-1).sum(dim=-1)
        n = int(valid_counts.max().item())
        if n <= 0:
            continue
        rem = n % k_sq
        if rem:
            n += k_sq - rem
        if n < ids.shape[-2]:
            inputs[values_key] = val[..., :n, :].contiguous()
            inputs[pos_key] = ids[..., :n, :].contiguous()
    return inputs


def _activation_from_name(name: str) -> Any:
    import torch.nn as nn

    low = (name or "").strip().lower()
    if not low or low.endswith("identity"):
        return nn.Identity()
    if low.endswith("tanh"):
        return nn.Tanh()
    if low.endswith("gelu"):
        return nn.GELU()
    if low.endswith("relu"):
        return nn.ReLU()
    if low.endswith("silu") or low.endswith("swish"):
        return nn.SiLU()
    if low.endswith("sigmoid"):
        return nn.Sigmoid()
    logger.warning("Unknown Dense activation %r; falling back to Identity", name)
    return nn.Identity()


def _sliding_window_bounds(
    total_s: float, *, seconds: float, stride: float, max_windows: int = 256
) -> list[tuple[float, float]]:
    """Compute non-redundant sliding window bounds matching heylook's windowing contract."""
    win_s = max(0.5, float(seconds))
    step_s = max(0.25, float(stride))
    if total_s <= win_s + 1e-6:
        return [(0.0, total_s)]
    bounds: list[tuple[float, float]] = []
    start = 0.0
    while start < total_s - 1e-6 and len(bounds) < max_windows:
        end = min(total_s, start + win_s)
        bounds.append((round(start, 3), round(end, 3)))
        if end >= total_s - 1e-6:
            break
        start += step_s
    return bounds


@runtime_checkable
class VisionEmbedder(Protocol):
    """Pluggable vision/text embedder producing L2-normalized float32 vectors."""

    backend_name: str
    dimensions: int
    prompt_name: str

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None
    ) -> np.ndarray: ...

    async def embed_image(
        self, jpeg_b64: str, *, request_id: str | None = None
    ) -> np.ndarray: ...

    async def embed_frames(
        self, frames_b64: list[str], *, request_id: str | None = None
    ) -> np.ndarray: ...

    async def abort_request(self, request_id: str) -> None: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class MultimodalEmbedder(VisionEmbedder, Protocol):
    """Full multimodal EmbeddingGemma 2 service (text, image, frames, audio, windowed audio/video)."""

    @property
    def supports_audio(self) -> bool: ...

    def space_key(self) -> EmbeddingSpace: ...

    async def embed_texts(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        task: EmbeddingTask | None = None,
    ) -> np.ndarray: ...

    async def embed_audio(
        self, wav_bytes: bytes, *, request_id: str | None = None
    ) -> np.ndarray: ...

    async def embed_audio_windows(
        self,
        wav_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float = 5.0,
        request_id: str | None = None,
    ) -> list[AudioWindowEmbedding]: ...

    async def embed_video_windows(
        self,
        video_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float | None = None,
        sampling: Literal["fps", "content"] = "content",
        mime_type: str = "video/mp4",
        request_id: str | None = None,
    ) -> list[VideoWindowEmbedding]: ...


class LocalCudaEmbeddingGemma2:
    """In-process `google/embeddinggemma-2` embedder running on local CUDA (bfloat16) or CPU.

    - Supports text, image, multi-frame video, and optional `gemma4_audio` tower.
    - Reads `modules.json` (`1_Pooling` + `2_Dense` / `3_Dense` + `Normalize`) and
      `config_sentence_transformers.json` (`prompts`) dynamically in pure PyTorch.
    - Never uses `float16` (overflows to NaN on Gemma 2 / EmbeddingGemma 2).
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cuda",
        prompt_name: str = "Retrieval-query",
        dimensions: int = 768,
        vision_tokens: int | None = None,
        min_free_vram_mb: int = 1300,
        retry_cooldown_s: float = 20.0,
        enable_audio_tower: bool = False,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        self.device_spec = (device or "cuda").strip()
        self.prompt_name = (prompt_name or "Retrieval-query").strip()
        self.dimensions = max(128, min(768, int(dimensions)))
        self.vision_tokens = (
            int(vision_tokens)
            if (vision_tokens is not None and not isinstance(vision_tokens, bool) and int(vision_tokens) > 0)
            else None
        )
        self.min_free_vram_mb = max(0, int(min_free_vram_mb))
        self.retry_cooldown_s = max(1.0, float(retry_cooldown_s))
        self.enable_audio_tower = bool(enable_audio_tower)
        self.backend_name = "local_cuda"

        self._load_lock = asyncio.Lock()
        self._infer_lock = asyncio.Lock()
        self._loaded = False
        self._audio_loaded = False
        self._pooling_kernel_size: int = 3
        self._load_failed_reason: str | None = None
        self._load_permanent_error: bool = False
        self._load_retry_after: float = 0.0
        self._load_fail_count: int = 0
        self._device: Any = None
        self._dtype: Any = None
        self._processor: Any = None
        self._model: Any = None
        self._pooling_cfg: dict[str, Any] = {"pooling_mode_mean_tokens": True}
        self._dense_layers: list[Any] = []
        self._prompts: dict[str, str] = {}

    @property
    def supports_video_frames(self) -> bool:
        return True

    @property
    def supports_audio(self) -> bool:
        return self.enable_audio_tower and (self._audio_loaded if self._loaded else self.available)

    @property
    def audio_backend_name(self) -> str:
        return self.backend_name

    def space_key(self) -> EmbeddingSpace:
        return EmbeddingSpace(
            model_id=self.model_path.name or "google_embeddinggemma-2",
            runtime=self.backend_name,
            dimensions=self.dimensions,
        )

    def audio_space_key(self) -> EmbeddingSpace:
        return self.space_key()

    async def embed_texts_for_audio(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        task: EmbeddingTask | None = None,
    ) -> np.ndarray:
        return await self.embed_texts(texts, prompt_name=prompt_name, task=task)

    async def warm(self) -> bool:
        """Best-effort background pre-load (skips cleanly if checkpoint dir is absent)."""
        if not self.available:
            return False
        try:
            await self._ensure_loaded()
            return True
        except Exception as exc:
            logger.debug("LocalCudaEmbeddingGemma2 background warm skipped: %s", exc)
            return False

    @property
    def available(self) -> bool:
        return not self._load_permanent_error and self.model_path.is_dir()

    def _load_sync(self) -> None:
        if self._loaded:
            return
        if not self.model_path.is_dir():
            raise FileNotFoundError(
                f"Local EmbeddingGemma 2 directory not found: {self.model_path}"
            )

        import torch
        import torch.nn as nn
        from safetensors.torch import load_file as safetensors_load_file
        from transformers import (
            EmbeddingGemma2Config,
            EmbeddingGemma2Model,
            EmbeddingGemma2Processor,
        )

        use_cuda = self.device_spec.startswith("cuda") and torch.cuda.is_available()
        device = torch.device(self.device_spec if use_cuda else "cpu")
        if use_cuda and self.min_free_vram_mb > 0:
            try:
                free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
                free_mb = free_bytes / (1024.0 * 1024.0)
                if free_mb < self.min_free_vram_mb:
                    raise RuntimeError(
                        f"Insufficient CUDA VRAM ({free_mb:.0f} MiB free; need >= {self.min_free_vram_mb} MiB)"
                    )
            except RuntimeError:
                raise
            except Exception as exc:
                logger.debug("CUDA mem_get_info pre-check skipped: %s", exc)
        # Never use float16 for EmbeddingGemma 2 (overflows to NaN).
        dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float32
        self.backend_name = "local_cuda" if use_cuda else "local_cpu"

        st_cfg_path = self.model_path / "config_sentence_transformers.json"
        if st_cfg_path.is_file():
            try:
                st_cfg = json.loads(st_cfg_path.read_text(encoding="utf-8"))
                prompts = st_cfg.get("prompts")
                if isinstance(prompts, dict):
                    self._prompts = {str(k): str(v) for k, v in prompts.items()}
            except Exception as exc:
                logger.warning("Could not parse config_sentence_transformers.json: %s", exc)

        # Parse SentenceTransformers modules.json for pooling & Dense projection heads.
        self._pooling_cfg = {"pooling_mode_mean_tokens": True}
        self._dense_layers = []
        modules_path = self.model_path / "modules.json"
        if modules_path.is_file():
            modules = json.loads(modules_path.read_text(encoding="utf-8"))
            for mod in modules:
                mtype = str(mod.get("type") or "")
                rel_path = str(mod.get("path") or "").strip()
                mod_dir = self.model_path / rel_path if rel_path else self.model_path
                if "Pooling" in mtype:
                    p_cfg = mod_dir / "config.json"
                    if p_cfg.is_file():
                        self._pooling_cfg = json.loads(p_cfg.read_text(encoding="utf-8"))
                elif "Dense" in mtype:
                    d_cfg_path = mod_dir / "config.json"
                    if not d_cfg_path.is_file():
                        continue
                    d_cfg = json.loads(d_cfg_path.read_text(encoding="utf-8"))
                    in_f = int(d_cfg["in_features"])
                    out_f = int(d_cfg["out_features"])
                    use_bias = bool(d_cfg.get("bias", True))
                    act = _activation_from_name(str(d_cfg.get("activation_function") or ""))
                    linear = nn.Linear(in_f, out_f, bias=use_bias)
                    st_weights = mod_dir / "model.safetensors"
                    pt_weights = mod_dir / "pytorch_model.bin"
                    state: dict[str, Any] = {}
                    if st_weights.is_file():
                        state = safetensors_load_file(str(st_weights), device="cpu")
                    elif pt_weights.is_file():
                        state = torch.load(str(pt_weights), map_location="cpu", weights_only=True)
                    mapped: dict[str, Any] = {}
                    for k, v in state.items():
                        clean_k = k[len("linear.") :] if k.startswith("linear.") else k
                        if clean_k in ("weight", "bias"):
                            mapped[clean_k] = v
                    linear.load_state_dict(mapped, strict=True)
                    block = nn.Sequential(linear, act).to(device=device, dtype=torch.float32).eval()
                    self._dense_layers.append(block)

        t0 = time.monotonic()
        cfg = EmbeddingGemma2Config.from_pretrained(str(self.model_path), local_files_only=True)
        has_audio_cfg = getattr(cfg, "audio_config", None) is not None
        if not self.enable_audio_tower:
            cfg.audio_config = None
            has_audio_cfg = False
        processor = EmbeddingGemma2Processor.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        model = EmbeddingGemma2Model.from_pretrained(
            str(self.model_path),
            config=cfg,
            dtype=dtype,
            local_files_only=True,
        )
        model = model.to(device=device).eval()

        self._device = device
        self._dtype = dtype
        self._processor = processor
        self._model = model
        self._audio_loaded = bool(has_audio_cfg)
        vis_cfg = getattr(cfg, "vision_config", None)
        self._pooling_kernel_size = max(1, int(getattr(vis_cfg, "pooling_kernel_size", 3) or 3))
        self._loaded = True
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        logger.info(
            "Loaded LocalCudaEmbeddingGemma2 (%s, dtype=%s, audio=%s, dense_heads=%d, prompts=%d) in %.0f ms",
            device,
            dtype,
            self._audio_loaded,
            len(self._dense_layers),
            len(self._prompts),
            elapsed_ms,
        )

    async def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._load_permanent_error and self._load_failed_reason is not None:
            raise FileNotFoundError(self._load_failed_reason)
        now = time.monotonic()
        if self._load_failed_reason is not None and now < self._load_retry_after:
            raise RuntimeError(self._load_failed_reason)
        async with self._load_lock:
            if self._loaded:
                return
            if self._load_permanent_error and self._load_failed_reason is not None:
                raise FileNotFoundError(self._load_failed_reason)
            now = time.monotonic()
            if self._load_failed_reason is not None and now < self._load_retry_after:
                raise RuntimeError(self._load_failed_reason)
            try:
                await asyncio.to_thread(self._load_sync)
                self._load_failed_reason = None
                self._load_fail_count = 0
                self._load_retry_after = 0.0
            except FileNotFoundError as exc:
                self._load_permanent_error = True
                self._load_failed_reason = f"Failed to load local EmbeddingGemma 2: {exc}"
                raise FileNotFoundError(self._load_failed_reason) from exc
            except Exception as exc:
                self._load_fail_count += 1
                backoff = min(60.0, self.retry_cooldown_s * (2 ** min(2, self._load_fail_count - 1)))
                self._load_retry_after = time.monotonic() + backoff
                self._load_failed_reason = f"Failed to load local EmbeddingGemma 2: {exc}"
                raise RuntimeError(self._load_failed_reason) from exc

    def _pool_and_project_sync(self, last_hidden_state: Any, attention_mask: Any) -> np.ndarray:
        import torch

        hidden = last_hidden_state.float()
        if attention_mask is None:
            mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.float32)
        else:
            mask = attention_mask.to(device=hidden.device, dtype=torch.float32)

        pcfg = self._pooling_cfg
        mode_str = str(pcfg.get("pooling_mode") or "").strip().lower()
        if pcfg.get("pooling_mode_cls_token") or mode_str == "cls":
            pooled = hidden[:, 0]
        elif pcfg.get("pooling_mode_lasttoken") or mode_str in ("lasttoken", "last_token"):
            lengths = mask.sum(dim=1).long().clamp(min=1) - 1
            batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
            pooled = hidden[batch_idx, lengths]
        elif pcfg.get("pooling_mode_max_tokens") or mode_str == "max":
            expanded = mask.unsqueeze(-1).bool()
            masked = hidden.masked_fill(~expanded, -1e9)
            pooled = masked.max(dim=1).values
        else:
            expanded = mask.unsqueeze(-1)
            summed = (hidden * expanded).sum(dim=1)
            denom = expanded.sum(dim=1).clamp(min=1e-9)
            pooled = summed / denom

        for layer in self._dense_layers:
            pooled = layer(pooled)

        if self.dimensions < pooled.shape[-1]:
            pooled = pooled[:, : self.dimensions]
        raw_norms = torch.linalg.vector_norm(pooled, ord=2, dim=-1)
        if not torch.isfinite(pooled).all() or (raw_norms <= 1e-12).any():
            raise RuntimeError("LocalCudaEmbeddingGemma2 produced non-finite or zero-norm vectors")
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        out = pooled.detach().cpu().numpy().astype(np.float32, copy=False)
        if not np.isfinite(out).all():
            raise RuntimeError("LocalCudaEmbeddingGemma2 produced non-finite embeddings")
        return out

    def _forward_batch_sync(self, inputs: dict[str, Any]) -> np.ndarray:
        import torch

        trimmed = trim_visual_padding(dict(inputs), pooling_kernel_size=self._pooling_kernel_size)
        moved: dict[str, Any] = {}
        for k, v in trimmed.items():
            if hasattr(v, "to"):
                if getattr(v, "is_floating_point", lambda: False)():
                    moved[k] = v.to(device=self._device, dtype=self._dtype)
                else:
                    moved[k] = v.to(device=self._device)
            else:
                moved[k] = v

        try:
            with torch.inference_mode():
                out = self._model(**moved)
                last_hidden = (
                    out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                )
                return self._pool_and_project_sync(last_hidden, moved.get("attention_mask"))
        except RuntimeError as exc:
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", ())
            is_oom = (bool(oom_cls) and isinstance(exc, oom_cls)) or "out of memory" in str(exc).lower()
            if is_oom and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            raise

    def _embed_texts_sync(
        self, texts: list[str], prompt_name: str | None, task: str | None = None
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        pname = resolve_prompt_name(
            prompt_name=prompt_name,
            task=task,
            default_prompt=self.prompt_name,
            advertised=self._prompts.keys() if self._prompts else None,
        )
        prefix = self._prompts.get(pname, "") if pname else ""
        prefixed = [f"{prefix}{t}" for t in texts]
        inputs = dict(
            self._processor(
                text=prefixed,
                padding=True,
                truncation=True,
                max_length=_LOCAL_TEXT_MAX_TOKENS,
                return_tensors="pt",
            )
        )
        attn = inputs.get("attention_mask")
        ids = inputs.get("input_ids")
        if (
            len(prefixed) <= 1
            or attn is None
            or ids is None
            or not hasattr(attn, "sum")
            or int(ids.shape[0]) != len(prefixed)
        ):
            return self._forward_batch_sync(inputs)

        lengths = [int(n) for n in attn.sum(dim=-1).tolist()]
        max_len = max(lengths, default=0)
        if len(prefixed) * max_len <= _LOCAL_TEXT_MAX_TOKENS:
            return self._forward_batch_sync(inputs)

        # Length-sorted token-budgeted chunking prevents quadratic padding VRAM spikes
        # alongside FlashHead while restoring the caller's exact input row order.
        tokenizer = getattr(self._processor, "tokenizer", None)
        pad_left = getattr(tokenizer, "padding_side", "right") == "left"
        order = sorted(range(len(prefixed)), key=lambda i: lengths[i])
        out = np.empty((len(prefixed), self.dimensions), dtype=np.float32)
        start = 0
        while start < len(order):
            end = start
            chunk_longest = 0
            while (
                end < len(order)
                and (end - start + 1) * max(chunk_longest, lengths[order[end]]) <= _LOCAL_TEXT_MAX_TOKENS
            ):
                chunk_longest = max(chunk_longest, lengths[order[end]])
                end += 1
            end = max(end, start + 1)
            chunk_idx = order[start:end]
            chunk_longest = max(1, max(lengths[i] for i in chunk_idx))
            cols = slice(-chunk_longest, None) if pad_left else slice(0, chunk_longest)
            sub_inputs = {
                "input_ids": ids[chunk_idx, cols],
                "attention_mask": attn[chunk_idx, cols],
            }
            sub_vecs = self._forward_batch_sync(sub_inputs)
            for pos, row_idx in enumerate(chunk_idx):
                out[row_idx] = sub_vecs[pos]
            start = end
        return out

    def _embed_image_sync(self, jpeg_b64: str) -> np.ndarray:
        img = _decode_pil_rgb(jpeg_b64)
        proc_kwargs: dict[str, Any] = {"images": [img], "return_tensors": "pt"}
        if self.vision_tokens is not None:
            proc_kwargs["images_kwargs"] = {"max_soft_tokens": self.vision_tokens}
        inputs = self._processor(**proc_kwargs)
        vecs = self._forward_batch_sync(dict(inputs))
        return vecs[0]

    def _embed_frames_sync(self, frames_b64: list[str]) -> np.ndarray:
        imgs = [_decode_pil_rgb(b) for b in frames_b64 if b]
        if not imgs:
            raise ValueError("No frames provided")
        if len(imgs) == 1:
            proc_kwargs: dict[str, Any] = {"images": imgs, "return_tensors": "pt"}
            if self.vision_tokens is not None:
                proc_kwargs["images_kwargs"] = {"max_soft_tokens": self.vision_tokens}
            inputs = self._processor(**proc_kwargs)
            return self._forward_batch_sync(dict(inputs))[0]
        try:
            inputs = self._processor(
                videos=[imgs],
                load_audio_from_video=False,
                videos_kwargs={"do_sample_frames": False},
                return_tensors="pt",
            )
            return self._forward_batch_sync(dict(inputs))[0]
        except Exception as exc:
            logger.debug("EmbeddingGemma2 video pass fell back to frame average: %s", exc)
            vecs = []
            for im in imgs:
                pk: dict[str, Any] = {"images": [im], "return_tensors": "pt"}
                if self.vision_tokens is not None:
                    pk["images_kwargs"] = {"max_soft_tokens": self.vision_tokens}
                vecs.append(self._forward_batch_sync(dict(self._processor(**pk)))[0])
            return l2_normalize_rows(np.mean(np.stack(vecs, axis=0), axis=0))

    def _embed_audio_waveform_sync(self, wav_f32: np.ndarray) -> np.ndarray:
        if not self._audio_loaded:
            raise RuntimeError("LocalCudaEmbeddingGemma2 audio tower is disabled or unavailable")
        padded = pad_audio_to_sscp_multiple(wav_f32)
        inputs = self._processor(audio=[padded], return_tensors="pt")
        return self._forward_batch_sync(dict(inputs))[0]

    def _embed_audio_sync(self, wav_bytes: bytes) -> np.ndarray:
        wav_f32, total_s = decode_wav_to_16k_f32(wav_bytes)
        if total_s <= _LOCAL_AUDIO_MAX_SECONDS:
            return self._embed_audio_waveform_sync(wav_f32)
        windows = self._embed_audio_windows_sync(
            wav_bytes, seconds=_LOCAL_AUDIO_MAX_SECONDS, stride=_LOCAL_AUDIO_MAX_SECONDS
        )
        return l2_normalize_rows(np.mean(np.stack([w.embedding for w in windows], axis=0), axis=0))

    def _embed_audio_windows_sync(
        self, wav_bytes: bytes, *, seconds: float, stride: float
    ) -> list[AudioWindowEmbedding]:
        wav_f32, total_s = decode_wav_to_16k_f32(wav_bytes)
        win_s = min(_LOCAL_AUDIO_MAX_SECONDS, max(0.5, float(seconds)))
        step_s = max(0.25, float(stride))
        bounds = _sliding_window_bounds(total_s, seconds=win_s, stride=step_s)
        out: list[AudioWindowEmbedding] = []
        for start_s, end_s in bounds:
            i0 = int(round(start_s * _AUDIO_SR))
            i1 = max(i0 + 1, int(round(end_s * _AUDIO_SR)))
            vec = self._embed_audio_waveform_sync(wav_f32[i0:i1])
            out.append(AudioWindowEmbedding(start_s=start_s, end_s=end_s, embedding=vec))
        return out

    async def embed_texts(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        task: EmbeddingTask | None = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        await self._ensure_loaded()
        async with self._infer_lock:
            return await asyncio.to_thread(self._embed_texts_sync, texts, prompt_name, task)

    async def embed_image(
        self, jpeg_b64: str, *, request_id: str | None = None
    ) -> np.ndarray:
        _ = request_id
        await self._ensure_loaded()
        async with self._infer_lock:
            return await asyncio.to_thread(self._embed_image_sync, jpeg_b64)

    async def embed_frames(
        self, frames_b64: list[str], *, request_id: str | None = None
    ) -> np.ndarray:
        _ = request_id
        await self._ensure_loaded()
        async with self._infer_lock:
            return await asyncio.to_thread(self._embed_frames_sync, frames_b64)

    async def embed_audio(
        self, wav_bytes: bytes, *, request_id: str | None = None
    ) -> np.ndarray:
        _ = request_id
        await self._ensure_loaded()
        async with self._infer_lock:
            return await asyncio.to_thread(self._embed_audio_sync, wav_bytes)

    async def embed_audio_windows(
        self,
        wav_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float = 5.0,
        request_id: str | None = None,
    ) -> list[AudioWindowEmbedding]:
        _ = request_id
        await self._ensure_loaded()
        async with self._infer_lock:
            return await asyncio.to_thread(
                self._embed_audio_windows_sync, wav_bytes, seconds=seconds, stride=stride
            )

    async def embed_video_windows(
        self,
        video_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float | None = None,
        sampling: Literal["fps", "content"] = "content",
        mime_type: str = "video/mp4",
        request_id: str | None = None,
    ) -> list[VideoWindowEmbedding]:
        _ = (video_bytes, seconds, stride, sampling, mime_type, request_id)
        raise NotImplementedError(
            "LocalCudaEmbeddingGemma2 operates on decoded frames; use embed_frames() or HeylookAneEmbeddingAdapter"
        )

    async def abort_request(self, request_id: str) -> None:
        _ = request_id

    async def aclose(self) -> None:
        async with self._load_lock:
            async with self._infer_lock:
                if not self._loaded:
                    return
                self._model = None
                self._processor = None
                self._dense_layers = []
                self._loaded = False
                self._audio_loaded = False
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass


class HeylookAneEmbeddingAdapter:
    """Non-evicting CoreAI ANE `POST /v1/embeddings` multimodal adapter.

    Hard-gated on `engine.runtime == "coreai-ane"` / `engine.embedding.compute == "ane"`
    so it NEVER evicts the resident MLX chat model on the Mac Studio.
    """

    def __init__(
        self,
        llm_client: Any,
        *,
        prompt_name: str = "Retrieval-query",
        dimensions: int = 768,
        preferred_vision_tokens: int | None = 280,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._client = llm_client
        self.prompt_name = (prompt_name or "Retrieval-query").strip()
        self.dimensions = max(128, min(768, int(dimensions)))
        self.preferred_vision_tokens = (
            int(preferred_vision_tokens) if preferred_vision_tokens else None
        )
        self.timeout_seconds = timeout_seconds
        self.backend_name = "heylook_ane"
        self._resolve_lock = asyncio.Lock()
        self._model_id: str | None = None
        self._unavailable_reason: str | None = None
        self._unavailable_retry_after: float = 0.0
        self._unavailable_cooldown_s: float = 15.0
        self._max_items: int = 16
        self._advertised_prompts: set[str] = set()
        self._modalities: set[str] = set()
        self._avail_vision_tokens: list[int] = []
        self._resolved_vision_tokens: int | None = None
        self._effective_dimensions: int = self.dimensions
        self._audio_windows_caps: dict[str, Any] | None = None
        self._video_windows_caps: dict[str, Any] | None = None

    @property
    def supports_video_frames(self) -> bool:
        # POST /v1/embeddings video blocks take encoded containers, not raw JPEG frame lists.
        return False

    @property
    def supports_audio(self) -> bool:
        if self._model_id is None:
            return self._unavailable_reason is None or time.monotonic() >= self._unavailable_retry_after
        return not self._modalities or "audio" in self._modalities

    @property
    def audio_backend_name(self) -> str:
        return self.backend_name

    def space_key(self) -> EmbeddingSpace:
        return EmbeddingSpace(
            model_id=self._model_id or "embeddinggemma-2-ane",
            runtime=self.backend_name,
            dimensions=self._effective_dimensions,
        )

    def audio_space_key(self) -> EmbeddingSpace:
        return self.space_key()

    async def embed_texts_for_audio(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        task: EmbeddingTask | None = None,
    ) -> np.ndarray:
        return await self.embed_texts(texts, prompt_name=prompt_name, task=task)

    async def warm(self) -> bool:
        try:
            model_id = await self._resolve_model()
            if hasattr(self._client, "ensure_model_loaded"):
                await self._client.ensure_model_loaded(model_id, warm=True)
            return True
        except Exception as exc:
            logger.debug("HeylookAneEmbeddingAdapter background warm skipped: %s", exc)
            return False

    async def _resolve_model(self) -> str:
        if self._model_id:
            return self._model_id
        now = time.monotonic()
        if self._unavailable_reason and now < self._unavailable_retry_after:
            raise RuntimeError(self._unavailable_reason)
        async with self._resolve_lock:
            if self._model_id:
                return self._model_id
            now = time.monotonic()
            if self._unavailable_reason and now < self._unavailable_retry_after:
                raise RuntimeError(self._unavailable_reason)
            from talking_head.clients.heylook import select_best_ane_embedding_model

            infos = await self._client.list_model_info()
            best = select_best_ane_embedding_model(infos)
            if best is None:
                self._unavailable_reason = (
                    "No non-evicting coreai-ane embedding model advertised by heylook"
                )
                self._unavailable_retry_after = time.monotonic() + self._unavailable_cooldown_s
                raise RuntimeError(self._unavailable_reason)
            self._unavailable_reason = None
            self._unavailable_retry_after = 0.0
            self._model_id = best.id
            emb_eng = best.embedding_engine or {}
            limits = emb_eng.get("limits")
            raw_items = (
                limits.get("items") or limits.get("max_batch_size")
                if isinstance(limits, dict)
                else None
            )
            if isinstance(raw_items, int) and not isinstance(raw_items, bool) and raw_items > 0:
                self._max_items = raw_items
            raw_dims = emb_eng.get("dimensions")
            if isinstance(raw_dims, list):
                valid_dims = [
                    int(d) for d in raw_dims if isinstance(d, int) and not isinstance(d, bool) and d > 0
                ]
                if valid_dims and self.dimensions not in valid_dims:
                    self._effective_dimensions = min(
                        valid_dims, key=lambda d: abs(d - self.dimensions)
                    )
                else:
                    self._effective_dimensions = self.dimensions
            else:
                self._effective_dimensions = self.dimensions
            self._advertised_prompts = set(best.embedding_prompts)
            self._modalities = set(best.embedding_modalities)
            self._audio_windows_caps = best.embedding_audio_windows
            self._video_windows_caps = best.embedding_video_windows

            # Pin vision_tokens when advertised so ANE compact frames match CUDA/MLX BF16 (0.996-0.999).
            avail_vt = list(best.embedding_vision_tokens)
            self._avail_vision_tokens = avail_vt
            if avail_vt and self.preferred_vision_tokens:
                if self.preferred_vision_tokens in avail_vt:
                    self._resolved_vision_tokens = self.preferred_vision_tokens
                else:
                    self._resolved_vision_tokens = min(
                        avail_vt, key=lambda v: abs(v - self.preferred_vision_tokens)
                    )
            else:
                self._resolved_vision_tokens = None
            return best.id

    @staticmethod
    def _extract_embeddings(resp: Any, expected: int) -> np.ndarray:
        """Unpack heylook `POST /v1/embeddings` `{data: [{index, embedding}, ...]}` into `(N, D)`."""
        if isinstance(resp, dict):
            rows = resp.get("data")
            if not isinstance(rows, list):
                raise RuntimeError("heylook /v1/embeddings response missing 'data' list")
            ordered = sorted(
                (r for r in rows if isinstance(r, dict) and "embedding" in r),
                key=lambda r: int(r.get("index", 0)),
            )
            vecs = [r["embedding"] for r in ordered]
        elif isinstance(resp, list):
            vecs = resp
        else:
            raise RuntimeError(f"Unexpected heylook /v1/embeddings response type: {type(resp).__name__}")
        if len(vecs) != expected:
            raise RuntimeError(
                f"heylook /v1/embeddings returned {len(vecs)} vectors for {expected} inputs"
            )
        return l2_normalize_rows(np.asarray(vecs, dtype=np.float32))

    async def embed_texts(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        task: EmbeddingTask | None = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        model_id = await self._resolve_model()
        pname = resolve_prompt_name(
            prompt_name=prompt_name,
            task=task,
            default_prompt=self.prompt_name,
            advertised=self._advertised_prompts if self._advertised_prompts else None,
        )
        batch_cap = max(1, int(self._max_items))
        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_cap):
            batch = texts[start : start + batch_cap]
            items: list[dict[str, Any]] = []
            for text in batch:
                item: dict[str, Any] = {"content": [{"type": "text", "text": str(text)}]}
                if pname:
                    item["prompt_name"] = pname
                items.append(item)
            resp = await self._client.embed(
                model=model_id,
                inputs=items,
                dimensions=self._effective_dimensions,
                timeout_seconds=self.timeout_seconds,
            )
            chunks.append(self._extract_embeddings(resp, len(batch)))
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    async def embed_image(
        self, jpeg_b64: str, *, request_id: str | None = None
    ) -> np.ndarray:
        model_id = await self._resolve_model()
        clean = strip_data_url_prefix(jpeg_b64)
        # Pure media items omit prompt_name per EmbeddingGemma 2 / heylook contract.
        item: dict[str, Any] = {
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": clean},
                }
            ]
        }
        embed_kwargs: dict[str, Any] = {
            "model": model_id,
            "inputs": [item],
            "dimensions": self._effective_dimensions,
            "request_id": request_id,
            "timeout_seconds": self.timeout_seconds,
        }
        if self._resolved_vision_tokens is not None:
            embed_kwargs["vision_tokens"] = self._resolved_vision_tokens
        resp = await self._client.embed(**embed_kwargs)
        return self._extract_embeddings(resp, 1)[0]

    async def embed_frames(
        self, frames_b64: list[str], *, request_id: str | None = None
    ) -> np.ndarray:
        valid = [strip_data_url_prefix(f) for f in frames_b64 if f]
        if not valid:
            raise ValueError("No frames provided")
        if len(valid) == 1:
            return await self.embed_image(valid[0], request_id=request_id)
        model_id = await self._resolve_model()
        blocks = [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
            }
            for data in valid
        ]
        # Prefer one joint multi-image request (1 RTT, cross-frame attention matching CUDA's
        # 140-token video frame budget when 140 is advertised).
        joint_vt = (
            140 if 140 in self._avail_vision_tokens else self._resolved_vision_tokens
        )
        joint_kwargs: dict[str, Any] = {
            "model": model_id,
            "inputs": [{"content": blocks}],
            "dimensions": self._effective_dimensions,
            "request_id": request_id,
            "timeout_seconds": self.timeout_seconds,
        }
        if joint_vt is not None:
            joint_kwargs["vision_tokens"] = joint_vt
        try:
            resp = await self._client.embed(**joint_kwargs)
            return self._extract_embeddings(resp, 1)[0]
        except Exception as exc:
            if is_embed_cancelled_error(exc) or getattr(exc, "status_code", None) not in (400, 422):
                raise
            logger.debug("Joint multi-frame ANE embed fell back to batched frame average: %s", exc)
        # Fallback: single batched POST (1 RTT, distinct X-Request-ID) and mean-pool.
        batch_items = [{"content": [blk]} for blk in blocks]
        batch_kwargs: dict[str, Any] = {
            "model": model_id,
            "inputs": batch_items,
            "dimensions": self._effective_dimensions,
            "request_id": f"{request_id}-b" if request_id else None,
            "timeout_seconds": self.timeout_seconds,
        }
        if self._resolved_vision_tokens is not None:
            batch_kwargs["vision_tokens"] = self._resolved_vision_tokens
        resp = await self._client.embed(**batch_kwargs)
        vecs = self._extract_embeddings(resp, len(batch_items))
        return l2_normalize_rows(np.mean(vecs, axis=0))

    async def embed_audio(
        self, wav_bytes: bytes, *, request_id: str | None = None
    ) -> np.ndarray:
        if not wav_bytes:
            raise ValueError("Empty WAV payload")
        model_id = await self._resolve_model()
        if self._modalities and "audio" not in self._modalities:
            raise RuntimeError(f"heylook model {model_id!r} does not advertise 'audio' modality")
        # Pure media items omit prompt_name per EmbeddingGemma 2 / heylook contract.
        item: dict[str, Any] = {
            "content": [
                {
                    "type": "audio",
                    "source": {
                        "type": "base64",
                        "media_type": "audio/wav",
                        "data": base64.b64encode(wav_bytes).decode("ascii"),
                    },
                }
            ]
        }
        resp = await self._client.embed(
            model=model_id,
            inputs=[item],
            dimensions=self._effective_dimensions,
            request_id=request_id,
            timeout_seconds=max(self.timeout_seconds, 20.0),
        )
        return self._extract_embeddings(resp, 1)[0]

    async def embed_audio_windows(
        self,
        wav_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float = 5.0,
        request_id: str | None = None,
    ) -> list[AudioWindowEmbedding]:
        if not wav_bytes:
            raise ValueError("Empty WAV payload")
        model_id = await self._resolve_model()
        if self._modalities and "audio" not in self._modalities:
            raise RuntimeError(f"heylook model {model_id!r} does not advertise 'audio' modality")
        if not self._audio_windows_caps:
            # Older server without native audio_windows: single whole-clip embedding.
            vec = await self.embed_audio(wav_bytes, request_id=request_id)
            _, dur_s = decode_wav_to_16k_f32(wav_bytes)
            return [AudioWindowEmbedding(start_s=0.0, end_s=round(dur_s, 3), embedding=vec)]
        max_s = float(self._audio_windows_caps.get("max_seconds") or 30.0)
        win_s = max(0.5, min(max_s, float(seconds)))
        win_spec: dict[str, Any] = {"seconds": win_s}
        if self._audio_windows_caps.get("supports_stride", True):
            win_spec["stride"] = max(0.25, float(stride))
        # Standalone windowed audio block; never include prompt_name or sampling.
        item: dict[str, Any] = {
            "content": [
                {
                    "type": "audio",
                    "windows": win_spec,
                    "source": {
                        "type": "base64",
                        "media_type": "audio/wav",
                        "data": base64.b64encode(wav_bytes).decode("ascii"),
                    },
                }
            ]
        }
        resp = await self._client.embed(
            model=model_id,
            inputs=[item],
            dimensions=self._effective_dimensions,
            request_id=request_id,
            timeout_seconds=max(self.timeout_seconds, 30.0),
        )
        rows = resp.get("data") if isinstance(resp, dict) else None
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("heylook /v1/embeddings audio_windows response missing 'data'")
        row0 = rows[0]
        raw_windows = row0.get("windows") if isinstance(row0, dict) else None
        if not isinstance(raw_windows, list) or not raw_windows:
            vec = self._extract_embeddings(resp, 1)[0]
            return [AudioWindowEmbedding(start_s=0.0, end_s=win_s, embedding=vec)]
        out: list[AudioWindowEmbedding] = []
        for w in raw_windows:
            if not isinstance(w, dict) or "embedding" not in w:
                continue
            out.append(
                AudioWindowEmbedding(
                    start_s=float(w.get("start") or 0.0),
                    end_s=float(w.get("end") or 0.0),
                    embedding=l2_normalize_rows(np.asarray(w["embedding"], dtype=np.float32)),
                )
            )
        return out

    async def embed_video_windows(
        self,
        video_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float | None = None,
        sampling: Literal["fps", "content"] = "content",
        mime_type: str = "video/mp4",
        request_id: str | None = None,
    ) -> list[VideoWindowEmbedding]:
        if not video_bytes:
            raise ValueError("Empty video payload")
        model_id = await self._resolve_model()
        if not self._video_windows_caps:
            raise RuntimeError(f"heylook model {model_id!r} does not advertise video_windows")
        max_s = float(self._video_windows_caps.get("max_seconds") or 13.0)
        win_s = max(0.5, min(max_s, float(seconds)))
        allowed_sampling = set(self._video_windows_caps.get("sampling") or ("fps",))
        eff_sampling = sampling if sampling in allowed_sampling else str(
            self._video_windows_caps.get("default_sampling") or "fps"
        )
        win_spec: dict[str, Any] = {"seconds": win_s, "sampling": eff_sampling}
        if stride is not None and self._video_windows_caps.get("supports_stride", True):
            win_spec["stride"] = max(0.25, float(stride))
        item: dict[str, Any] = {
            "content": [
                {
                    "type": "video",
                    "windows": win_spec,
                    "source": {
                        "type": "base64",
                        "media_type": mime_type,
                        "data": base64.b64encode(video_bytes).decode("ascii"),
                    },
                }
            ]
        }
        resp = await self._client.embed(
            model=model_id,
            inputs=[item],
            dimensions=self._effective_dimensions,
            request_id=request_id,
            timeout_seconds=max(self.timeout_seconds, 45.0),
        )
        rows = resp.get("data") if isinstance(resp, dict) else None
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("heylook /v1/embeddings video_windows response missing 'data'")
        raw_windows = rows[0].get("windows") if isinstance(rows[0], dict) else None
        if not isinstance(raw_windows, list):
            return []
        out: list[VideoWindowEmbedding] = []
        for w in raw_windows:
            if not isinstance(w, dict) or "embedding" not in w:
                continue
            ft = tuple(float(t) for t in (w.get("frame_times") or ()))
            out.append(
                VideoWindowEmbedding(
                    start_s=float(w.get("start") or 0.0),
                    end_s=float(w.get("end") or 0.0),
                    frame_times=ft,
                    embedding=l2_normalize_rows(np.asarray(w["embedding"], dtype=np.float32)),
                )
            )
        return out

    async def abort_request(self, request_id: str) -> None:
        if hasattr(self._client, "abort_request"):
            await self._client.abort_request(request_id)

    async def aclose(self) -> None:
        return None


class FailoverEmbedder:
    """Primary-with-failover multimodal embedder (e.g. local RTX 4090 CUDA -> Mac ANE).

    Runs on `primary` when available. On transient primary failure (e.g. 4090 VRAM saturated),
    fails over to `secondary` (`coreai-ane`) for `primary_retry_cooldown_s` before probing
    `primary` again. If `primary` lacks audio (e.g. `enable_audio_tower=False`), audio calls
    route directly to `secondary` without marking `primary` failed.
    """

    def __init__(
        self,
        primary: VisionEmbedder,
        secondary: VisionEmbedder,
        *,
        primary_retry_cooldown_s: float = 30.0,
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self.primary_retry_cooldown_s = max(1.0, float(primary_retry_cooldown_s))
        self.dimensions = int(primary.dimensions)
        self.prompt_name = str(primary.prompt_name)
        self._using_secondary: bool = False
        self._primary_permanent_error: bool = False
        self._primary_retry_after: float = 0.0
        self._audio_using_secondary: bool = False
        self._audio_primary_permanent_error: bool = False
        self._audio_primary_retry_after: float = 0.0
        self._active_req_target: dict[str, VisionEmbedder] = {}

    @property
    def backend_name(self) -> str:
        if self._using_secondary:
            return f"{self._secondary.backend_name}:failover"
        return self._primary.backend_name

    @property
    def supports_video_frames(self) -> bool:
        active = self._secondary if self._using_secondary else self._primary
        return bool(getattr(active, "supports_video_frames", True))

    @property
    def supports_audio(self) -> bool:
        return bool(getattr(self._primary, "supports_audio", False)) or bool(
            getattr(self._secondary, "supports_audio", False)
        )

    @property
    def audio_backend_name(self) -> str:
        if getattr(self._primary, "supports_audio", False) and self._should_try_primary_audio():
            return str(getattr(self._primary, "audio_backend_name", self._primary.backend_name))
        if getattr(self._secondary, "supports_audio", False):
            sec_name = str(
                getattr(self._secondary, "audio_backend_name", self._secondary.backend_name)
            )
            return f"{sec_name}:audio"
        return self.backend_name

    def space_key(self) -> EmbeddingSpace:
        active = self._secondary if self._using_secondary else self._primary
        fn = getattr(active, "space_key", None)
        if fn is not None:
            return fn()
        return EmbeddingSpace(
            model_id="embeddinggemma-2", runtime=self.backend_name, dimensions=self.dimensions
        )

    def audio_space_key(self) -> EmbeddingSpace:
        target = (
            self._primary
            if (getattr(self._primary, "supports_audio", False) and self._should_try_primary_audio())
            else self._secondary
        )
        fn = getattr(target, "audio_space_key", None) or getattr(target, "space_key", None)
        if fn is not None:
            return fn()
        return EmbeddingSpace(
            model_id="embeddinggemma-2", runtime=self.audio_backend_name, dimensions=self.dimensions
        )

    async def warm(self) -> bool:
        """Pre-load primary embedder in background; leave secondary lazy until needed."""
        primary_warm = getattr(self._primary, "warm", None)
        if primary_warm is not None:
            return bool(await primary_warm())
        return False

    def _should_try_primary(self) -> bool:
        if self._primary_permanent_error:
            return False
        if not self._using_secondary:
            return True
        return time.monotonic() >= self._primary_retry_after

    def _mark_primary_failed(self, exc: Exception) -> None:
        if isinstance(exc, FileNotFoundError):
            self._primary_permanent_error = True
        else:
            self._primary_retry_after = time.monotonic() + self.primary_retry_cooldown_s
        if not self._using_secondary:
            logger.info(
                "Primary embedder (%s) unavailable; attempting failover to %s: %s",
                self._primary.backend_name,
                self._secondary.backend_name,
                exc,
            )
        self._using_secondary = True

    def _mark_primary_recovered(self) -> None:
        if self._using_secondary:
            logger.info(
                "Primary embedder (%s) recovered from %s failover",
                self._primary.backend_name,
                self._secondary.backend_name,
            )
        self._using_secondary = False
        self._primary_retry_after = 0.0

    def _should_try_primary_audio(self) -> bool:
        if self._audio_primary_permanent_error:
            return False
        if not self._audio_using_secondary:
            return True
        return time.monotonic() >= self._audio_primary_retry_after

    def _mark_primary_audio_failed(self, exc: Exception) -> None:
        if isinstance(exc, FileNotFoundError):
            self._audio_primary_permanent_error = True
        else:
            self._audio_primary_retry_after = time.monotonic() + self.primary_retry_cooldown_s
        if not self._audio_using_secondary:
            logger.info(
                "Primary audio embedder (%s) unavailable; failing audio probes over to %s: %s",
                self._primary.backend_name,
                self._secondary.backend_name,
                exc,
            )
        self._audio_using_secondary = True

    def _mark_primary_audio_recovered(self) -> None:
        if self._audio_using_secondary:
            logger.info(
                "Primary audio embedder (%s) recovered from %s failover",
                self._primary.backend_name,
                self._secondary.backend_name,
            )
        self._audio_using_secondary = False
        self._audio_primary_retry_after = 0.0

    async def embed_texts(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        task: EmbeddingTask | None = None,
    ) -> np.ndarray:
        def _call(target: Any) -> Any:
            if task is not None:
                try:
                    return target.embed_texts(texts, prompt_name=prompt_name, task=task)
                except TypeError:
                    pass
            return target.embed_texts(texts, prompt_name=prompt_name)

        if self._should_try_primary():
            try:
                out = await _call(self._primary)
                self._mark_primary_recovered()
                return out
            except Exception as exc:
                if is_embed_cancelled_error(exc):
                    raise
                self._mark_primary_failed(exc)
        return await _call(self._secondary)

    async def embed_texts_for_audio(
        self,
        texts: list[str],
        *,
        prompt_name: str | None = None,
        task: EmbeddingTask | None = None,
    ) -> np.ndarray:
        """Embed text probes in the exact runtime space that serves `embed_audio()`."""

        def _call(target: Any) -> Any:
            fn = getattr(target, "embed_texts_for_audio", target.embed_texts)
            if task is not None:
                try:
                    return fn(texts, prompt_name=prompt_name, task=task)
                except TypeError:
                    pass
            return fn(texts, prompt_name=prompt_name)

        if getattr(self._primary, "supports_audio", False) and self._should_try_primary_audio():
            try:
                out = await _call(self._primary)
                self._mark_primary_audio_recovered()
                return out
            except Exception as exc:
                if is_embed_cancelled_error(exc):
                    raise
                self._mark_primary_audio_failed(exc)
        return await _call(self._secondary)

    async def embed_image(
        self, jpeg_b64: str, *, request_id: str | None = None
    ) -> np.ndarray:
        if self._should_try_primary():
            try:
                if request_id:
                    self._active_req_target[request_id] = self._primary
                out = await self._primary.embed_image(jpeg_b64, request_id=request_id)
                self._mark_primary_recovered()
                return out
            except Exception as exc:
                if is_embed_cancelled_error(exc):
                    raise
                self._mark_primary_failed(exc)
            finally:
                if request_id:
                    self._active_req_target.pop(request_id, None)
        if request_id:
            self._active_req_target[request_id] = self._secondary
        try:
            return await self._secondary.embed_image(jpeg_b64, request_id=request_id)
        finally:
            if request_id:
                self._active_req_target.pop(request_id, None)

    async def embed_frames(
        self, frames_b64: list[str], *, request_id: str | None = None
    ) -> np.ndarray:
        if self._should_try_primary():
            try:
                if request_id:
                    self._active_req_target[request_id] = self._primary
                out = await self._primary.embed_frames(frames_b64, request_id=request_id)
                self._mark_primary_recovered()
                return out
            except Exception as exc:
                if is_embed_cancelled_error(exc):
                    raise
                self._mark_primary_failed(exc)
            finally:
                if request_id:
                    self._active_req_target.pop(request_id, None)
        if request_id:
            self._active_req_target[request_id] = self._secondary
        try:
            return await self._secondary.embed_frames(frames_b64, request_id=request_id)
        finally:
            if request_id:
                self._active_req_target.pop(request_id, None)

    async def embed_audio(
        self, wav_bytes: bytes, *, request_id: str | None = None
    ) -> np.ndarray:
        primary_audio = getattr(self._primary, "embed_audio", None)
        if (
            primary_audio is not None
            and getattr(self._primary, "supports_audio", False)
            and self._should_try_primary_audio()
        ):
            try:
                if request_id:
                    self._active_req_target[request_id] = self._primary
                out = await primary_audio(wav_bytes, request_id=request_id)
                self._mark_primary_audio_recovered()
                return out
            except Exception as exc:
                if is_embed_cancelled_error(exc):
                    raise
                self._mark_primary_audio_failed(exc)
            finally:
                if request_id:
                    self._active_req_target.pop(request_id, None)
        sec_audio = getattr(self._secondary, "embed_audio", None)
        if sec_audio is None:
            raise RuntimeError("Neither primary nor secondary embedder supports audio")
        if request_id:
            self._active_req_target[request_id] = self._secondary
        try:
            return await sec_audio(wav_bytes, request_id=request_id)
        finally:
            if request_id:
                self._active_req_target.pop(request_id, None)

    async def embed_audio_windows(
        self,
        wav_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float = 5.0,
        request_id: str | None = None,
    ) -> list[AudioWindowEmbedding]:
        primary_fn = getattr(self._primary, "embed_audio_windows", None)
        if (
            primary_fn is not None
            and getattr(self._primary, "supports_audio", False)
            and self._should_try_primary_audio()
        ):
            try:
                if request_id:
                    self._active_req_target[request_id] = self._primary
                out = await primary_fn(
                    wav_bytes, seconds=seconds, stride=stride, request_id=request_id
                )
                self._mark_primary_audio_recovered()
                return out
            except Exception as exc:
                if is_embed_cancelled_error(exc):
                    raise
                self._mark_primary_audio_failed(exc)
            finally:
                if request_id:
                    self._active_req_target.pop(request_id, None)
        sec_fn = getattr(self._secondary, "embed_audio_windows", None)
        if sec_fn is None:
            raise RuntimeError("Neither primary nor secondary embedder supports audio_windows")
        if request_id:
            self._active_req_target[request_id] = self._secondary
        try:
            return await sec_fn(
                wav_bytes, seconds=seconds, stride=stride, request_id=request_id
            )
        finally:
            if request_id:
                self._active_req_target.pop(request_id, None)

    async def embed_video_windows(
        self,
        video_bytes: bytes,
        *,
        seconds: float = 10.0,
        stride: float | None = None,
        sampling: Literal["fps", "content"] = "content",
        mime_type: str = "video/mp4",
        request_id: str | None = None,
    ) -> list[VideoWindowEmbedding]:
        sec_fn = getattr(self._secondary, "embed_video_windows", None)
        if sec_fn is None:
            raise RuntimeError("Secondary embedder does not support native video_windows")
        if request_id:
            self._active_req_target[request_id] = self._secondary
        try:
            return await sec_fn(
                video_bytes,
                seconds=seconds,
                stride=stride,
                sampling=sampling,
                mime_type=mime_type,
                request_id=request_id,
            )
        finally:
            if request_id:
                self._active_req_target.pop(request_id, None)

    async def abort_request(self, request_id: str) -> None:
        target = self._active_req_target.get(request_id)
        if target is not None:
            await target.abort_request(request_id)
        else:
            await self._secondary.abort_request(request_id)

    async def aclose(self) -> None:
        await self._primary.aclose()
        await self._secondary.aclose()


# Backward-compatible alias used by decisions_vision.py and existing tests.
FailoverVisionEmbedder = FailoverEmbedder
