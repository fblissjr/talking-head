"""Tier-1 Jev / Google Decisions-style visual observer powered by EmbeddingGemma 2.

Separates continuous, low-latency visual perception (Tier 1) from heavyweight VLM pixel
prefills (Tier 2):

- **Local CUDA (`LocalCudaEmbeddingGemma2`)**: Runs `google/embeddinggemma-2` directly on
  the RTX 4090 (`audio_config=None`, `torch.bfloat16`, ~1.5-2.5 GiB VRAM), executing the
  checkpoint's `modules.json` pooling + dense projection stack in pure PyTorch with zero
  `sentence_transformers` dependency and zero Mac LAN/GPU contention.
- **Remote CoreAI ANE (`HeylookAneEmbeddingAdapter`)**: Optional alternative that calls
  `heylook`'s `POST /v1/embeddings` strictly gated on non-evicting `coreai-ane` rows.
- **Fallback (`SmartVisionObserver`)**: Automatic CPU-only 32x32 frame-diff fallback in
  `--mock` mode or when no embedding backend is available.

All default probes strictly follow `CAMERA_RULES`: they observe actions, gestures, props,
presence, gaze, and broad affect — never physical appearance judgments.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from talking_head.background import ThrottledWarning
from talking_head.interfaces import VisionDecision
from talking_head.orchestrator.vision_observer import SmartVisionObserver
from talking_head.vision_geometry import (
    VisionGeometry,
    prepare_aligned_jpeg_b64,
    strip_data_url_prefix,
)

logger = logging.getLogger(__name__)
# Per-frame paths: report a persistent fault without one line per frame.
_motion_embed_failed = ThrottledWarning(logger, "2-frame motion embedding failed; using the still")
_align_failed = ThrottledWarning(
    logger, "Patch-aligning a camera frame failed; sending it unaligned (more vision tokens)"
)

# Visual deixis phrases where the caller explicitly asks the avatar to inspect pixels closely.
_DETAIL_DEIXIS_RE = re.compile(
    r"\b("
    r"look at|see this|see that|see what|what is this|what's this|whats this|"
    r"what am i holding|what do i have|read this|what does this say|check this out|"
    r"can you see|do you see|show you|showing you|look here|look closely|"
    r"what color|how many|is this a|guess what i"
    r")\b",
    re.IGNORECASE,
)

# Motion deixis phrases that specifically benefit from a 2-4 frame video burst when supported.
_MOTION_DEIXIS_RE = re.compile(
    r"\b("
    r"watch this|watch me|look what i'?m doing|see me|how am i moving|"
    r"watch what i|did you see that|am i doing this right"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ChoiceProbe:
    """Single-select (`choice`) Decisions probe scored via temperature-scaled softmax."""

    name: str
    options: dict[str, tuple[str, ...]]
    temperature: float = 0.07


@dataclass(frozen=True)
class BinaryProbe:
    """Yes/No (`binary`) Decisions probe scored via contrastive positive/negative margin."""

    name: str
    positive_prompts: tuple[str, ...]
    negative_prompts: tuple[str, ...]
    scale: float = 16.0
    bias: float = 0.0
    on_threshold: float = 0.68
    off_threshold: float = 0.45
    cooldown_s: float = 20.0
    proactive: bool = False
    escalates_media: Literal["none", "still_detail", "video_burst"] = "none"
    cue_phrase: str = ""
    reflex_pose: str | None = None


@dataclass(frozen=True)
class ScoreProbe:
    """Rubric (`score`) Decisions probe scored via expected value over ordered anchors."""

    name: str
    anchor_prompts: tuple[tuple[str, ...], ...]
    temperature: float = 0.08


@dataclass(frozen=True)
class ProbeCatalog:
    """Complete set of Decisions probes embedded once at startup."""

    choices: tuple[ChoiceProbe, ...]
    binaries: tuple[BinaryProbe, ...]
    scores: tuple[ScoreProbe, ...]


DEFAULT_TALKING_HEAD_PROBES = ProbeCatalog(
    choices=(
        ChoiceProbe(
            name="presence",
            options={
                "present": (
                    "a photo of one person facing the camera",
                    "a close-up portrait of a single person",
                ),
                "away": (
                    "an empty room or plain background with no person visible",
                    "an empty chair or wall with nobody in frame",
                ),
                "multiple": (
                    "a photo of two or more people together in frame",
                    "multiple people standing or sitting side by side",
                ),
            },
            temperature=0.035,
        ),
        ChoiceProbe(
            name="gaze",
            options={
                "at_camera": (
                    "a portrait of a person looking straight at the camera",
                    "a person making direct eye contact with the lens",
                ),
                "looking_away": (
                    "a person looking away to the side, not at the camera",
                    "a person turned sideways or looking down away from the lens",
                ),
            },
            temperature=0.035,
        ),
        ChoiceProbe(
            name="affect",
            options={
                "smiling": (
                    "a smiling happy face laughing warmly",
                    "a cheerful grinning expression",
                ),
                "neutral": (
                    "a calm, serious, or neutral face",
                    "a relaxed neutral expression",
                ),
                "surprised": (
                    "a genuinely surprised or amazed face with wide eyes",
                    "an astonished open-mouthed expression",
                ),
                "puzzled": (
                    "a puzzled, confused, or deeply thinking face",
                    "a furrowed-brow questioning expression",
                ),
            },
            temperature=0.035,
        ),
    ),
    binaries=(
        BinaryProbe(
            name="waving",
            positive_prompts=(
                "a person waving hello with an open raised hand toward the camera",
                "a raised hand waving directly at the camera",
            ),
            negative_prompts=(
                "a person sitting normally with hands down, not waving",
                "a portrait with no raised hand waving",
            ),
            on_threshold=0.68,
            off_threshold=0.45,
            cooldown_s=20.0,
            proactive=True,
            escalates_media="video_burst",
            cue_phrase="waving at the camera",
            reflex_pose="wave",
        ),
        BinaryProbe(
            name="thumbs_up",
            positive_prompts=(
                "a person giving a clear thumbs up hand gesture",
                "a hand holding up a thumb in approval",
            ),
            negative_prompts=(
                "a person sitting normally without giving a thumbs up",
                "a portrait with hands relaxed and no thumbs up gesture",
            ),
            on_threshold=0.68,
            off_threshold=0.45,
            cooldown_s=20.0,
            proactive=True,
            escalates_media="still_detail",
            cue_phrase="giving a thumbs up",
            reflex_pose="happy",
        ),
        BinaryProbe(
            name="holding_up_object",
            positive_prompts=(
                "a person holding an object, drawing, book, toy, or mug close up to the camera",
                "hands presenting an item forward right in front of the lens",
            ),
            negative_prompts=(
                "a portrait with nothing held up to the camera",
                "a person talking without holding any object up",
            ),
            on_threshold=0.66,
            off_threshold=0.45,
            cooldown_s=18.0,
            proactive=True,
            escalates_media="still_detail",
            cue_phrase="holding something up to show the camera",
        ),
        BinaryProbe(
            name="pet_visible",
            positive_prompts=(
                "a dog, cat, or furry pet animal visible in the photo",
                "a cute pet animal next to a person",
            ),
            negative_prompts=(
                "a photo with no dog, cat, or animal visible",
                "an indoor portrait with only a person and no pets",
            ),
            on_threshold=0.70,
            off_threshold=0.48,
            cooldown_s=30.0,
            proactive=True,
            escalates_media="still_detail",
            cue_phrase="a pet appeared on camera",
        ),
        BinaryProbe(
            name="active_motion",
            positive_prompts=(
                "a person making big animated hand gestures or lively physical movement",
                "dynamic gesturing or moving energetically in frame",
            ),
            negative_prompts=(
                "a person sitting still and calm with minimal movement",
                "a steady still portrait pose",
            ),
            on_threshold=0.68,
            off_threshold=0.46,
            cooldown_s=15.0,
            proactive=False,
            escalates_media="video_burst",
            cue_phrase="gesturing animatedly",
        ),
    ),
    scores=(
        ScoreProbe(
            name="engagement",
            anchor_prompts=(
                ("an empty background with nobody present",),
                ("a distracted person looking away from the camera",),
                ("a calm attentive person facing forward neutrally",),
                ("a warm smiling person engaging directly with the camera",),
                ("an excited animated person laughing, waving, or enthusiastically showing something",),
            ),
            temperature=0.04,
        ),
    ),
)


@dataclass
class FrameObservation:
    """Result of one continuous Tier-1 webcam frame evaluation."""

    should_trigger_proactive: bool = False
    proactive_reason: str = ""
    proactive_cues: list[str] = field(default_factory=list)
    scene_delta: float = 0.0
    escalate_media: Literal["none", "still_detail", "video_burst"] = "none"
    reflex_pose_hint: str | None = None
    vad_pause_scale: float = 1.0
    snapshot: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class VisionEmbedder(Protocol):
    """Pluggable multimodal embedder producing L2-normalized float32 vectors."""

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


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr32 = np.asarray(arr, dtype=np.float32)
    if arr32.ndim == 1:
        norm = float(np.linalg.norm(arr32))
        return arr32 / max(norm, 1e-12)
    norms = np.linalg.norm(arr32, axis=-1, keepdims=True)
    return arr32 / np.maximum(norms, 1e-12)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps), 1e-12)


def _sigmoid(x: float) -> float:
    clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _decode_pil_rgb(jpeg_b64: str) -> Image.Image:
    raw = base64.b64decode(strip_data_url_prefix(jpeg_b64), validate=False)
    if not raw:
        raise ValueError("Empty image payload")
    with Image.open(io.BytesIO(raw)) as opened:
        return opened.convert("RGB")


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


class LocalCudaEmbeddingGemma2:
    """In-process `google/embeddinggemma-2` embedder running on local CUDA (bfloat16) or CPU.

    - Drops `audio_config=None` to skip loading the audio encoder (~1.5-2.5 GiB VRAM).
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
        min_free_vram_mb: int = 1300,
        retry_cooldown_s: float = 20.0,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        self.device_spec = (device or "cuda").strip()
        self.prompt_name = (prompt_name or "Retrieval-query").strip()
        self.dimensions = max(128, min(768, int(dimensions)))
        self.min_free_vram_mb = max(0, int(min_free_vram_mb))
        self.retry_cooldown_s = max(1.0, float(retry_cooldown_s))
        self.backend_name = "local_cuda"

        self._load_lock = asyncio.Lock()
        self._infer_lock = asyncio.Lock()
        self._loaded = False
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
        cfg.audio_config = None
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
        self._loaded = True
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        logger.info(
            "Loaded LocalCudaEmbeddingGemma2 (%s, dtype=%s, dense_heads=%d, prompts=%d) in %.0f ms",
            device,
            dtype,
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
        if pcfg.get("pooling_mode_cls_token"):
            pooled = hidden[:, 0]
        elif pcfg.get("pooling_mode_lasttoken"):
            lengths = mask.sum(dim=1).long().clamp(min=1) - 1
            batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
            pooled = hidden[batch_idx, lengths]
        elif pcfg.get("pooling_mode_max_tokens"):
            expanded = mask.unsqueeze(-1).bool()
            masked = hidden.masked_fill(~expanded, -1e9)
            pooled = masked.max(dim=1).values
        else:
            # Default: masked mean pooling (standard for EmbeddingGemma 2).
            expanded = mask.unsqueeze(-1)
            summed = (hidden * expanded).sum(dim=1)
            denom = expanded.sum(dim=1).clamp(min=1e-9)
            pooled = summed / denom

        for layer in self._dense_layers:
            pooled = layer(pooled)

        if self.dimensions < pooled.shape[-1]:
            pooled = pooled[:, : self.dimensions]
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return pooled.detach().cpu().numpy().astype(np.float32, copy=False)

    def _forward_batch_sync(self, inputs: dict[str, Any]) -> np.ndarray:
        import torch

        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if getattr(v, "is_floating_point", lambda: False)():
                    moved[k] = v.to(device=self._device, dtype=self._dtype)
                else:
                    moved[k] = v.to(device=self._device)
            else:
                moved[k] = v

        with torch.inference_mode():
            out = self._model(**moved)
            last_hidden = getattr(out, "last_hidden_state", out[0])
            return self._pool_and_project_sync(last_hidden, moved.get("attention_mask"))

    def _embed_texts_sync(self, texts: list[str], prompt_name: str | None) -> np.ndarray:
        pname = self.prompt_name if prompt_name is None else prompt_name
        prefix = self._prompts.get(pname, "") if pname else ""
        prefixed = [f"{prefix}{t}" for t in texts]
        inputs = self._processor(text=prefixed, padding=True, truncation=True, return_tensors="pt")
        return self._forward_batch_sync(dict(inputs))

    def _embed_image_sync(self, jpeg_b64: str) -> np.ndarray:
        img = _decode_pil_rgb(jpeg_b64)
        inputs = self._processor(images=[img], return_tensors="pt")
        vecs = self._forward_batch_sync(dict(inputs))
        return vecs[0]

    def _embed_frames_sync(self, frames_b64: list[str]) -> np.ndarray:
        imgs = [_decode_pil_rgb(b) for b in frames_b64 if b]
        if not imgs:
            raise ValueError("No frames provided")
        if len(imgs) == 1:
            inputs = self._processor(images=imgs, return_tensors="pt")
            return self._forward_batch_sync(dict(inputs))[0]
        try:
            inputs = self._processor(
                videos=[imgs],
                load_audio_from_video=False,
                return_tensors="pt",
            )
            return self._forward_batch_sync(dict(inputs))[0]
        except Exception as exc:
            logger.debug("EmbeddingGemma2 video pass fell back to frame average: %s", exc)
            vecs = [
                self._forward_batch_sync(dict(self._processor(images=[im], return_tensors="pt")))[0]
                for im in imgs
            ]
            return _l2_normalize_rows(np.mean(np.stack(vecs, axis=0), axis=0))

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None
    ) -> np.ndarray:
        await self._ensure_loaded()
        async with self._infer_lock:
            return await asyncio.to_thread(self._embed_texts_sync, texts, prompt_name)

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

    async def abort_request(self, request_id: str) -> None:
        _ = request_id

    async def aclose(self) -> None:
        if not self._loaded:
            return
        self._model = None
        self._processor = None
        self._dense_layers = []
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class HeylookAneEmbeddingAdapter:
    """Optional Tier-1 embedder calling non-evicting CoreAI ANE `POST /v1/embeddings`.

    Hard-gated on `engine.runtime == "coreai-ane"` / `engine.embedding.compute == "ane"`
    so it NEVER evicts the resident MLX chat model on the Mac Studio.
    """

    def __init__(
        self,
        llm_client: Any,
        *,
        prompt_name: str = "Retrieval-query",
        dimensions: int = 768,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._client = llm_client
        self.prompt_name = (prompt_name or "Retrieval-query").strip()
        self.dimensions = max(128, min(768, int(dimensions)))
        self.timeout_seconds = timeout_seconds
        self.backend_name = "heylook_ane"
        self._model_id: str | None = None
        self._unavailable_reason: str | None = None
        self._max_items: int = 16
        self._advertised_prompts: set[str] = set()

    @property
    def supports_video_frames(self) -> bool:
        # CoreAI ANE embeds single images per HTTP call (~188 ms), not fused multi-frame bursts.
        return False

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
        if self._unavailable_reason:
            raise RuntimeError(self._unavailable_reason)
        from talking_head.clients.heylook import select_best_ane_embedding_model

        infos = await self._client.list_model_info()
        best = select_best_ane_embedding_model(infos)
        if best is None:
            self._unavailable_reason = (
                "No non-evicting coreai-ane embedding model advertised by heylook"
            )
            raise RuntimeError(self._unavailable_reason)
        self._model_id = best.id
        limits = (best.embedding_engine or {}).get("limits")
        raw_items = limits.get("items") if isinstance(limits, dict) else None
        if isinstance(raw_items, int) and not isinstance(raw_items, bool) and raw_items > 0:
            self._max_items = raw_items
        self._advertised_prompts = set(best.embedding_prompts)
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
        return _l2_normalize_rows(np.asarray(vecs, dtype=np.float32))

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        model_id = await self._resolve_model()
        pname = (self.prompt_name if prompt_name is None else prompt_name) or ""
        if pname and self._advertised_prompts and pname not in self._advertised_prompts:
            pname = ""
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
                dimensions=self.dimensions,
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
        resp = await self._client.embed(
            model=model_id,
            inputs=[item],
            dimensions=self.dimensions,
            request_id=request_id,
            timeout_seconds=self.timeout_seconds,
        )
        return self._extract_embeddings(resp, 1)[0]

    async def embed_frames(
        self, frames_b64: list[str], *, request_id: str | None = None
    ) -> np.ndarray:
        valid = [strip_data_url_prefix(f) for f in frames_b64 if f]
        if not valid:
            raise ValueError("No frames provided")
        vecs = [await self.embed_image(f, request_id=request_id) for f in valid]
        return _l2_normalize_rows(np.mean(np.stack(vecs, axis=0), axis=0))

    async def abort_request(self, request_id: str) -> None:
        if hasattr(self._client, "abort_request"):
            await self._client.abort_request(request_id)

    async def aclose(self) -> None:
        return None


class FailoverVisionEmbedder:
    """Primary-with-failover embedder (e.g. local RTX 4090 CUDA -> non-evicting Mac ANE).

    Runs on `primary` when available. On transient primary failure (e.g. 4090 VRAM saturated by
    another workload), fails over to `secondary` (`coreai-ane`) for `primary_retry_cooldown_s`
    before probing `primary` again. If `primary` hits a permanent `FileNotFoundError`, stays on
    `secondary`. If both are unavailable, raises so `DecisionsVisionObserver` falls back cleanly
    to `SmartVisionObserver` (`pixel_diff`).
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
                "Tier-1 primary embedder (%s) unavailable; attempting failover to %s: %s",
                self._primary.backend_name,
                self._secondary.backend_name,
                exc,
            )
        self._using_secondary = True

    def _mark_primary_recovered(self) -> None:
        if self._using_secondary:
            logger.info(
                "Tier-1 primary embedder (%s) recovered from %s failover",
                self._primary.backend_name,
                self._secondary.backend_name,
            )
        self._using_secondary = False
        self._primary_retry_after = 0.0

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None
    ) -> np.ndarray:
        if self._should_try_primary():
            try:
                out = await self._primary.embed_texts(texts, prompt_name=prompt_name)
                self._mark_primary_recovered()
                return out
            except Exception as exc:
                self._mark_primary_failed(exc)
        return await self._secondary.embed_texts(texts, prompt_name=prompt_name)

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

    async def abort_request(self, request_id: str) -> None:
        target = self._active_req_target.get(request_id)
        if target is not None:
            await target.abort_request(request_id)
        else:
            await self._secondary.abort_request(request_id)

    async def aclose(self) -> None:
        await self._primary.aclose()
        await self._secondary.aclose()


class VisualDecisionEngine:
    """Stateless-math + temporal-hysteresis Decisions classifier over `VisionEmbedder` vectors."""

    def __init__(
        self,
        embedder: VisionEmbedder,
        *,
        catalog: ProbeCatalog = DEFAULT_TALKING_HEAD_PROBES,
        ema_alpha: float = 0.45,
        proactive_cooldown_s: float = 12.0,
        semantic_diff_threshold: float = 0.18,
        proactive_scene_delta: float = 0.24,
    ) -> None:
        self.embedder = embedder
        self.catalog = catalog
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.proactive_cooldown_s = float(proactive_cooldown_s)
        self.semantic_diff_threshold = float(semantic_diff_threshold)
        self.proactive_scene_delta = float(proactive_scene_delta)

        self._init_lock = asyncio.Lock()
        self._ready = False
        self._active_proto_backend: str | None = None
        # Per-backend cached normalized prototype bundles so failover across CUDA BF16 <->
        # CoreML ANE FP16 never dot-products vectors from different embedding spaces.
        self._prototypes_by_backend: dict[
            str,
            tuple[
                dict[str, tuple[list[str], np.ndarray, float]],
                dict[str, tuple[BinaryProbe, np.ndarray, np.ndarray]],
                dict[str, tuple[np.ndarray, float]],
            ],
        ] = {}
        # Active normalized prototype vectors (for `_active_proto_backend`):
        self._choice_vecs: dict[str, tuple[list[str], np.ndarray, float]] = {}
        self._binary_vecs: dict[str, tuple[BinaryProbe, np.ndarray, np.ndarray]] = {}
        self._score_vecs: dict[str, tuple[np.ndarray, float]] = {}

        # Temporal smoothing & hysteresis state (reset per session/persona):
        self._ema_choices: dict[str, dict[str, float]] = {}
        self._ema_binaries: dict[str, float] = {}
        self._ema_scores: dict[str, float] = {}
        self._active_binaries: set[str] = set()
        self._probe_last_fired: dict[str, float] = {}
        self._last_proactive_ts: float = 0.0
        self._last_presence: str | None = None
        self._has_baseline: bool = False
        self._last_vlm_vec: np.ndarray | None = None
        self._last_vlm_vec_backend: str | None = None
        self._last_vlm_ts: float = 0.0
        self._last_vec: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        return self._ready and self._active_proto_backend == self.embedder.backend_name

    def reset_temporal_state(self) -> None:
        self._ema_choices.clear()
        self._ema_binaries.clear()
        self._ema_scores.clear()
        self._active_binaries.clear()
        self._probe_last_fired.clear()
        self._last_proactive_ts = 0.0
        self._last_presence = None
        self._has_baseline = False
        self._last_vlm_vec = None
        self._last_vlm_vec_backend = None
        self._last_vlm_ts = 0.0
        self._last_vec = None

    def mark_vlm_sent(self, vec: np.ndarray | None = None, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        if vec is not None:
            self._last_vlm_vec = vec.copy()
            self._last_vlm_vec_backend = self.embedder.backend_name
        elif self._last_vec is not None:
            self._last_vlm_vec = self._last_vec.copy()
            self._last_vlm_vec_backend = self.embedder.backend_name
        self._last_vlm_ts = ts

    def current_scene_delta(self) -> float:
        """Compute live cosine delta between the latest frame vector and the last VLM-sent vector."""
        if (
            self._last_vlm_vec is None
            or self._last_vec is None
            or self._last_vlm_vec_backend != self.embedder.backend_name
        ):
            return 1.0
        return float(max(0.0, min(2.0, 1.0 - float(np.dot(self._last_vec, self._last_vlm_vec)))))

    def seconds_since_last_vlm(self, *, now: float | None = None) -> float:
        if self._last_vlm_ts <= 0.0:
            return float("inf")
        ts = time.monotonic() if now is None else now
        return max(0.0, ts - self._last_vlm_ts)

    def _activate_prototype_bundle(self, backend: str) -> bool:
        bundle = self._prototypes_by_backend.get(backend)
        if bundle is None:
            return False
        self._choice_vecs, self._binary_vecs, self._score_vecs = bundle
        self._active_proto_backend = backend
        self._ready = True
        return True

    async def ensure_ready(self) -> None:
        target_backend = self.embedder.backend_name
        if self._ready and self._active_proto_backend == target_backend:
            return
        async with self._init_lock:
            target_backend = self.embedder.backend_name
            if self._ready and self._active_proto_backend == target_backend:
                return
            if self._activate_prototype_bundle(target_backend):
                return
            all_texts: list[str] = []
            # Record slices into `all_texts` so everything embeds in one batched pass.
            choice_slices: list[tuple[ChoiceProbe, list[tuple[str, int, int]]]] = []
            for cp in self.catalog.choices:
                opt_slices: list[tuple[str, int, int]] = []
                for opt_key, prompts in cp.options.items():
                    s = len(all_texts)
                    all_texts.extend(prompts)
                    opt_slices.append((opt_key, s, len(all_texts)))
                choice_slices.append((cp, opt_slices))

            binary_slices: list[tuple[BinaryProbe, int, int, int, int]] = []
            for bp in self.catalog.binaries:
                ps = len(all_texts)
                all_texts.extend(bp.positive_prompts)
                pe = len(all_texts)
                ns = len(all_texts)
                all_texts.extend(bp.negative_prompts)
                ne = len(all_texts)
                binary_slices.append((bp, ps, pe, ns, ne))

            score_slices: list[tuple[ScoreProbe, list[tuple[int, int]]]] = []
            for sp in self.catalog.scores:
                lvl_slices: list[tuple[int, int]] = []
                for prompts in sp.anchor_prompts:
                    s = len(all_texts)
                    all_texts.extend(prompts)
                    lvl_slices.append((s, len(all_texts)))
                score_slices.append((sp, lvl_slices))

            matrix = await self.embedder.embed_texts(all_texts)
            matrix = _l2_normalize_rows(matrix)
            # Re-read backend_name AFTER embed_texts in case FailoverVisionEmbedder switched.
            actual_backend = self.embedder.backend_name

            choice_vecs: dict[str, tuple[list[str], np.ndarray, float]] = {}
            for cp, opt_slices in choice_slices:
                keys: list[str] = []
                vecs: list[np.ndarray] = []
                for opt_key, s, e in opt_slices:
                    keys.append(opt_key)
                    vecs.append(_l2_normalize_rows(np.mean(matrix[s:e], axis=0)))
                choice_vecs[cp.name] = (keys, np.stack(vecs, axis=0), cp.temperature)

            binary_vecs: dict[str, tuple[BinaryProbe, np.ndarray, np.ndarray]] = {}
            for bp, ps, pe, ns, ne in binary_slices:
                p_vec = _l2_normalize_rows(np.mean(matrix[ps:pe], axis=0))
                n_vec = _l2_normalize_rows(np.mean(matrix[ns:ne], axis=0))
                binary_vecs[bp.name] = (bp, p_vec, n_vec)

            score_vecs: dict[str, tuple[np.ndarray, float]] = {}
            for sp, lvl_slices in score_slices:
                vecs = [_l2_normalize_rows(np.mean(matrix[s:e], axis=0)) for s, e in lvl_slices]
                score_vecs[sp.name] = (np.stack(vecs, axis=0), sp.temperature)

            self._prototypes_by_backend[actual_backend] = (choice_vecs, binary_vecs, score_vecs)
            self._activate_prototype_bundle(actual_backend)
            logger.info(
                "VisualDecisionEngine ready (%s, %d prompts across %d choices / %d binaries / %d scores)",
                actual_backend,
                len(all_texts),
                len(self._choice_vecs),
                len(self._binary_vecs),
                len(self._score_vecs),
            )

    def score_vector(
        self,
        frame_vec: np.ndarray,
        *,
        motion_vec: np.ndarray | None = None,
        mode: str,
        embed_ms: float = 0.0,
        now: float | None = None,
        allow_video: bool = False,
    ) -> FrameObservation:
        """Score one L2-normalized image embedding (plus optional 2-frame motion embedding)."""
        ts = time.monotonic() if now is None else now
        v = _l2_normalize_rows(frame_vec)
        v_motion = _l2_normalize_rows(motion_vec) if motion_vec is not None else v
        self._last_vec = v

        scene_delta = (
            float(max(0.0, min(2.0, 1.0 - float(np.dot(v, self._last_vlm_vec)))))
            if (
                self._last_vlm_vec is not None
                and self._last_vlm_vec_backend == self.embedder.backend_name
            )
            else 1.0
        )

        # 1) Choice probes (softmax + EMA).
        choices_out: dict[str, dict[str, Any]] = {}
        for name, (keys, mat, temp) in self._choice_vecs.items():
            cosines = mat @ v
            raw_probs = _softmax(cosines / max(temp, 1e-4))
            prev = self._ema_choices.get(name)
            smoothed: dict[str, float] = {}
            for idx, key in enumerate(keys):
                val = float(raw_probs[idx])
                if prev is not None and key in prev:
                    val = self.ema_alpha * val + (1.0 - self.ema_alpha) * prev[key]
                smoothed[key] = round(val, 4)
            # Re-normalize EMA slightly so probabilities sum cleanly to 1.0.
            total = sum(smoothed.values()) or 1.0
            smoothed = {k: round(p / total, 4) for k, p in smoothed.items()}
            self._ema_choices[name] = smoothed
            top_k = max(smoothed, key=lambda k: smoothed[k])
            choices_out[name] = {
                "top": top_k,
                "confidence": smoothed[top_k],
                "probs": smoothed,
            }

        # 2) Contrastive binary probes (margin sigmoid + EMA + dual-threshold hysteresis).
        binaries_out: dict[str, dict[str, Any]] = {}
        newly_triggered: list[BinaryProbe] = []
        active_probes: list[BinaryProbe] = []
        for name, (bp, p_vec, n_vec) in self._binary_vecs.items():
            single_margin = float(np.dot(v, p_vec) - np.dot(v, n_vec))
            if bp.escalates_media == "video_burst" and motion_vec is not None:
                motion_margin = float(np.dot(v_motion, p_vec) - np.dot(v_motion, n_vec))
                margin = max(single_margin, motion_margin)
            else:
                margin = single_margin
            raw_p = _sigmoid(bp.scale * margin + bp.bias)
            prev_p = self._ema_binaries.get(name)
            p = raw_p if prev_p is None else (self.ema_alpha * raw_p + (1.0 - self.ema_alpha) * prev_p)
            self._ema_binaries[name] = p

            was_active = name in self._active_binaries
            if not was_active and p >= bp.on_threshold:
                self._active_binaries.add(name)
                newly_triggered.append(bp)
            elif was_active and p <= bp.off_threshold:
                self._active_binaries.discard(name)

            is_active = name in self._active_binaries
            if is_active:
                active_probes.append(bp)
            binaries_out[name] = {
                "prob": round(p, 4),
                "margin": round(margin, 4),
                "active": is_active,
            }

        # 3) Ordinal score probes (expected value 1..K + EMA).
        scores_out: dict[str, float] = {}
        for name, (mat, temp) in self._score_vecs.items():
            cosines = mat @ v
            probs = _softmax(cosines / max(temp, 1e-4))
            levels = np.arange(1, len(probs) + 1, dtype=np.float32)
            raw_score = float(np.dot(levels, probs))
            prev_s = self._ema_scores.get(name)
            val = raw_score if prev_s is None else (self.ema_alpha * raw_score + (1.0 - self.ema_alpha) * prev_s)
            self._ema_scores[name] = val
            scores_out[name] = round(val, 2)

        # Build compact natural-language cues for the user turn (strictly actions/broad affect).
        cue_phrases: list[str] = []
        pres = choices_out.get("presence", {})
        gaze = choices_out.get("gaze", {})
        affect = choices_out.get("affect", {})
        if pres.get("top") == "away" and float(pres.get("confidence", 0.0)) >= 0.65:
            cue_phrases.append("caller stepped away from camera")
        elif pres.get("top") == "multiple" and float(pres.get("confidence", 0.0)) >= 0.65:
            cue_phrases.append("multiple people on camera")
        else:
            aff_top = str(affect.get("top") or "")
            aff_conf = float(affect.get("confidence", 0.0))
            if aff_top and aff_top != "neutral" and aff_conf >= 0.55:
                cue_phrases.append(f"{aff_top} ({aff_conf:.2f})")
            gaze_top = str(gaze.get("top") or "")
            gaze_conf = float(gaze.get("confidence", 0.0))
            if gaze_top == "looking_away" and gaze_conf >= 0.68:
                cue_phrases.append("looking away from camera")
            elif gaze_top == "at_camera" and gaze_conf >= 0.60:
                cue_phrases.append("looking at camera")

        for bp in active_probes:
            if bp.cue_phrase:
                cue_phrases.append(bp.cue_phrase)

        visual_summary = (
            f"[Live camera cues: {', '.join(cue_phrases)}]"
            if cue_phrases
            else ""
        )

        # Gentle gaze-aware VAD pause scaling when caller looks away to think.
        vad_pause_scale = (
            1.25
            if (gaze.get("top") == "looking_away" and float(gaze.get("confidence", 0.0)) >= 0.72)
            else 1.0
        )

        # Reflex pose hint (only on fresh edge-trigger so it never flickers).
        reflex_pose_hint: str | None = None
        for bp in newly_triggered:
            if bp.reflex_pose:
                reflex_pose_hint = bp.reflex_pose
                break

        # Media escalation recommendation for the next VLM turn.
        escalate_media: Literal["none", "still_detail", "video_burst"] = "none"
        for bp in active_probes:
            if bp.escalates_media == "video_burst" and allow_video:
                escalate_media = "video_burst"
                break
            if bp.escalates_media == "still_detail":
                escalate_media = "still_detail"
            elif bp.escalates_media == "video_burst" and not allow_video and escalate_media == "none":
                escalate_media = "still_detail"

        # Proactive trigger evaluation (never fires on very first baseline frame).
        should_trigger = False
        proactive_reason = ""
        proactive_cues: list[str] = []
        cur_presence = str(pres.get("top") or "present")
        returned_to_camera = (
            self._last_presence == "away"
            and cur_presence in ("present", "multiple")
            and float(pres.get("confidence", 0.0)) >= 0.65
        )
        self._last_presence = cur_presence

        if not self._has_baseline:
            self._has_baseline = True
            self._last_proactive_ts = ts
            proactive_reason = "proactive_baseline"
        elif mode == "proactive":
            global_ready = (ts - self._last_proactive_ts) >= self.proactive_cooldown_s
            if global_ready:
                for bp in newly_triggered:
                    if not bp.proactive:
                        continue
                    last_f = self._probe_last_fired.get(bp.name, 0.0)
                    if (ts - last_f) >= bp.cooldown_s:
                        should_trigger = True
                        proactive_reason = f"cue:{bp.name}"
                        proactive_cues = [bp.cue_phrase or bp.name]
                        self._probe_last_fired[bp.name] = ts
                        self._last_proactive_ts = ts
                        break
                if not should_trigger and returned_to_camera:
                    last_ret = self._probe_last_fired.get("returned", 0.0)
                    if (ts - last_ret) >= 25.0:
                        should_trigger = True
                        proactive_reason = "cue:returned_to_camera"
                        proactive_cues = ["caller just returned to the camera"]
                        self._probe_last_fired["returned"] = ts
                        self._last_proactive_ts = ts
                if (
                    not should_trigger
                    and self._last_vlm_vec is not None
                    and scene_delta >= self.proactive_scene_delta
                ):
                    should_trigger = True
                    proactive_reason = f"semantic_change:{scene_delta:.3f}"
                    proactive_cues = list(cue_phrases[:3])
                    self._last_proactive_ts = ts

        snapshot = {
            "ready": True,
            "backend": self.embedder.backend_name,
            "embed_ms": round(embed_ms, 1),
            "scene_delta": round(scene_delta, 4),
            "choices": choices_out,
            "binaries": binaries_out,
            "scores": scores_out,
            "active_cues": cue_phrases,
            "visual_summary": visual_summary,
            "escalate_media": escalate_media,
            "vad_pause_scale": vad_pause_scale,
        }
        return FrameObservation(
            should_trigger_proactive=should_trigger,
            proactive_reason=proactive_reason,
            proactive_cues=proactive_cues,
            scene_delta=scene_delta,
            escalate_media=escalate_media,
            reflex_pose_hint=reflex_pose_hint,
            vad_pause_scale=vad_pause_scale,
            snapshot=snapshot,
        )


class DecisionsVisionObserver:
    """Session-level VisionObserver uniting Tier-1 Decisions + ring buffer + Tier-2 escalation.

    Implements the `VisionObserver` protocol cleanly and falls back to `SmartVisionObserver`
    whenever `embedder` is None or fails to initialize.
    """

    def __init__(
        self,
        embedder: VisionEmbedder | None = None,
        *,
        catalog: ProbeCatalog = DEFAULT_TALKING_HEAD_PROBES,
        ema_alpha: float = 0.45,
        heartbeat_s: float = 30.0,
        proactive_cooldown_s: float = 12.0,
        semantic_diff_threshold: float = 0.18,
        proactive_scene_delta: float = 0.24,
        ring_maxlen: int = 6,
        retry_cooldown_s: float = 30.0,
        video_burst_max_frames: int = 4,
        video_burst_max_tokens: int = 108,
        video_burst_max_edge: int = 384,
    ) -> None:
        self._fallback = SmartVisionObserver(
            heartbeat_s=heartbeat_s,
            proactive_cooldown_s=proactive_cooldown_s,
        )
        self._engine = (
            VisualDecisionEngine(
                embedder,
                catalog=catalog,
                ema_alpha=ema_alpha,
                proactive_cooldown_s=proactive_cooldown_s,
                semantic_diff_threshold=semantic_diff_threshold,
                proactive_scene_delta=proactive_scene_delta,
            )
            if embedder is not None
            else None
        )
        self.heartbeat_s = float(heartbeat_s)
        self.retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self.video_burst_max_frames = max(2, min(8, int(video_burst_max_frames)))
        self.video_burst_max_tokens = max(32, int(video_burst_max_tokens))
        self.video_burst_max_edge = max(128, int(video_burst_max_edge))
        self._ring: deque[tuple[float, str]] = deque(maxlen=max(2, int(ring_maxlen)))
        self._last_obs: FrameObservation | None = None
        self._last_obs_ts: float = 0.0
        self._last_motion_gray: np.ndarray | None = None
        self._embedder_disabled_reason: str | None = None
        self._embedder_permanent_error: bool = False
        self._embedder_retry_after: float = 0.0

    def _embedder_in_backoff(self, ts: float | None = None) -> bool:
        if self._embedder_disabled_reason is None:
            return False
        if self._embedder_permanent_error:
            return True
        now = time.monotonic() if ts is None else ts
        return now < self._embedder_retry_after

    @property
    def active_backend(self) -> str:
        if self._engine is not None and self._embedder_disabled_reason is None:
            return self._engine.embedder.backend_name
        return "pixel_diff"

    def reset(self) -> None:
        self._fallback.reset()
        if self._engine is not None:
            self._engine.reset_temporal_state()
        self._ring.clear()
        self._last_obs = None
        self._last_obs_ts = 0.0
        self._last_motion_gray = None

    def mark_vlm_sent(
        self,
        *,
        now: float | None = None,
        jpeg_b64: str | None = None,
    ) -> None:
        """Record that a frame/video burst was just sent to the VLM (syncs engine + pixel_diff baseline)."""
        ts = time.monotonic() if now is None else now
        if self._engine is not None:
            self._engine.mark_vlm_sent(now=ts)
        if jpeg_b64:
            gray = SmartVisionObserver._decode_tiny_gray(jpeg_b64)
            if gray is not None:
                self._fallback._last_sent_gray = gray
            self._fallback._last_sent_ts = ts

    def push_frame(self, jpeg_b64: str, *, now: float | None = None) -> None:
        clean = strip_data_url_prefix(jpeg_b64)
        if not clean:
            return
        ts = time.monotonic() if now is None else now
        self._ring.append((ts, clean))

    def get_ring_frames(
        self,
        *,
        max_frames: int = 4,
        max_age_s: float = 2.6,
        now: float | None = None,
    ) -> list[str]:
        """Return up to `max_frames` recent frames (even count >= 2 for Qwen4 temporal_patch=2)."""
        ts = time.monotonic() if now is None else now
        recent = [b for t, b in self._ring if (ts - t) <= max_age_s]
        if len(recent) < 2:
            return []
        cap = max(2, int(max_frames))
        if cap % 2 == 1:
            cap -= 1
        if len(recent) <= cap:
            # Ensure even frame count so temporal_patch_size=2 never pads unevenly.
            return recent[-(len(recent) - (len(recent) % 2)) :]
        # Evenly sample `cap` frames preserving first & latest frame.
        indices = np.linspace(0, len(recent) - 1, cap).round().astype(int).tolist()
        return [recent[i] for i in indices]

    def observe_frame(
        self,
        jpeg_b64: str,
        *,
        mode: str,
        now: float | None = None,
    ) -> tuple[bool, float, str]:
        """Synchronous VisionObserver compatibility hook (records ring frame + CPU diff fallback)."""
        self.push_frame(jpeg_b64, now=now)
        return self._fallback.observe_frame(jpeg_b64, mode=mode, now=now)

    async def process_frame(
        self,
        jpeg_b64: str,
        *,
        mode: str,
        now: float | None = None,
        allow_video: bool = False,
        request_id: str | None = None,
        push_to_ring: bool = True,
    ) -> FrameObservation:
        """Async Tier-1 classification of one incoming webcam frame."""
        ts = time.monotonic() if now is None else now
        if push_to_ring:
            self.push_frame(jpeg_b64, now=ts)

        norm_mode = "smart_kv" if mode == "smart" else mode
        if norm_mode == "off" or not jpeg_b64:
            return FrameObservation(snapshot={"ready": False, "backend": self.active_backend})

        if self._engine is None or self._embedder_in_backoff(ts):
            trig, diff, reason = self._fallback.observe_frame(jpeg_b64, mode=norm_mode, now=ts)
            retry_in = (
                round(max(0.0, self._embedder_retry_after - ts), 1)
                if (self._embedder_disabled_reason and not self._embedder_permanent_error)
                else None
            )
            obs = FrameObservation(
                should_trigger_proactive=trig,
                proactive_reason=reason,
                scene_delta=diff,
                snapshot={
                    "ready": True,
                    "backend": "pixel_diff",
                    "scene_delta": round(diff, 4),
                    "active_cues": [],
                    "visual_summary": "",
                    "disabled_reason": self._embedder_disabled_reason,
                    "retry_in_s": retry_in,
                },
            )
            self._last_obs = obs
            self._last_obs_ts = ts
            return obs

        was_degraded = self._embedder_disabled_reason is not None
        try:
            t0 = time.monotonic()
            rid = request_id or f"th-emb-{uuid.uuid4().hex[:8]}"
            # Embed image FIRST so FailoverVisionEmbedder settles any primary <-> secondary
            # transition before ensure_ready() matches text prototypes to the exact active backend.
            vec = await self._engine.embedder.embed_image(jpeg_b64, request_id=rid)
            await self._engine.ensure_ready()
            if was_degraded:
                logger.info(
                    "Tier-1 VisionEmbedder (%s) recovered after transient fallback",
                    self._engine.embedder.backend_name,
                )
                self._embedder_disabled_reason = None
                self._embedder_retry_after = 0.0
            # When consecutive frames show real pixel motion and the active embedder supports
            # native multi-frame video clips (e.g. local CUDA; skipped on image-only heylook_ane),
            # run a 2-frame temporal clip pass for motion/gesture probes (`waving`, `active_motion`).
            motion_vec: np.ndarray | None = None
            cur_gray = SmartVisionObserver._decode_tiny_gray(jpeg_b64)
            motion_diff = (
                SmartVisionObserver._frame_diff(cur_gray, self._last_motion_gray)
                if (cur_gray is not None and self._last_motion_gray is not None)
                else 0.0
            )
            if cur_gray is not None:
                self._last_motion_gray = cur_gray
            supports_vid = bool(getattr(self._engine.embedder, "supports_video_frames", True))
            if supports_vid and motion_diff >= 0.025 and len(self._ring) >= 2:
                prev_ts, prev_b64 = self._ring[-2]
                if 0.0 <= (ts - prev_ts) <= 2.5:
                    pair = [prev_b64, self._ring[-1][1]]
                    try:
                        motion_vec = await self._engine.embedder.embed_frames(
                            pair, request_id=f"{rid}-m"
                        )
                    except Exception as exc:
                        _motion_embed_failed(exc)
            embed_ms = (time.monotonic() - t0) * 1000.0
            obs = self._engine.score_vector(
                vec,
                motion_vec=motion_vec,
                mode=norm_mode,
                embed_ms=embed_ms,
                now=ts,
                allow_video=allow_video,
            )
            self._last_obs = obs
            self._last_obs_ts = ts
            return obs
        except Exception as exc:
            is_permanent = isinstance(exc, FileNotFoundError)
            self._embedder_permanent_error = is_permanent
            self._embedder_disabled_reason = str(exc)
            self._embedder_retry_after = float("inf") if is_permanent else (ts + self.retry_cooldown_s)
            logger.warning(
                "Tier-1 VisionEmbedder (%s) unavailable (%s); falling back to SmartVisionObserver: %s",
                self._engine.embedder.backend_name,
                "permanent" if is_permanent else f"retrying in {self.retry_cooldown_s:.0f}s",
                exc,
            )
            trig, diff, reason = self._fallback.observe_frame(jpeg_b64, mode=norm_mode, now=ts)
            obs = FrameObservation(
                should_trigger_proactive=trig,
                proactive_reason=reason,
                scene_delta=diff,
                snapshot={
                    "ready": True,
                    "backend": "pixel_diff",
                    "scene_delta": round(diff, 4),
                    "active_cues": [],
                    "visual_summary": "",
                    "disabled_reason": self._embedder_disabled_reason,
                    "retry_in_s": None if is_permanent else round(self.retry_cooldown_s, 1),
                },
            )
            self._last_obs = obs
            self._last_obs_ts = ts
            return obs

    @staticmethod
    def _safe_align_jpeg(
        jpeg_b64: str,
        *,
        max_tokens: int,
        geometry: VisionGeometry,
        max_edge: int | None = None,
    ) -> str:
        """Patch-align JPEG bytes; preserve synthetic test payloads verbatim if not real JPEG."""
        try:
            aligned, _w, _h, _tok = prepare_aligned_jpeg_b64(
                jpeg_b64,
                max_tokens=max_tokens,
                patch_align_px=geometry.patch_align_px,
                min_pixels=geometry.min_pixels,
                max_pixels=geometry.max_pixels,
                max_edge=max_edge,
                quality=85,
            )
            return aligned
        except Exception as exc:
            _align_failed(exc)
            return strip_data_url_prefix(jpeg_b64)

    async def inspect_turn(
        self,
        *,
        latest_jpeg_b64: str | None,
        detail_jpeg_b64: str | None = None,
        vision_enabled: bool,
        mode: str = "smart",
        now: float | None = None,
        user_text: str = "",
        allow_video: bool = False,
        force_detail: bool = False,
        geometry: VisionGeometry | None = None,
        ambient_max_tokens: int = 128,
        detail_max_tokens: int = 260,
        video_burst_fps: float = 2.0,
    ) -> VisionDecision:
        """Select Tier-1 cues-only, patch-aligned still, or zero-MP4 video burst for a turn."""
        norm_mode = "smart_kv" if mode == "smart" else mode
        if not vision_enabled or norm_mode == "off" or not (latest_jpeg_b64 or detail_jpeg_b64):
            return VisionDecision(attach_image_b64=None, reason="vision_off", media_tier="none")

        geom = geometry or VisionGeometry()
        ts = time.monotonic() if now is None else now
        has_motion_deixis = bool(user_text and _MOTION_DEIXIS_RE.search(user_text))
        has_detail_deixis = bool(user_text and _DETAIL_DEIXIS_RE.search(user_text))
        detail_src = detail_jpeg_b64 or latest_jpeg_b64 or ""
        ambient_src = latest_jpeg_b64 or detail_src

        # Fallback path when no Tier-1 embedding engine is active.
        if self._engine is None or self._embedder_in_backoff(ts):
            if force_detail or has_detail_deixis or has_motion_deixis:
                if allow_video and has_motion_deixis:
                    burst = self.get_ring_frames(max_frames=self.video_burst_max_frames, now=ts)
                    if len(burst) >= 2:
                        aligned_burst = [
                            self._safe_align_jpeg(
                                f,
                                max_tokens=self.video_burst_max_tokens,
                                geometry=geom,
                                max_edge=self.video_burst_max_edge,
                            )
                            for f in burst
                        ]
                        self.mark_vlm_sent(now=ts, jpeg_b64=burst[-1])
                        return VisionDecision(
                            attach_image_b64=None,
                            attach_video_frames_b64=aligned_burst,
                            attach_video_fps=video_burst_fps,
                            media_tier="video_burst",
                            reason="motion_deixis_video_burst",
                        )
                aligned = self._safe_align_jpeg(
                    detail_src, max_tokens=detail_max_tokens, geometry=geom
                )
                self.mark_vlm_sent(now=ts, jpeg_b64=detail_src)
                return VisionDecision(
                    attach_image_b64=aligned,
                    media_tier="still_detail",
                    reason="show_and_tell_forced" if force_detail else "visual_deixis_detail",
                )
            dec = await self._fallback.inspect_turn(
                latest_jpeg_b64=detail_src if norm_mode == "show_and_tell" else ambient_src,
                vision_enabled=vision_enabled,
                mode=norm_mode,
                now=ts,
            )
            if dec.attach_image_b64:
                tok_budget = detail_max_tokens if norm_mode == "show_and_tell" else ambient_max_tokens
                aligned = self._safe_align_jpeg(
                    dec.attach_image_b64, max_tokens=tok_budget, geometry=geom
                )
                return VisionDecision(
                    attach_image_b64=aligned,
                    visual_summary=dec.visual_summary,
                    reason=dec.reason,
                    media_tier="still_detail" if norm_mode == "show_and_tell" else "still_ambient",
                )
            return VisionDecision(
                attach_image_b64=None,
                visual_summary=dec.visual_summary,
                reason=dec.reason,
                media_tier="cues_only" if dec.visual_summary else "none",
            )

        # Tier-1 EmbeddingGemma 2 active path: ensure we have a fresh observation.
        obs = self._last_obs
        if obs is None or (ts - self._last_obs_ts) > 1.2:
            obs = await self.process_frame(
                ambient_src,
                mode=norm_mode,
                now=ts,
                allow_video=allow_video,
                push_to_ring=False,
            )
        # If process_frame triggered fallback due to an error, delegate cleanly.
        if self._embedder_in_backoff(ts):
            return await self.inspect_turn(
                latest_jpeg_b64=latest_jpeg_b64,
                detail_jpeg_b64=detail_jpeg_b64,
                vision_enabled=vision_enabled,
                mode=norm_mode,
                now=ts,
                user_text=user_text,
                allow_video=allow_video,
                force_detail=force_detail,
                geometry=geom,
                ambient_max_tokens=ambient_max_tokens,
                detail_max_tokens=detail_max_tokens,
                video_burst_fps=video_burst_fps,
            )

        snap = obs.snapshot
        cues = list(snap.get("active_cues") or [])
        summary = str(snap.get("visual_summary") or "")
        scene_delta = self._engine.current_scene_delta()
        elapsed_vlm = self._engine.seconds_since_last_vlm(now=ts)

        # 1) Motion burst escalation (zero-MP4 2-4 frames when supported by heylook + Qwen4).
        want_video = allow_video and (has_motion_deixis or obs.escalate_media == "video_burst")
        if want_video:
            burst = self.get_ring_frames(max_frames=self.video_burst_max_frames, now=ts)
            if len(burst) >= 2:
                aligned_burst = [
                    self._safe_align_jpeg(
                        f,
                        max_tokens=self.video_burst_max_tokens,
                        geometry=geom,
                        max_edge=self.video_burst_max_edge,
                    )
                    for f in burst
                ]
                self.mark_vlm_sent(now=ts, jpeg_b64=burst[-1])
                return VisionDecision(
                    attach_image_b64=None,
                    visual_summary=summary,
                    reason="motion_deixis_video" if has_motion_deixis else "tier1_motion_video",
                    attach_video_frames_b64=aligned_burst,
                    attach_video_fps=video_burst_fps,
                    media_tier="video_burst",
                    cues=cues,
                )

        # 2) Detail still escalation (Show & Tell, explicit button, visual deixis, or salient prop).
        if (
            force_detail
            or norm_mode == "show_and_tell"
            or has_detail_deixis
            or has_motion_deixis
            or obs.escalate_media in ("still_detail", "video_burst")
        ):
            aligned = self._safe_align_jpeg(
                detail_src, max_tokens=detail_max_tokens, geometry=geom
            )
            self.mark_vlm_sent(now=ts, jpeg_b64=detail_src)
            why = (
                "show_and_tell_forced"
                if force_detail
                else (
                    "show_and_tell"
                    if norm_mode == "show_and_tell"
                    else ("visual_deixis" if (has_detail_deixis or has_motion_deixis) else f"tier1_escalate:{obs.escalate_media}")
                )
            )
            return VisionDecision(
                attach_image_b64=aligned,
                visual_summary=summary,
                reason=why,
                media_tier="still_detail",
                cues=cues,
            )

        # 3) First VLM frame, large semantic delta, or periodic heartbeat -> compact ambient still.
        is_first = self._engine._last_vlm_vec is None
        if (
            is_first
            or scene_delta >= self._engine.semantic_diff_threshold
            or elapsed_vlm >= self.heartbeat_s
        ):
            aligned = self._safe_align_jpeg(
                ambient_src, max_tokens=ambient_max_tokens, geometry=geom
            )
            self.mark_vlm_sent(now=ts, jpeg_b64=ambient_src)
            if is_first:
                why = "first_frame"
            elif scene_delta >= self._engine.semantic_diff_threshold:
                why = f"semantic_delta:{scene_delta:.3f}"
            else:
                why = f"heartbeat:{elapsed_vlm:.1f}s"
            return VisionDecision(
                attach_image_b64=aligned,
                visual_summary=summary,
                reason=why,
                media_tier="still_ambient",
                cues=cues,
            )

        # 4) Routine static scene -> cues-only text on user turn (0 image tokens, full KV cache hit).
        return VisionDecision(
            attach_image_b64=None,
            visual_summary=summary or "[Live camera cues: scene steady, looking at camera]",
            reason=f"tier1_cues_kv_reuse:{scene_delta:.3f}",
            media_tier="cues_only",
            cues=cues,
        )
