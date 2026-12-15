"""Native client for fblissjr/heylookitsanllm (/v1/messages SSE + lifecycle + abort).

Speaks heylook's exact Anthropic-Messages-conformant wire protocol (v2.0.304+):
- Sends optional `x-api-key` resolved from config (`api_key` or `api_key_file`) and
  a fresh per-request `X-Request-ID` UUID so in-flight calls are immediately cancellable
  via `DELETE /v1/requests/{id}` or closed early during thinking via
  `POST /v1/requests/{id}/reasoning-end`.
- Reads full `/v1/models` metadata (`capabilities`, `sampler_defaults`, and the
  `engine` tree: `decoding`, `thinking.depth`, `speculative`, `cache`, `audio`)
  so model selection, `reasoning_effort`, vision planning (`/image-plan`), and
  explicit warm loading (`/models/{id}/load?warm=true`) adapt dynamically.
- Parses `message_start`, `heylook_progress` (prefill progress), `ping`
  keepalives, `content_block_delta` (`thinking_delta` + `text_delta`),
  `message_delta` (usage including `cache_read_input_tokens`), and
  `message_stop` (`performance.generation_tps` + `performance.cache`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import ssl
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Protocol, runtime_checkable
from urllib.parse import quote

import httpx

from talking_head.config import HeylookConfig
from talking_head.vision_geometry import VisionGeometry

logger = logging.getLogger(__name__)

VOICE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")

_VOICE_EFFORT_ORDER = ("minimal", "low", "medium", "high", "xhigh", "max")
_PARAM_B_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*[bB](?!\w)")
_MOE_ACTIVE_RE = re.compile(r"[-_]A(\d+(?:\.\d+)?)[bB](?!\w)", re.IGNORECASE)
# Sentinel distinguishing "caller omitted override (fall back to HeylookConfig)" from
# explicit `None` ("omit from /v1/messages so heylook's 4-layer sampler cascade wins").
UNSET: Any = object()

PRESET_EXTERNAL_KEY_MIN_VERSION: tuple[int, int, int] = (2, 0, 419)
GLOBAL_VOICE_DELETE_MIN_VERSION: tuple[int, int, int] = (2, 0, 429)
HEYLOOK_V2_458_MIN_VERSION: tuple[int, int, int] = (2, 0, 458)


def parse_server_version(raw: str | None) -> tuple[int, ...] | None:
    """Parse a numeric semver prefix like `'2.0.458'` or `'v2.0.425-rc1'` into ints."""
    text = str(raw or "").strip()
    if not text:
        return None
    if text.startswith(("v", "V")):
        text = text[1:]
    parts: list[int] = []
    for chunk in text.split("."):
        digits: list[str] = []
        for ch in chunk:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if not digits:
            break
        parts.append(int("".join(digits)))
    return tuple(parts) if len(parts) >= 2 else None


def server_version_at_least(raw: str | None, minimum: tuple[int, int, int]) -> bool:
    """Return True only when `raw` parses as a numeric version `>= minimum`."""
    parsed = parse_server_version(raw)
    if parsed is None:
        return False
    padded = parsed + (0,) * max(0, len(minimum) - len(parsed))
    return padded[: len(minimum)] >= minimum


def _fact_value(obj: Any) -> Any:
    """Unwrap heylook's `{value, provenance, source}` metadata wrapper."""
    if isinstance(obj, dict) and "value" in obj:
        return obj.get("value")
    return obj


class HeylookHTTPStatusError(RuntimeError):
    """HTTP error raised by HeylookMessagesClient carrying the numeric status code."""

    def __init__(self, message: str, *, status_code: int, path: str = "", body: str = "") -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.path = path
        self.body = body


@dataclass
class HeylookModelInfo:
    id: str
    capabilities: set[str] = field(default_factory=set)
    modalities: set[str] = field(default_factory=set)
    thinking_default: bool = False
    provider: str = ""
    decoding_mode: str | None = None
    speculative_drafter: str | None = None
    cache_reuse: str | None = None
    sampler_defaults: dict[str, Any] = field(default_factory=dict)
    thinking_depth_values: list[str] = field(default_factory=list)
    thinking_depth_default: str | None = None
    thinking_depth_off: list[str] = field(default_factory=list)
    thinking_depth_changes_prefix: bool = False
    thinking_depth_off_rejects_depth: bool = False
    audio_engine: dict[str, Any] | None = None
    vision_engine: dict[str, Any] | None = None
    embedding_engine: dict[str, Any] | None = None
    engine_runtime: str = ""
    metal_keep_alive_seconds: int | None = None

    @classmethod
    def from_api_dict(cls, m: dict[str, Any]) -> HeylookModelInfo:
        caps_raw = m.get("capabilities")
        caps = {str(c) for c in caps_raw} if isinstance(caps_raw, list) else set()
        mods_raw = m.get("modalities")
        mods = {str(c) for c in mods_raw} if isinstance(mods_raw, list) else set()

        engine = m.get("engine") if isinstance(m.get("engine"), dict) else {}
        decoding = engine.get("decoding") if isinstance(engine.get("decoding"), dict) else {}
        spec = engine.get("speculative") if isinstance(engine.get("speculative"), dict) else {}
        cache = engine.get("cache") if isinstance(engine.get("cache"), dict) else {}
        think = engine.get("thinking") if isinstance(engine.get("thinking"), dict) else {}
        depth = think.get("depth") if isinstance(think.get("depth"), dict) else {}

        cache_reuse = _fact_value(cache.get("reuse_mode")) or _fact_value(cache.get("reuse_class"))
        spec_drafter = _fact_value(spec.get("drafter"))
        dec_mode = _fact_value(decoding.get("mode"))

        depth_vals_raw = depth.get("values")
        depth_vals = [str(v) for v in depth_vals_raw] if isinstance(depth_vals_raw, list) else []
        depth_off_raw = depth.get("off")
        depth_off = [str(v) for v in depth_off_raw] if isinstance(depth_off_raw, list) else []
        depth_default_raw = depth.get("default")
        depth_default = str(depth_default_raw) if depth_default_raw is not None else None

        sampler_defaults = (
            dict(m["sampler_defaults"]) if isinstance(m.get("sampler_defaults"), dict) else {}
        )
        audio_engine = (
            dict(engine["audio"]) if isinstance(engine.get("audio"), dict) else None
        )
        vision_engine = (
            dict(engine["vision"]) if isinstance(engine.get("vision"), dict) else None
        )
        embedding_engine = (
            dict(engine["embedding"]) if isinstance(engine.get("embedding"), dict) else None
        )
        engine_runtime = str(_fact_value(engine.get("runtime")) or "").strip().lower()
        settings_obj = engine.get("settings") if isinstance(engine.get("settings"), dict) else {}
        mka_raw = _fact_value(settings_obj.get("metal_keep_alive"))
        metal_keep_alive_seconds: int | None = None
        if isinstance(mka_raw, (int, float)) and not isinstance(mka_raw, bool) and mka_raw >= 0:
            metal_keep_alive_seconds = int(mka_raw)
        elif isinstance(mka_raw, str) and mka_raw.strip().isdigit():
            metal_keep_alive_seconds = int(mka_raw.strip())

        return cls(
            id=str(m["id"]),
            capabilities=caps,
            modalities=mods,
            thinking_default=bool(m.get("thinking_default", False)),
            provider=str(m.get("provider") or ""),
            decoding_mode=str(dec_mode) if dec_mode is not None else None,
            speculative_drafter=str(spec_drafter) if spec_drafter else None,
            cache_reuse=str(cache_reuse) if cache_reuse is not None else None,
            sampler_defaults=sampler_defaults,
            thinking_depth_values=depth_vals,
            thinking_depth_default=depth_default,
            thinking_depth_off=depth_off,
            thinking_depth_changes_prefix=bool(depth.get("changes_prefix", False)),
            thinking_depth_off_rejects_depth=bool(depth.get("off_rejects_depth", False)),
            audio_engine=audio_engine,
            vision_engine=vision_engine,
            embedding_engine=embedding_engine,
            engine_runtime=engine_runtime,
            metal_keep_alive_seconds=metal_keep_alive_seconds,
        )

    @property
    def supports_chat(self) -> bool:
        # Backward compat if an older/mock server omits `capabilities`
        return not self.capabilities or "chat" in self.capabilities

    @property
    def supports_vision(self) -> bool:
        return not self.capabilities or "vision" in self.capabilities

    @property
    def supports_system_media(self) -> bool:
        if "system_media" in self.capabilities:
            return True
        raw = _fact_value((self.vision_engine or {}).get("supports_system_media"))
        return bool(raw) if isinstance(raw, bool) else False

    @property
    def supports_video(self) -> bool:
        if "video" in self.capabilities and self.supports_chat:
            return True
        raw = _fact_value((self.vision_engine or {}).get("supports_video"))
        return bool(raw) if isinstance(raw, bool) else False

    @property
    def vision_patch_align_px(self) -> int:
        raw = _fact_value((self.vision_engine or {}).get("patch_align_px"))
        if isinstance(raw, (int, float)) and raw > 0:
            return int(raw)
        # Sensible model-family defaults before heylook Phase 3 exposes engine.vision:
        # Gemma 4 uses 16x3=48 px alignment; Qwen3/Qwen4 VL uses 16x2=32 px alignment.
        low = self.id.lower()
        if "gemma-4" in low or "gemma4" in low:
            return 48
        return 32

    @property
    def vision_min_pixels(self) -> int:
        raw = _fact_value((self.vision_engine or {}).get("min_pixels"))
        if isinstance(raw, (int, float)) and raw > 0:
            return int(raw)
        return 65536

    @property
    def vision_max_pixels(self) -> int:
        raw = _fact_value((self.vision_engine or {}).get("max_pixels"))
        if isinstance(raw, (int, float)) and raw > 0:
            return int(raw)
        return 16777216

    @property
    def vision_native_grid_px(self) -> int:
        raw = _fact_value((self.vision_engine or {}).get("native_grid_px"))
        if isinstance(raw, (int, float)) and raw > 0:
            return int(raw)
        return 768

    @property
    def vision_temporal_patch_size(self) -> int:
        raw = _fact_value((self.vision_engine or {}).get("temporal_patch_size"))
        if isinstance(raw, (int, float)) and raw > 0:
            return int(raw)
        return 2

    def vision_geometry(self) -> VisionGeometry:
        return VisionGeometry(
            patch_align_px=self.vision_patch_align_px,
            min_pixels=self.vision_min_pixels,
            max_pixels=self.vision_max_pixels,
            native_grid_px=self.vision_native_grid_px,
            temporal_patch_size=self.vision_temporal_patch_size,
            supports_system_media=self.supports_system_media,
            supports_video=self.supports_video,
        )

    @property
    def supports_embedding(self) -> bool:
        return (
            "embedding" in self.capabilities
            or "embeddings" in self.capabilities
            or self.embedding_engine is not None
        )

    @property
    def embedding_compute(self) -> str:
        eng = self.embedding_engine or {}
        raw = eng.get("compute")
        if raw is None:
            raw = eng.get("compute_placement")
        return str(_fact_value(raw) or "").strip().lower()

    @property
    def is_ane_embedding(self) -> bool:
        """True only for non-evicting CoreAI ANE embedding models (never MLX/GGUF LRU models)."""
        return self.supports_embedding and (
            self.engine_runtime == "coreai-ane" or self.embedding_compute == "ane"
        )

    @property
    def embedding_modalities(self) -> set[str]:
        raw = (self.embedding_engine or {}).get("modalities")
        if isinstance(raw, list):
            return {str(x).lower() for x in raw}
        return {str(x).lower() for x in self.modalities}

    @property
    def embedding_prompts(self) -> list[str]:
        raw = (self.embedding_engine or {}).get("prompts")
        if isinstance(raw, dict):
            return [str(k) for k in raw.keys()]
        if isinstance(raw, list):
            return [str(k) for k in raw]
        return []

    @property
    def embedding_vision_tokens(self) -> list[int]:
        raw = (self.embedding_engine or {}).get("vision_tokens")
        if isinstance(raw, list):
            out: list[int] = []
            for x in raw:
                if isinstance(x, int) and not isinstance(x, bool) and x > 0:
                    out.append(int(x))
            return out
        return []

    @property
    def embedding_audio_windows(self) -> dict[str, Any] | None:
        raw = (self.embedding_engine or {}).get("audio_windows")
        return dict(raw) if isinstance(raw, dict) else None

    @property
    def embedding_video_windows(self) -> dict[str, Any] | None:
        raw = (self.embedding_engine or {}).get("video_windows")
        return dict(raw) if isinstance(raw, dict) else None

    @property
    def supports_thinking(self) -> bool:
        return not self.capabilities or "thinking" in self.capabilities

    @property
    def supports_thinking_budget(self) -> bool:
        return not self.capabilities or "thinking_budget" in self.capabilities

    @property
    def supports_reasoning_effort(self) -> bool:
        return "reasoning_effort" in self.capabilities and bool(self.thinking_depth_values)

    @property
    def supports_layer_contrast(self) -> bool:
        return "layer_contrast" in self.capabilities

    @property
    def supports_stt(self) -> bool:
        return "stt" in self.capabilities

    @property
    def supports_tts(self) -> bool:
        return "tts" in self.capabilities

    @property
    def supports_tts_streaming(self) -> bool:
        return "tts_streaming" in self.capabilities or bool(
            (self.audio_engine or {}).get("supports_streaming_pcm")
        )

    @property
    def supports_tts_instruct(self) -> bool:
        return "tts_instruct" in self.capabilities or bool(
            (self.audio_engine or {}).get("supports_instruct")
        )

    @property
    def supports_tts_prosody(self) -> bool:
        return "tts_prosody" in self.capabilities or bool(
            (self.audio_engine or {}).get("supports_prosody")
        )

    @property
    def tts_prosody_axes(self) -> list[str]:
        raw = (self.audio_engine or {}).get("prosody_axes")
        return [str(a) for a in raw if str(a).strip()] if isinstance(raw, list) else []

    @property
    def tts_prosody_bounds(self) -> tuple[float, float, int]:
        """Return `(weight_min, weight_max, max_axes)` for `POST /v1/audio/speech` `prosody`."""
        limits = (self.audio_engine or {}).get("limits")
        if not isinstance(limits, dict):
            return -2.0, 2.0, 16
        wmin = limits.get("prosody_weight_min")
        wmax = limits.get("prosody_weight_max")
        max_axes = limits.get("max_prosody_axes")
        lo = float(wmin) if isinstance(wmin, (int, float)) and not isinstance(wmin, bool) else -2.0
        hi = float(wmax) if isinstance(wmax, (int, float)) and not isinstance(wmax, bool) else 2.0
        if lo > hi:
            lo, hi = hi, lo
        cap = (
            int(max_axes)
            if isinstance(max_axes, (int, float)) and not isinstance(max_axes, bool) and max_axes > 0
            else 16
        )
        return lo, hi, cap

    @property
    def supports_voice_cloning(self) -> bool:
        return "voice_cloning" in self.capabilities or bool(
            (self.audio_engine or {}).get("supports_ref_audio")
        )

    @property
    def tts_max_instruct_chars(self) -> int:
        limits = (self.audio_engine or {}).get("limits")
        raw = limits.get("max_instruct_chars") if isinstance(limits, dict) else None
        return int(raw) if isinstance(raw, (int, float)) and raw > 0 else 512

    @property
    def audio_voices(self) -> list[str]:
        raw = (self.audio_engine or {}).get("voices")
        return [str(v) for v in raw] if isinstance(raw, list) else []

    @property
    def audio_builtin_voices(self) -> list[str]:
        """Preset built-in speakers, excluding user-registered clones (heylook v2.0.351+)."""
        raw = (self.audio_engine or {}).get("builtin_voices")
        if isinstance(raw, list):
            return [str(v) for v in raw]
        return self.audio_voices

    @property
    def audio_registered_voices(self) -> list[str]:
        """Server-side registered clone voices in `<model_dir>/voices/` (heylook v2.0.351+)."""
        raw = (self.audio_engine or {}).get("registered_voices")
        return [str(v) for v in raw] if isinstance(raw, list) else []

    @property
    def audio_sample_rate(self) -> int | None:
        raw = (self.audio_engine or {}).get("sample_rate")
        return int(raw) if isinstance(raw, (int, float)) and raw > 0 else None

    @property
    def tts_model_type(self) -> str:
        return str((self.audio_engine or {}).get("tts_model_type") or "").lower()

    @property
    def audio_compute(self) -> str:
        return str(_fact_value((self.audio_engine or {}).get("compute")) or "").strip().lower()

    @property
    def is_diffusion(self) -> bool:
        return self.decoding_mode == "diffusion" or "diffusion" in self.id.lower()

    @property
    def has_speculative_drafter(self) -> bool:
        return bool(self.speculative_drafter)

    def pick_voice_reasoning_effort(
        self,
        preferred: str | None = None,
        *,
        thinking_enabled: bool = True,
    ) -> str | None:
        """Select a guaranteed-valid `reasoning_effort` value for this model.

        Never returns a value outside `thinking_depth_values` (which would 400 on heylook).
        """
        if not self.supports_reasoning_effort:
            return None

        allowed = self.thinking_depth_values
        off_set = set(self.thinking_depth_off)
        if not thinking_enabled:
            # Never emit a non-off reasoning_effort alongside `thinking: disabled` (heylook rejects as conflicting).
            # Models with a depth-only off switch (no boolean `thinking` cap) disable via depth.off.
            if not self.supports_thinking:
                if preferred and preferred in allowed and (preferred in off_set or preferred == "none"):
                    return preferred
                for off_val in (*self.thinking_depth_off, "none"):
                    if off_val in allowed:
                        return off_val
            return None

        if preferred and preferred in allowed and preferred not in off_set and preferred != "none":
            return preferred

        # Thinking enabled: choose the lowest-latency non-off tier for live voice calls.
        for tier in _VOICE_EFFORT_ORDER:
            if tier in allowed and tier not in off_set:
                return tier
        for val in allowed:
            if val not in off_set and val != "none":
                return val
        return None


def select_best_voice_model(
    infos: list[HeylookModelInfo],
    *,
    resident: list[str] | None = None,
) -> HeylookModelInfo | None:
    """Rank chat-capable models for low-latency live voice + optional webcam calls.

    Prefers autoregressive MLX models with vision + speculative drafter + sparse MoE
    active parameter geometry (and already-resident models), while penalizing diffusion
    models, 100B+ giants, and sub-2B toy checkpoints.
    """
    chat_models = [m for m in infos if m.supports_chat]
    if not chat_models:
        return None

    resident_set = set(resident or [])

    def _score(idx_model: tuple[int, HeylookModelInfo]) -> tuple[float, int]:
        idx, m = idx_model
        score = 0.0
        if m.is_diffusion:
            score -= 60.0
        if m.supports_vision:
            score += 20.0
        if m.has_speculative_drafter:
            score += 20.0
        if m.provider == "mlx":
            score += 10.0
        if _MOE_ACTIVE_RE.search(m.id):
            score += 12.0
        if m.id in resident_set:
            score += 15.0

        # Estimate total parameter scale from ID (avoid picking 235B or 0.6B by default)
        sizes = [float(s) for s in _PARAM_B_RE.findall(m.id)]
        if sizes:
            largest_b = max(sizes)
            if largest_b >= 100.0:
                score -= 25.0
            elif largest_b < 2.0:
                score -= 15.0
        # Higher score wins; preserve server list order on ties (-idx)
        return (score, -idx)

    return max(enumerate(chat_models), key=_score)[1]


def select_best_tts_model(
    infos: list[HeylookModelInfo],
    *,
    resident: list[str] | None = None,
    prefer_voice_cloning: bool = False,
) -> HeylookModelInfo | None:
    """Rank TTS models from `/v1/models` for consistent multi-clause avatar speech.

    Prefers streaming PCM16 models with deterministic voices (CustomVoice built-in
    speakers or Base models with server-side `<model_dir>/voices/` clips) over
    unconditioned Base checkpoints that randomize speaker identity per clause.
    """
    tts_models = [m for m in infos if m.supports_tts]
    if not tts_models:
        return None

    resident_set = set(resident or [])

    def _score(idx_model: tuple[int, HeylookModelInfo]) -> tuple[float, int]:
        idx, m = idx_model
        score = 0.0
        if m.supports_tts_streaming:
            score += 20.0
        if prefer_voice_cloning:
            if m.supports_voice_cloning:
                score += 40.0
                # Prefer dual-capable CustomVoice (voice_cloning + tts_instruct, heylook v2.0.351+)
                # over Base-only so built-in and cloned characters share one hot TTS model and
                # cloned voices unlock dynamic prosody/instruct steering.
                if m.supports_tts_instruct:
                    score += 15.0
        else:
            # Deterministic voice across SpeechChunker clauses is critical for avatars
            if m.audio_builtin_voices or m.audio_voices:
                score += 30.0
            if m.tts_model_type == "custom_voice":
                score += 10.0
            if m.supports_voice_cloning and m.supports_tts_instruct:
                score += 5.0
        if m.supports_tts_prosody:
            score += 10.0
        if m.id in resident_set:
            score += 10.0
        return (score, -idx)

    return max(enumerate(tts_models), key=_score)[1]


def select_best_stt_model(
    infos: list[HeylookModelInfo],
    *,
    resident: list[str] | None = None,
) -> HeylookModelInfo | None:
    """Rank STT models from `/v1/models`, preferring ANE Cohere over ANE Parakeet, then MLX Parakeet."""
    stt_models = [m for m in infos if m.supports_stt]
    if not stt_models:
        return None

    resident_set = set(resident or [])

    def _score(idx_model: tuple[int, HeylookModelInfo]) -> tuple[float, int]:
        idx, m = idx_model
        low = m.id.lower()
        is_ane = m.engine_runtime == "coreai-ane" or m.audio_compute == "ane"
        arch = str((m.audio_engine or {}).get("architecture") or "").lower()
        is_cohere = "cohere" in low or "cohere" in arch
        is_parakeet = "parakeet" in low

        score = 0.0
        if is_ane:
            score += 30.0
        if is_cohere and is_ane:
            score += 40.0
        elif is_parakeet:
            score += 25.0
        elif is_cohere:
            score += 20.0
        if "nemotron" in low or "streaming" in low:
            score -= 10.0
        if m.id in resident_set:
            score += 10.0
        return (score, -idx)

    return max(enumerate(stt_models), key=_score)[1]


def select_best_ane_embedding_model(
    infos: list[HeylookModelInfo],
    *,
    resident: list[str] | None = None,
) -> HeylookModelInfo | None:
    """Strictly select a non-evicting ANE multimodal embedding model from `/v1/models`.

    Refuses MLX/GGUF embedding rows because those share heylook's 1-model LLM LRU and
    would evict the active chat model on every webcam frame.
    """
    candidates = [
        m
        for m in infos
        if m.is_ane_embedding and (not m.embedding_modalities or "image" in m.embedding_modalities)
    ]
    if not candidates:
        return None
    resident_set = set(resident or [])

    def _score(idx_model: tuple[int, HeylookModelInfo]) -> tuple[float, int]:
        idx, m = idx_model
        low = m.id.lower()
        score = 0.0
        if "embeddinggemma" in low:
            score += 30.0
        if "video" in m.embedding_modalities:
            score += 10.0
        if m.id in resident_set:
            score += 15.0
        return (score, -idx)

    return max(enumerate(candidates), key=_score)[1]


@dataclass
class LLMStreamEvent:
    kind: str  # "request_id" | "prefill_progress" | "thinking" | "text" | "usage" | "performance" | "done"
    text: str = ""
    request_id: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    performance: dict[str, Any] = field(default_factory=dict)
    prefill: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Contract shared by `HeylookMessagesClient` and `MockHeylookClient` (S6)."""

    supports_model_catalog: bool
    supports_presets: bool
    supports_voice_registry: bool
    supports_remote_embeddings: bool
    supports_model_preload: bool

    def shared_client_for(self, base_url: str, headers: dict[str, str]) -> httpx.AsyncClient | None: ...

    def get_cached_model_info(self, model_id: str | None) -> HeylookModelInfo | None: ...

    def cached_model_infos(self) -> list[HeylookModelInfo]: ...

    async def get_capabilities(self) -> dict[str, Any]: ...

    async def get_system_metrics(self) -> dict[str, Any]: ...

    async def get_resident_models(self) -> list[str]: ...

    async def get_performance_profile(self, time_range: str = "1h") -> dict[str, Any] | None: ...

    async def list_model_info(self) -> list[HeylookModelInfo]: ...

    async def list_models(self) -> list[str]: ...

    async def load_model(
        self,
        model_id: str,
        *,
        warm: bool = True,
        warm_vision: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]: ...

    async def ensure_model_loaded(
        self,
        model_id: str | None = None,
        *,
        warm: bool = True,
        warm_vision: bool = False,
    ) -> tuple[str, bool, float]: ...

    async def register_voice(
        self,
        model_id: str,
        name: str,
        wav_bytes: bytes,
        *,
        ref_text: str = "",
        overwrite: bool = True,
    ) -> dict[str, Any]: ...

    async def delete_voice(self, model_id: str | None, name: str) -> dict[str, Any]: ...

    async def list_presets(self, *, timeout_seconds: float = 10.0) -> list[dict[str, Any]]: ...

    async def create_preset(
        self,
        *,
        name: str,
        system_prompt: str | None = None,
        params: dict[str, Any] | None = None,
        external_key: str | None = None,
        tags: list[str] | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]: ...

    async def update_preset(
        self,
        preset_id: str,
        *,
        name: str | None = None,
        system_prompt: str | None = None,
        tags: list[str] | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]: ...

    async def delete_preset(
        self, preset_id: str, *, timeout_seconds: float = 10.0
    ) -> dict[str, Any]: ...

    async def sync_presets(
        self,
        presets: list[dict[str, Any]],
        *,
        mode: str = "apply",
        overwrite: bool = False,
        auto_update: bool = True,
        sync_params: bool = False,
        reset_params: bool = False,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]: ...

    async def plan_image_sizes(
        self,
        model_id: str,
        sizes: list[tuple[int, int]],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None: ...

    async def embed(
        self,
        *,
        model: str,
        inputs: list[dict[str, Any]],
        dimensions: int | None = None,
        vision_tokens: int | None = None,
        request_id: str | None = None,
        timeout_seconds: float = 15.0,
        max_attempts: int = 2,
    ) -> dict[str, Any]: ...

    async def warm_cache(self, **kwargs: Any) -> dict[str, Any] | None: ...

    def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        thinking_enabled: bool | None = None,
        thinking_budget_tokens: int | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = UNSET,
        temperature: float | None = UNSET,
        top_p: float | None = UNSET,
        top_k: int | None = UNSET,
        min_p: float | None = UNSET,
        presence_penalty: float | None = UNSET,
        layer_contrast: float | None = UNSET,
        image_b64: str | None = None,
        image_media_type: str = "image/jpeg",
        avatar_portrait_b64: str | None = None,
        avatar_portrait_label: str = "",
        avatar_portrait_mode: str = "auto",
        video_frames_b64: list[str] | None = None,
        video_fps: float = 2.0,
        request_id: str | None = None,
    ) -> AsyncIterator[LLMStreamEvent]: ...

    async def abort_request(self, request_id: str) -> bool: ...

    async def end_reasoning(self, request_id: str) -> bool: ...

    async def aclose(self) -> None: ...


def resolve_heylook_api_key(
    explicit_key: str = "",
    explicit_key_file: str = "",
) -> str | None:
    """Resolve optional heylook access key from config (`api_key` or `api_key_file`)."""
    if explicit_key.strip():
        return explicit_key.strip()
    key_file = explicit_key_file.strip()
    if key_file:
        candidate = Path(key_file).expanduser()
        try:
            if candidate.is_file():
                raw = candidate.read_text(encoding="utf-8").strip()
                if raw:
                    return raw
        except OSError as exc:
            logger.warning("heylook api_key_file %s could not be read: %s", candidate, exc)
            return None
        logger.warning("heylook api_key_file %s is missing or empty", candidate)
    return None


def build_heylook_headers(
    explicit_key: str = "",
    *,
    explicit_key_file: str = "",
    backend: str = "heylook_audio",
    fallback_api_key: str = "",
    fallback_api_key_file: str = "",
) -> dict[str, str]:
    """Resolve auth headers from config for heylook LLM, STT, TTS, doctor, and tuner."""
    key = resolve_heylook_api_key(explicit_key, explicit_key_file)
    if key:
        return {"x-api-key": key}
    if backend == "heylook_audio":
        key = resolve_heylook_api_key(fallback_api_key, fallback_api_key_file)
        if key:
            return {"x-api-key": key}
    return {}


DEFAULT_HTTP_KEEPALIVE_EXPIRY_S = 60.0


def build_http_async_client(
    *,
    base_url: str,
    headers: dict[str, str],
    timeout: httpx.Timeout,
    verify: ssl.SSLContext | bool = True,
) -> httpx.AsyncClient:
    """Create a pooled HTTP/2-capable httpx.AsyncClient with warm keep-alive."""
    return httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        headers=headers,
        timeout=timeout,
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=DEFAULT_HTTP_KEEPALIVE_EXPIRY_S,
        ),
        http2=True,
        verify=verify,
    )


def build_messages_payload(
    *,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    thinking_enabled: bool,
    thinking_budget_tokens: int | None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    layer_contrast: float | None = None,
    reasoning_effort: str | None = None,
    image_b64: str | None = None,
    image_media_type: str = "image/jpeg",
    avatar_portrait_b64: str | None = None,
    avatar_portrait_label: str = "",
    avatar_portrait_mode: str = "auto",
    video_frames_b64: list[str] | None = None,
    video_fps: float = 2.0,
    include_thinking: bool = True,
    include_thinking_budget: bool = True,
    include_layer_contrast: bool = True,
    allow_images: bool = True,
    supports_system_media: bool = False,
    allow_video: bool = False,
    open_final_user_turn: bool = False,
) -> dict[str, Any]:
    """Construct a schema-valid heylookitsanllm POST /v1/messages body.

    Unset sampler fields (`max_tokens=None`, `temperature=None`) are omitted so
    heylook's 4-layer sampler cascade (vendor metadata -> model config) applies.
    When thinking is enabled with a budget and `max_tokens` is tight, expands
    `max_tokens` so the thinking budget does not starve the spoken reply.
    """
    system_field: str | list[dict[str, Any]] = system_prompt
    wire_messages: list[dict[str, Any]] = []
    eff_media_type = (image_media_type or "").strip() or "image/jpeg"
    clean_portrait_b64 = (avatar_portrait_b64 or "").strip() or None
    clean_turn_image_b64 = (image_b64 or "").strip() or None

    mode = (avatar_portrait_mode or "auto").strip().lower()
    if clean_portrait_b64 and allow_images and mode not in ("off", "mirror_pass"):
        label = avatar_portrait_label.strip() or (
            "This image shows your own appearance on this video call. Stay consistent with "
            "it if the caller asks; otherwise do not describe yourself unprompted."
        )
        portrait_block: dict[str, Any] = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": eff_media_type,
                "data": clean_portrait_b64,
            },
        }
        if supports_system_media and mode in ("auto", "system_media"):
            # Native system-turn media (heylook Phase 2): place portrait first so APC
            # checkpoints cleanly right after [system + system_media].
            sys_blocks: list[dict[str, Any]] = [
                {"type": "text", "text": label},
                portrait_block,
            ]
            if system_prompt:
                sys_blocks.append({"type": "text", "text": system_prompt})
            system_field = sys_blocks
        elif mode in ("turn0_prefill", "system_media"):
            # Pinned visual bootstrap turn outside caller history (never touched by
            # TurnManager._attach_image or _trim_history).
            wire_messages.append(
                {
                    "role": "user",
                    "content": [
                        portrait_block,
                        {"type": "text", "text": label},
                    ],
                }
            )
            wire_messages.append(
                {
                    "role": "assistant",
                    "content": "Got it, I know what I look like and will stay consistent with my appearance.",
                }
            )

    def _norm_frames(raw_frames: list[str] | None) -> list[str]:
        if not raw_frames:
            return []
        cleaned = [s for f in raw_frames if isinstance(f, str) and (s := f.strip())]
        if len(cleaned) < 2:
            return []
        if len(cleaned) % 2 == 1:
            cleaned.append(cleaned[-1])
        return cleaned

    # Normalize zero-MP4 video burst frames (even frame count for temporal_patch_size=2).
    norm_video_frames = _norm_frames(video_frames_b64)

    for idx, msg in enumerate(messages):
        is_last_user = idx == len(messages) - 1 and msg["role"] == "user"
        msg_video_frames = (
            norm_video_frames
            if (is_last_user and norm_video_frames)
            else (
                _norm_frames(msg.get("video_frames_b64"))
                if (msg["role"] == "user" and isinstance(msg.get("content"), str))
                else []
            )
        )
        msg_video_fps = (
            float(video_fps)
            if (is_last_user and norm_video_frames)
            else float(msg.get("video_fps") or video_fps)
        )
        if msg_video_frames and allow_video:
            blocks: list[dict[str, Any]] = [
                {
                    "type": "video",
                    "source": {
                        "type": "frames",
                        "frames": [
                            {"media_type": eff_media_type, "data": f}
                            for f in msg_video_frames
                        ],
                        "fps": msg_video_fps,
                    },
                }
            ]
            if msg.get("content") or not (is_last_user and open_final_user_turn):
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
            wire_messages.append({"role": "user", "content": blocks})
            continue

        # An earlier user message may carry the camera frame it was sent with (`image_b64`).
        # Re-sending it in place keeps the request's image set, and so heylook's prefix-cache
        # key, the same from turn to turn until a new frame replaces it.
        msg_image = clean_turn_image_b64 if (is_last_user and clean_turn_image_b64) else None
        if msg_image is None and msg_video_frames and allow_images:
            msg_image = msg_video_frames[-1]
        if (
            msg_image is None
            and allow_images
            and msg["role"] == "user"
            and isinstance(msg.get("content"), str)
        ):
            raw_msg_img = msg.get("image_b64")
            msg_image = raw_msg_img.strip() if isinstance(raw_msg_img, str) else None
            if not msg_image:
                msg_image = None
        if msg_image:
            blocks = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": eff_media_type,
                        "data": msg_image,
                    },
                },
            ]
            if msg.get("content") or not (is_last_user and open_final_user_turn):
                blocks.append({"type": "text", "text": msg.get("content", "")})
            wire_messages.append({"role": "user", "content": blocks})
        else:
            wire_messages.append({"role": msg["role"], "content": msg["content"]})

    effective_max_tokens = max_tokens
    if (
        effective_max_tokens is not None
        and include_thinking
        and thinking_enabled
        and include_thinking_budget
        and thinking_budget_tokens is not None
        and thinking_budget_tokens > 0
        and effective_max_tokens < thinking_budget_tokens + 96
    ):
        effective_max_tokens = thinking_budget_tokens + effective_max_tokens

    body: dict[str, Any] = {
        "model": model,
        "system": system_field,
        "messages": wire_messages,
        "stream": True,
    }
    if open_final_user_turn:
        body["open_final_user_turn"] = True
    if effective_max_tokens is not None:
        body["max_tokens"] = effective_max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if min_p is not None:
        body["min_p"] = min_p
    if presence_penalty is not None:
        body["presence_penalty"] = presence_penalty
    if include_layer_contrast and layer_contrast is not None and layer_contrast > 0.0:
        body["layer_contrast"] = layer_contrast
    if include_thinking:
        thinking: dict[str, Any] = {"type": "enabled" if thinking_enabled else "disabled"}
        # heylook v2.0.419+: budget_tokens=0 explicitly uncaps thinking (overriding any
        # model.heylook.toml default), while omitting budget_tokens (None) inherits it.
        if (
            thinking_enabled
            and include_thinking_budget
            and thinking_budget_tokens is not None
            and thinking_budget_tokens >= 0
        ):
            thinking["budget_tokens"] = int(thinking_budget_tokens)
        body["thinking"] = thinking
    if reasoning_effort and (thinking_enabled or not include_thinking):
        body["reasoning_effort"] = reasoning_effort
    return body


def parse_sse_data(raw_data: str) -> list[LLMStreamEvent]:
    """Convert one SSE `data:` JSON frame from heylook /v1/messages into typed events."""
    payload = json.loads(raw_data)
    etype = payload.get("type")
    out: list[LLMStreamEvent] = []

    if etype == "ping":
        return out
    if etype == "heylook_progress":
        prefill = payload.get("prefill") or {}
        if prefill:
            out.append(LLMStreamEvent(kind="prefill_progress", prefill=prefill))
    elif etype == "message_start":
        msg = payload.get("message") or {}
        req_id = msg.get("id")
        if req_id:
            out.append(LLMStreamEvent(kind="request_id", request_id=str(req_id)))
    elif etype == "content_block_delta":
        delta = payload.get("delta") or {}
        dtype = delta.get("type")
        if dtype == "thinking_delta":
            # heylook emits both `thinking` and `text` spellings on ThinkingDelta
            chunk = delta.get("thinking") or delta.get("text") or ""
            if chunk:
                out.append(LLMStreamEvent(kind="thinking", text=chunk))
        elif dtype == "text_delta":
            chunk = delta.get("text") or ""
            if chunk:
                out.append(LLMStreamEvent(kind="text", text=chunk))
    elif etype == "message_delta":
        usage = payload.get("usage") or {}
        delta = payload.get("delta") or {}
        out.append(
            LLMStreamEvent(
                kind="usage",
                usage=usage,
                stop_reason=delta.get("stop_reason"),
            )
        )
    elif etype == "message_stop":
        perf = payload.get("performance")
        if isinstance(perf, dict) and perf:
            out.append(LLMStreamEvent(kind="performance", performance=perf))
        out.append(LLMStreamEvent(kind="done"))
    elif etype == "error":
        err = payload.get("error") or payload
        if isinstance(err, dict):
            err_type = err.get("type") or "stream_error"
            err_msg = err.get("message") or json.dumps(err)
            raise RuntimeError(f"heylook stream error ({err_type}): {err_msg}")
        raise RuntimeError(f"heylook stream error: {err}")

    return out


class HeylookMessagesClient:
    """Real HTTP/SSE client for heylookitsanllm (v2.0.304+ lifecycle & capabilities)."""

    supports_model_catalog: bool = True
    supports_presets: bool = True
    supports_voice_registry: bool = True
    supports_remote_embeddings: bool = True
    supports_model_preload: bool = True

    def __init__(self, config: HeylookConfig) -> None:
        self._cfg = config
        self._api_key = resolve_heylook_api_key(config.api_key, config.api_key_file)
        headers: dict[str, str] = {}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        self._client = build_http_async_client(
            base_url=config.base_url,
            headers=headers,
            timeout=httpx.Timeout(
                connect=5.0,
                read=config.timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
        )
        self._init_model: str | None = config.model or None
        self._cached_model: str | None = self._init_model
        self._warmed_model: str | None = None
        self._model_meta: dict[str, HeylookModelInfo] = {}
        self._cache_warm_supported: bool | None = None
        self.server_version: str | None = None

    def shared_client_for(self, base_url: str, headers: dict[str, str]) -> httpx.AsyncClient | None:
        """Return the pooled client if endpoint and auth headers match heylook's client."""
        own_headers = {"x-api-key": self._api_key} if self._api_key else {}
        if base_url.rstrip("/") == self._cfg.base_url.rstrip("/") and headers == own_headers:
            return self._client
        return None

    def get_cached_model_info(self, model_id: str | None) -> HeylookModelInfo | None:
        return self._model_meta.get(model_id) if model_id else None

    def cached_model_infos(self) -> list[HeylookModelInfo]:
        return list(self._model_meta.values())

    async def get_capabilities(self) -> dict[str, Any]:
        resp = await self._client.get("/v1/capabilities", timeout=10.0)
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/capabilities", resp.status_code, resp.text)
        body = resp.json()
        if isinstance(body, dict):
            ver = body.get("server_version")
            if isinstance(ver, str) and ver.strip():
                self.server_version = ver.strip()
            return body
        return {}

    async def get_system_metrics(self) -> dict[str, Any]:
        resp = await self._client.get("/v1/system/metrics", timeout=10.0)
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/system/metrics", resp.status_code, resp.text)
        body = resp.json()
        if isinstance(body, dict):
            ver = body.get("server_version")
            if isinstance(ver, str) and ver.strip():
                self.server_version = ver.strip()
            return body
        return {}

    async def get_resident_models(self) -> list[str]:
        try:
            met = await self.get_system_metrics()
            models_map = met.get("models")
            if isinstance(models_map, dict):
                return [str(k) for k in models_map.keys()]
        except Exception as exc:
            logger.debug("get_resident_models failed: %s", exc)
        return []

    async def get_performance_profile(self, time_range: str = "1h") -> dict[str, Any] | None:
        try:
            resp = await self._client.get(
                f"/v1/performance/profile/{quote(time_range, safe='')}",
                timeout=10.0,
            )
            if resp.status_code == 200:
                body = resp.json()
                return body if isinstance(body, dict) else None
        except Exception:
            pass
        return None

    async def list_model_info(self) -> list[HeylookModelInfo]:
        resp = await self._client.get("/v1/models", timeout=10.0)
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/models", resp.status_code, resp.text)
        body = resp.json()
        data = body.get("data") or body.get("models") or []
        infos: list[HeylookModelInfo] = []
        for m in data:
            if not isinstance(m, dict) or "id" not in m:
                continue
            info = HeylookModelInfo.from_api_dict(m)
            self._model_meta[info.id] = info
            infos.append(info)
        return infos

    async def list_models(self) -> list[str]:
        """Return chat-capable model IDs (excluding embedding/audio-only models)."""
        infos = await self.list_model_info()
        return [info.id for info in infos if info.supports_chat]

    async def load_model(
        self,
        model_id: str,
        *,
        warm: bool = True,
        warm_vision: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Explicitly load a model via POST /v1/models/{id}/load?warm=true.

        Moves multi-GB silent weight loading out of /v1/messages into a dedicated
        lifecycle call with its own `load_timeout_seconds` timeout.
        """
        read_timeout = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self._cfg.load_timeout_seconds)
        )
        t0 = time.perf_counter()
        encoded = quote(model_id, safe="")
        params: dict[str, str] = {"warm": "true" if warm else "false"}
        if warm_vision:
            params["warm_vision"] = "true"
        logger.info("Loading heylook model=%s warm=%s warm_vision=%s", model_id, warm, warm_vision)
        resp = await self._client.post(
            f"/v1/models/{encoded}/load",
            params=params,
            timeout=httpx.Timeout(connect=5.0, read=read_timeout, write=10.0, pool=5.0),
        )
        if resp.status_code >= 400:
            raise self._format_http_error(f"/v1/models/{model_id}/load", resp.status_code, resp.text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._warmed_model = model_id
        # Refresh model metadata so observed `decoding.mode` / `speculative.in_force` populate
        try:
            await self.list_model_info()
        except Exception as exc:
            logger.debug("Post-load list_model_info failed for %s: %s", model_id, exc)
        payload = resp.json() if resp.content else {}
        if not isinstance(payload, dict):
            payload = {"result": payload}
        payload.setdefault("model_id", model_id)
        payload["elapsed_ms"] = round(elapsed_ms, 1)
        logger.info(
            "Model load complete model=%s elapsed_ms=%.1f warm_ms=%s warm_vision_ms=%s",
            model_id,
            elapsed_ms,
            payload.get("warm_ms"),
            payload.get("warm_vision_ms"),
        )
        return payload

    async def ensure_model_loaded(
        self,
        model_id: str | None = None,
        *,
        warm: bool = True,
        warm_vision: bool = False,
    ) -> tuple[str, bool, float]:
        """Ensure `model_id` is resident on heylook, returning `(id, loaded_now, elapsed_ms)`."""
        resolved, _ = await self._resolve_model(model_id)
        resident = await self.get_resident_models()
        if resolved in resident:
            self._warmed_model = resolved
            return resolved, False, 0.0
        res = await self.load_model(resolved, warm=warm, warm_vision=warm_vision)
        return resolved, True, float(res.get("elapsed_ms") or 0.0)

    async def register_voice(
        self,
        model_id: str,
        name: str,
        wav_bytes: bytes,
        *,
        ref_text: str = "",
        overwrite: bool = True,
    ) -> dict[str, Any]:
        """Register a named voice clip via POST /v1/audio/voices (multipart/form-data)."""
        clean_name = name.strip()
        if not VOICE_NAME_RE.match(clean_name):
            raise ValueError(
                f"Invalid voice name {name!r}: must match {VOICE_NAME_RE.pattern}"
            )
        if not wav_bytes:
            raise ValueError("Voice registration requires non-empty WAV bytes")
        data: dict[str, str] = {
            "model": model_id,
            "name": clean_name,
            "overwrite": "true" if overwrite else "false",
            "owner_app": "talking-head",
        }
        if ref_text.strip():
            data["ref_text"] = ref_text.strip()
        files = {"file": (f"{clean_name}.wav", wav_bytes, "audio/wav")}
        logger.info("Registering heylook voice name=%s model=%s bytes=%d", clean_name, model_id, len(wav_bytes))
        resp = await self._client.post(
            "/v1/audio/voices",
            data=data,
            files=files,
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=30.0, pool=5.0),
        )
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/audio/voices", resp.status_code, resp.text)
        body = resp.json() if resp.content else {}
        try:
            await self.list_model_info()
        except Exception as exc:
            logger.debug("Post-register list_model_info failed: %s", exc)
        return body if isinstance(body, dict) else {"result": body}

    async def delete_voice(self, model_id: str | None, name: str) -> dict[str, Any]:
        """Delete a named voice globally (`DELETE /v1/audio/voices/{name}` on 2.0.429+).

        Falls back to legacy `DELETE /v1/audio/voices/{model}/{name}` when connected to a
        verified pre-2.0.429 server or when global DELETE answers HTTP 405.
        """
        clean_name = name.strip()
        if not VOICE_NAME_RE.match(clean_name):
            raise ValueError(
                f"Invalid voice name {name!r}: must match {VOICE_NAME_RE.pattern}"
            )
        clean_model = str(model_id or "").strip()
        global_path = f"/v1/audio/voices/{quote(clean_name, safe='')}"
        legacy_path = (
            f"/v1/audio/voices/{quote(clean_model, safe='')}/{quote(clean_name, safe='')}"
            if clean_model
            else ""
        )
        known_legacy = (
            parse_server_version(self.server_version) is not None
            and not server_version_at_least(self.server_version, GLOBAL_VOICE_DELETE_MIN_VERSION)
        )
        path = legacy_path if (known_legacy and legacy_path) else global_path
        logger.info("Deleting heylook voice name=%s model=%s", clean_name, clean_model or "*")
        resp = await self._client.delete(path, timeout=10.0)
        if resp.status_code == 405 and path == global_path and legacy_path:
            path = legacy_path
            resp = await self._client.delete(path, timeout=10.0)
        if resp.status_code >= 400:
            raise self._format_http_error(path, resp.status_code, resp.text)
        body = resp.json() if resp.content else {"deleted": True}
        try:
            await self.list_model_info()
        except Exception as exc:
            logger.debug("Post-delete list_model_info failed: %s", exc)
        return body if isinstance(body, dict) else {"deleted": True}

    async def list_presets(self, *, timeout_seconds: float = 10.0) -> list[dict[str, Any]]:
        """List saved presets from GET /v1/presets."""
        resp = await self._client.get("/v1/presets", timeout=float(timeout_seconds))
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/presets", resp.status_code, resp.text)
        body = resp.json() if resp.content else {}
        raw_list = body.get("presets", []) if isinstance(body, dict) else []
        return [p for p in raw_list if isinstance(p, dict)]

    async def create_preset(
        self,
        *,
        name: str,
        system_prompt: str | None = None,
        params: dict[str, Any] | None = None,
        external_key: str | None = None,
        tags: list[str] | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        """Create a preset via POST /v1/presets."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Preset name must not be empty")
        payload: dict[str, Any] = {
            "name": clean_name,
            "system_prompt": system_prompt,
            "params": dict(params) if params is not None else {},
        }
        clean_ext = (external_key or "").strip()
        if clean_ext:
            payload["external_key"] = clean_ext
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        if clean_tags:
            payload["tags"] = clean_tags
        resp = await self._client.post(
            "/v1/presets",
            json=payload,
            timeout=float(timeout_seconds),
        )
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/presets", resp.status_code, resp.text)
        body = resp.json() if resp.content else {}
        return body if isinstance(body, dict) else {"result": body}

    async def update_preset(
        self,
        preset_id: str,
        *,
        name: str | None = None,
        system_prompt: str | None = None,
        tags: list[str] | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        """Patch a preset via PUT /v1/presets/{id}, omitting `params` so sampler knobs stay intact.

        `preset_id` must be the internal preset `id` (never a raw slash `external_key`,
        because heylook's PUT/DELETE `/v1/presets/{preset_id}` routes do not use `:path`).
        """
        clean_id = preset_id.strip()
        if not clean_id:
            raise ValueError("Preset ID must not be empty")
        payload: dict[str, Any] = {}
        if name is not None:
            payload["name"] = name.strip()
        if system_prompt is not None:
            payload["system_prompt"] = system_prompt
        if tags is not None:
            payload["tags"] = [str(t).strip() for t in tags if str(t).strip()]
        path = f"/v1/presets/{quote(clean_id, safe='')}"
        resp = await self._client.put(path, json=payload, timeout=float(timeout_seconds))
        if resp.status_code >= 400:
            raise self._format_http_error(path, resp.status_code, resp.text)
        body = resp.json() if resp.content else {}
        return body if isinstance(body, dict) else {"result": body}

    async def delete_preset(
        self, preset_id: str, *, timeout_seconds: float = 10.0
    ) -> dict[str, Any]:
        """Delete a preset via DELETE /v1/presets/{id} (pass internal preset `id`)."""
        clean_id = preset_id.strip()
        if not clean_id:
            raise ValueError("Preset ID must not be empty")
        path = f"/v1/presets/{quote(clean_id, safe='')}"
        resp = await self._client.delete(path, timeout=float(timeout_seconds))
        if resp.status_code >= 400:
            raise self._format_http_error(path, resp.status_code, resp.text)
        body = resp.json() if resp.content else {"status": "deleted", "id": clean_id}
        return body if isinstance(body, dict) else {"result": body}

    async def sync_presets(
        self,
        presets: list[dict[str, Any]],
        *,
        mode: str = "apply",
        overwrite: bool = False,
        auto_update: bool = True,
        sync_params: bool = False,
        reset_params: bool = False,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        """Batch-sync app presets via POST /v1/presets/sync."""
        payload = {
            "presets": list(presets),
            "mode": mode,
            "overwrite": bool(overwrite),
            "auto_update": bool(auto_update),
            "sync_params": bool(sync_params),
            "reset_params": bool(reset_params),
        }
        resp = await self._client.post(
            "/v1/presets/sync",
            json=payload,
            timeout=float(timeout_seconds),
        )
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/presets/sync", resp.status_code, resp.text)
        body = resp.json() if resp.content else {}
        return body if isinstance(body, dict) else {"result": body}

    async def plan_image_sizes(
        self,
        model_id: str,
        sizes: list[tuple[int, int]],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        """Query POST /v1/models/{id}/image-plan (resident vision models only)."""
        encoded = quote(model_id, safe="")
        body: dict[str, Any] = {"sizes": [[int(w), int(h)] for w, h in sizes]}
        if max_tokens is not None and int(max_tokens) > 0:
            body["max_tokens"] = int(max_tokens)
        try:
            resp = await self._client.post(
                f"/v1/models/{encoded}/image-plan",
                json=body,
                timeout=10.0,
            )
            if resp.status_code == 200:
                body = resp.json()
                return body if isinstance(body, dict) else None
        except Exception:
            pass
        return None

    async def _resolve_model(self, override: str | None) -> tuple[str, HeylookModelInfo | None]:
        if override:
            if override not in self._model_meta:
                try:
                    await self.list_model_info()
                except Exception:
                    pass
            return override, self._model_meta.get(override)
        cfg_model = (self._cfg.model or "").strip() or None
        if cfg_model:
            if cfg_model not in self._model_meta:
                try:
                    await self.list_model_info()
                except Exception:
                    pass
            self._cached_model = cfg_model
            return cfg_model, self._model_meta.get(cfg_model)
        # If `config.model` was cleared after init (e.g. stale overlay discarded), drop
        # the stale initial cache so we re-rank live models instead of staying pinned.
        if self._init_model and self._cached_model == self._init_model:
            self._cached_model = None
        if self._cached_model:
            if self._cached_model not in self._model_meta:
                try:
                    await self.list_model_info()
                except Exception:
                    pass
            return self._cached_model, self._model_meta.get(self._cached_model)
        infos = await self.list_model_info()
        resident = await self.get_resident_models()
        best = select_best_voice_model(infos, resident=resident)
        if best is None:
            raise RuntimeError(
                f"No chat-capable models reported by {self._cfg.base_url}/v1/models; "
                "set [heylook].model in talking-head.toml"
            )
        self._cached_model = best.id
        return self._cached_model, best

    @staticmethod
    def _format_http_error(path: str, status_code: int, raw_body: str) -> "HeylookHTTPStatusError":
        snippet = raw_body[:500]
        err_code = ""
        try:
            parsed = json.loads(raw_body)
            err_obj = parsed.get("error") if isinstance(parsed, dict) else None
            if isinstance(err_obj, dict):
                err_code = str(err_obj.get("code") or "")
        except Exception:
            pass

        if status_code == 401:
            return HeylookHTTPStatusError(
                f"heylook {path} returned 401 auth_required: set [heylook].api_key "
                "or [heylook].api_key_file in config",
                status_code=status_code,
                path=path,
                body=snippet,
            )
        if status_code == 403:
            return HeylookHTTPStatusError(
                f"heylook {path} returned 403 ({err_code or 'host/origin rejected'}): {snippet}",
                status_code=status_code,
                path=path,
                body=snippet,
            )
        if status_code == 503 and err_code == "auth_misconfigured":
            return HeylookHTTPStatusError(
                "heylook returned 503 auth_misconfigured: check key file "
                "permissions (must be chmod 0600 and non-empty)",
                status_code=status_code,
                path=path,
                body=snippet,
            )
        if status_code == 503:
            return HeylookHTTPStatusError(
                f"heylook {path} busy (503 model_overloaded): {snippet}",
                status_code=status_code,
                path=path,
                body=snippet,
            )
        return HeylookHTTPStatusError(
            f"heylook {path} failed ({status_code}): {snippet}",
            status_code=status_code,
            path=path,
            body=snippet,
        )

    async def embed(
        self,
        *,
        model: str,
        inputs: list[dict[str, Any]],
        dimensions: int | None = None,
        vision_tokens: int | None = None,
        request_id: str | None = None,
        timeout_seconds: float = 15.0,
        max_attempts: int = 2,
    ) -> dict[str, Any]:
        """Call POST /v1/embeddings (strict body: model, input, optional dimensions/vision_tokens).

        Retries transient HTTP 503 (e.g. model_overloaded or Metal/ANE OOM recovery with
        Retry-After) while failing fast on 503 auth_misconfigured.
        """
        body: dict[str, Any] = {"model": model, "input": inputs}
        if dimensions is not None:
            body["dimensions"] = int(dimensions)
        if (
            vision_tokens is not None
            and not isinstance(vision_tokens, bool)
            and int(vision_tokens) > 0
        ):
            body["vision_tokens"] = int(vision_tokens)
        attempts = max(1, int(max_attempts))
        for attempt in range(attempts):
            req_id = (
                request_id
                if (request_id and attempt == 0)
                else f"th-emb-{uuid.uuid4().hex[:10]}"
            )
            resp = await self._client.post(
                "/v1/embeddings",
                json=body,
                headers={"X-Request-ID": req_id},
                timeout=float(timeout_seconds),
            )
            if resp.status_code == 503 and attempt + 1 < attempts:
                err = self._format_http_error("/v1/embeddings", resp.status_code, resp.text)
                if "auth_misconfigured" in str(err):
                    raise err
                retry_hdr = resp.headers.get("retry-after")
                try:
                    delay_s = float(retry_hdr) if retry_hdr else 1.5
                except ValueError:
                    delay_s = 1.5
                delay_s = max(0.25, min(5.0, delay_s))
                logger.warning(
                    "heylook /v1/embeddings 503 req=%s attempt=%d/%d retrying_in=%.2fs",
                    req_id,
                    attempt + 1,
                    attempts,
                    delay_s,
                )
                await asyncio.sleep(delay_s)
                continue
            if resp.status_code >= 400:
                raise self._format_http_error("/v1/embeddings", resp.status_code, resp.text)
            data = resp.json()
            return data if isinstance(data, dict) else {"data": []}
        return {"data": []}

    async def warm_cache(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        thinking_enabled: bool | None = None,
        thinking_budget_tokens: int | None = None,
        reasoning_effort: str | None = None,
        image_b64: str | None = None,
        image_media_type: str = "image/jpeg",
        avatar_portrait_b64: str | None = None,
        avatar_portrait_label: str = "",
        avatar_portrait_mode: str = "auto",
        video_frames_b64: list[str] | None = None,
        video_fps: float = 2.0,
        open_final_user_turn: bool = True,
        request_id: str | None = None,
        timeout_seconds: float = 4.0,
    ) -> dict[str, Any] | None:
        """Prefill KV/DeltaNet + vision features into heylook's PrefixCacheStore without decoding.

        Auto-disables cleanly on 404/405 against older heylook builds lacking POST /v1/cache/warm.
        """
        if self._cache_warm_supported is False:
            return None
        resolved_model, meta = await self._resolve_model(model)
        if meta is not None and not meta.supports_vision and (image_b64 or video_frames_b64):
            return None
        want_thinking = (
            self._cfg.thinking_enabled if thinking_enabled is None else thinking_enabled
        )
        budget = (
            self._cfg.thinking_budget_tokens
            if thinking_budget_tokens is None
            else thinking_budget_tokens
        )
        requested_effort = (
            self._cfg.reasoning_effort if reasoning_effort is None else reasoning_effort
        )
        resolved_effort = (
            meta.pick_voice_reasoning_effort(requested_effort, thinking_enabled=want_thinking)
            if meta is not None
            else (requested_effort if want_thinking else None)
        )
        payload = build_messages_payload(
            model=resolved_model,
            system_prompt=system_prompt,
            messages=messages,
            thinking_enabled=want_thinking,
            thinking_budget_tokens=budget,
            reasoning_effort=resolved_effort,
            image_b64=image_b64,
            image_media_type=image_media_type,
            avatar_portrait_b64=avatar_portrait_b64,
            avatar_portrait_label=avatar_portrait_label,
            avatar_portrait_mode=avatar_portrait_mode,
            video_frames_b64=video_frames_b64,
            video_fps=video_fps,
            include_thinking=(meta.supports_thinking if meta is not None else True),
            include_thinking_budget=(meta.supports_thinking_budget if meta is not None else True),
            include_layer_contrast=False,
            allow_images=(meta.supports_vision if meta is not None else True),
            supports_system_media=(meta.supports_system_media if meta is not None else False),
            allow_video=(meta.supports_video if meta is not None else False),
            open_final_user_turn=open_final_user_turn,
        )
        payload.pop("stream", None)
        req_id = request_id or f"th-warm-{uuid.uuid4().hex[:10]}"
        try:
            resp = await self._client.post(
                "/v1/cache/warm",
                json=payload,
                headers={"X-Request-ID": req_id},
                timeout=float(timeout_seconds),
            )
            if resp.status_code in (404, 405):
                self._cache_warm_supported = False
                return None
            if resp.status_code >= 400:
                logger.debug("heylook /v1/cache/warm status=%d req=%s", resp.status_code, req_id)
                return None
            self._cache_warm_supported = True
            self._warmed_model = resolved_model
            out = resp.json() if resp.content else {}
            return out if isinstance(out, dict) else {}
        except Exception as exc:
            logger.debug("heylook /v1/cache/warm skipped req=%s: %s", req_id, exc)
            return None

    async def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        thinking_enabled: bool | None = None,
        thinking_budget_tokens: int | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = UNSET,
        temperature: float | None = UNSET,
        top_p: float | None = UNSET,
        top_k: int | None = UNSET,
        min_p: float | None = UNSET,
        presence_penalty: float | None = UNSET,
        layer_contrast: float | None = UNSET,
        image_b64: str | None = None,
        image_media_type: str = "image/jpeg",
        avatar_portrait_b64: str | None = None,
        avatar_portrait_label: str = "",
        avatar_portrait_mode: str = "auto",
        video_frames_b64: list[str] | None = None,
        video_fps: float = 2.0,
        request_id: str | None = None,
    ) -> AsyncIterator[LLMStreamEvent]:
        resolved_model, meta = await self._resolve_model(model)
        if (image_b64 or video_frames_b64) and meta is not None and not meta.supports_vision:
            raise RuntimeError(
                f"Model {resolved_model!r} does not advertise 'vision' capability; "
                "disable webcam vision or switch to a vision model."
            )

        # Ensure cold models load under `load_timeout_seconds` instead of tripping short read timeout.
        if self._cfg.preload_on_start and self._warmed_model != resolved_model:
            await self.ensure_model_loaded(
                resolved_model,
                warm=True,
                warm_vision=bool(
                    image_b64
                    or video_frames_b64
                    or avatar_portrait_b64
                    or (meta is not None and meta.supports_vision)
                ),
            )
            meta = self._model_meta.get(resolved_model, meta)

        want_thinking = (
            self._cfg.thinking_enabled if thinking_enabled is None else thinking_enabled
        )
        budget = (
            self._cfg.thinking_budget_tokens
            if thinking_budget_tokens is None
            else thinking_budget_tokens
        )
        requested_effort = (
            self._cfg.reasoning_effort if reasoning_effort is None else reasoning_effort
        )
        resolved_effort = (
            meta.pick_voice_reasoning_effort(requested_effort, thinking_enabled=want_thinking)
            if meta is not None
            else (requested_effort if want_thinking else None)
        )

        payload = build_messages_payload(
            model=resolved_model,
            system_prompt=system_prompt,
            messages=messages,
            thinking_enabled=want_thinking,
            thinking_budget_tokens=budget,
            max_tokens=self._cfg.max_tokens if max_tokens is UNSET else max_tokens,
            temperature=self._cfg.temperature if temperature is UNSET else temperature,
            top_p=self._cfg.top_p if top_p is UNSET else top_p,
            top_k=self._cfg.top_k if top_k is UNSET else top_k,
            min_p=self._cfg.min_p if min_p is UNSET else min_p,
            presence_penalty=(
                self._cfg.presence_penalty if presence_penalty is UNSET else presence_penalty
            ),
            layer_contrast=self._cfg.layer_contrast if layer_contrast is UNSET else layer_contrast,
            reasoning_effort=resolved_effort,
            image_b64=image_b64,
            image_media_type=image_media_type,
            avatar_portrait_b64=avatar_portrait_b64,
            avatar_portrait_label=avatar_portrait_label,
            avatar_portrait_mode=avatar_portrait_mode,
            video_frames_b64=video_frames_b64,
            video_fps=video_fps,
            include_thinking=(meta.supports_thinking if meta is not None else True),
            include_thinking_budget=(meta.supports_thinking_budget if meta is not None else True),
            include_layer_contrast=(meta.supports_layer_contrast if meta is not None else False),
            allow_images=(meta.supports_vision if meta is not None else True),
            supports_system_media=(meta.supports_system_media if meta is not None else False),
            allow_video=(meta.supports_video if meta is not None else False),
        )

        # Fresh per-request X-Request-ID enables DELETE /v1/requests/{id} and /reasoning-end.
        client_req_id = request_id or f"th-{uuid.uuid4().hex}"
        yield LLMStreamEvent(kind="request_id", request_id=client_req_id)

        logger.debug(
            "heylook stream_turn req=%s model=%s messages=%d has_image=%s think=%s",
            client_req_id,
            resolved_model,
            len(messages),
            bool(image_b64),
            want_thinking,
        )
        max_attempts = 3
        for attempt in range(max_attempts):
            async with self._client.stream(
                "POST",
                "/v1/messages",
                json=payload,
                headers={
                    "Accept": "text/event-stream",
                    "X-Request-ID": client_req_id,
                },
                # Read per request, not at construction: startup can drop a stale tuned
                # overlay (and with it this value) after the client already exists.
                timeout=httpx.Timeout(
                    connect=5.0, read=float(self._cfg.timeout_seconds), write=10.0, pool=5.0
                ),
            ) as resp:
                if resp.status_code == 503 and attempt + 1 < max_attempts:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    if "auth_misconfigured" in body:
                        raise self._format_http_error("/v1/messages", resp.status_code, body)
                    retry_after_raw = resp.headers.get("retry-after", "")
                    try:
                        delay = max(1.0, min(5.0, float(retry_after_raw)))
                    except ValueError:
                        delay = 1.0 * (attempt + 1)
                    logger.warning(
                        "heylook 503 model_overloaded req=%s attempt=%d/%d retrying_in=%.2fs",
                        client_req_id,
                        attempt + 1,
                        max_attempts,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue

                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    logger.error(
                        "heylook /v1/messages error req=%s status=%d body=%s",
                        client_req_id,
                        resp.status_code,
                        body[:300],
                    )
                    raise self._format_http_error("/v1/messages", resp.status_code, body)

                self._warmed_model = resolved_model
                req_header = resp.headers.get("x-request-id")
                if req_header and req_header != client_req_id:
                    yield LLMStreamEvent(kind="request_id", request_id=req_header)

                async for line in resp.aiter_lines():
                    if not line or line.startswith(":") or line.startswith("event:"):
                        continue
                    if line.startswith("data:"):
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        for ev in parse_sse_data(raw):
                            # Keep client_req_id authoritative for DELETE /v1/requests/{id}
                            if ev.kind == "request_id" and client_req_id:
                                continue
                            yield ev
                return

    async def abort_request(self, request_id: str) -> bool:
        """Send server-side abort to heylookitsanllm (DELETE /v1/requests/{id})."""
        try:
            resp = await self._client.delete(f"/v1/requests/{request_id}", timeout=2.0)
            logger.info("heylook abort req=%s status=%d", request_id, resp.status_code)
            return resp.status_code < 400
        except httpx.HTTPError as exc:
            err_detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.warning("heylook abort failed req=%s err=%s", request_id, err_detail)
            return False

    async def end_reasoning(self, request_id: str) -> bool:
        """Close an open thinking block at the next token (POST /v1/requests/{id}/reasoning-end)."""
        try:
            resp = await self._client.post(
                f"/v1/requests/{request_id}/reasoning-end", timeout=2.0
            )
            return resp.status_code < 400
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


class MockHeylookClient:
    """Zero-dependency streaming mock that exercises thinking, vision, and abort paths."""

    supports_model_catalog: bool = False
    supports_presets: bool = False
    supports_voice_registry: bool = False
    supports_remote_embeddings: bool = False
    supports_model_preload: bool = False

    DEFAULT_TOKEN_DELAY_S: float = 0.028

    def __init__(self, token_delay_s: float | None = None) -> None:
        self._delay = self.DEFAULT_TOKEN_DELAY_S if token_delay_s is None else token_delay_s
        self.aborted_ids: list[str] = []
        self.reasoning_ended_ids: list[str] = []
        self.registered_voices: dict[str, dict[str, Any]] = {}
        self.presets: dict[str, dict[str, Any]] = {}
        self.last_call: dict[str, Any] = {}
        self._model_meta: dict[str, HeylookModelInfo] = {}

    def shared_client_for(self, base_url: str, headers: dict[str, str]) -> httpx.AsyncClient | None:
        _ = (base_url, headers)
        return None

    async def list_models(self) -> list[str]:
        return ["mock-mlx-qwen3-vl-8b"]

    async def list_model_info(self) -> list[HeylookModelInfo]:
        info = HeylookModelInfo(
            id="mock-mlx-qwen3-vl-8b",
            capabilities={"chat", "vision", "thinking", "thinking_budget"},
            provider="mlx",
            decoding_mode="autoregressive",
        )
        self._model_meta[info.id] = info
        return [info]

    def get_cached_model_info(self, model_id: str | None) -> HeylookModelInfo | None:
        return self._model_meta.get(model_id) if model_id else None

    def cached_model_infos(self) -> list[HeylookModelInfo]:
        return list(self._model_meta.values())

    async def get_capabilities(self) -> dict[str, Any]:
        return {"server_version": "mock", "endpoints": {"messages": {"endpoint": "/v1/messages"}}}

    async def get_system_metrics(self) -> dict[str, Any]:
        return {"models": {"mock-mlx-qwen3-vl-8b": {"status": "loaded"}}}

    async def get_resident_models(self) -> list[str]:
        return ["mock-mlx-qwen3-vl-8b"]

    async def get_performance_profile(self, time_range: str = "1h") -> dict[str, Any] | None:
        _ = time_range
        return None

    async def load_model(
        self,
        model_id: str,
        *,
        warm: bool = True,
        warm_vision: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        return {"model_id": model_id, "elapsed_ms": 0.0, "warm": warm, "warm_vision": warm_vision}

    async def ensure_model_loaded(
        self,
        model_id: str | None = None,
        *,
        warm: bool = True,
        warm_vision: bool = False,
    ) -> tuple[str, bool, float]:
        return (model_id or "mock-mlx-qwen3-vl-8b"), False, 0.0

    async def register_voice(
        self,
        model_id: str,
        name: str,
        wav_bytes: bytes,
        *,
        ref_text: str = "",
        overwrite: bool = True,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not VOICE_NAME_RE.match(clean_name):
            raise ValueError(f"Invalid voice name {name!r}")
        rec = {
            "model": model_id,
            "name": clean_name,
            "bytes": len(wav_bytes),
            "has_ref_text": bool(ref_text.strip()),
        }
        self.registered_voices[clean_name] = rec
        return rec

    async def delete_voice(self, model_id: str | None, name: str) -> dict[str, Any]:
        self.registered_voices.pop(name.strip(), None)
        return {"deleted": True, "model": model_id, "name": name.strip()}

    async def list_presets(self, *, timeout_seconds: float = 10.0) -> list[dict[str, Any]]:
        _ = timeout_seconds
        return [dict(p) for p in self.presets.values()]

    async def create_preset(
        self,
        *,
        name: str,
        system_prompt: str | None = None,
        params: dict[str, Any] | None = None,
        external_key: str | None = None,
        tags: list[str] | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        _ = timeout_seconds
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Preset name must not be empty")
        preset_id = f"mock-preset-{len(self.presets) + 1}"
        rec: dict[str, Any] = {
            "id": preset_id,
            "name": clean_name,
            "system_prompt": system_prompt,
            "params": dict(params) if params is not None else {},
        }
        clean_ext = (external_key or "").strip()
        if clean_ext:
            rec["external_key"] = clean_ext
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        if clean_tags:
            rec["tags"] = clean_tags
        self.presets[preset_id] = rec
        return dict(rec)

    async def update_preset(
        self,
        preset_id: str,
        *,
        name: str | None = None,
        system_prompt: str | None = None,
        tags: list[str] | None = None,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        _ = timeout_seconds
        clean_id = preset_id.strip()
        if not clean_id:
            raise ValueError("Preset ID must not be empty")
        rec = self.presets.setdefault(clean_id, {"id": clean_id, "name": clean_id, "params": {}})
        if name is not None:
            rec["name"] = name.strip()
        if system_prompt is not None:
            rec["system_prompt"] = system_prompt
        if tags is not None:
            rec["tags"] = [str(t).strip() for t in tags if str(t).strip()]
        return dict(rec)

    async def delete_preset(
        self, preset_id: str, *, timeout_seconds: float = 10.0
    ) -> dict[str, Any]:
        _ = timeout_seconds
        clean_id = preset_id.strip()
        if not clean_id:
            raise ValueError("Preset ID must not be empty")
        self.presets.pop(clean_id, None)
        return {"status": "deleted", "id": clean_id}

    async def sync_presets(
        self,
        presets: list[dict[str, Any]],
        *,
        mode: str = "apply",
        overwrite: bool = False,
        auto_update: bool = True,
        sync_params: bool = False,
        reset_params: bool = False,
        timeout_seconds: float = 10.0,
    ) -> dict[str, Any]:
        _ = timeout_seconds
        results: list[dict[str, Any]] = []

        def _prompt_hash(txt: str | None) -> str | None:
            norm = (txt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
            return hashlib.sha256(norm.encode("utf-8")).hexdigest() if norm else None

        for item in presets:
            ext_key = (str(item.get("external_key") or "").strip() or None)
            name = str(item.get("name") or "").strip()
            sys_prompt = item.get("system_prompt")
            new_hash = _prompt_hash(sys_prompt)
            match = next(
                (
                    p
                    for p in self.presets.values()
                    if ext_key and str(p.get("external_key") or "") == ext_key
                ),
                None,
            )
            if match is None and name:
                match = next(
                    (p for p in self.presets.values() if str(p.get("name") or "").strip() == name),
                    None,
                )
            if match is None:
                if mode == "apply":
                    pid = f"mock-preset-{len(self.presets) + 1}"
                    self.presets[pid] = {
                        "id": pid,
                        "name": name or (ext_key or pid),
                        "external_key": ext_key,
                        "system_prompt": sys_prompt,
                        "params": dict(item.get("params") or {}) if item.get("params") else {},
                        "seeded_sha256": new_hash,
                        "prompt_sha256": new_hash,
                    }
                    results.append({"id": pid, "external_key": ext_key, "action": "create"})
                else:
                    results.append({"external_key": ext_key, "action": "create"})
                continue

            cur_prompt_sha = _prompt_hash(match.get("system_prompt"))
            seeded_sha = match.get("seeded_sha256")
            if ext_key and not match.get("external_key") and mode == "apply":
                match["external_key"] = ext_key
            can_update = bool(overwrite) or (
                bool(auto_update) and seeded_sha is not None and seeded_sha == cur_prompt_sha
            )
            if cur_prompt_sha == new_hash:
                if mode == "apply" and new_hash and not seeded_sha:
                    match["seeded_sha256"] = new_hash
                results.append({"id": match["id"], "external_key": ext_key, "action": "unchanged"})
            elif can_update:
                if mode == "apply":
                    match["system_prompt"] = sys_prompt
                    match["seeded_sha256"] = new_hash
                    match["prompt_sha256"] = new_hash
                    if reset_params:
                        match["params"] = dict(item.get("params") or {})
                    elif sync_params and isinstance(item.get("params"), dict):
                        match.setdefault("params", {}).update(item["params"])
                results.append({"id": match["id"], "external_key": ext_key, "action": "update"})
            else:
                results.append(
                    {
                        "id": match["id"],
                        "external_key": ext_key,
                        "action": "skip_existing",
                        "remote_system_prompt": match.get("system_prompt"),
                    }
                )
        return {"mode": mode, "results": results}

    async def embed(
        self,
        *,
        model: str,
        inputs: list[dict[str, Any]],
        dimensions: int | None = None,
        vision_tokens: int | None = None,
        request_id: str | None = None,
        timeout_seconds: float = 15.0,
        max_attempts: int = 2,
    ) -> dict[str, Any]:
        _ = (model, vision_tokens, request_id, timeout_seconds, max_attempts)
        dim = max(1, int(dimensions or 8))
        vec = [1.0] + [0.0] * (dim - 1)
        return {
            "data": [{"index": idx, "embedding": list(vec)} for idx in range(len(inputs))]
        }

    async def plan_image_sizes(
        self,
        model_id: str,
        sizes: list[tuple[int, int]],
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any] | None:
        return None

    async def warm_cache(self, **_kwargs: Any) -> dict[str, Any] | None:
        return {"warmed": True, "mock": True}

    async def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        thinking_enabled: bool | None = None,
        thinking_budget_tokens: int | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = UNSET,
        temperature: float | None = UNSET,
        top_p: float | None = UNSET,
        top_k: int | None = UNSET,
        min_p: float | None = UNSET,
        presence_penalty: float | None = UNSET,
        layer_contrast: float | None = UNSET,
        image_b64: str | None = None,
        image_media_type: str = "image/jpeg",
        avatar_portrait_b64: str | None = None,
        avatar_portrait_label: str = "",
        avatar_portrait_mode: str = "auto",
        video_frames_b64: list[str] | None = None,
        video_fps: float = 2.0,
        request_id: str | None = None,
    ) -> AsyncIterator[LLMStreamEvent]:
        self.last_call = {
            "system_prompt": system_prompt,
            "messages": list(messages),
            "model": model,
            "thinking_enabled": thinking_enabled,
            "thinking_budget_tokens": thinking_budget_tokens,
            "reasoning_effort": reasoning_effort,
            "max_tokens": None if max_tokens is UNSET else max_tokens,
            "temperature": None if temperature is UNSET else temperature,
            "top_p": None if top_p is UNSET else top_p,
            "top_k": None if top_k is UNSET else top_k,
            "min_p": None if min_p is UNSET else min_p,
            "presence_penalty": None if presence_penalty is UNSET else presence_penalty,
            "layer_contrast": None if layer_contrast is UNSET else layer_contrast,
            "has_image": bool(image_b64) or any(
                isinstance(m, dict) and bool(m.get("image_b64")) for m in messages
            ),
            "has_avatar_portrait": bool(avatar_portrait_b64),
            "avatar_portrait_mode": avatar_portrait_mode,
            "video_frame_count": len(video_frames_b64 or []),
            "video_fps": video_fps,
            "request_id": request_id,
        }
        req_id = request_id or f"mock-req-{abs(hash((len(messages), system_prompt[:16]))) % 100000:05d}"
        yield LLMStreamEvent(kind="request_id", request_id=req_id)

        last_user_raw = messages[-1]["content"] if messages else "hello"
        last_user = last_user_raw if isinstance(last_user_raw, str) else str(last_user_raw)
        if thinking_enabled:
            thought = (
                f"Caller said '{last_user[:40]}'. Stay in character, keep it brief, "
                "no markdown, sound reactive and slightly uncanny."
            )
            for word in thought.split(" "):
                if req_id in self.reasoning_ended_ids:
                    break
                if self._delay > 0:
                    await asyncio.sleep(self._delay)
                yield LLMStreamEvent(kind="thinking", text=word + " ")

        vision_note = (
            " Also, I can see a webcam frame attached to this turn, though honestly I am just guessing what is in your room."
            if image_b64
            else ""
        )
        prompt_l = system_prompt.lower()
        if req_id.startswith("th-guided-q-"):
            if len(messages) >= 5:
                reply = "<status>ready</status>"
            elif len(messages) >= 3:
                reply = (
                    "<status>ask</status>\n"
                    "<dimension>voice_and_delivery</dimension>\n"
                    "<lead>Nice! Now let's dial in how they sound when they pick up the call.</lead>\n"
                    "<question>Which vocal vibe fits this character best?</question>\n"
                    "<option_1_label>Crisp & Playful</option_1_label>\n"
                    "<option_1_detail>Bright, nimble cadence with quick reactions and upbeat energy</option_1_detail>\n"
                    "<option_2_label>Warm & Unhurried</option_2_label>\n"
                    "<option_2_detail>Cozy, grounded storytelling tone with relaxed pauses</option_2_detail>\n"
                    "<option_3_label>Theatrical & Bold</option_3_label>\n"
                    "<option_3_detail>Dramatic rises, expressive emphasis, and playful gravitas</option_3_detail>"
                )
            else:
                reply = (
                    "<status>ask</status>\n"
                    "<dimension>persona_and_dynamic</dimension>\n"
                    "<lead>Before I build the first draft, I'd love a little more direction! You're welcome to skip and I'll make a best guess.</lead>\n"
                    "<question>What kind of dynamic should this character have with the caller?</question>\n"
                    "<option_1_label>Co-Conspirator</option_1_label>\n"
                    "<option_1_detail>Treats the caller like a partner-in-crime ready for spontaneous riffs</option_1_detail>\n"
                    "<option_2_label>Quirky Mentor</option_2_label>\n"
                    "<option_2_detail>Playfully shares strange wisdom and cheers on bold ideas</option_2_detail>\n"
                    "<option_3_label>Deadpan Rival</option_3_label>\n"
                    "<option_3_detail>Keeps a straight face while lobbing dry, good-natured banter</option_3_detail>"
                )
        elif req_id.startswith("th-guided-syn-"):
            reply = (
                "<name>Captain Ember</name>\n"
                "<tagline>A quick-witted starship navigator who turns every call into a lively deckside riff.</tagline>\n"
                "<badge>NAVIGATOR · LIVE</badge>\n"
                "<greeting>Hey, chart-check complete—pull up a seat and tell me where we're steering today!</greeting>\n"
                "<system_prompt>You are Captain Ember, an upbeat starship navigator who loves trading tall tales, clever riddles, and everyday adventures over a video call. You treat every caller like your favorite co-pilot on the midnight bridge.\n\n"
                "You speak with crisp enthusiasm, sprinkle in playful nautical-space metaphors without overdoing them, and love following unexpected tangents.\n\n"
                "You sound like this:\n"
                "\"Ooh, okay, plotting a course straight toward that idea right now.\"\n"
                "\"Wait—tell me you actually tried that! How did it turn out?\"\n"
                "\"Fair warning, my compass points toward snacks after nine.\"</system_prompt>\n"
                "<appearance_summary>You wear a weathered brass-trimmed jacket over a cozy knit collar with bright, curious eyes. Warm cockpit-style lighting catches your expression as you lean toward the camera.</appearance_summary>\n"
                "<show_own_portrait>true</show_own_portrait>\n"
                "<dumb_mode>false</dumb_mode>\n"
                "<voice_source>builtin</voice_source>\n"
                "<voice>ryan</voice>\n"
                "<voice_design_description>Warm, energetic mid-range voice with a crisp conversational cadence and an easy smile.</voice_design_description>\n"
                "<tts_instruct>Warm, lively, and quick to smile with buoyant conversational pacing.</tts_instruct>\n"
                "<speech_speed>1.05</speech_speed>\n"
                "<speech_pitch_semitones>0.0</speech_pitch_semitones>\n"
                "<voice_fx_preset>none</voice_fx_preset>\n"
                "<tts_prosody>warm=0.3, energetic=0.3</tts_prosody>\n"
                "<llm_temperature>0.95</llm_temperature>\n"
                "<dynamic_emotion_instruct>true</dynamic_emotion_instruct>\n"
                "<tags>guided, adventure, witty, space</tags>\n"
                "<starter_hooks>Ask about today's wildest detour\nPitch a ridiculous mission together\nCompare favorite midnight snacks</starter_hooks>\n"
                "<summary>Built Captain Ember with a lively navigator persona and matching warm voice.</summary>"
            )
        elif req_id.startswith("th-admin-sql-"):
            reply = (
                "```sql\n"
                "SELECT slug, display_name, version_num, voice_source, voice_id\n"
                "FROM v_active_characters\n"
                "ORDER BY is_builtin DESC, slug\n"
                "LIMIT 50;\n"
                "```"
            )
        elif "ms. sterling" in prompt_l or "classroom teacher" in prompt_l:
            reply = (
                f"Ooh, what a fun question about '{last_user}'!{vision_note} "
                "Let's explore that together—what's your favorite guess so far?"
            )
        elif "babushka" in prompt_l:
            reply = (
                f"Hello, sweetheart! You say '{last_user}', yes?{vision_note} "
                "Tell Babushka more after you grab nice warm tea!"
            )
        elif "brad miller" in prompt_l or "job interview" in prompt_l:
            reply = (
                f"Awesome answer on '{last_user}'—putting a gold star right next to that!{vision_note} "
                "Now tell me, what would you bring to the breakroom on day one?"
            )
        else:
            reply = (
                f"Haha, '{last_user}' went straight from audio to text to my Mac model, "
                f"and now I'm speaking it back to you.{vision_note} "
                "Pretty fun setup, right?"
            )

        words = reply.split(" ")
        for idx, word in enumerate(words):
            if self._delay > 0:
                await asyncio.sleep(self._delay)
            suffix = " " if idx < len(words) - 1 else ""
            yield LLMStreamEvent(kind="text", text=word + suffix)

        cached = 96 if len(messages) > 1 and not image_b64 else 0
        yield LLMStreamEvent(
            kind="usage",
            usage={
                "input_tokens": 24 if cached else 120,
                "cache_read_input_tokens": cached,
                "output_tokens": len(words),
            },
            stop_reason="end_turn",
        )
        perf_payload: dict[str, Any] = {
            "generation_tps": round(1.0 / max(self._delay, 1e-3), 1),
            "tokens_per_second": round(1.0 / max(self._delay, 1e-3), 1),
            "cache": {
                "outcome": "reused" if cached else "miss",
                "cause": "new_image_set" if image_b64 else ("cold" if not cached else None),
                "cached_tokens": cached,
            },
            "backend": "mock",
        }
        yield LLMStreamEvent(
            kind="performance",
            performance=perf_payload,
        )
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> bool:
        self.aborted_ids.append(request_id)
        return True

    async def end_reasoning(self, request_id: str) -> bool:
        self.reasoning_ended_ids.append(request_id)
        return True

    async def aclose(self) -> None:
        return None


def create_llm_client(config: HeylookConfig) -> LLMClient:
    if config.backend == "mock":
        return MockHeylookClient()
    return HeylookMessagesClient(config)
