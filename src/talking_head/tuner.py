"""Built-in two-layer capability discovery & empirical auto-tuner (`talking-head-tune`).

Layer 1 — Zero-cost runtime capability resolution (`resolve_runtime_profile`):
  Queries live `heylook` metadata (`/v1/capabilities`, `/v1/models`, `/v1/system/metrics`,
  and `/v1/models/{id}/image-plan` when resident) plus local CUDA GPU info to derive
  model- and hardware-aware defaults without running inference or modifying user files.

Layer 2 — Empirical tuner (`run_empirical_tune` / `talking-head-tune` / `POST /api/tune`):
  Runs live probes shaped like real voice turns (explicit `/load?warm=true`, a warm
  follow-up turn with thinking off and again with thinking on, follow-up turns with and
  without a webcam frame to read the prefix-cache outcome, `/image-plan`, a streaming TTS
  probe, local GPU + renderer `/health`) and writes a companion gitignored
  `talking-head.tuned.toml`. Explicit user keys in `talking-head.toml` ALWAYS take precedence.

  What the overlay holds, and nothing else:
    * `[tune_meta]`: every measurement, plus the provenance used to detect a stale overlay.
    * Model pins (`heylook.model`, `stt.model`, `tts.model`): last-known-good IDs for a
      start where Layer 1 cannot reach the server. Layer 1 re-resolves them otherwise.
    * A setting only when a measurement moves it off its built-in default. A knob that no
      probe informs is never written, so the file never presents a constant as a result.

  Findings the tuner must not act on (an explicit `thinking_enabled`, the vision mode) are
  reported as `recommendations` instead of being applied.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import inspect
import io
import json
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    LLMClient,
    build_heylook_headers,
    build_http_async_client,
    select_best_ane_embedding_model,
    select_best_stt_model,
    select_best_tts_model,
    select_best_voice_model,
)
from talking_head.clients.tts import probe_tts_stream
from talking_head.config import (
    AppConfig,
    HeylookConfig,
    OrchestratorConfig,
    RendererConfig,
    STTConfig,
    TTSConfig,
    VisionConfig,
    load_config,
    tuned_config_path_for,
)

DEFAULT_IMAGE_PLAN_SIZES: list[tuple[int, int]] = [
    (384, 384),
    (512, 512),
    (640, 480),
    (768, 768),
    (1280, 720),
]

# Version of the overlay's contract (which keys the tuner writes and what they mean).
# Bump it whenever that changes: an overlay with an older value is treated as stale.
TUNE_SCHEMA = 2

# Converts a measured token rate into a rate of speakable characters (English prose).
_CHARS_PER_TOKEN = 4.0
# Dead air allowed between the first generated word and the first audio packet. It is
# shared by the chunker's wait for a first clause and the TTS time-to-first-audio.
_FIRST_AUDIO_BUDGET_MS = 420.0
# Bounds on the chunker's share of that budget, and the share assumed when TTS was not probed.
_FIRST_CLAUSE_WAIT_MIN_MS = 60.0
_FIRST_CLAUSE_WAIT_MAX_MS = 200.0
_FIRST_CLAUSE_WAIT_NOMINAL_MS = 160.0
# The first clause is never tuned below this many characters, and moves in steps of
# `_FIRST_CHUNK_STEP` so run-to-run measurement noise does not flip the result.
_FIRST_CHUNK_MIN_CHARS_FLOOR = 12
_FIRST_CHUNK_STEP = 4
# Speech first-audio probes per tune; the median is kept (see `_probe_tts_ttfa`).
_TTS_PROBE_SAMPLES = 3
# Extra first-word delay from thinking above which the report advises turning it off.
_THINKING_PENALTY_ADVISORY_MS = 400.0
# Reply ceiling for probe turns: long enough for a stable tokens-per-second reading.
_PROBE_MAX_TOKENS = 64

# Sized like a Workshop-authored character prompt, because prompt length drives prefill
# time on a cache miss. A one-line prompt would under-report what a live turn waits for.
_PROBE_SYSTEM_PROMPT = (
    "You are Juniper, a retired lighthouse keeper on a live video call with a family "
    "member. You are warm, dry-humoured and curious, and you speak the way people talk "
    "out loud: plain words, contractions, no lists and no stage directions. You grew up "
    "on a windy stretch of coast, kept the lamp for most of your working life, and now "
    "spend your days repairing clocks, feeding an ungrateful cat called Biscuit and "
    "arguing with the radio. You like to hear what the caller has been up to before you "
    "offer anything about yourself, and you remember small details they mention. You "
    "have opinions about weather, tea, tide tables and people who do not return "
    "borrowed tools. You never mention being an AI or a character, never describe your "
    "own actions, and never read out punctuation or formatting. When you do not know "
    "something you say so and move on. If the caller seems tired you keep things light; "
    "if they are excited you match them. Keep every reply to one or two short spoken "
    "sentences, and leave room for the caller to answer."
)
_PROBE_USER_TURNS: tuple[str, ...] = (
    "Hey, it's me. How has your day been so far?",
    "Nice. What do you think I should make for dinner tonight?",
    "Good idea. Anything I should pick up on the way home?",
)

# Every config key an overlay has ever supplied, with how a new value reaches a running
# orchestrator. `apply_tuned_sections_live` is the only reader.
#   live:         takes effect on the next turn of every session
#   new_sessions: stored in the running config; sessions already open keep their value
#   restart:      read once at process start (HTTP client construction, renderer process)
_LIVE_APPLY: dict[str, dict[str, str]] = {
    "orchestrator": {
        "first_chunk_min_chars": "live",
        "chunk_min_chars": "live",
        "chunk_max_chars": "live",
        "vision_max_edge": "new_sessions",
    },
    "heylook": {
        "model": "new_sessions",
        "reasoning_effort": "live",
        "thinking_max_wait_seconds": "live",
        "load_timeout_seconds": "live",
        "preload_on_start": "live",
        "timeout_seconds": "restart",
    },
    "stt": {"model": "live", "backend": "restart", "base_url": "restart"},
    "tts": {
        "model": "new_sessions",
        "sample_rate": "live",
        "backend": "restart",
        "base_url": "restart",
    },
    "renderer": {
        "flashhead_compile_mode": "restart",
        "flashhead_fp8": "restart",
    },
}
_SECTION_MODELS: dict[str, type[BaseModel]] = {
    "orchestrator": OrchestratorConfig,
    "heylook": HeylookConfig,
    "stt": STTConfig,
    "tts": TTSConfig,
    "vision": VisionConfig,
    "renderer": RendererConfig,
}


def _field_default(section: str, key: str) -> Any:
    """Built-in default of `section.key`, or `None` when the key is not a config field."""
    model = _SECTION_MODELS.get(section)
    info = model.model_fields.get(key) if model is not None else None
    return info.get_default(call_default_factory=True) if info is not None else None


@dataclass
class GPUInfo:
    available: bool = False
    name: str = ""
    sm_major: int = 0
    sm_minor: int = 0
    total_vram_mb: float = 0.0
    free_vram_mb: float = 0.0

    @property
    def sm_tag(self) -> str:
        return f"sm{self.sm_major}{self.sm_minor}" if self.available else "none"

    @property
    def supports_native_fp8(self) -> bool:
        return self.available and (self.sm_major, self.sm_minor) >= (8, 9)


def _parse_nvidia_smi_gpu_line(line: str) -> GPUInfo | None:
    """Parse one CSV line from `nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free`."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 4:
        return None
    try:
        name = parts[0]
        cap_parts = parts[1].split(".")
        sm_major = int(cap_parts[0])
        sm_minor = int(cap_parts[1]) if len(cap_parts) > 1 else 0
        total_mb = round(float(parts[2]), 1)
        free_mb = round(float(parts[3]), 1)
    except (ValueError, IndexError):
        return None
    return GPUInfo(
        available=True,
        name=name,
        sm_major=sm_major,
        sm_minor=sm_minor,
        total_vram_mb=total_mb,
        free_vram_mb=free_mb,
    )


def probe_local_gpu() -> GPUInfo:
    """Inspect local CUDA GPU architecture and free VRAM without creating a CUDA context.

    Prefers `nvidia-smi` so lightweight processes (like the orchestrator or `talking-head-check`)
    do not allocate a ~380 MiB PyTorch CUDA context just to read GPU telemetry.
    """
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [
                    nvsmi,
                    "--query-gpu=name,compute_cap,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parsed = _parse_nvidia_smi_gpu_line(line)
                    if parsed is not None:
                        return parsed
        except Exception:
            pass

    try:
        import torch

        if not torch.cuda.is_available():
            return GPUInfo(available=False)
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        return GPUInfo(
            available=True,
            name=str(props.name),
            sm_major=int(props.major),
            sm_minor=int(props.minor),
            total_vram_mb=round(total_b / (1024 * 1024), 1),
            free_vram_mb=round(free_b / (1024 * 1024), 1),
        )
    except Exception:
        return GPUInfo(available=False)


def recommend_renderer_settings(gpu: GPUInfo) -> dict[str, Any]:
    """Derive safe CUDA renderer defaults from GPU compute capability and VRAM headroom."""
    if not gpu.available:
        return {}
    return {
        "flashhead_compile_mode": "default",
        "flashhead_fp8": False,
    }


def choose_vision_edge_from_plan(
    plan: dict[str, Any] | None,
    *,
    max_tokens_budget: int = 260,
    default_edge: int = 512,
) -> tuple[int, int | None]:
    """Pick the sharpest webcam edge from `/v1/models/{id}/image-plan` within a token budget.

    Prefers engine-verified `recommended` / `recommended_tokens` (heylook v2.0.348+ budget-aware
    `/image-plan`) when present and within `max_tokens_budget`.
    """
    if not isinstance(plan, dict):
        return default_edge, None
    images = plan.get("images")
    if not isinstance(images, list) or not images:
        return default_edge, None

    rec_candidates: list[tuple[int, int]] = []
    parsed: list[tuple[int, int]] = []
    for item in images:
        if not isinstance(item, dict):
            continue
        rec_size = item.get("recommended")
        rec_tok = item.get("recommended_tokens")
        if (
            isinstance(rec_size, list)
            and len(rec_size) == 2
            and isinstance(rec_tok, (int, float))
            and rec_tok > 0
            and rec_tok <= max_tokens_budget
        ):
            rec_candidates.append((int(max(rec_size[0], rec_size[1])), int(rec_tok)))
        size = item.get("target") or item.get("size")
        tokens = item.get("tokens")
        if (
            isinstance(size, list)
            and len(size) == 2
            and isinstance(tokens, (int, float))
            and tokens > 0
        ):
            edge = int(max(size[0], size[1]))
            parsed.append((edge, int(tokens)))

    if rec_candidates:
        best_edge, best_tok = max(rec_candidates, key=lambda x: (x[0], -x[1]))
        return best_edge, best_tok

    if not parsed:
        return default_edge, None

    within = [pair for pair in parsed if pair[1] <= max_tokens_budget]
    if within:
        best_edge, best_tok = max(within, key=lambda x: (x[0], -x[1]))
        return best_edge, best_tok
    smallest_edge, smallest_tok = min(parsed, key=lambda x: (x[1], x[0]))
    return smallest_edge, smallest_tok


def _choose_probe_image_dims(
    plan: dict[str, Any] | None,
    *,
    max_tokens_budget: int = 260,
    default_edge: int = 512,
) -> tuple[int, int]:
    """Return the exact `(width, height)` pair behind `choose_vision_edge_from_plan`."""
    if not isinstance(plan, dict):
        return default_edge, default_edge
    images = plan.get("images")
    if not isinstance(images, list) or not images:
        return default_edge, default_edge

    rec_candidates: list[tuple[int, int, int]] = []
    parsed: list[tuple[int, int, int]] = []
    for item in images:
        if not isinstance(item, dict):
            continue
        rec_size = item.get("recommended")
        rec_tok = item.get("recommended_tokens")
        if (
            isinstance(rec_size, list)
            and len(rec_size) == 2
            and isinstance(rec_tok, (int, float))
            and rec_tok > 0
            and rec_tok <= max_tokens_budget
        ):
            rec_candidates.append((int(rec_size[0]), int(rec_size[1]), int(rec_tok)))
        size = item.get("target") or item.get("size")
        tokens = item.get("tokens")
        if (
            isinstance(size, list)
            and len(size) == 2
            and isinstance(tokens, (int, float))
            and tokens > 0
        ):
            parsed.append((int(size[0]), int(size[1]), int(tokens)))

    if rec_candidates:
        w, h, _ = max(rec_candidates, key=lambda x: (max(x[0], x[1]), -x[2]))
        return w, h
    if not parsed:
        return default_edge, default_edge
    within = [p for p in parsed if p[2] <= max_tokens_budget]
    if within:
        w, h, _ = max(within, key=lambda x: (max(x[0], x[1]), -x[2]))
        return w, h
    w, h, _ = min(parsed, key=lambda x: (x[2], max(x[0], x[1])))
    return w, h


def tune_chunker_from_tps(
    generation_tps: float | None,
    *,
    tts_ttfa_ms: float | None = None,
    max_first_chunk_chars: int | None = None,
) -> dict[str, int]:
    """Size the chunker's first clause from measured LLM throughput and TTS time-to-first-audio.

    Only `first_chunk_min_chars` is returned, because it is the only chunker knob a probe
    informs. It is the number of characters the LLM emits while the chunker may wait:

        wait  = _FIRST_AUDIO_BUDGET_MS - tts_ttfa_ms, kept inside the _FIRST_CLAUSE_WAIT_* bounds
        chars = wait * generation_tps * _CHARS_PER_TOKEN

    A faster LLM therefore earns a longer first clause (better prosody for the same dead
    air) and a slower TTS a shorter one (it needs the head start). The result never
    decreases as throughput rises and never increases as TTS gets slower.

    `chunk_min_chars` and `chunk_max_chars` shape the prosody of later clauses. Any LLM
    that outruns speech keeps the TTS queue ahead of playback whatever their value, so no
    measurement here argues for moving them and they are left to the config defaults.

    Returns an empty dict when throughput was not measured.
    """
    if generation_tps is None or generation_tps <= 0:
        return {}
    if tts_ttfa_ms is None:
        wait_ms = _FIRST_CLAUSE_WAIT_NOMINAL_MS
    else:
        wait_ms = min(
            _FIRST_CLAUSE_WAIT_MAX_MS,
            max(_FIRST_CLAUSE_WAIT_MIN_MS, _FIRST_AUDIO_BUDGET_MS - tts_ttfa_ms),
        )
    raw_chars = (wait_ms / 1000.0) * generation_tps * _CHARS_PER_TOKEN
    stepped = int(round(raw_chars / _FIRST_CHUNK_STEP)) * _FIRST_CHUNK_STEP
    # The first clause may be more eager than later ones, never less.
    default_ceiling = int(_field_default("orchestrator", "chunk_min_chars"))
    ceiling = (
        max(_FIRST_CHUNK_MIN_CHARS_FLOOR, int(max_first_chunk_chars))
        if max_first_chunk_chars is not None
        else default_ceiling
    )
    return {
        "first_chunk_min_chars": max(_FIRST_CHUNK_MIN_CHARS_FLOOR, min(ceiling, stepped)),
    }


# No load timeout is ever derived below this; a hung load is cheap to wait out.
_LOAD_TIMEOUT_FLOOR_S = 60.0
# Ceiling for the estimate made from weight size alone.
_LOAD_TIMEOUT_MEMORY_CAP_S = 360.0


def derive_load_timeout_seconds(
    *,
    measured_cold_load_ms: float | None = None,
    resident_memory_mb: float | None = None,
    historical_load_ms: float | None = None,
) -> float:
    """Timeout a cold `POST /v1/models/{id}/load` needs, from whatever evidence exists.

    Takes the LARGEST estimate rather than the first available one. A load timed while the
    weights were still in the OS page cache finishes far faster than a load after a reboot,
    so a single quick measurement must not pull the timeout under what the weight size
    alone implies.
    """
    estimates: list[float] = []
    if measured_cold_load_ms is not None and measured_cold_load_ms > 0:
        estimates.append(max(_LOAD_TIMEOUT_FLOOR_S, (measured_cold_load_ms / 1000.0) * 2.5 + 15.0))
    if resident_memory_mb is not None and resident_memory_mb > 0:
        # Weight size at a conservative disk-read rate, plus a shader-compile cushion.
        est_s = (resident_memory_mb / 1024.0) * 1.6 + 25.0
        estimates.append(min(_LOAD_TIMEOUT_MEMORY_CAP_S, max(_LOAD_TIMEOUT_FLOOR_S, est_s)))
    if historical_load_ms is not None and historical_load_ms > 0:
        estimates.append(max(_LOAD_TIMEOUT_FLOOR_S, (historical_load_ms / 1000.0) * 3.0 + 30.0))
    if not estimates:
        return float(_field_default("heylook", "load_timeout_seconds"))
    return round(max(estimates), 1)


def derive_stream_timeout_seconds(
    *,
    warm_ttft_ms: float | None = None,
    vision_ttft_ms: float | None = None,
    other_ttft_ms: tuple[float | None, ...] = (),
) -> float:
    """Read timeout a `/v1/messages` stream needs, from the slowest measured first word.

    Pass every first-word latency that was measured (thinking on, image attached, ...):
    the timeout has to cover the worst of them with a wide margin.
    """
    candidates = [
        v for v in (warm_ttft_ms, vision_ttft_ms, *other_ttft_ms) if v is not None and v > 0
    ]
    if not candidates:
        return float(_field_default("heylook", "timeout_seconds"))
    worst_s = max(candidates) / 1000.0
    return round(min(60.0, max(20.0, worst_s * 5.0 + 12.0)), 1)


@dataclass
class RuntimeProfile:
    server_version: str = ""
    metal_device: str = ""
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    endpoints: list[str] = field(default_factory=list)
    audio_on_heylook: bool = False
    audio_stt_models: list[str] = field(default_factory=list)
    audio_tts_models: list[str] = field(default_factory=list)
    recommended_stt_model: str = ""
    recommended_tts_model: str = ""
    recommended_tts_sample_rate: int | None = None
    recommended_tts_voices: list[str] = field(default_factory=list)
    selected_model: str = ""
    chat_models: list[str] = field(default_factory=list)
    resident_models: list[str] = field(default_factory=list)
    resident_memory_mb: float | None = None
    model_capabilities: list[str] = field(default_factory=list)
    decoding_mode: str | None = None
    speculative_drafter: str | None = None
    cache_reuse: str | None = None
    thinking_depth_values: list[str] = field(default_factory=list)
    thinking_depth_changes_prefix: bool = False
    recommended_reasoning_effort: str | None = None
    recommended_vision_max_edge: int = 512
    vision_tokens_est: int | None = None
    vision_patch_align_px: int = 32
    vision_min_pixels: int = 65536
    supports_system_media: bool = False
    supports_video: bool = False
    supports_cache_warm: bool = False
    metal_keep_alive_seconds: int | None = None
    tts_supports_voice_cloning: bool = False
    tts_supports_instruct: bool = False
    tts_supports_prosody: bool = False
    tts_prosody_axes: list[str] = field(default_factory=list)
    ane_embedding_model: str = ""
    gpu: GPUInfo = field(default_factory=GPUInfo)
    recommended_renderer: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""
    drift_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_capability_fingerprint(profile: RuntimeProfile) -> str:
    """Deterministic fingerprint of server version, endpoints, model metadata, and GPU."""
    basis = {
        "server_version": profile.server_version,
        "endpoints": sorted(profile.endpoints),
        "audio_on_heylook": profile.audio_on_heylook,
        "selected_model": profile.selected_model,
        "model_capabilities": sorted(profile.model_capabilities),
        "decoding_mode": profile.decoding_mode,
        "speculative_drafter": profile.speculative_drafter,
        "thinking_depth_values": list(profile.thinking_depth_values),
        "gpu_name": profile.gpu.name,
        "gpu_sm": profile.gpu.sm_tag,
    }
    raw = json.dumps(basis, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def detect_capability_drift(
    saved_meta: dict[str, Any],
    live: RuntimeProfile,
) -> list[str]:
    """Compare a saved `[tune_meta]` block against the live RuntimeProfile.

    Everything worth telling the user, including the advisory fingerprint mismatch. Only
    the subset from `_structural_drift_reasons` makes an overlay stale (see
    `overlay_stale_reasons`).
    """
    if not saved_meta:
        return []
    reasons = _structural_drift_reasons(saved_meta, live)

    saved_fp = str(saved_meta.get("fingerprint") or "")
    if saved_fp and live.fingerprint and saved_fp != live.fingerprint and not reasons:
        reasons.append("model capabilities, drafter, or reasoning depth metadata changed")

    return reasons


def _structural_drift_reasons(saved_meta: dict[str, Any], live: RuntimeProfile) -> list[str]:
    """Drift that invalidates what an overlay measured or pinned.

    The capability fingerprint is deliberately not here: it folds in engine facts the
    server only reports once a model is resident, so it can differ between a tune (model
    warm) and a cold start with nothing actually changed.
    """
    reasons: list[str] = []

    saved_schema = saved_meta.get("schema")
    if not isinstance(saved_schema, int) or saved_schema < TUNE_SCHEMA:
        reasons.append(
            f"overlay written by an older tuner (schema {saved_schema or 1}, current {TUNE_SCHEMA})"
        )

    saved_ver = str(saved_meta.get("server_version") or "")
    if saved_ver and live.server_version and saved_ver != live.server_version:
        reasons.append(f"heylook upgraded ({saved_ver} -> {live.server_version})")

    saved_model = str(saved_meta.get("selected_model") or "")
    if saved_model and live.chat_models and saved_model not in live.chat_models:
        reasons.append(f"tuned LLM {saved_model!r} is no longer offered")
    elif saved_model and live.selected_model and saved_model != live.selected_model:
        reasons.append(f"active model changed ({saved_model} -> {live.selected_model})")

    for label, key, offered in (
        ("STT", "stt_model", live.audio_stt_models),
        ("TTS", "tts_model", live.audio_tts_models),
    ):
        pinned = str(saved_meta.get(key) or "")
        if pinned and offered and pinned not in offered:
            reasons.append(f"tuned {label} model {pinned!r} is no longer offered")

    saved_audio = bool(saved_meta.get("audio_on_heylook", False))
    if live.audio_on_heylook != saved_audio:
        state = "added" if live.audio_on_heylook else "removed"
        reasons.append(f"heylook /v1/audio/* endpoints {state}")

    saved_gpu = str(saved_meta.get("gpu_name") or "")
    if saved_gpu and live.gpu.name and saved_gpu != live.gpu.name:
        reasons.append(f"GPU changed ({saved_gpu} -> {live.gpu.name})")

    return reasons


def overlay_stale_reasons(cfg: AppConfig, live: RuntimeProfile) -> list[str]:
    """Why the loaded tuned overlay must not be trusted for this run (empty when it is fine).

    Call it only with a profile resolved from a reachable server. While the server cannot
    be consulted the overlay stays in force as the last-known-good configuration.
    """
    if not cfg.tuned_fields() or live.server_version in ("", "mock"):
        return []
    return _structural_drift_reasons(cfg.tune_meta, live)


def _inherit_heylook_audio_urls(cfg: AppConfig, sections: set[str]) -> None:
    """Same rule `load_config` applies: non-explicit heylook_audio endpoints follow the LLM URL."""
    for sec in sorted(sections):
        sub = getattr(cfg, sec)
        if sub.backend == "heylook_audio" and not cfg.is_explicit(sec, "base_url"):
            sub.base_url = cfg.heylook.base_url


def discard_tuned_overlay(cfg: AppConfig) -> list[str]:
    """Undo a stale overlay in place: every value it supplied returns to its built-in default.

    Explicit user keys were never touched by the overlay and are not touched here. The
    caller re-runs Layer 1 (`resolve_runtime_profile` + `apply_runtime_profile`) afterwards
    so model IDs are resolved again from the live server. `cfg.tune_meta` is kept so the
    drift stays visible until the tuner is re-run. Returns the `section.key` names reverted.
    """
    reverted: list[str] = []
    for sec, keys in sorted(cfg.tuned_fields().items()):
        sub = getattr(cfg, sec, None)
        if not isinstance(sub, BaseModel):
            continue
        for key in sorted(keys):
            if cfg.is_explicit(sec, key) or key not in type(sub).model_fields:
                continue
            default = _field_default(sec, key)
            if getattr(sub, key) != default:
                setattr(sub, key, default)
                reverted.append(f"{sec}.{key}")
    cfg.set_tuned_fields({})
    # A reverted endpoint falls back to the standalone-audio default URL; re-point it.
    _inherit_heylook_audio_urls(
        cfg,
        {
            sec
            for sec in ("stt", "tts")
            if f"{sec}.base_url" in reverted or f"{sec}.backend" in reverted
        },
    )
    return reverted


async def resolve_runtime_profile(
    cfg: AppConfig,
    llm: LLMClient | None = None,
    *,
    model_override: str | None = None,
) -> RuntimeProfile:
    """Layer 1: Zero-cost discovery of heylook capabilities, model metadata, and GPU headroom."""
    gpu = probe_local_gpu()
    profile = RuntimeProfile(
        gpu=gpu,
        recommended_renderer=recommend_renderer_settings(gpu),
        recommended_vision_max_edge=cfg.orchestrator.vision_max_edge,
    )

    if cfg.heylook.backend == "mock":
        profile.server_version = "mock"
        profile.selected_model = model_override or cfg.heylook.model or "mock-mlx-qwen3-vl-8b"
        profile.fingerprint = compute_capability_fingerprint(profile)
        return profile

    owns_client = llm is None
    client = llm if llm is not None else HeylookMessagesClient(cfg.heylook)
    try:
        caps = await client.get_capabilities()
        profile.server_version = str(caps.get("server_version") or "")
        metal = caps.get("metal") if isinstance(caps.get("metal"), dict) else {}
        profile.metal_device = str(metal.get("device_name") or "")
        endpoints_obj = caps.get("endpoints") if isinstance(caps.get("endpoints"), dict) else {}
        profile.endpoints = sorted(str(k) for k in endpoints_obj.keys())
        profile.supports_cache_warm = "cache_warm" in endpoints_obj
        profile.audio_on_heylook = any(
            k in endpoints_obj for k in ("audio_transcriptions", "audio_speech")
        ) or any("audio" in str(k).lower() for k in endpoints_obj.keys())

        try:
            metrics = await client.get_system_metrics()
            sys_info = metrics.get("system") if isinstance(metrics.get("system"), dict) else {}
            if isinstance(sys_info.get("ram_total_gb"), (int, float)):
                profile.ram_total_gb = round(float(sys_info["ram_total_gb"]), 2)
            if isinstance(sys_info.get("ram_available_gb"), (int, float)):
                profile.ram_available_gb = round(float(sys_info["ram_available_gb"]), 2)
            models_map = metrics.get("models") if isinstance(metrics.get("models"), dict) else {}
            profile.resident_models = [str(k) for k in models_map.keys()]
        except Exception:
            models_map = {}

        infos = await client.list_model_info()
        profile.chat_models = [m.id for m in infos if m.supports_chat]
        profile.audio_stt_models = [m.id for m in infos if m.supports_stt]
        profile.audio_tts_models = [m.id for m in infos if m.supports_tts]
        if profile.audio_stt_models or profile.audio_tts_models:
            profile.audio_on_heylook = True
        best_stt = select_best_stt_model(infos, resident=profile.resident_models)
        if best_stt is not None:
            profile.recommended_stt_model = best_stt.id
        best_tts = select_best_tts_model(
            infos,
            resident=profile.resident_models,
            prefer_voice_cloning=bool(cfg.tts.ref_audio_path.strip()),
        )
        if best_tts is not None:
            profile.recommended_tts_model = best_tts.id
            profile.recommended_tts_sample_rate = best_tts.audio_sample_rate
            profile.recommended_tts_voices = list(
                best_tts.audio_builtin_voices or best_tts.audio_voices
            )
            profile.tts_supports_voice_cloning = best_tts.supports_voice_cloning
            profile.tts_supports_instruct = best_tts.supports_tts_instruct
            profile.tts_supports_prosody = best_tts.supports_tts_prosody
            profile.tts_prosody_axes = list(best_tts.tts_prosody_axes)

        ane_emb = select_best_ane_embedding_model(infos)
        if ane_emb is not None:
            profile.ane_embedding_model = ane_emb.id

        requested = model_override or cfg.heylook.model
        chosen: HeylookModelInfo | None = None
        if requested:
            chosen = next((m for m in infos if m.id == requested), None)
            if chosen is None:
                profile.warnings.append(
                    f"Configured model {requested!r} was not found in /v1/models"
                )
        if chosen is None:
            chosen = select_best_voice_model(infos, resident=profile.resident_models)

        if chosen is not None:
            profile.selected_model = chosen.id
            profile.model_capabilities = sorted(chosen.capabilities)
            profile.decoding_mode = chosen.decoding_mode
            profile.speculative_drafter = chosen.speculative_drafter
            profile.cache_reuse = chosen.cache_reuse
            profile.thinking_depth_values = list(chosen.thinking_depth_values)
            profile.thinking_depth_changes_prefix = chosen.thinking_depth_changes_prefix
            profile.vision_patch_align_px = chosen.vision_patch_align_px
            profile.vision_min_pixels = chosen.vision_min_pixels
            profile.supports_system_media = chosen.supports_system_media
            profile.supports_video = chosen.supports_video
            profile.metal_keep_alive_seconds = chosen.metal_keep_alive_seconds
            # The tier to use IF thinking is on, whatever the configured thinking state.
            # It is safe to hold while thinking is off: `stream_turn` re-resolves the
            # effort per request and drops a non-off tier when thinking is disabled.
            profile.recommended_reasoning_effort = chosen.pick_voice_reasoning_effort(
                cfg.heylook.reasoning_effort,
                thinking_enabled=True,
            )
            if chosen.is_diffusion:
                profile.warnings.append(
                    f"Selected model {chosen.id!r} uses diffusion decoding; token-by-token "
                    "clause streaming will wait for block refinement."
                )

            res_entry = models_map.get(chosen.id) if isinstance(models_map, dict) else None
            if isinstance(res_entry, dict) and isinstance(res_entry.get("memory_mb"), (int, float)):
                profile.resident_memory_mb = round(float(res_entry["memory_mb"]), 1)

            # Query /v1/models/{id}/image-plan only if the model is already resident (never triggers cold load)
            if chosen.supports_vision and chosen.id in profile.resident_models:
                plan = await client.plan_image_sizes(
                    chosen.id,
                    DEFAULT_IMAGE_PLAN_SIZES,
                    max_tokens=cfg.vision.detail_max_tokens,
                )
                edge, tok = choose_vision_edge_from_plan(
                    plan,
                    max_tokens_budget=cfg.vision.detail_max_tokens,
                    default_edge=cfg.orchestrator.vision_max_edge,
                )
                profile.recommended_vision_max_edge = edge
                profile.vision_tokens_est = tok
    finally:
        if owns_client:
            await client.aclose()

    profile.fingerprint = compute_capability_fingerprint(profile)
    profile.drift_reasons = detect_capability_drift(cfg.tune_meta, profile)
    return profile


def apply_runtime_profile(cfg: AppConfig, profile: RuntimeProfile) -> dict[str, Any]:
    """Apply non-explicit runtime capability defaults onto `cfg` in place.

    Never overrides keys explicitly written in the user's primary `talking-head.toml`.
    Returns a summary of fields updated.
    """
    applied: dict[str, Any] = {}
    if profile.selected_model and not cfg.is_explicit("heylook", "model") and not cfg.heylook.model:
        cfg.heylook.model = profile.selected_model
        applied["heylook.model"] = profile.selected_model

    if (
        profile.recommended_reasoning_effort
        and not cfg.is_explicit("heylook", "reasoning_effort")
        and cfg.heylook.reasoning_effort is None
    ):
        cfg.heylook.reasoning_effort = profile.recommended_reasoning_effort
        applied["heylook.reasoning_effort"] = profile.recommended_reasoning_effort

    if (
        profile.vision_tokens_est is not None
        and not cfg.is_explicit("orchestrator", "vision_max_edge")
    ):
        cfg.orchestrator.vision_max_edge = profile.recommended_vision_max_edge
        applied["orchestrator.vision_max_edge"] = profile.recommended_vision_max_edge

    # If heylook exposes native audio routes, wire backend/base_url when unset and
    # fill install-local STT/TTS model IDs whenever `heylook_audio` is active without an explicit pin.
    if profile.audio_on_heylook:
        stt_model = profile.recommended_stt_model or (
            profile.audio_stt_models[0] if profile.audio_stt_models else ""
        )
        tts_model = profile.recommended_tts_model or (
            profile.audio_tts_models[0] if profile.audio_tts_models else ""
        )
        if not cfg.is_explicit("stt", "base_url") and not cfg.is_explicit("stt", "backend"):
            cfg.stt.backend = "heylook_audio"
            cfg.stt.base_url = cfg.heylook.base_url
            applied["stt.backend"] = "heylook_audio"
        if cfg.stt.backend == "heylook_audio":
            if not cfg.is_explicit("stt", "base_url") and cfg.stt.base_url != cfg.heylook.base_url:
                cfg.stt.base_url = cfg.heylook.base_url
                applied["stt.base_url"] = cfg.heylook.base_url
            tuned_stt = "model" in cfg.tuned_fields().get("stt", set())
            if (
                stt_model
                and not cfg.is_explicit("stt", "model")
                and (not tuned_stt or cfg.stt.model not in profile.audio_stt_models)
                and cfg.stt.model != stt_model
            ):
                cfg.stt.model = stt_model
                applied["stt.model"] = stt_model

        if not cfg.is_explicit("tts", "base_url") and not cfg.is_explicit("tts", "backend"):
            cfg.tts.backend = "heylook_audio"
            cfg.tts.base_url = cfg.heylook.base_url
            applied["tts.backend"] = "heylook_audio"
        if cfg.tts.backend == "heylook_audio":
            if not cfg.is_explicit("tts", "base_url") and cfg.tts.base_url != cfg.heylook.base_url:
                cfg.tts.base_url = cfg.heylook.base_url
                applied["tts.base_url"] = cfg.heylook.base_url
            tuned_tts = "model" in cfg.tuned_fields().get("tts", set())
            if (
                tts_model
                and not cfg.is_explicit("tts", "model")
                and (not tuned_tts or cfg.tts.model not in profile.audio_tts_models)
                and cfg.tts.model != tts_model
            ):
                cfg.tts.model = tts_model
                applied["tts.model"] = tts_model
            if profile.recommended_tts_sample_rate and not cfg.is_explicit("tts", "sample_rate"):
                cfg.tts.sample_rate = profile.recommended_tts_sample_rate
                applied["tts.sample_rate"] = profile.recommended_tts_sample_rate

    return applied


@dataclass
class EmpiricalMetrics:
    cold_load_ms: float | None = None
    was_cold: bool = False
    # Warm follow-up turn, thinking off, text only: the steady state of a live call.
    # `warm_ttft_ms` is the time from sending the request to the first SPOKEN text delta.
    warm_ttft_ms: float | None = None
    warm_generation_tps: float | None = None
    cache_outcome: str | None = None
    cache_cause: str | None = None
    cache_read_tokens: int | None = None
    speculative_draft_share: float | None = None
    # The same follow-up turn with thinking on at the configured budget and effort.
    configured_thinking_enabled: bool = False
    thinking_first_text_ms: float | None = None
    thinking_duration_ms: float | None = None
    thinking_penalty_ms: float | None = None
    # One conversation with a frame on turn 1, a NEW frame on turn 2, and no frame on turn 3.
    vision_ttft_ms: float | None = None
    vision_followup_ttft_ms: float | None = None
    vision_followup_cache_outcome: str | None = None
    vision_followup_cache_cause: str | None = None
    vision_followup_cache_read_tokens: int | None = None
    vision_followup_cached_images: int | None = None
    vision_followup_total_images: int | None = None
    text_after_vision_ttft_ms: float | None = None
    text_after_vision_cache_outcome: str | None = None
    text_after_vision_cache_cause: str | None = None
    text_after_vision_cache_read_tokens: int | None = None
    text_after_vision_cached_images: int | None = None
    text_after_vision_total_images: int | None = None
    tts_ttfa_ms: float | None = None
    tts_raw_pcm: bool | None = None
    tts_voice_cache: str | None = None
    renderer_backend: str | None = None
    renderer_vram_mb: float | None = None
    # Optional probes that failed. The tune still completes without their measurements.
    probe_errors: list[str] = field(default_factory=list)


@dataclass
class TuneReport:
    tuned_at: str
    profile: RuntimeProfile
    metrics: EmpiricalMetrics
    tuned_sections: dict[str, dict[str, Any]]
    written_path: str | None = None
    # Findings the tuner will not act on itself (explicit settings, the vision mode).
    recommendations: list[str] = field(default_factory=list)
    # Why a knob the tuner looked at was left at its default.
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tuned_at": self.tuned_at,
            "profile": self.profile.to_dict(),
            "metrics": asdict(self.metrics),
            "tuned_sections": self.tuned_sections,
            "written_path": self.written_path,
            "recommendations": list(self.recommendations),
            "notes": list(self.notes),
        }


def _make_probe_jpeg_b64(
    edge: int = 384, *, variant: int = 0, height: int | None = None
) -> str:
    """Create a small synthetic portrait-like JPEG in memory for the vision probes.

    Each `variant` yields different pixels, the way consecutive webcam frames differ.
    When `height` is provided, uses `(edge, height)` so the probe matches the exact
    aspect-aligned frame size returned by `/image-plan`.
    """
    from PIL import Image, ImageDraw

    w = max(32, int(edge))
    h = max(32, int(height)) if height is not None else w
    backgrounds = ((36, 42, 58), (58, 44, 36), (40, 58, 44))
    img = Image.new("RGB", (w, h), backgrounds[variant % len(backgrounds)])
    draw = ImageDraw.Draw(img)
    pad_x = w // 5 + (variant % 3) * max(1, w // 24)
    pad_y = h // 5 + (variant % 3) * max(1, h // 24)
    draw.ellipse((pad_x, pad_y, w - pad_x, h - pad_y), fill=(210, 175, 145))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class _TurnProbe:
    reply: str = ""
    first_text_ms: float | None = None
    generation_tps: float | None = None
    thinking_duration_ms: float | None = None
    thinking_chars: int = 0
    cache_outcome: str | None = None
    cache_cause: str | None = None
    cache_read_tokens: int | None = None
    vision_cached_images: int | None = None
    vision_total_images: int | None = None
    draft_share: float | None = None


async def _probe_turn(
    client: HeylookMessagesClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    thinking_enabled: bool,
    image_b64: str | None = None,
) -> _TurnProbe:
    """Run one turn through the same client path a live call uses and time its first word.

    Samplers, thinking budget and reasoning effort are left to the client's config so the
    request matches a live turn. Only `max_tokens` is overridden, to keep the probe short.
    """
    probe = _TurnProbe()
    parts: list[str] = []
    usage: dict[str, Any] = {}
    perf: dict[str, Any] = {}
    turn_max_tokens = _PROBE_MAX_TOKENS
    if thinking_enabled:
        cfg_budget = getattr(getattr(client, "_cfg", None), "thinking_budget_tokens", None)
        if isinstance(cfg_budget, int) and not isinstance(cfg_budget, bool) and cfg_budget > 0:
            budget = cfg_budget
        else:
            model_default = 0
            cached_fn = getattr(client, "cached_model_infos", None)
            if callable(cached_fn):
                meta = cached_fn().get(model)
                raw_def = (getattr(meta, "sampler_defaults", None) or {}).get("thinking_budget_tokens")
                if isinstance(raw_def, int) and not isinstance(raw_def, bool) and raw_def > 0:
                    model_default = raw_def
            budget = max(256, model_default)
        turn_max_tokens = max(_PROBE_MAX_TOKENS, budget + _PROBE_MAX_TOKENS)
    t0 = time.perf_counter()
    async for ev in client.stream_turn(
        system_prompt=_PROBE_SYSTEM_PROMPT,
        messages=list(messages),
        model=model,
        thinking_enabled=thinking_enabled,
        max_tokens=turn_max_tokens,
        image_b64=image_b64,
    ):
        if ev.kind == "thinking":
            probe.thinking_chars += len(ev.text or "")
        elif ev.kind == "text":
            if probe.first_text_ms is None:
                probe.first_text_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            parts.append(ev.text)
        elif ev.kind == "usage":
            usage = ev.usage or {}
        elif ev.kind == "performance":
            perf = ev.performance or {}

    probe.reply = "".join(parts).strip()
    tps = perf.get("generation_tps") or perf.get("tokens_per_second")
    if isinstance(tps, (int, float)):
        probe.generation_tps = round(float(tps), 1)
    think_ms = perf.get("thinking_duration_ms")
    if isinstance(think_ms, (int, float)):
        probe.thinking_duration_ms = round(float(think_ms), 1)
    cache_obj = perf.get("cache") if isinstance(perf.get("cache"), dict) else {}
    if cache_obj.get("outcome") is not None:
        probe.cache_outcome = str(cache_obj["outcome"])
    if cache_obj.get("cause") is not None:
        probe.cache_cause = str(cache_obj["cause"])
    cached_tok = usage.get("cache_read_input_tokens")
    if cached_tok is None:
        cached_tok = cache_obj.get("cached_tokens")
    if isinstance(cached_tok, (int, float)):
        probe.cache_read_tokens = int(cached_tok)
    v_cached = cache_obj.get("vision_cached_images")
    if v_cached is None:
        v_cached = cache_obj.get("vision_cached")
    if isinstance(v_cached, (int, float)):
        probe.vision_cached_images = int(v_cached)
    v_total = cache_obj.get("vision_total_images")
    if v_total is None:
        v_total = cache_obj.get("vision_total")
    if isinstance(v_total, (int, float)):
        probe.vision_total_images = int(v_total)
    spec_obj = perf.get("speculative") if isinstance(perf.get("speculative"), dict) else {}
    if isinstance(spec_obj.get("draft_share"), (int, float)):
        probe.draft_share = round(float(spec_obj["draft_share"]), 3)
    return probe


async def _probe_conversation(
    client: HeylookMessagesClient,
    *,
    model: str,
    thinking_enabled: bool,
    images: tuple[str | None, ...],
    max_retained_media_turns: int = 2,
) -> list[_TurnProbe]:
    """One probe conversation; turn `i` sends `_PROBE_USER_TURNS[i]` with `images[i]` attached.

    Turn 1 primes the server's prefix cache with the system prompt. Later turns mirror live
    `TurnManager` history retention: up to `max_retained_media_turns` prior user messages keep
    their `image_b64` in place so prefix-scoped media APC is actually exercised.
    """
    history: list[dict[str, Any]] = []
    out: list[_TurnProbe] = []
    retain = max(0, int(max_retained_media_turns))
    for prompt, image in zip(_PROBE_USER_TURNS, images):
        entry: dict[str, Any] = {"role": "user", "content": prompt}
        if image and retain > 0:
            entry["image_b64"] = image
        history.append(entry)
        if retain > 0:
            # Keep `image_b64` only on the most recent `retain` media-bearing user turns.
            media_indices = [
                idx
                for idx, m in enumerate(history)
                if m.get("role") == "user" and m.get("image_b64")
            ]
            for stale_idx in media_indices[:-retain]:
                history[stale_idx].pop("image_b64", None)
        probe = await _probe_turn(
            client,
            model=model,
            messages=history,
            thinking_enabled=thinking_enabled,
            image_b64=image if (image and retain == 0) else None,
        )
        out.append(probe)
        # Keep roles alternating even if the reply came back empty.
        history.append({"role": "assistant", "content": probe.reply or "Mm-hm."})
    return out


def _is_cache_miss(outcome: str | None, cached_tokens: int | None) -> bool:
    if outcome is not None:
        return outcome.strip().lower() == "miss"
    return cached_tokens == 0


def _audio_section_uses_heylook(cfg: AppConfig, section: str) -> bool:
    """True when `[stt]` / `[tts]` talks to heylook, or will once Layer 1 has wired it."""
    sub = getattr(cfg, section)
    if cfg.is_explicit(section, "backend") or cfg.is_explicit(section, "base_url"):
        return bool(sub.backend == "heylook_audio")
    return True


async def _probe_tts_ttfa(
    cfg: AppConfig,
    *,
    backend_override: str | None = None,
    base_url_override: str | None = None,
    model_override: str | None = None,
    meta_out: dict[str, Any] | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[float | None, bool | None]:
    backend = backend_override or cfg.tts.backend
    if backend == "mock":
        return None, None
    headers = build_heylook_headers(
        cfg.tts.api_key,
        explicit_key_file=cfg.tts.api_key_file,
        backend=backend,
        fallback_api_key=cfg.heylook.api_key,
        fallback_api_key_file=cfg.heylook.api_key_file,
    )
    base = (base_url_override or cfg.tts.base_url).rstrip("/")
    model = model_override or cfg.tts.model
    # One probe is not a measurement: it opens a new connection, and the first request after
    # an idle spell is the slowest. A lone slow sample sits right at the point where
    # `first_chunk_min_chars` steps down, so the tuned value flipped between runs with nothing
    # changed. Calls reuse a warm pooled connection, so reuse one client across all samples
    # and take the median.
    samples: list[float] = []
    raw_pcm: bool | None = None
    voice_caches: list[str] = []
    accepts_client = "client" in inspect.signature(probe_tts_stream).parameters
    owns_pool = accepts_client and http_client is None
    pooled_hc = (
        build_http_async_client(
            base_url=base,
            headers=headers,
            timeout=cfg.tts.timeout_seconds,
        )
        if owns_pool
        else http_client
    )
    try:
        for _ in range(_TTS_PROBE_SAMPLES):
            probe_kwargs: dict[str, Any] = {
                "base_url": base,
                "model": model,
                "voice": cfg.tts.voice,
                "language": (cfg.tts.language or None) if backend == "heylook_audio" else None,
                "headers": headers,
                "timeout_seconds": cfg.tts.timeout_seconds,
                "read_full_stream": False,
            }
            if accepts_client and pooled_hc is not None:
                probe_kwargs["client"] = pooled_hc
            try:
                res = await probe_tts_stream(**probe_kwargs)
            except Exception:
                continue
            if not res.get("ok"):
                continue
            if res.get("raw_pcm") is not None:
                raw_pcm = res.get("raw_pcm")
            if res.get("voice_cache"):
                voice_caches.append(str(res["voice_cache"]))
            if res.get("ttfa_ms") is not None:
                samples.append(float(res["ttfa_ms"]))
    finally:
        if owns_pool and pooled_hc is not None:
            await pooled_hc.aclose()
    if meta_out is not None and voice_caches:
        meta_out["voice_cache"] = voice_caches[-1]
        meta_out["voice_caches"] = list(voice_caches)
    if not samples:
        return None, raw_pcm
    return round(statistics.median(samples), 1), raw_pcm


async def _probe_renderer_health(cfg: AppConfig) -> tuple[str | None, float | None]:
    from talking_head.doctor import ws_url_to_http_health

    try:
        async with httpx.AsyncClient(timeout=3.0) as hc:
            resp = await hc.get(ws_url_to_http_health(cfg.renderer.ws_url))
            if resp.status_code == 200:
                body = resp.json()
                backend = str(body.get("backend") or "") or None
                vram = body.get("vram_mb")
                return backend, (round(float(vram), 1) if isinstance(vram, (int, float)) else None)
    except Exception:
        pass
    return None, None


def _build_recommendations(cfg: AppConfig, metrics: EmpiricalMetrics) -> list[str]:
    """Plain-language findings the tuner reports instead of applying.

    Sentences name the `[tune_meta]` key that holds each measurement rather than repeating
    the value, so the text stays true when the overlay is read later.
    """
    recs: list[str] = []

    penalty = metrics.thinking_penalty_ms
    if penalty is not None and penalty > _THINKING_PENALTY_ADVISORY_MS:
        if metrics.configured_thinking_enabled:
            line = (
                "Thinking delays the first spoken word on this server (tune_meta."
                "thinking_penalty_ms; compare thinking_first_text_ms with warm_ttft_ms). "
                "For live voice set `thinking_enabled = false` under [heylook]."
            )
            if cfg.is_explicit("heylook", "thinking_enabled"):
                line += " It is set explicitly in your config, so the tuner leaves it alone."
            recs.append(line)
        else:
            recs.append(
                "Thinking is off, which is the low-latency choice here: turning it on would "
                "delay the first spoken word by tune_meta.thinking_penalty_ms."
            )

    if metrics.cache_outcome is not None or metrics.cache_read_tokens is not None:
        if _is_cache_miss(metrics.cache_outcome, metrics.cache_read_tokens):
            recs.append(
                "A text-only follow-up turn missed the prefix cache (tune_meta.cache_outcome / "
                "cache_cause), so every turn reprocesses the whole conversation. Check the "
                "cache settings heylook reports for this model."
            )

    saw_followup = (
        metrics.vision_followup_cache_outcome is not None
        or metrics.vision_followup_cache_read_tokens is not None
    )
    if saw_followup and _is_cache_miss(
        metrics.vision_followup_cache_outcome, metrics.vision_followup_cache_read_tokens
    ):
        line = (
            "A turn that carries a new webcam frame misses the prefix cache (tune_meta."
            "vision_followup_cache_outcome / vision_followup_cache_cause): the server "
            "reprocesses the whole prompt. A vision mode that attaches a frame to every "
            "turn pays that on every turn (compare vision_followup_ttft_ms with warm_ttft_ms)."
        )
        saw_text_after = (
            metrics.text_after_vision_cache_outcome is not None
            or metrics.text_after_vision_cache_read_tokens is not None
        )
        if saw_text_after:
            if _is_cache_miss(
                metrics.text_after_vision_cache_outcome,
                metrics.text_after_vision_cache_read_tokens,
            ):
                line += (
                    " The text-only turn after it missed as well (tune_meta."
                    "text_after_vision_cache_cause), so one frame costs two slow turns."
                )
            else:
                line += (
                    " The text-only turn after it reused the cache, so a mode that attaches "
                    "a frame only when the scene changes keeps the other turns fast."
                )
        recs.append(line)
    elif saw_followup:
        recs.append(
            "Prefix-scoped media APC reused cached tokens on a new-frame follow-up "
            "(tune_meta.vision_followup_cache_outcome / vision_followup_cache_read_tokens): "
            "multi-turn camera retention ([vision].max_retained_media_turns = 2) and "
            "speculative /v1/cache/warm stay fast without full-prefix re-prefill."
        )

    return recs


async def run_empirical_tune(
    cfg: AppConfig,
    *,
    model_override: str | None = None,
    probe_vision: bool | None = None,
    probe_tts: bool = True,
    write_path: Path | None = None,
    dry_run: bool = False,
) -> TuneReport:
    """Layer 2: Run live probes against heylook + optional TTS/renderer and emit tuned settings.

    `probe_vision=None` probes vision whenever the selected model supports it; `False` skips it.
    """
    metrics = EmpiricalMetrics(configured_thinking_enabled=bool(cfg.heylook.thinking_enabled))
    notes: list[str] = []
    client: HeylookMessagesClient | None = None
    if cfg.heylook.backend != "mock":
        # Probe with at least the default read timeout, so an overlay that tightened it
        # earlier cannot cut a probe short and bias the next tune.
        probe_hl = cfg.heylook.model_copy(
            update={
                "timeout_seconds": max(
                    float(cfg.heylook.timeout_seconds),
                    float(_field_default("heylook", "timeout_seconds")),
                )
            }
        )
        client = HeylookMessagesClient(probe_hl)
    hist_load_ms: float | None = None
    tts_model_used = ""

    try:
        profile = await resolve_runtime_profile(cfg, llm=client, model_override=model_override)
        target_model = profile.selected_model

        if client is not None and target_model:
            # 1. Explicit warm load if cold
            was_resident = target_model in profile.resident_models
            if not was_resident:
                load_res = await client.load_model(
                    target_model,
                    warm=True,
                    warm_vision=("vision" in profile.model_capabilities),
                )
                metrics.was_cold = True
                elapsed_raw = load_res.get("elapsed_ms")
                if isinstance(elapsed_raw, (int, float)) and float(elapsed_raw) > 0:
                    metrics.cold_load_ms = float(elapsed_raw)
                # Refresh profile now that model is resident (observed decoding/speculative/memory_mb)
                profile = await resolve_runtime_profile(cfg, llm=client, model_override=target_model)

            # 2. Query /v1/models/{id}/image-plan now that model is definitely resident
            probe_img_dims: tuple[int, int] | None = None
            if "vision" in profile.model_capabilities:
                plan = await client.plan_image_sizes(
                    target_model,
                    DEFAULT_IMAGE_PLAN_SIZES,
                    max_tokens=cfg.vision.detail_max_tokens,
                )
                edge, tok = choose_vision_edge_from_plan(
                    plan,
                    max_tokens_budget=cfg.vision.detail_max_tokens,
                    default_edge=cfg.orchestrator.vision_max_edge,
                )
                probe_img_dims = _choose_probe_image_dims(
                    plan,
                    max_tokens_budget=cfg.vision.detail_max_tokens,
                    default_edge=edge,
                )
                profile.recommended_vision_max_edge = edge
                profile.vision_tokens_est = tok

            # 3. Baseline: a warm follow-up turn with thinking off. A failure here is fatal:
            #    without it there is nothing to tune from.
            base = await _probe_conversation(
                client, model=target_model, thinking_enabled=False, images=(None, None)
            )
            steady = base[1] if base[1].first_text_ms is not None else base[0]
            metrics.warm_ttft_ms = steady.first_text_ms
            metrics.warm_generation_tps = steady.generation_tps
            metrics.cache_outcome = steady.cache_outcome
            metrics.cache_cause = steady.cache_cause
            metrics.cache_read_tokens = steady.cache_read_tokens
            metrics.speculative_draft_share = steady.draft_share

            # 4. The same follow-up turn with thinking on, at the configured budget and
            #    effort, so the report can say what thinking costs before the first word.
            if {"thinking", "reasoning_effort"} & set(profile.model_capabilities):
                try:
                    think = await _probe_conversation(
                        client, model=target_model, thinking_enabled=True, images=(None, None)
                    )
                    metrics.thinking_first_text_ms = think[1].first_text_ms
                    metrics.thinking_duration_ms = think[1].thinking_duration_ms
                    if think[1].first_text_ms is None:
                        notes.append(
                            "The thinking probe produced no spoken text inside its token "
                            "ceiling, so the cost of thinking was not measured."
                        )
                    elif think[1].thinking_duration_ms is None and think[1].thinking_chars == 0:
                        notes.append(
                            "The thinking probe emitted an empty <think> block on this casual "
                            "turn, so thinking penalty was not recorded (the raw latency delta "
                            "reflects only the thinking-template prefix change)."
                        )
                    elif metrics.warm_ttft_ms is not None:
                        metrics.thinking_penalty_ms = round(
                            think[1].first_text_ms - metrics.warm_ttft_ms, 1
                        )
                except Exception as exc:
                    metrics.probe_errors.append(f"thinking probe failed: {str(exc)[:200]}")

            # 5. Vision: a frame on turn 1, a NEW frame on turn 2 (what a mode that attaches
            #    every turn does), then a text-only turn 3 (what a mode that skips unchanged
            #    frames does). The cache outcome of turns 2 and 3 is the finding.
            want_vision = probe_vision if probe_vision is not None else True
            if want_vision and "vision" in profile.model_capabilities:
                try:
                    edge_px = profile.recommended_vision_max_edge
                    img_w, img_h = probe_img_dims if probe_img_dims is not None else (edge_px, edge_px)
                    vis = await _probe_conversation(
                        client,
                        model=target_model,
                        thinking_enabled=False,
                        images=(
                            _make_probe_jpeg_b64(img_w, variant=0, height=img_h),
                            _make_probe_jpeg_b64(img_w, variant=1, height=img_h),
                            None,
                        ),
                        max_retained_media_turns=cfg.vision.max_retained_media_turns,
                    )
                    metrics.vision_ttft_ms = vis[0].first_text_ms
                    metrics.vision_followup_ttft_ms = vis[1].first_text_ms
                    metrics.vision_followup_cache_outcome = vis[1].cache_outcome
                    metrics.vision_followup_cache_cause = vis[1].cache_cause
                    metrics.vision_followup_cache_read_tokens = vis[1].cache_read_tokens
                    metrics.vision_followup_cached_images = vis[1].vision_cached_images
                    metrics.vision_followup_total_images = vis[1].vision_total_images
                    metrics.text_after_vision_ttft_ms = vis[2].first_text_ms
                    metrics.text_after_vision_cache_outcome = vis[2].cache_outcome
                    metrics.text_after_vision_cache_cause = vis[2].cache_cause
                    metrics.text_after_vision_cache_read_tokens = vis[2].cache_read_tokens
                    metrics.text_after_vision_cached_images = vis[2].vision_cached_images
                    metrics.text_after_vision_total_images = vis[2].vision_total_images
                except Exception as exc:
                    metrics.probe_errors.append(f"vision probe failed: {str(exc)[:200]}")

            # Historical load time fallback from /v1/performance/profile/1h if model was already warm
            if metrics.cold_load_ms is None:
                perf_prof = await client.get_performance_profile("1h")
                if isinstance(perf_prof, dict):
                    for row in perf_prof.get("timing_breakdown") or []:
                        if isinstance(row, dict) and row.get("operation") == "model_load":
                            avg = row.get("avg_time_ms")
                            if isinstance(avg, (int, float)) and avg > 0:
                                hist_load_ms = float(avg)
                                break

        if probe_tts:
            tts_meta: dict[str, Any] = {}
            # If heylook exposes native audio and user did not force a different non-mock server,
            # warm-load the audio model (non-evicting in heylook v2.0.312+) and measure real TTFA.
            if (
                client is not None
                and profile.audio_on_heylook
                and profile.recommended_tts_model
                and (
                    cfg.tts.backend == "heylook_audio"
                    or (cfg.tts.backend == "mock" and not cfg.is_explicit("tts", "backend"))
                )
            ):
                tts_model_used = (
                    cfg.tts.model
                    if cfg.is_explicit("tts", "model") and cfg.tts.model
                    else profile.recommended_tts_model
                )
                if tts_model_used not in profile.resident_models:
                    try:
                        await client.load_model(tts_model_used, warm=True)
                    except Exception:
                        pass
                tts_headers = build_heylook_headers(
                    cfg.tts.api_key,
                    explicit_key_file=cfg.tts.api_key_file,
                    backend="heylook_audio",
                    fallback_api_key=cfg.heylook.api_key,
                    fallback_api_key_file=cfg.heylook.api_key_file,
                )
                shared_hc = client.shared_client_for(cfg.heylook.base_url, tts_headers)
                metrics.tts_ttfa_ms, metrics.tts_raw_pcm = await _probe_tts_ttfa(
                    cfg,
                    backend_override="heylook_audio",
                    base_url_override=cfg.heylook.base_url,
                    model_override=tts_model_used,
                    meta_out=tts_meta,
                    http_client=shared_hc,
                )
            else:
                metrics.tts_ttfa_ms, metrics.tts_raw_pcm = await _probe_tts_ttfa(
                    cfg,
                    meta_out=tts_meta,
                )
            if tts_meta.get("voice_cache"):
                metrics.tts_voice_cache = str(tts_meta["voice_cache"])
        metrics.renderer_backend, metrics.renderer_vram_mb = await _probe_renderer_health(cfg)
    finally:
        if client is not None:
            await client.aclose()

    # ── Tuned sections: a key is written only when a measurement moves it off its default ──
    orch_section: dict[str, Any] = {}
    for key, value in tune_chunker_from_tps(
        metrics.warm_generation_tps,
        tts_ttfa_ms=metrics.tts_ttfa_ms,
        max_first_chunk_chars=cfg.orchestrator.chunk_min_chars,
    ).items():
        if value != _field_default("orchestrator", key):
            orch_section[key] = value
        else:
            notes.append(
                f"orchestrator.{key} left at its default: the measured token rate and TTS "
                "latency derive the same value."
            )
    if (
        profile.vision_tokens_est is not None
        and profile.recommended_vision_max_edge != _field_default("orchestrator", "vision_max_edge")
    ):
        orch_section["vision_max_edge"] = profile.recommended_vision_max_edge

    heylook_section: dict[str, Any] = {}
    if profile.selected_model:
        heylook_section["model"] = profile.selected_model

    # Timeouts are only ever RAISED. Tightening one below its default buys nothing in
    # normal operation, and a too-tight read timeout fails a slow but healthy turn.
    if metrics.warm_ttft_ms is not None:
        needed_stream_s = derive_stream_timeout_seconds(
            warm_ttft_ms=metrics.warm_ttft_ms,
            vision_ttft_ms=metrics.vision_ttft_ms,
            other_ttft_ms=(
                metrics.thinking_first_text_ms,
                metrics.vision_followup_ttft_ms,
                metrics.text_after_vision_ttft_ms,
            ),
        )
        if needed_stream_s > float(_field_default("heylook", "timeout_seconds")):
            heylook_section["timeout_seconds"] = needed_stream_s
        else:
            notes.append(
                "heylook.timeout_seconds left at its default: the slowest measured first "
                "word needs less."
            )
    if any(
        v is not None and v > 0
        for v in (metrics.cold_load_ms, profile.resident_memory_mb, hist_load_ms)
    ):
        needed_load_s = derive_load_timeout_seconds(
            measured_cold_load_ms=metrics.cold_load_ms,
            resident_memory_mb=profile.resident_memory_mb,
            historical_load_ms=hist_load_ms,
        )
        if needed_load_s > float(_field_default("heylook", "load_timeout_seconds")):
            heylook_section["load_timeout_seconds"] = needed_load_s
        else:
            notes.append(
                "heylook.load_timeout_seconds left at its default: the measured load time "
                "and the weight size both need less."
            )

    tuned_sections: dict[str, dict[str, Any]] = {}
    if orch_section:
        tuned_sections["orchestrator"] = orch_section
    if heylook_section:
        tuned_sections["heylook"] = heylook_section

    # Audio model pins. An explicit `model` is the user's choice and is not shadowed; a
    # section the user pointed at another server is left alone. `base_url` is never written:
    # a non-explicit heylook_audio endpoint follows `heylook.base_url` at load time, and a
    # copy made here would keep pointing at the old host after the user moves the server.
    pinned_stt = ""
    pinned_tts = ""
    if profile.audio_on_heylook:
        if _audio_section_uses_heylook(cfg, "stt"):
            if cfg.is_explicit("stt", "model") and cfg.stt.model:
                pinned_stt = cfg.stt.model
            else:
                pinned_stt = profile.recommended_stt_model or (
                    profile.audio_stt_models[0] if profile.audio_stt_models else ""
                )
                if pinned_stt:
                    tuned_sections["stt"] = {"model": pinned_stt}
        if _audio_section_uses_heylook(cfg, "tts"):
            tts_sec: dict[str, Any] = {}
            if cfg.is_explicit("tts", "model") and cfg.tts.model:
                pinned_tts = cfg.tts.model
            else:
                pinned_tts = (
                    tts_model_used
                    or profile.recommended_tts_model
                    or (profile.audio_tts_models[0] if profile.audio_tts_models else "")
                )
                if pinned_tts:
                    tts_sec["model"] = pinned_tts
            rate = profile.recommended_tts_sample_rate
            if (
                rate
                and not cfg.is_explicit("tts", "sample_rate")
                and rate != _field_default("tts", "sample_rate")
            ):
                tts_sec["sample_rate"] = rate
            if tts_sec:
                tuned_sections["tts"] = tts_sec

    if cfg.renderer.backend == "flashhead_lite":
        r_sec: dict[str, Any] = {}
        c_mode = profile.recommended_renderer.get("flashhead_compile_mode")
        if c_mode is not None and c_mode != _field_default("renderer", "flashhead_compile_mode"):
            r_sec["flashhead_compile_mode"] = c_mode
        fp8_val = profile.recommended_renderer.get("flashhead_fp8")
        if fp8_val is not None and fp8_val != _field_default("renderer", "flashhead_fp8"):
            r_sec["flashhead_fp8"] = bool(fp8_val)
        if r_sec:
            tuned_sections["renderer"] = r_sec

    tuned_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta_section: dict[str, Any] = {
        "schema": TUNE_SCHEMA,
        "tuned_at": tuned_at,
        "fingerprint": profile.fingerprint,
        "server_version": profile.server_version,
        "metal_device": profile.metal_device,
        "selected_model": profile.selected_model,
        "stt_model": pinned_stt,
        "tts_model": pinned_tts,
        "audio_on_heylook": profile.audio_on_heylook,
        "gpu_name": profile.gpu.name,
        "gpu_sm": profile.gpu.sm_tag,
        "probe_system_prompt_chars": len(_PROBE_SYSTEM_PROMPT),
        "configured_thinking_enabled": metrics.configured_thinking_enabled,
    }
    measured: dict[str, Any] = {
        "warm_ttft_ms": metrics.warm_ttft_ms,
        "warm_generation_tps": metrics.warm_generation_tps,
        "cache_outcome": metrics.cache_outcome,
        "cache_cause": metrics.cache_cause,
        "cache_read_tokens": metrics.cache_read_tokens,
        "thinking_first_text_ms": metrics.thinking_first_text_ms,
        "thinking_duration_ms": metrics.thinking_duration_ms,
        "thinking_penalty_ms": metrics.thinking_penalty_ms,
        "vision_ttft_ms": metrics.vision_ttft_ms,
        "vision_followup_ttft_ms": metrics.vision_followup_ttft_ms,
        "vision_followup_cache_outcome": metrics.vision_followup_cache_outcome,
        "vision_followup_cache_cause": metrics.vision_followup_cache_cause,
        "vision_followup_cache_read_tokens": metrics.vision_followup_cache_read_tokens,
        "vision_followup_cached_images": metrics.vision_followup_cached_images,
        "vision_followup_total_images": metrics.vision_followup_total_images,
        "text_after_vision_ttft_ms": metrics.text_after_vision_ttft_ms,
        "text_after_vision_cache_outcome": metrics.text_after_vision_cache_outcome,
        "text_after_vision_cache_cause": metrics.text_after_vision_cache_cause,
        "text_after_vision_cache_read_tokens": metrics.text_after_vision_cache_read_tokens,
        "text_after_vision_cached_images": metrics.text_after_vision_cached_images,
        "text_after_vision_total_images": metrics.text_after_vision_total_images,
        "cold_load_ms": metrics.cold_load_ms,
        "vision_tokens_est": profile.vision_tokens_est,
        "tts_ttfa_ms": metrics.tts_ttfa_ms,
        "tts_voice_cache": metrics.tts_voice_cache,
        "supports_system_media": profile.supports_system_media or None,
        "supports_video": profile.supports_video or None,
        "supports_cache_warm": profile.supports_cache_warm or None,
        "metal_keep_alive_seconds": profile.metal_keep_alive_seconds,
        "tts_supports_prosody": profile.tts_supports_prosody or None,
        "ane_embedding_model": profile.ane_embedding_model or None,
    }
    meta_section.update({k: v for k, v in measured.items() if v is not None})
    tuned_sections["tune_meta"] = meta_section

    report = TuneReport(
        tuned_at=tuned_at,
        profile=profile,
        metrics=metrics,
        tuned_sections=tuned_sections,
        recommendations=_build_recommendations(cfg, metrics),
        notes=notes,
    )

    # Mock mode measures nothing, and its default output path is the real overlay next to
    # the user's config: never write there. An explicit `write_path` is still honoured.
    if not dry_run and (client is not None or write_path is not None):
        out_path = write_path or tuned_config_path_for(cfg.config_path)
        out_path.write_text(render_tuned_toml(report), encoding="utf-8")
        report.written_path = str(out_path)

    return report


def apply_tuned_sections_live(
    cfg: AppConfig,
    tuned_sections: dict[str, dict[str, Any]],
    profile: RuntimeProfile | None = None,
) -> dict[str, list[str]]:
    """Bring a RUNNING config in line with what a restart would load from a fresh overlay.

    Three steps, mirroring startup: values only the previous overlay supplied go back to
    their defaults, the new overlay's values are applied, then Layer 1 fills whatever is
    left unresolved. Explicit user keys are never touched.

    Returns `section.key` names grouped by how each change takes effect (see `_LIVE_APPLY`):
    `live`, `new_sessions`, `restart`, plus `kept_explicit` for overlay keys the user's
    config overrides. Keys in `restart` are NOT written to the running config, so it keeps
    describing what is actually in force. Session-held copies of the `live` keys are the
    caller's to update.
    """
    sections = {
        sec: body
        for sec, body in tuned_sections.items()
        if sec != "tune_meta" and isinstance(body, dict)
    }
    outcome: dict[str, list[str]] = {
        "live": [],
        "new_sessions": [],
        "restart": [],
        "kept_explicit": [],
    }

    def _valid(sec: str, key: str) -> bool:
        sub = getattr(cfg, sec, None)
        return isinstance(sub, BaseModel) and key in type(sub).model_fields

    def _how(sec: str, key: str) -> str:
        return _LIVE_APPLY.get(sec, {}).get(key, "restart")

    targets: dict[tuple[str, str], Any] = {}
    for sec, keys in cfg.tuned_fields().items():
        for key in keys:
            if _valid(sec, key) and key not in sections.get(sec, {}):
                targets[(sec, key)] = _field_default(sec, key)
    new_fields: dict[str, set[str]] = {}
    for sec, body in sections.items():
        for key, value in body.items():
            if not _valid(sec, key):
                continue
            if cfg.is_explicit(sec, key):
                outcome["kept_explicit"].append(f"{sec}.{key}")
                continue
            targets[(sec, key)] = value
            new_fields.setdefault(sec, set()).add(key)
    # A reverted audio endpoint goes back to following the LLM URL, as `load_config` has it.
    for sec in ("stt", "tts"):
        if (sec, "base_url") in targets and "base_url" not in sections.get(sec, {}):
            backend = targets.get((sec, "backend"), getattr(cfg, sec).backend)
            if backend == "heylook_audio":
                targets[(sec, "base_url")] = cfg.heylook.base_url

    watched = set(targets) | {
        (sec, key) for sec, keys in _LIVE_APPLY.items() for key in keys if _valid(sec, key)
    }

    def _snapshot() -> dict[tuple[str, str], Any]:
        return {(sec, key): getattr(getattr(cfg, sec), key) for sec, key in watched}

    before = _snapshot()
    deferred: set[tuple[str, str]] = set()
    for (sec, key), value in targets.items():
        if cfg.is_explicit(sec, key):
            continue
        if _how(sec, key) == "restart":
            if before[(sec, key)] != value:
                deferred.add((sec, key))
            continue
        setattr(getattr(cfg, sec), key, value)

    cfg.set_tuned_fields(new_fields)
    cfg.tune_meta = dict(tuned_sections.get("tune_meta", {}))
    if profile is not None:
        mid = _snapshot()
        apply_runtime_profile(cfg, profile)
        post = _snapshot()
        # Layer 1 may wire an endpoint (backend / base_url) that the already-built HTTP
        # clients cannot follow. Leave such a section exactly as it was and report it.
        for sec in _LIVE_APPLY:
            changed = [k for s, k in watched if s == sec and post[(s, k)] != mid[(s, k)]]
            if any(_how(sec, k) == "restart" for k in changed):
                for k in changed:
                    setattr(getattr(cfg, sec), k, mid[(sec, k)])
                    deferred.add((sec, k))

    after = _snapshot()
    for sec, key in sorted(watched):
        name = f"{sec}.{key}"
        if (sec, key) in deferred:
            outcome["restart"].append(name)
        elif after[(sec, key)] != before[(sec, key)]:
            outcome[_how(sec, key)].append(name)
    return outcome


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, list):
        return "[" + ", ".join(_toml_value(v) for v in val) + "]"
    return json.dumps(str(val))


def _comment_block(label: str, text: str, *, width: int = 96) -> list[str]:
    """Wrap one sentence into `# label: ...` TOML comment lines."""
    out: list[str] = []
    line = f"# {label}:"
    for word in text.split():
        if len(line) + 1 + len(word) > width:
            out.append(line)
            line = "#  "
        line += f" {word}"
    out.append(line)
    return out


def render_tuned_toml(report: TuneReport) -> str:
    """Serialize TuneReport into a clean, human-readable TOML overlay file."""
    lines = [
        "# Auto-generated by `talking-head-tune` — do not commit (gitignored).",
        "# Precedence: explicit keys in talking-head.toml ALWAYS override values here.",
        "# Holds measurements ([tune_meta]), model pins, and only those settings a measurement",
        "# moved off their built-in default. Anything absent was left at its default on purpose.",
        f"# Tuned at: {report.tuned_at}",
    ]
    for rec in report.recommendations:
        lines.extend(_comment_block("RECOMMENDATION", rec))
    for note in report.notes:
        lines.extend(_comment_block("note", note))
    lines.append("")
    section_order = ("tune_meta", "orchestrator", "heylook", "stt", "tts", "vision", "renderer")
    for sec in section_order:
        body = report.tuned_sections.get(sec)
        if not body:
            continue
        lines.append(f"[{sec}]")
        for k, v in body.items():
            if v is None:
                continue
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _fmt_ms(value: float | None) -> str:
    return f"{value:.0f} ms" if value is not None else "not measured"


def format_report_lines(report: TuneReport) -> list[str]:
    """Human-readable summary of a tune: what was measured, written, and left alone."""
    p = report.profile
    m = report.metrics
    out = [
        f"heylook:  v{p.server_version or '?'} ({p.metal_device or 'unknown'})",
        f"model:    {p.selected_model or '(none)'} "
        f"[caps={','.join(p.model_capabilities) or 'none'}]",
    ]
    if p.speculative_drafter:
        out.append(f"drafter:  {p.speculative_drafter} (draft_share={m.speculative_draft_share})")
    if m.cold_load_ms is not None:
        out.append(f"load:     {m.cold_load_ms:.0f} ms (cold)")
    if m.warm_ttft_ms is not None:
        out.append(
            f"first word, thinking off: {_fmt_ms(m.warm_ttft_ms)} | "
            f"{m.warm_generation_tps or '?'} tok/s | cache={m.cache_outcome or '?'} "
            f"({m.cache_read_tokens or 0} tok reused)"
        )
    if m.thinking_first_text_ms is not None or m.thinking_penalty_ms is not None:
        state = "configured ON" if m.configured_thinking_enabled else "configured off"
        out.append(
            f"first word, thinking on:  {_fmt_ms(m.thinking_first_text_ms)} "
            f"(thinking itself {_fmt_ms(m.thinking_duration_ms)}, "
            f"penalty {_fmt_ms(m.thinking_penalty_ms)}; {state})"
        )
    if m.vision_ttft_ms is not None:
        out.append(f"first word, first frame:  {_fmt_ms(m.vision_ttft_ms)}")
    if m.vision_followup_ttft_ms is not None or m.vision_followup_cache_outcome is not None:
        tok_s = (
            f" ({m.vision_followup_cache_read_tokens} tok reused)"
            if m.vision_followup_cache_read_tokens is not None
            else ""
        )
        vhit_s = (
            f" | v-hit {m.vision_followup_cached_images}/{m.vision_followup_total_images}"
            if m.vision_followup_cached_images is not None and m.vision_followup_total_images
            else ""
        )
        out.append(
            f"follow-up with new frame: {_fmt_ms(m.vision_followup_ttft_ms)} | "
            f"cache={m.vision_followup_cache_outcome or '?'}{tok_s}"
            f"{' (' + m.vision_followup_cache_cause + ')' if m.vision_followup_cache_cause else ''}"
            f"{vhit_s}"
        )
    if m.text_after_vision_ttft_ms is not None or m.text_after_vision_cache_outcome is not None:
        tok_s = (
            f" ({m.text_after_vision_cache_read_tokens} tok reused)"
            if m.text_after_vision_cache_read_tokens is not None
            else ""
        )
        vhit_s = (
            f" | v-hit {m.text_after_vision_cached_images}/{m.text_after_vision_total_images}"
            if m.text_after_vision_cached_images is not None and m.text_after_vision_total_images
            else ""
        )
        out.append(
            f"text turn after a frame:  {_fmt_ms(m.text_after_vision_ttft_ms)} | "
            f"cache={m.text_after_vision_cache_outcome or '?'}{tok_s}"
            f"{' (' + m.text_after_vision_cache_cause + ')' if m.text_after_vision_cache_cause else ''}"
            f"{vhit_s}"
        )
    if m.tts_ttfa_ms is not None:
        tts_bits: list[str] = [_fmt_ms(m.tts_ttfa_ms)]
        if m.tts_raw_pcm is not None:
            tts_bits.append("raw PCM16" if m.tts_raw_pcm else "WAV")
        if m.tts_voice_cache:
            tts_bits.append(f"voice_cache={m.tts_voice_cache}")
        out.append("TTS first audio:          " + " | ".join(tts_bits))
    if m.renderer_backend:
        vram_s = f" ({m.renderer_vram_mb:.0f} MiB VRAM)" if m.renderer_vram_mb is not None else ""
        out.append(f"renderer: {m.renderer_backend}{vram_s}")
    if p.vision_tokens_est is not None:
        out.append(
            f"image:    vision_max_edge={p.recommended_vision_max_edge}px "
            f"(~{p.vision_tokens_est} tok via /image-plan, align={p.vision_patch_align_px}px)"
        )
    vision_flags = [
        f
        for f, on in (
            ("system_media", p.supports_system_media),
            ("video", p.supports_video),
            ("cache_warm", p.supports_cache_warm),
        )
        if on
    ]
    if p.metal_keep_alive_seconds is not None:
        vision_flags.append(f"metal_keep_alive={p.metal_keep_alive_seconds}s")
    if vision_flags:
        out.append(f"features: {', '.join(vision_flags)}")
    if p.ane_embedding_model:
        out.append(f"ane-emb:  {p.ane_embedding_model} (non-evicting coreai-ane failover)")
    if p.gpu.available:
        out.append(
            f"GPU:      {p.gpu.name} ({p.gpu.sm_tag}, "
            f"{p.gpu.free_vram_mb:.0f}/{p.gpu.total_vram_mb:.0f} MiB free)"
        )
    if p.audio_on_heylook:
        tts_caps = [
            f
            for f, on in (
                ("clone", p.tts_supports_voice_cloning),
                ("instruct", p.tts_supports_instruct),
                (f"prosody({len(p.tts_prosody_axes)} axes)", p.tts_supports_prosody),
            )
            if on
        ]
        tts_extra = f" [{', '.join(tts_caps)}]" if tts_caps else ""
        out.append(
            f"audio:    native heylook /v1/audio/* discovered "
            f"(stt={p.audio_stt_models}, tts={p.audio_tts_models}){tts_extra}"
        )

    written = [
        f"{sec}.{key}={_toml_value(val)}"
        for sec, body in report.tuned_sections.items()
        if sec != "tune_meta"
        for key, val in body.items()
    ]
    out.append("")
    out.append("settings written: " + (", ".join(written) if written else "(none)"))
    for err in m.probe_errors:
        out.append(f"PROBE FAILED: {err}")
    for rec in report.recommendations:
        out.append(f"RECOMMENDATION: {rec}")
    for note in report.notes:
        out.append(f"note: {note}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-tune talking-head defaults from live heylook + GPU capabilities"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to talking-head.toml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Target heylook model ID to tune (overrides config / auto-ranking)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Destination path for tuned TOML overlay (default: sibling talking-head.tuned.toml)",
    )
    parser.add_argument(
        "--probe-vision",
        action="store_true",
        help="Accepted for compatibility: the vision probes now run whenever the model has vision",
    )
    parser.add_argument(
        "--no-probe-vision",
        action="store_true",
        help="Skip the webcam-frame turns (first-frame latency and prefix-cache outcome)",
    )
    parser.add_argument(
        "--no-probe-tts",
        action="store_true",
        help="Skip TTS TTFA streaming probe",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print tuned TOML without writing to disk",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full JSON report to stdout",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, load_tuned=False)
    out_path = Path(args.output) if args.output else None
    report = asyncio.run(
        run_empirical_tune(
            cfg,
            model_override=args.model,
            probe_vision=(False if args.no_probe_vision else None),
            probe_tts=(not args.no_probe_tts),
            write_path=out_path,
            dry_run=args.dry_run,
        )
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return

    for line in format_report_lines(report):
        print(line)
    for w in report.profile.warnings:
        print(f"WARN:     {w}", file=sys.stderr)

    print("")
    if args.dry_run:
        print(render_tuned_toml(report))
    elif report.written_path:
        print(f"Wrote tuned overlay -> {report.written_path}")
        print("")
        print(render_tuned_toml(report))


if __name__ == "__main__":
    main()
