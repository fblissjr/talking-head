"""Built-in two-layer capability discovery & empirical auto-tuner (`talking-head-tune`).

Layer 1 — Zero-cost runtime capability resolution (`resolve_runtime_profile`):
  Queries live `heylook` metadata (`/v1/capabilities`, `/v1/models`, `/v1/system/metrics`,
  and `/v1/models/{id}/image-plan` when resident) plus local CUDA GPU info to derive
  model- and hardware-aware defaults without running inference or modifying user files.

Layer 2 — Empirical tuner (`run_empirical_tune` / `talking-head-tune` / `POST /api/tune`):
  Runs fast live probes (explicit `/load?warm=true`, 2 warm voice turns, `/image-plan`,
  optional vision & TTS probes, local GPU + renderer `/health`) and writes derived
  defaults + capability fingerprint to a companion gitignored `talking-head.tuned.toml`.
  Explicit user keys in `talking-head.toml` ALWAYS take precedence.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    resolve_heylook_api_key,
    select_best_tts_model,
    select_best_voice_model,
)
from talking_head.config import (
    AppConfig,
    load_config,
    tuned_config_path_for,
)

DEFAULT_IMAGE_PLAN_SIZES: list[tuple[int, int]] = [
    (384, 384),
    (512, 512),
    (640, 480),
    (768, 768),
]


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
    if gpu.free_vram_mb >= 14000:
        mt_batch = 16
    elif gpu.free_vram_mb >= 8000:
        mt_batch = 8
    else:
        mt_batch = 4
    return {
        "musetalk_batch_size": mt_batch,
        "flashhead_compile_mode": "default",
        "flashhead_use_idle_diffusion": False,
        "flashhead_fp8": False,
    }


def choose_vision_edge_from_plan(
    plan: dict[str, Any] | None,
    *,
    max_tokens_budget: int = 260,
    default_edge: int = 512,
) -> tuple[int, int | None]:
    """Pick the sharpest webcam edge from `/v1/models/{id}/image-plan` within a token budget."""
    if not isinstance(plan, dict):
        return default_edge, None
    images = plan.get("images")
    if not isinstance(images, list) or not images:
        return default_edge, None

    parsed: list[tuple[int, int]] = []
    for item in images:
        if not isinstance(item, dict):
            continue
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

    if not parsed:
        return default_edge, None

    within = [pair for pair in parsed if pair[1] <= max_tokens_budget]
    if within:
        best_edge, best_tok = max(within, key=lambda x: (x[0], -x[1]))
        return best_edge, best_tok
    smallest_edge, smallest_tok = min(parsed, key=lambda x: (x[1], x[0]))
    return smallest_edge, smallest_tok


def tune_chunker_from_tps(
    generation_tps: float | None,
    *,
    tts_ttfa_ms: float | None = None,
) -> dict[str, int]:
    """Adapt SpeechChunker clause sizes to measured LLM throughput and TTS TTFA."""
    if generation_tps is None:
        first_min, min_c, max_c = 24, 40, 160
    elif generation_tps >= 45.0:
        # Fast models (50+ tok/s) emit 32 chars in ~150 ms -> smoother prosody without micro-chops
        first_min, min_c, max_c = 32, 48, 160
    elif generation_tps >= 20.0:
        first_min, min_c, max_c = 24, 40, 160
    else:
        # Slower models flush clauses eagerly to minimize dead air
        first_min, min_c, max_c = 16, 28, 140

    if tts_ttfa_ms is not None and tts_ttfa_ms >= 450.0:
        first_min = max(14, first_min - 6)

    return {
        "first_chunk_min_chars": first_min,
        "chunk_min_chars": min_c,
        "chunk_max_chars": max_c,
    }


def derive_load_timeout_seconds(
    *,
    measured_cold_load_ms: float | None = None,
    resident_memory_mb: float | None = None,
    historical_load_ms: float | None = None,
) -> float:
    """Derive a physics-grounded cold-load timeout instead of an arbitrary hardcoded constant."""
    if measured_cold_load_ms is not None and measured_cold_load_ms > 0:
        return round(max(60.0, (measured_cold_load_ms / 1000.0) * 2.5 + 15.0), 1)
    if resident_memory_mb is not None and resident_memory_mb > 0:
        # Conservative ~1.0 GB/s cold weight load + Metal JIT cushion, bounded [60s, 360s]
        est_s = (resident_memory_mb / 1024.0) * 1.6 + 25.0
        return round(min(360.0, max(60.0, est_s)), 1)
    if historical_load_ms is not None and historical_load_ms > 0:
        return round(max(60.0, (historical_load_ms / 1000.0) * 3.0 + 30.0), 1)
    return 180.0


def derive_stream_timeout_seconds(
    *,
    warm_ttft_ms: float | None = None,
    vision_ttft_ms: float | None = None,
) -> float:
    """Derive a tight per-turn `/v1/messages` read timeout for already-resident turns."""
    candidates = [v for v in (warm_ttft_ms, vision_ttft_ms) if v is not None and v > 0]
    if not candidates:
        return 30.0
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
    """Compare a saved `[tune_meta]` block against the live RuntimeProfile."""
    if not saved_meta:
        return []
    reasons: list[str] = []

    saved_ver = str(saved_meta.get("server_version") or "")
    if saved_ver and live.server_version and saved_ver != live.server_version:
        reasons.append(f"heylook upgraded ({saved_ver} -> {live.server_version})")

    saved_model = str(saved_meta.get("selected_model") or "")
    if saved_model and live.selected_model and saved_model != live.selected_model:
        reasons.append(f"active model changed ({saved_model} -> {live.selected_model})")

    saved_audio = bool(saved_meta.get("audio_on_heylook", False))
    if live.audio_on_heylook != saved_audio:
        state = "added" if live.audio_on_heylook else "removed"
        reasons.append(f"heylook /v1/audio/* endpoints {state}")

    saved_gpu = str(saved_meta.get("gpu_name") or "")
    if saved_gpu and live.gpu.name and saved_gpu != live.gpu.name:
        reasons.append(f"GPU changed ({saved_gpu} -> {live.gpu.name})")

    saved_fp = str(saved_meta.get("fingerprint") or "")
    if saved_fp and live.fingerprint and saved_fp != live.fingerprint and not reasons:
        reasons.append("model capabilities, drafter, or reasoning depth metadata changed")

    return reasons


async def resolve_runtime_profile(
    cfg: AppConfig,
    llm: HeylookMessagesClient | None = None,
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
        profile.audio_stt_models = [m.id for m in infos if m.supports_stt]
        profile.audio_tts_models = [m.id for m in infos if m.supports_tts]
        if profile.audio_stt_models or profile.audio_tts_models:
            profile.audio_on_heylook = True
        if profile.audio_stt_models:
            profile.recommended_stt_model = profile.audio_stt_models[0]
        best_tts = select_best_tts_model(
            infos,
            resident=profile.resident_models,
            prefer_voice_cloning=bool(cfg.tts.ref_audio_path.strip()),
        )
        if best_tts is not None:
            profile.recommended_tts_model = best_tts.id
            profile.recommended_tts_sample_rate = best_tts.audio_sample_rate
            profile.recommended_tts_voices = list(best_tts.audio_voices)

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
                plan = await client.plan_image_sizes(chosen.id, DEFAULT_IMAGE_PLAN_SIZES)
                edge, tok = choose_vision_edge_from_plan(
                    plan,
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
            if stt_model and not cfg.is_explicit("stt", "model") and cfg.stt.model not in profile.audio_stt_models:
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
            if tts_model and not cfg.is_explicit("tts", "model") and cfg.tts.model not in profile.audio_tts_models:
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
    warm_ttft_ms: float | None = None
    warm_generation_tps: float | None = None
    cache_outcome: str | None = None
    cache_read_tokens: int | None = None
    speculative_draft_share: float | None = None
    vision_ttft_ms: float | None = None
    tts_ttfa_ms: float | None = None
    tts_raw_pcm: bool | None = None
    renderer_backend: str | None = None
    renderer_vram_mb: float | None = None


@dataclass
class TuneReport:
    tuned_at: str
    profile: RuntimeProfile
    metrics: EmpiricalMetrics
    tuned_sections: dict[str, dict[str, Any]]
    written_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tuned_at": self.tuned_at,
            "profile": self.profile.to_dict(),
            "metrics": asdict(self.metrics),
            "tuned_sections": self.tuned_sections,
            "written_path": self.written_path,
        }


def _make_probe_jpeg_b64(edge: int = 384) -> str:
    """Create a tiny synthetic portrait-like JPEG in memory for optional vision TTFT probing."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (edge, edge), (36, 42, 58))
    draw = ImageDraw.Draw(img)
    pad = edge // 5
    draw.ellipse((pad, pad, edge - pad, edge - pad), fill=(210, 175, 145))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _probe_tts_ttfa(
    cfg: AppConfig,
    *,
    backend_override: str | None = None,
    base_url_override: str | None = None,
    model_override: str | None = None,
) -> tuple[float | None, bool | None]:
    backend = backend_override or cfg.tts.backend
    if backend == "mock":
        return None, None
    headers: dict[str, str] = {}
    if cfg.tts.api_key:
        headers["x-api-key"] = cfg.tts.api_key
    elif backend == "heylook_audio":
        key = resolve_heylook_api_key(cfg.heylook.api_key)
        if key:
            headers["x-api-key"] = key

    base = (base_url_override or cfg.tts.base_url).rstrip("/")
    model = model_override or cfg.tts.model
    try:
        async with httpx.AsyncClient(base_url=base, headers=headers, timeout=20.0) as hc:
            t0 = time.perf_counter()
            ttfa_ms: float | None = None
            head = b""
            async with hc.stream(
                "POST",
                "/v1/audio/speech",
                json={
                    "model": model,
                    "input": "Hello there.",
                    "voice": cfg.tts.voice,
                    "response_format": "pcm",
                    "stream": True,
                },
            ) as resp:
                if resp.status_code >= 400:
                    return None, None
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if ttfa_ms is None:
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0
                    if len(head) < 16:
                        head += chunk[: 16 - len(head)]
                    if len(head) >= 16 and ttfa_ms is not None:
                        break
            is_wav = head[:4] == b"RIFF" and head[8:12] == b"WAVE"
            return (round(ttfa_ms, 1) if ttfa_ms is not None else None), (not is_wav)
    except Exception:
        return None, None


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


async def run_empirical_tune(
    cfg: AppConfig,
    *,
    model_override: str | None = None,
    probe_vision: bool = False,
    probe_tts: bool = True,
    write_path: Path | None = None,
    dry_run: bool = False,
) -> TuneReport:
    """Layer 2: Run live probes against heylook + optional TTS/renderer and emit tuned settings."""
    metrics = EmpiricalMetrics()
    client = HeylookMessagesClient(cfg.heylook) if cfg.heylook.backend != "mock" else None

    try:
        profile = await resolve_runtime_profile(cfg, llm=client, model_override=model_override)
        target_model = profile.selected_model

        if client is not None and target_model:
            # 1. Explicit warm load if cold
            was_resident = target_model in profile.resident_models
            if not was_resident:
                load_res = await client.load_model(target_model, warm=True)
                metrics.was_cold = True
                metrics.cold_load_ms = float(load_res.get("elapsed_ms") or 0.0)
                # Refresh profile now that model is resident (observed decoding/speculative/memory_mb)
                profile = await resolve_runtime_profile(cfg, llm=client, model_override=target_model)

            # 2. Query /v1/models/{id}/image-plan now that model is definitely resident
            if "vision" in profile.model_capabilities:
                plan = await client.plan_image_sizes(target_model, DEFAULT_IMAGE_PLAN_SIZES)
                edge, tok = choose_vision_edge_from_plan(
                    plan,
                    default_edge=cfg.orchestrator.vision_max_edge,
                )
                profile.recommended_vision_max_edge = edge
                profile.vision_tokens_est = tok

            # 3. Two short voice turns (Turn 1 primes persona prefix, Turn 2 measures warm cache-hit TTFT & tok/s)
            history: list[dict[str, Any]] = []
            probe_prompts = [
                "Say hello in one quick spoken sentence.",
                "Give one short spoken fun fact about Mars.",
            ]
            for idx, prompt in enumerate(probe_prompts):
                history.append({"role": "user", "content": prompt})
                t0 = time.perf_counter()
                ttft_ms: float | None = None
                text_parts: list[str] = []
                last_usage: dict[str, Any] = {}
                last_perf: dict[str, Any] = {}

                async for ev in client.stream_turn(
                    system_prompt="You are on a live voice call. Reply in 1 short spoken sentence.",
                    messages=list(history),
                    model=target_model,
                    thinking_enabled=False,
                    max_tokens=48,
                ):
                    if ev.kind == "text":
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        text_parts.append(ev.text)
                    elif ev.kind == "usage":
                        last_usage = ev.usage
                    elif ev.kind == "performance":
                        last_perf = ev.performance

                reply = "".join(text_parts).strip()
                if reply:
                    history.append({"role": "assistant", "content": reply})

                # Record Turn 2 (warm cache reuse) as primary steady-state metric
                if idx == 1 or metrics.warm_ttft_ms is None:
                    if ttft_ms is not None:
                        metrics.warm_ttft_ms = round(ttft_ms, 1)
                    tps = last_perf.get("generation_tps") or last_perf.get("tokens_per_second")
                    if isinstance(tps, (int, float)):
                        metrics.warm_generation_tps = round(float(tps), 1)
                    cache_obj = last_perf.get("cache") if isinstance(last_perf.get("cache"), dict) else {}
                    if cache_obj.get("outcome") is not None:
                        metrics.cache_outcome = str(cache_obj["outcome"])
                    cached_tok = last_usage.get("cache_read_input_tokens")
                    if cached_tok is None:
                        cached_tok = cache_obj.get("cached_tokens")
                    if isinstance(cached_tok, (int, float)):
                        metrics.cache_read_tokens = int(cached_tok)
                    spec_obj = (
                        last_perf.get("speculative")
                        if isinstance(last_perf.get("speculative"), dict)
                        else {}
                    )
                    if isinstance(spec_obj.get("draft_share"), (int, float)):
                        metrics.speculative_draft_share = round(float(spec_obj["draft_share"]), 3)

            # 4. Optional live vision turn probe
            if probe_vision and "vision" in profile.model_capabilities:
                jpeg_b64 = _make_probe_jpeg_b64(profile.recommended_vision_max_edge)
                t0 = time.perf_counter()
                async for ev in client.stream_turn(
                    system_prompt="Reply in 1 short spoken sentence.",
                    messages=[{"role": "user", "content": "What color is the circle?"}],
                    model=target_model,
                    thinking_enabled=False,
                    max_tokens=32,
                    image_b64=jpeg_b64,
                ):
                    if ev.kind == "text" and metrics.vision_ttft_ms is None:
                        metrics.vision_ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            # Historical load time fallback from /v1/performance/profile/1h if model was already warm
            hist_load_ms: float | None = None
            if metrics.cold_load_ms is None:
                perf_prof = await client.get_performance_profile("1h")
                if isinstance(perf_prof, dict):
                    for row in perf_prof.get("timing_breakdown") or []:
                        if isinstance(row, dict) and row.get("operation") == "model_load":
                            avg = row.get("avg_time_ms")
                            if isinstance(avg, (int, float)) and avg > 0:
                                hist_load_ms = float(avg)
                                break
        else:
            hist_load_ms = None

        if probe_tts:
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
                tts_model = (
                    cfg.tts.model
                    if cfg.is_explicit("tts", "model") and cfg.tts.model
                    else profile.recommended_tts_model
                )
                if tts_model not in profile.resident_models:
                    try:
                        await client.load_model(tts_model, warm=True)
                    except Exception:
                        pass
                metrics.tts_ttfa_ms, metrics.tts_raw_pcm = await _probe_tts_ttfa(
                    cfg,
                    backend_override="heylook_audio",
                    base_url_override=cfg.heylook.base_url,
                    model_override=tts_model,
                )
            else:
                metrics.tts_ttfa_ms, metrics.tts_raw_pcm = await _probe_tts_ttfa(cfg)
        metrics.renderer_backend, metrics.renderer_vram_mb = await _probe_renderer_health(cfg)
    finally:
        if client is not None:
            await client.aclose()

    # Build tuned sections (only non-secret operational parameters!)
    chunker_knobs = tune_chunker_from_tps(
        metrics.warm_generation_tps,
        tts_ttfa_ms=metrics.tts_ttfa_ms,
    )
    orch_section: dict[str, Any] = {
        **chunker_knobs,
        "vision_max_edge": profile.recommended_vision_max_edge,
    }

    heylook_section: dict[str, Any] = {
        "timeout_seconds": derive_stream_timeout_seconds(
            warm_ttft_ms=metrics.warm_ttft_ms,
            vision_ttft_ms=metrics.vision_ttft_ms,
        ),
        "load_timeout_seconds": derive_load_timeout_seconds(
            measured_cold_load_ms=metrics.cold_load_ms,
            resident_memory_mb=profile.resident_memory_mb,
            historical_load_ms=hist_load_ms,
        ),
        "preload_on_start": True,
    }
    if profile.selected_model:
        heylook_section["model"] = profile.selected_model
    if profile.recommended_reasoning_effort:
        heylook_section["reasoning_effort"] = profile.recommended_reasoning_effort
    if "thinking" in profile.model_capabilities:
        heylook_section["thinking_max_wait_seconds"] = 3.0

    tuned_sections: dict[str, dict[str, Any]] = {
        "orchestrator": orch_section,
        "heylook": heylook_section,
    }

    if profile.audio_on_heylook:
        stt_model = profile.recommended_stt_model or (
            profile.audio_stt_models[0] if profile.audio_stt_models else ""
        )
        tts_model = profile.recommended_tts_model or (
            profile.audio_tts_models[0] if profile.audio_tts_models else ""
        )
        if stt_model:
            tuned_sections["stt"] = {
                "backend": "heylook_audio",
                "base_url": cfg.heylook.base_url,
                "model": stt_model,
            }
        if tts_model:
            tts_sec: dict[str, Any] = {
                "backend": "heylook_audio",
                "base_url": cfg.heylook.base_url,
                "model": tts_model,
            }
            if profile.recommended_tts_sample_rate:
                tts_sec["sample_rate"] = profile.recommended_tts_sample_rate
            tuned_sections["tts"] = tts_sec

    if profile.recommended_renderer:
        tuned_sections["renderer"] = dict(profile.recommended_renderer)

    tuned_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta_section: dict[str, Any] = {
        "tuned_at": tuned_at,
        "fingerprint": profile.fingerprint,
        "server_version": profile.server_version,
        "metal_device": profile.metal_device,
        "selected_model": profile.selected_model,
        "audio_on_heylook": profile.audio_on_heylook,
        "gpu_name": profile.gpu.name,
        "gpu_sm": profile.gpu.sm_tag,
    }
    if metrics.warm_ttft_ms is not None:
        meta_section["warm_ttft_ms"] = metrics.warm_ttft_ms
    if metrics.warm_generation_tps is not None:
        meta_section["warm_generation_tps"] = metrics.warm_generation_tps
    if metrics.cold_load_ms is not None:
        meta_section["cold_load_ms"] = metrics.cold_load_ms
    if profile.vision_tokens_est is not None:
        meta_section["vision_tokens_est"] = profile.vision_tokens_est
    if metrics.tts_ttfa_ms is not None:
        meta_section["tts_ttfa_ms"] = metrics.tts_ttfa_ms
    tuned_sections["tune_meta"] = meta_section

    report = TuneReport(
        tuned_at=tuned_at,
        profile=profile,
        metrics=metrics,
        tuned_sections=tuned_sections,
    )

    if not dry_run:
        out_path = write_path or tuned_config_path_for(cfg.config_path)
        out_path.write_text(render_tuned_toml(report), encoding="utf-8")
        report.written_path = str(out_path)

    return report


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


def render_tuned_toml(report: TuneReport) -> str:
    """Serialize TuneReport into a clean, human-readable TOML overlay file."""
    lines = [
        "# Auto-generated by `talking-head-tune` — do not commit (gitignored).",
        "# Precedence: explicit keys in talking-head.toml ALWAYS override values here.",
        f"# Tuned at: {report.tuned_at}",
        "",
    ]
    section_order = ("tune_meta", "orchestrator", "heylook", "stt", "tts", "renderer")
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
        help="Also run one live synthetic JPEG vision turn to measure vision TTFT",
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
            probe_vision=args.probe_vision,
            probe_tts=(not args.no_probe_tts),
            write_path=out_path,
            dry_run=args.dry_run,
        )
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return

    p = report.profile
    m = report.metrics
    print(f"heylook:  v{p.server_version or '?'} ({p.metal_device or 'unknown'})")
    print(
        f"model:    {p.selected_model or '(none)'} "
        f"[caps={','.join(p.model_capabilities) or 'none'}]"
    )
    if p.speculative_drafter:
        print(f"drafter:  {p.speculative_drafter} (draft_share={m.speculative_draft_share})")
    if m.cold_load_ms is not None:
        print(f"load:     {m.cold_load_ms:.0f} ms (cold)")
    if m.warm_ttft_ms is not None:
        print(
            f"warm LLM: TTFT={m.warm_ttft_ms:.0f} ms | {m.warm_generation_tps or '?'} tok/s "
            f"| cache={m.cache_outcome or '?'} ({m.cache_read_tokens or 0} tok)"
        )
    if m.vision_ttft_ms is not None:
        print(f"vision:   TTFT={m.vision_ttft_ms:.0f} ms")
    if p.vision_tokens_est is not None:
        print(
            f"image:    vision_max_edge={p.recommended_vision_max_edge}px "
            f"(~{p.vision_tokens_est} tok via /image-plan)"
        )
    if p.gpu.available:
        print(
            f"GPU:      {p.gpu.name} ({p.gpu.sm_tag}, "
            f"{p.gpu.free_vram_mb:.0f}/{p.gpu.total_vram_mb:.0f} MiB free)"
        )
    if p.audio_on_heylook:
        print(
            f"audio:    native heylook /v1/audio/* discovered "
            f"(stt={p.audio_stt_models}, tts={p.audio_tts_models})"
        )
    for w in p.warnings:
        print(f"WARN:     {w}", file=sys.stderr)

    print("")
    if args.dry_run:
        print(render_tuned_toml(report))
    elif report.written_path:
        print(f"Wrote tuned overlay -> {report.written_path}")


if __name__ == "__main__":
    main()
