"""FastAPI + WebSocket orchestrator server (`talking-head`).

Run locally in zero-GPU demo mode (orchestrator + in-process mock renderer + X-Ray UI):
    uv run talking-head --mock

Run connected to your Mac heylookitsanllm + RTX 4090 renderer:
    uv run talking-head --config talking-head.toml
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import json
import logging
import math
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
import numpy as np
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from talking_head.audio_utils import resample_pcm16_bytes
from talking_head.auth import AuthError, RequestAuthResolver
from talking_head.background import ThrottledWarning, spawn
from talking_head.clients.heylook import (
    UNSET,
    HeylookMessagesClient,
    build_heylook_headers,
    create_llm_client,
)
from talking_head.clients.renderer_client import (
    InProcessRendererClient,
    RendererClient,
    WebSocketRendererClient,
)
from talking_head.clients.stt import create_stt_client
from talking_head.clients.tts import create_tts_client, sanitize_prosody_weights
from talking_head.config import AppConfig, StorageConfig, load_config
from talking_head.db import BlobStore, Database, Repository
from talking_head.db.cleanup import cleanup_stored_media
from talking_head.version import code_version
from talking_head.logging_setup import configure_logging, normalize_log_level, uvicorn_log_level
from talking_head.orchestrator.app_presets import (
    AppPresetRegistry,
)
from talking_head.orchestrator.decisions_audio import (
    DecisionsAudioObserver,
    load_audio_probe_catalog,
)
from talking_head.orchestrator.decisions_vision import (
    DecisionsVisionObserver,
    FailoverVisionEmbedder,
    HeylookAneEmbeddingAdapter,
    LocalCudaEmbeddingGemma2,
    VisionEmbedder,
    load_probe_catalog,
)
from talking_head.orchestrator.dreamer import MemoryDreamer
from talking_head.orchestrator.turn_manager import VOICE_ONLY_PERSONA_FIELDS, TurnManager
from talking_head.orchestrator.vision_observer import VISION_MODES
from talking_head.orchestrator.vad import (
    SileroVADOnnx,
    TurnEndpointDetector,
    calibrate_noise_floor,
    load_shared_vad_sessions,
)
from talking_head.prompts import (
    MAX_MEMORY_FACTS,
    build_banter_cue,
    build_sfx_cue,
)
from talking_head.orchestrator.call_settings import (
    LIVE_OVERRIDE_FIELDS,
    CallModes,
    CallOverrides,
    ResolvedSettings,
    resolve_call_settings,
    settings_keys,
)
from talking_head.renderer.base import create_renderer_backend
from talking_head.transport.webrtc import MediaSyncBridge, WebRTCManager
from talking_head.tuner import (
    RuntimeProfile,
    apply_runtime_profile,
    discard_tuned_overlay,
    overlay_stale_reasons,
    resolve_runtime_profile,
)
from talking_head.orchestrator.uploads import (
    _decode_data_url,
)
from talking_head.orchestrator.services import AppServices
from talking_head.orchestrator.services import access, characters, live_sessions, model_info, presets, voices
from talking_head.orchestrator.services.characters import LoadedCharacter
from talking_head.orchestrator.routes import characters as characters_routes
from talking_head.orchestrator.routes import history as history_routes
from talking_head.orchestrator.routes import system as system_routes
from talking_head.orchestrator.routes import voices as voices_routes
from talking_head.orchestrator.routes import workshop as workshop_routes

logger = logging.getLogger(__name__)

_AUDIO_ENV_PRESETS: dict[str, dict[str, Any]] = {
    "headphones": {
        "barge_in_rms_multiplier": 1.0,
        "barge_in_min_speech_ms": 100,
        "barge_in_grace_ms": 50,
        "silero_barge_in_threshold": 0.55,
        "silence_ms": 600,
        "barge_in_adaptive": True,
    },
    "speakers": {
        "barge_in_rms_multiplier": 2.4,
        "barge_in_min_speech_ms": 280,
        "barge_in_grace_ms": 750,
        "silero_barge_in_threshold": 0.85,
        "silence_ms": 650,
        "barge_in_adaptive": True,
    },
    "noisy": {
        "barge_in_rms_multiplier": 3.2,
        "barge_in_min_speech_ms": 380,
        "barge_in_grace_ms": 900,
        "silero_barge_in_threshold": 0.90,
        "silence_ms": 950,
        "barge_in_adaptive": True,
    },
    "ptt": {
        "barge_in_rms_multiplier": 99.0,
        "barge_in_min_speech_ms": 1000,
        "barge_in_grace_ms": 750,
        "silero_barge_in_threshold": 0.99,
        "silence_ms": 650,
        "barge_in_adaptive": False,
    },
}












































def _parse_opt_float(
    val: Any, *, lo: float | None = None, hi: float | None = None
) -> float | None:
    if val is None or val == "":
        return None
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric value: {val!r}")
    if lo is not None:
        num = max(lo, num)
    if hi is not None:
        num = min(hi, num)
    return round(num, 4)


def _parse_opt_int(val: Any, *, lo: int | None = None, hi: int | None = None) -> int | None:
    if val is None or val == "":
        return None
    num_f = float(val)
    if not math.isfinite(num_f):
        raise ValueError(f"Non-finite integer value: {val!r}")
    num = int(round(num_f))
    if lo is not None:
        num = max(lo, num)
    if hi is not None:
        num = min(hi, num)
    return num


def _find_web_dir() -> Path:
    here = Path(__file__).resolve()
    for candidate in (
        here.parents[3] / "web",  # editable checkout: repo/web
        Path.cwd() / "web",
    ):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Could not locate web/ directory")










def create_orchestrator_app(
    config: AppConfig,
    *,
    in_process_renderer: bool = False,
    data_dir: str | Path | None = None,
    vision_embedder: VisionEmbedder | None = None,
) -> FastAPI:
    web_dir = _find_web_dir()
    temp_data_dir: Path | None = None
    if data_dir is not None:
        resolved_data_dir = Path(data_dir)
    elif config.heylook.backend == "mock" and not config.is_explicit("storage", "data_dir"):
        temp_data_dir = Path(tempfile.mkdtemp(prefix="talking_head_mock_"))
        resolved_data_dir = temp_data_dir
    else:
        # TALKING_HEAD_DATA_DIR relocates the *default* data directory only: an explicit
        # [storage] data_dir key or a non-default value set in code still wins. The test
        # suite sets it so no test can open the real ./data database.
        env_data_dir = os.environ.get("TALKING_HEAD_DATA_DIR", "").strip()
        default_data_dir = StorageConfig.model_fields["data_dir"].default
        if (
            env_data_dir
            and config.storage.data_dir == default_data_dir
            and not config.is_explicit("storage", "data_dir")
        ):
            resolved_data_dir = Path(env_data_dir)
        else:
            resolved_data_dir = Path(config.storage.data_dir)

    # Say which database this process owns. Mock mode normally gets a throwaway one, but an
    # explicit [storage] data_dir wins, and then a "mock" run reads and writes real characters.
    if config.heylook.backend == "mock" and temp_data_dir is None and data_dir is None:
        logger.warning(
            "Mock mode is using the configured data directory %s (set by [storage] data_dir). "
            "Remove that key to get a throwaway one.",
            resolved_data_dir,
        )
    else:
        logger.info(
            "Data directory: %s%s", resolved_data_dir, " (throwaway)" if temp_data_dir else ""
        )

    db = Database(resolved_data_dir / "talking_head.db")
    blobs = BlobStore(resolved_data_dir, db)
    repo = Repository(db, blobs)
    auth_resolver = RequestAuthResolver(config.auth, repo)
    auth_resolver.validate_startup()

    llm = create_llm_client(config.heylook)

    def _shared_http_client(
        base_url: str, api_key: str, api_key_file: str, backend: str
    ) -> httpx.AsyncClient | None:
        if not isinstance(llm, HeylookMessagesClient):
            return None
        headers = build_heylook_headers(
            api_key,
            explicit_key_file=api_key_file,
            backend=backend,
            fallback_api_key=config.heylook.api_key,
            fallback_api_key_file=config.heylook.api_key_file,
        )
        return llm.shared_client_for(base_url, headers)

    clients: dict[str, Any] = {
        "stt": create_stt_client(
            config.stt,
            fallback_api_key=config.heylook.api_key,
            fallback_api_key_file=config.heylook.api_key_file,
            http_client=_shared_http_client(
                config.stt.base_url,
                config.stt.api_key,
                config.stt.api_key_file,
                config.stt.backend,
            ),
        ),
        "tts": create_tts_client(
            config.tts,
            fallback_api_key=config.heylook.api_key,
            fallback_api_key_file=config.heylook.api_key_file,
            http_client=_shared_http_client(
                config.tts.base_url,
                config.tts.api_key,
                config.tts.api_key_file,
                config.tts.backend,
            ),
        ),
    }
    webrtc = WebRTCManager()
    active_sessions: dict[str, dict[str, Any]] = {}
    runtime_state: dict[str, Any] = {
        "profile": None,
        "auto_applied": {},
        # Why the tuned overlay was ignored at startup (empty when it is in force).
        "tuned_overlay_ignored": [],
        "profile_error": None,
        "loading_model": None,
        "preload_task": None,
        "shutting_down": False,
    }
    dream_tasks: set[asyncio.Task[Any]] = set()
    shared_vad: dict[str, Any] = {"silero_session": None, "smart_turn": None}
    # Read once at startup: a bad catalog file stops the server here, not mid-call.
    probe_catalog = load_probe_catalog(config.vision.probe_catalog or None)
    audio_probe_catalog = load_audio_probe_catalog(config.vision.probe_catalog or None)
    # Pin the code version now: worked out on first use, a commit made after startup would be
    # reported as the running code.
    code_version()
    shared_vision_embedder: VisionEmbedder | None = vision_embedder
    if shared_vision_embedder is None:
        if config.vision.classifier_backend == "local_cuda":
            local_emb = LocalCudaEmbeddingGemma2(
                config.vision.embedding_model_path,
                device=config.vision.embedding_device,
                prompt_name=config.vision.embedding_prompt_name,
                dimensions=config.vision.embedding_dimensions,
                min_free_vram_mb=config.vision.classifier_min_free_vram_mb,
                enable_audio_tower=config.vision.embedding_enable_audio_tower,
            )
            if isinstance(llm, HeylookMessagesClient):
                ane_emb = HeylookAneEmbeddingAdapter(
                    llm,
                    prompt_name=config.vision.embedding_prompt_name,
                    dimensions=config.vision.embedding_dimensions,
                    preferred_vision_tokens=config.vision.embedding_vision_tokens,
                )
                shared_vision_embedder = FailoverVisionEmbedder(local_emb, ane_emb)
            else:
                shared_vision_embedder = local_emb
        elif config.vision.classifier_backend == "heylook_ane" and isinstance(
            llm, HeylookMessagesClient
        ):
            shared_vision_embedder = HeylookAneEmbeddingAdapter(
                llm,
                prompt_name=config.vision.embedding_prompt_name,
                dimensions=config.vision.embedding_dimensions,
                preferred_vision_tokens=config.vision.embedding_vision_tokens,
            )
    shared_audio_observer: DecisionsAudioObserver | None = None
    if (
        shared_vision_embedder is not None
        and config.vision.live_audio_probes_enabled
        and getattr(shared_vision_embedder, "supports_audio", False)
    ):
        shared_audio_observer = DecisionsAudioObserver(
            shared_vision_embedder,
            catalog=audio_probe_catalog,
            enabled=True,
        )
    app_presets = AppPresetRegistry(repo=repo)

    def _want_system_presets_sync() -> bool:
        return (
            config.orchestrator.sync_system_presets
            if config.orchestrator.sync_system_presets is not None
            else config.orchestrator.auto_tune_runtime
        )

    async def _ensure_system_presets_synced() -> None:
        if (
            config.heylook.backend != "mock"
            and _want_system_presets_sync()
            and isinstance(llm, HeylookMessagesClient)
        ):
            await app_presets.ensure_synced(llm, seed_missing=True, timeout_seconds=3.0)

    dreamer = MemoryDreamer(
        repo=repo,
        llm=llm,
        model_getter=lambda: config.heylook.model or None,
        is_busy_fn=lambda: any(s["manager"].is_busy for s in active_sessions.values()),
        prompt_getter=lambda: app_presets.get_prompt_and_params("memory_dream"),
        before_dream_sync=_ensure_system_presets_synced,
        default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
        embedder=shared_vision_embedder,
        semantic_dedup_enabled=config.orchestrator.memory_dedup_enabled,
        dedup_supersede_enabled=config.orchestrator.memory_dedup_supersede_enabled,
        dedup_skip_threshold=config.orchestrator.memory_dedup_skip_threshold,
        dedup_supersede_threshold=config.orchestrator.memory_dedup_supersede_threshold,
    )

    services = AppServices(
        config=config,
        repo=repo,
        blobs=blobs,
        llm=llm,
        clients=clients,
        app_presets=app_presets,
        auth_resolver=auth_resolver,
        webrtc=webrtc,
        active_sessions=active_sessions,
        runtime_state=runtime_state,
        shared_vision_embedder=shared_vision_embedder,
        resolved_data_dir=resolved_data_dir,
        in_process_renderer=in_process_renderer,
        dreamer=dreamer,
        ensure_system_presets_synced=_ensure_system_presets_synced,
    )
    services.access = access.build(services)
    services.live_sessions = live_sessions.build(services)
    services.model_info = model_info.build(services)
    services.voices = voices.build(services)
    services.characters = characters.build(services)
    services.presets = presets.build(services)
    _request_profile = services.access._request_profile
    _is_admin_profile = services.access._is_admin_profile
    _scoped_profile_id = services.access._scoped_profile_id
    _require_admin = services.access._require_admin
    _broadcast = services.live_sessions._broadcast
    _sync_live_sessions_for_character = services.live_sessions._sync_live_sessions_for_character
    _rotate_deleted_live_sessions = services.live_sessions._rotate_deleted_live_sessions
    _supports_vision_model = services.model_info._supports_vision_model
    _active_llm_model_id = services.model_info._active_llm_model_id
    _active_vision_geometry = services.model_info._active_vision_geometry
    _fallback_prompt_speakers = services.model_info._fallback_prompt_speakers
    _resolve_tts_model_for_mode = services.model_info._resolve_tts_model_for_mode
    _tts_instruct_policy = services.model_info._tts_instruct_policy
    _tts_prosody_policy = services.model_info._tts_prosody_policy
    _scope_voice_name = services.voices._scope_voice_name
    _avoid_builtin_voice_collision = services.voices._avoid_builtin_voice_collision
    _sync_persona_voice = services.voices._sync_persona_voice
    _tts_voices_for_mode = services.voices._tts_voices_for_mode
    _resolve_voice_fields = services.voices._resolve_voice_fields
    _resolve_portrait_bytes = services.characters._resolve_portrait_bytes
    _get_or_compute_mirror_description = services.characters._get_or_compute_mirror_description
    _load_character = services.characters._load_character
    _align_portrait_for_vlm = services.characters._align_portrait_for_vlm
    _normalize_prompt_for_sync = services.presets._normalize_prompt_for_sync
    _prompt_sha256 = services.presets._prompt_sha256
    _public_preset_sync = services.presets._public_preset_sync
    _inspect_linked_preset_for_character = services.presets._inspect_linked_preset_for_character
    _apply_preset_sync = services.presets._apply_preset_sync

    def _decode_ws_pcm(raw_b64: Any, *, max_bytes: int) -> bytes | None:
        if not raw_b64:
            return b""
        if not isinstance(raw_b64, str):
            return None
        if len(raw_b64) > ((max_bytes * 4) // 3) + 8:
            return None
        try:
            decoded = base64.b64decode(raw_b64, validate=True)
        except (binascii.Error, ValueError):
            return None
        if len(decoded) > max_bytes:
            return None
        return decoded

    async def _preload_model_bg(model_id: str) -> None:
        if not isinstance(llm, HeylookMessagesClient):
            return
        runtime_state["loading_model"] = model_id
        await _broadcast({"type": "model_loading", "model": model_id})
        try:
            _, loaded_now, elapsed_ms = await llm.ensure_model_loaded(
                model_id, warm=True, warm_vision=_supports_vision_model(model_id)
            )
            profile = await resolve_runtime_profile(config, llm=llm, model_override=model_id)
            applied = apply_runtime_profile(config, profile)
            runtime_state["profile"] = profile
            runtime_state["auto_applied"].update(applied)
            geom = _active_vision_geometry(model_id)
            for sess in list(active_sessions.values()):
                mgr = sess.get("manager")
                if mgr is not None and hasattr(mgr, "set_vision_geometry"):
                    mgr.set_vision_geometry(geom)
            await _broadcast(
                {
                    "type": "model_ready",
                    "model": model_id,
                    "loaded_now": loaded_now,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "vision_max_edge": config.orchestrator.vision_max_edge,
                    "vision_patch_align_px": geom.patch_align_px,
                    "vision_min_pixels": geom.min_pixels,
                    "supports_system_media": geom.supports_system_media,
                    "supports_video": geom.supports_video,
                    "reasoning_effort": config.heylook.reasoning_effort,
                }
            )
        except Exception as exc:
            runtime_state["profile_error"] = f"preload failed ({model_id}): {exc}"
            await _broadcast({"type": "error", "message": f"Model preload failed ({model_id}): {exc}"})
        finally:
            if runtime_state["loading_model"] == model_id:
                runtime_state["loading_model"] = None

    async def _preload_audio_models_bg(model_ids: list[str]) -> None:
        """Warm-load heylook STT/TTS models into the isolated non-evicting audio worker."""
        if not isinstance(llm, HeylookMessagesClient):
            return
        for mid in model_ids:
            try:
                await llm.ensure_model_loaded(mid, warm=True)
            except Exception as exc:
                await _broadcast(
                    {"type": "error", "message": f"Audio model preload failed ({mid}): {exc}"}
                )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.migrate()
        repo.seed_defaults()
        if config.storage.cleanup_on_start:
            try:
                await asyncio.to_thread(cleanup_stored_media, db, blobs.blobs_dir)
            except Exception:
                logger.exception("Stored media cleanup failed; startup continues")
        if config.vad.backend == "silero_smart_turn":
            sil_sess, st_runner = await asyncio.to_thread(load_shared_vad_sessions, config.vad)
            shared_vad["silero_session"] = sil_sess
            shared_vad["smart_turn"] = st_runner
        audio_preload_task: asyncio.Task[None] | None = None
        if config.heylook.backend != "mock" and config.orchestrator.auto_tune_runtime:
            try:
                hl_client = llm if isinstance(llm, HeylookMessagesClient) else None
                profile = await resolve_runtime_profile(config, llm=hl_client)

                # A tuned overlay describes one server build and one set of models. Once the
                # live server says otherwise, drop what the overlay supplied and let Layer 1
                # resolve from scratch. Until the server answers, the overlay stays in force.
                reverted: list[str] = []
                stale_reasons = overlay_stale_reasons(config, profile)
                if stale_reasons:
                    reverted = discard_tuned_overlay(config)
                    runtime_state["tuned_overlay_ignored"] = stale_reasons
                    logger.warning(
                        "Ignoring stale tuned overlay %s (%s): %d value(s) back to defaults "
                        "for this run [%s]. Re-run `talking-head-tune`.",
                        config.tuned_path,
                        "; ".join(stale_reasons),
                        len(reverted),
                        ", ".join(reverted) or "none differed",
                    )
                    profile = await resolve_runtime_profile(config, llm=hl_client)

                applied = apply_runtime_profile(config, profile)
                runtime_state["profile"] = profile
                runtime_state["auto_applied"] = applied
                runtime_state["profile_error"] = None

                # If native heylook /v1/audio/* settings were auto-resolved (or a stale overlay's
                # were dropped), rebuild STT/TTS clients: they bind their endpoint at construction.
                changed_keys = [*applied, *reverted]
                if any(k.startswith("stt.") for k in changed_keys):
                    await clients["stt"].aclose()
                    clients["stt"] = create_stt_client(
                        config.stt,
                        fallback_api_key=config.heylook.api_key,
                        fallback_api_key_file=config.heylook.api_key_file,
                        http_client=_shared_http_client(
                            config.stt.base_url,
                            config.stt.api_key,
                            config.stt.api_key_file,
                            config.stt.backend,
                        ),
                    )
                if any(k.startswith("tts.") for k in changed_keys):
                    await clients["tts"].aclose()
                    clients["tts"] = create_tts_client(
                        config.tts,
                        fallback_api_key=config.heylook.api_key,
                        fallback_api_key_file=config.heylook.api_key_file,
                        http_client=_shared_http_client(
                            config.tts.base_url,
                            config.tts.api_key,
                            config.tts.api_key_file,
                            config.tts.backend,
                        ),
                    )

                if config.heylook.preload_on_start and isinstance(llm, HeylookMessagesClient):
                    if (
                        profile.selected_model
                        and profile.selected_model not in profile.resident_models
                    ):
                        runtime_state["preload_task"] = asyncio.create_task(
                            _preload_model_bg(profile.selected_model)
                        )
                    # Non-evicting audio worker warm-load (heylook v2.0.311+)
                    cold_audio: list[str] = []
                    if (
                        config.stt.backend == "heylook_audio"
                        and config.stt.model
                        and config.stt.model in profile.audio_stt_models
                        and config.stt.model not in profile.resident_models
                    ):
                        cold_audio.append(config.stt.model)
                    if (
                        config.tts.backend == "heylook_audio"
                        and config.tts.model
                        and config.tts.model in profile.audio_tts_models
                        and config.tts.model not in profile.resident_models
                        and config.tts.model not in cold_audio
                    ):
                        cold_audio.append(config.tts.model)
                    if cold_audio:
                        audio_preload_task = asyncio.create_task(_preload_audio_models_bg(cold_audio))
            except Exception as exc:
                logger.warning("Runtime profile startup error: %s", exc)
                runtime_state["profile_error"] = str(exc)

        if (
            config.heylook.backend != "mock"
            and _want_system_presets_sync()
            and isinstance(llm, HeylookMessagesClient)
        ):
            try:
                await app_presets.sync_all(llm, seed_missing=True, timeout_seconds=5.0)
            except Exception as exc:
                logger.warning("System presets startup sync error: %s", exc)

        vision_warm_task: asyncio.Task[Any] | None = None
        if (
            shared_vision_embedder is not None
            and config.vision.classifier_backend != "pixel_diff"
            and hasattr(shared_vision_embedder, "warm")
        ):
            async def _warm_vision_bg() -> None:
                try:
                    await shared_vision_embedder.warm()
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    # Not fatal: the first frame warms it instead, at that frame's cost.
                    logger.warning("Background vision embedder warm failed: %s", exc)
                if shared_audio_observer is not None:
                    try:
                        await shared_audio_observer.warm()
                    except asyncio.CancelledError:
                        return
                    except Exception as exc:
                        logger.warning("Background live audio probe warm failed: %s", exc)

            vision_warm_task = spawn(_warm_vision_bg(), name="vision-embedder-warm")

        yield

        runtime_state["shutting_down"] = True
        for task in (
            runtime_state.get("preload_task"),
            audio_preload_task,
            vision_warm_task,
            *list(dream_tasks),
        ):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        await webrtc.aclose()
        if shared_vision_embedder is not None:
            try:
                await shared_vision_embedder.aclose()
            except Exception as exc:
                logger.debug("shared_vision_embedder.aclose failed: %s", exc)
        await llm.aclose()
        await clients["stt"].aclose()
        await clients["tts"].aclose()
        db.close()
        if temp_data_dir is not None and temp_data_dir.exists():
            shutil.rmtree(temp_data_dir, ignore_errors=True)

    app = FastAPI(title="talking-head", lifespan=lifespan)

    def _apply_security_headers(response: Response, path: str) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "connect-src 'self' ws: wss:; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'self'",
        )
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.middleware("http")
    async def _security_and_auth_middleware(request: Request, call_next):
        if config.auth.mode == "trusted_proxy":
            try:
                request.state.profile = auth_resolver.resolve_profile(request)
            except AuthError as exc:
                return _apply_security_headers(
                    JSONResponse({"detail": str(exc)}, status_code=401),
                    request.url.path,
                )
        response = await call_next(request)
        return _apply_security_headers(response, request.url.path)

    system_routes.register(app, services)
    history_routes.register(app, services)
    services.voice_catalog = voices_routes.register(app, services)
    workshop_routes.register(app, services)
    characters_routes.register(app, services)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
        try:
            profile = auth_resolver.resolve_profile(ws)
        except AuthError as exc:
            logger.warning("Rejected unauthenticated WebSocket session: %s", exc)
            await ws.close(code=4401)
            return

        await ws.accept()
        session_id = uuid.uuid4().hex[:12]
        send_lock = asyncio.Lock()
        disconnected = False

        async def emit(event: dict[str, Any]) -> None:
            nonlocal disconnected
            if disconnected:
                return
            async with send_lock:
                if disconnected:
                    return
                try:
                    await ws.send_text(json.dumps(event))
                except (WebSocketDisconnect, RuntimeError):
                    disconnected = True

        renderer: RendererClient
        if in_process_renderer:
            renderer = InProcessRendererClient(create_renderer_backend(config.renderer))
        else:
            renderer = WebSocketRendererClient(config.renderer.ws_url)

        if (
            isinstance(llm, HeylookMessagesClient)
            and config.tts.backend == "heylook_audio"
            and llm.get_cached_model_info(config.tts.model) is None
        ):
            try:
                await llm.list_model_info()
            except Exception:
                pass

        # The browser names the character it last had (`?character_id=`), so a reload or
        # reconnect starts as that character. Starting as the configured default and switching
        # once the client caught up showed the default's portrait at the start of every call.
        start_load: LoadedCharacter | None = None
        for start_key in (
            str(ws.query_params.get("character_id") or ""),
            config.orchestrator.default_persona,
            "teacher",
        ):
            start_load = await _load_character(start_key)
            if start_load is not None:
                break
        assert start_load is not None, "the built-in teacher persona always resolves"
        default_persona = start_load.persona

        session_state: dict[str, Any] = {
            "character_id": start_load.char_id,
            "character_version_id": start_load.version_id,
            "portrait_sha256": start_load.portrait_sha256,
            "custom_portrait_b64": None,
            "audio_env": "speakers",
            # The database session row for the current conversation. A new character or
            # "New conversation" starts a new row; `session_id` stays the connection's id.
            "db_session_id": session_id,
            "transport_mode": "ws_pts",
        }
        initial_portrait_b64 = start_load.portrait_b64
        initial_tts_model: str | None = start_load.tts_model or config.tts.model or None
        initial_tts_voice: str | None = start_load.voice
        # Counted per conversation (database session row), not per connection.
        session_completed_turns = 0
        session_recorded_turns = 0
        # Conversations stay ephemeral in RAM unless explicitly opted in.
        session_state["save_conversations"] = bool(config.storage.save_conversations)
        session_state["db_session_created"] = False
        ephemeral_records: list[dict[str, Any]] = []
        dreamed_ephemeral_ids: set[str] = set()

        def _ensure_db_session_created() -> None:
            if session_state.get("db_session_created"):
                return
            repo.create_session(
                session_id=str(session_state["db_session_id"]),
                profile_id=str(profile["id"]),
                character_id=session_state.get("character_id"),
                character_version_id=session_state.get("character_version_id"),
                audio_env_preset=str(session_state.get("audio_env") or "speakers"),
                vision_mode=manager.vision_mode,
                transport_mode=str(session_state.get("transport_mode") or "ws_pts"),
                active_llm_model=manager.model or config.heylook.model or "",
                active_tts_model=manager.tts_model or initial_tts_model or "",
                active_renderer=config.renderer.backend,
            )
            session_state["db_session_created"] = True

        def _update_db_session(**fields: Any) -> None:
            if session_state.get("db_session_created"):
                repo.update_session(str(session_state["db_session_id"]), **fields)

        def _persist_record_to_db(record: dict[str, Any]) -> None:
            # Privacy invariant: webcam images, audio, and video are never saved to disk.
            repo.record_turn(
                turn_id=record["turn_id"],
                session_id=str(session_state["db_session_id"]),
                seq_num=record["seq_num"],
                character_version_id=record.get("character_version_id")
                or session_state.get("character_version_id"),
                trigger_kind=record["trigger_kind"],
                user_text=record["user_text"],
                assistant_text=record["assistant_text"],
                thinking_text=record["thinking_text"],
                status=record["status"],
                abort_reason=record["abort_reason"],
                metrics=record["metrics"],
                vision_blob_sha256=None,
                vocal_cues=record.get("vocal_cues"),
            )

        def _flush_ephemeral_to_db() -> None:
            _ensure_db_session_created()
            if ephemeral_records:
                for rec in ephemeral_records:
                    _persist_record_to_db(rec)
                ephemeral_records.clear()

        async def _persist_turn(record: dict[str, Any]) -> None:
            nonlocal session_completed_turns, session_recorded_turns
            session_recorded_turns += 1
            if record.get("status") == "completed" and record.get("trigger_kind") in (
                "voice",
                "text",
                "ptt",
            ):
                session_completed_turns += 1
            rec = dict(record)
            rec["character_version_id"] = session_state.get("character_version_id")
            if session_state.get("save_conversations"):
                _ensure_db_session_created()
                _persist_record_to_db(rec)
            else:
                ephemeral_records.append(rec)
                if len(ephemeral_records) > 60:
                    del ephemeral_records[:-60]

        def _on_turn_metrics_late(turn_id: str, values: dict[str, float]) -> None:
            if session_state.get("db_session_created"):
                repo.update_turn_delivery(turn_id, values)

        def _memories_for_turn() -> list[str]:
            char_id = session_state.get("character_id")
            if not char_id:
                return []
            char = repo.get_character(str(char_id))
            if char is None or not char.get("memory_enabled", True):
                return []
            rows = repo.list_memories(str(char_id), profile_id=str(profile["id"]), active_only=True)
            facts = [str(r["fact_text"]) for r in rows if str(r.get("fact_text") or "").strip()]
            return facts[:MAX_MEMORY_FACTS]

        vision_observer = DecisionsVisionObserver(
            shared_vision_embedder,
            catalog=probe_catalog,
            video_burst_max_frames=config.vision.video_burst_max_frames,
            video_burst_max_tokens=config.vision.video_burst_max_tokens,
            video_burst_max_edge=config.vision.video_burst_max_edge,
        )
        init_geom = _active_vision_geometry()
        manager = TurnManager(
            llm=llm,
            stt=clients["stt"],
            tts=clients["tts"],
            renderer=renderer,
            emit=emit,
            persona=default_persona,
            thinking_enabled=config.heylook.thinking_enabled,
            thinking_budget_tokens=config.heylook.thinking_budget_tokens,
            reasoning_effort=config.heylook.reasoning_effort,
            thinking_max_wait_seconds=config.heylook.thinking_max_wait_seconds,
            vision_enabled=False,
            vision_mode="off",
            vision_observer=vision_observer,
            audio_observer=shared_audio_observer,
            chunking_enabled=config.orchestrator.chunking_enabled,
            first_chunk_min_chars=config.orchestrator.first_chunk_min_chars,
            chunk_min_chars=config.orchestrator.chunk_min_chars,
            chunk_max_chars=config.orchestrator.chunk_max_chars,
            show_inpaint_box=config.renderer.show_inpaint_box,
            model=config.heylook.model or None,
            tts_model=initial_tts_model,
            tts_voice=initial_tts_voice,
            tts_instruct_policy=_tts_instruct_policy,
            tts_prosody_policy=_tts_prosody_policy,
            max_tokens=config.heylook.max_tokens,
            temperature=config.heylook.temperature,
            top_p=config.heylook.top_p,
            top_k=config.heylook.top_k,
            min_p=config.heylook.min_p,
            presence_penalty=config.heylook.presence_penalty,
            layer_contrast=config.heylook.layer_contrast,
            max_spoken_chars=config.orchestrator.max_spoken_chars,
            dumb_mode=bool(default_persona.dumb_mode),
            dynamic_emotion_instruct=config.tts.dynamic_emotion_instruct,
            fallback_tts_model=config.tts.model or None,
            fallback_tts_voice=config.tts.voice or None,
            on_turn_finished=_persist_turn,
            on_turn_metrics_late=_on_turn_metrics_late,
            memories_provider=_memories_for_turn,
            on_before_turn_start=dreamer.abort_active,
            avatar_portrait_b64=initial_portrait_b64,
            avatar_awareness_mode=config.vision.avatar_awareness_mode,
            vision_geometry=init_geom,
            ambient_vision_max_tokens=config.vision.ambient_max_tokens,
            detail_vision_max_tokens=config.vision.detail_max_tokens,
            avatar_portrait_max_tokens=config.vision.avatar_portrait_max_tokens,
            speculative_warm_on_stt=config.vision.speculative_warm_on_stt,
            allow_video_bursts=config.vision.allow_video_bursts,
            video_burst_fps=config.vision.video_burst_fps,
            video_burst_max_frames=config.vision.video_burst_max_frames,
            video_burst_max_tokens=config.vision.video_burst_max_tokens,
            video_burst_max_edge=config.vision.video_burst_max_edge,
            max_retained_media_turns=config.vision.max_retained_media_turns,
        )
        session_vision_max_edge = config.orchestrator.vision_max_edge
        session_pause_classifier_during_speech = bool(config.vision.pause_classifier_during_speech)
        # In-call settings (orchestrator/call_settings.py): the caller's tweaks, the call-wide
        # modes, and the character on the call as loaded, before any tweak. Every change
        # re-resolves from that base, so no setting depends on the order of earlier changes.
        call_overrides = CallOverrides()
        call_modes = CallModes()
        session_state["base_load"] = start_load

        def _resolve_settings(load: LoadedCharacter, *, with_overrides: bool) -> ResolvedSettings:
            return resolve_call_settings(
                persona=load.persona,
                tts_model=load.tts_model,
                voice=load.voice,
                overrides=call_overrides if with_overrides else None,
                modes=call_modes,
                prosody_policy=_tts_prosody_policy,
                strict_caps=isinstance(llm, HeylookMessagesClient),
                default_tts_model=config.tts.model or None,
                default_temperature=config.heylook.temperature,
                default_dynamic_emotion=bool(config.tts.dynamic_emotion_instruct),
            )

        def _apply_resolved(
            res: ResolvedSettings,
            *,
            explicit_keys: Iterable[str] = (),
            persona: Literal["always", "if_changed"] = "always",
        ) -> bool:
            """Hand resolved settings to the TurnManager; True when the persona changed.

            `explicit_keys` are settings the current message already set on the manager, which
            the resolved values must not overwrite before they are recorded as overrides.
            """
            keys = set(explicit_keys)
            manager.tts_model = res.tts_model
            manager.tts_voice = res.voice
            persona_changed = res.persona != manager.persona
            if persona == "always" or persona_changed:
                manager.set_persona(res.persona)
            if "dumb_mode" not in keys:
                manager.dumb_mode = res.dumb_mode
            if "tts_prosody" not in keys:
                manager.tts_prosody = dict(res.tts_prosody)
            if "temperature" not in keys:
                manager.temperature = res.temperature
                manager.temperature_from_caller = res.temperature_from_caller
            if "dynamic_emotion_instruct" not in keys:
                manager.dynamic_emotion_instruct = res.dynamic_emotion_instruct
            return persona_changed

        def _prompt_inputs() -> tuple[Any, ...]:
            return (
                manager.persona.model_dump(exclude=set(VOICE_ONLY_PERSONA_FIELDS)),
                manager.dumb_mode,
                manager.supports_dynamic_emotion(),
                bool(manager.vision_enabled and manager.vision_mode != "off"),
                manager.avatar_awareness_mode,
                session_state.get("portrait_sha256"),
                manager.thinking_enabled,
                manager.thinking_budget_tokens,
                manager.reasoning_effort,
                manager.model,
            )

        _apply_resolved(_resolve_settings(start_load, with_overrides=True), persona="if_changed")

        def _session_config_fields() -> dict[str, Any]:
            prof_now: RuntimeProfile | None = runtime_state.get("profile")
            return {
                "profile": profile,
                "persona": manager.persona.model_dump(),
                "character_id": session_state.get("character_id"),
                "character_version_id": session_state.get("character_version_id"),
                "audio_env": session_state.get("audio_env", "speakers"),
                "save_conversations": bool(session_state.get("save_conversations")),
                "dumb_mode": manager.dumb_mode,
                "model": manager.model or (prof_now.selected_model if prof_now else ""),
                "tts_model": manager.tts_model or config.tts.model,
                "tts_voice": manager.effective_voice(),
                "tts_instruct": manager.persona.tts_instruct,
                "tts_prosody": dict(manager.tts_prosody),
                "dynamic_emotion_instruct": manager.dynamic_emotion_instruct,
                "thinking_enabled": manager.thinking_enabled,
                "thinking_budget_tokens": manager.thinking_budget_tokens,
                "reasoning_effort": manager.reasoning_effort,
                "thinking_max_wait_seconds": manager.thinking_max_wait_seconds,
                "max_tokens": None if manager.max_tokens is UNSET else manager.max_tokens,
                "temperature": None if manager.temperature is UNSET else manager.temperature,
                "top_p": None if manager.top_p is UNSET else manager.top_p,
                "top_k": None if manager.top_k is UNSET else manager.top_k,
                "min_p": None if manager.min_p is UNSET else manager.min_p,
                "presence_penalty": (
                    None if manager.presence_penalty is UNSET else manager.presence_penalty
                ),
                "layer_contrast": (
                    None if manager.layer_contrast is UNSET else manager.layer_contrast
                ),
                "vision_enabled": manager.vision_enabled,
                "vision_mode": manager.vision_mode,
                "vision_max_edge": session_vision_max_edge,
                "vision_patch_align_px": manager.vision_geometry.patch_align_px,
                "vision_min_pixels": manager.vision_geometry.min_pixels,
                "vision_ambient_max_tokens": manager.ambient_vision_max_tokens,
                "vision_detail_max_tokens": manager.detail_vision_max_tokens,
                "supports_system_media": manager.vision_geometry.supports_system_media,
                "supports_video": manager.vision_geometry.supports_video,
                "classifier_backend": vision_observer.active_backend,
                "classifier_poll_ms": config.vision.classifier_poll_ms,
                "classifier_max_edge": config.vision.classifier_max_edge,
                "pause_classifier_during_speech": session_pause_classifier_during_speech,
                "avatar_awareness_mode": manager.avatar_awareness_mode,
                "chunking_enabled": manager.chunking_enabled,
                "first_chunk_min_chars": manager.first_chunk_min_chars,
                "chunk_min_chars": manager.chunk_min_chars,
                "chunk_max_chars": manager.chunk_max_chars,
                "show_inpaint_box": manager.show_inpaint_box,
            }

        async def _emit_config_updated() -> None:
            await emit({"type": "config_updated", **_session_config_fields()})

        async def _show_portrait(
            persona_id: str, portrait_b64: str | None, portrait_sha: str | None
        ) -> None:
            await renderer.configure(persona_id=persona_id, portrait_b64=portrait_b64)
            manager.set_avatar_portrait(portrait_b64)
            session_state["portrait_sha256"] = portrait_sha

        def _set_character_state(
            load: LoadedCharacter,
            *,
            keep_overrides: bool = False,
            explicit_keys: Iterable[str] = (),
            temporary: bool = False,
        ) -> None:
            """Synchronous half of `_apply_character`: everything except the portrait.

            `temporary` (banter) leaves the database row alone and does not make `load` the
            base that later setting changes re-resolve from.
            """
            _apply_resolved(
                _resolve_settings(load, with_overrides=keep_overrides),
                explicit_keys=explicit_keys,
            )
            if not temporary:
                session_state["base_load"] = load
            session_state["character_id"] = load.char_id
            session_state["character_version_id"] = load.version_id
            if not temporary:
                _update_db_session(
                    character_id=load.char_id,
                    character_version_id=load.version_id,
                    active_tts_model=manager.tts_model or "",
                )

        async def _apply_character(
            load: LoadedCharacter,
            *,
            keep_overrides: bool = False,
            explicit_keys: Iterable[str] = (),
            portrait: Literal["always", "if_changed"] = "always",
            temporary: bool = False,
        ) -> None:
            """Put a loaded character on this call: voice, persona, live controls and portrait.

            `keep_overrides` re-applies the caller's session tweaks (a Workshop save of the
            character already on the call). `explicit_keys` are settings the same message set
            explicitly, which the character's saved values must not overwrite. `temporary`
            (banter) leaves the database row and the prompt prewarm alone.
            """
            prompt_before = _prompt_inputs()
            _set_character_state(
                load,
                keep_overrides=keep_overrides,
                explicit_keys=explicit_keys,
                temporary=temporary,
            )
            if portrait == "always" or (
                not session_state.get("custom_portrait_b64")
                and load.portrait_sha256 != session_state.get("portrait_sha256")
            ):
                await _show_portrait(manager.persona.id, load.portrait_b64, load.portrait_sha256)
            if not temporary and (not manager.history or _prompt_inputs() != prompt_before):
                manager.schedule_system_prewarm()

        def _peek_ephemeral_turns(char_id: str) -> list[dict[str, Any]]:
            if str(session_state.get("character_id") or "") != char_id:
                return []
            picked: list[dict[str, Any]] = []
            for rec in ephemeral_records:
                tid = str(rec.get("turn_id") or "")
                if tid in dreamed_ephemeral_ids:
                    continue
                if (
                    rec.get("status") == "completed"
                    and rec.get("trigger_kind") in ("voice", "text", "ptt")
                    and str(rec.get("user_text") or "").strip()
                ):
                    picked.append(
                        {
                            "id": tid,
                            "session_id": str(session_state["db_session_id"]),
                            "user_text": str(rec.get("user_text") or ""),
                            "assistant_text": str(rec.get("assistant_text") or ""),
                        }
                    )
            return picked

        def _mark_ephemeral_turns_dreamed(turn_ids: list[str]) -> None:
            dreamed_ephemeral_ids.update(str(t) for t in turn_ids if t)

        def _dream_on_conversation_end(
            *, turns_override: list[dict[str, Any]] | None = None
        ) -> None:
            """Extract memories for the character of the conversation that just ended."""
            if (
                runtime_state.get("shutting_down")
                or not config.orchestrator.auto_dream_on_close
                or session_completed_turns <= 0
                or not session_state.get("character_id")
                or config.heylook.backend == "mock"
            ):
                return
            if turns_override is not None and not turns_override:
                return
            dream_char_id = str(session_state["character_id"])
            dream_pid = str(profile["id"])

            async def _bg_dream() -> None:
                try:
                    await dreamer.dream(
                        dream_char_id,
                        profile_id=dream_pid,
                        job_type="session_close",
                        skip_if_busy=True,
                        turns_override=turns_override,
                    )
                except Exception:
                    logger.exception(
                        "Memory pass at conversation end failed char=%s", dream_char_id
                    )

            t = spawn(_bg_dream(), name=f"memory-pass-{dream_char_id}")
            dream_tasks.add(t)
            t.add_done_callback(dream_tasks.discard)

        def _end_conversation(*, skip_dream: bool = False) -> None:
            ram_turns: list[dict[str, Any]] | None = None
            was_saved = bool(session_state.get("db_session_created"))
            if not was_saved and session_state.get("character_id"):
                ram_turns = _peek_ephemeral_turns(str(session_state["character_id"]))
            ephemeral_records.clear()
            dreamed_ephemeral_ids.clear()
            if was_saved:
                repo.end_session(str(session_state["db_session_id"]))
                session_state["db_session_created"] = False
            if not skip_dream:
                if was_saved:
                    _dream_on_conversation_end()
                elif ram_turns:
                    _dream_on_conversation_end(turns_override=ram_turns)

        def _begin_conversation() -> None:
            nonlocal session_completed_turns, session_recorded_turns
            new_id = uuid.uuid4().hex[:12]
            session_state["db_session_id"] = new_id
            session_state["db_session_created"] = False
            ephemeral_records.clear()
            dreamed_ephemeral_ids.clear()
            session_completed_turns = 0
            session_recorded_turns = 0
            # Turn numbers count within one conversation row (B8). Only here, where a new row
            # exists, so a reused row can never see a number twice (UNIQUE(session_id, seq_num)).
            manager.restart_turn_numbering()
            if session_state.get("save_conversations"):
                _ensure_db_session_created()

        async def _rotate_if_deleted(deleted_ids: set[str]) -> None:
            if disconnected or str(session_state.get("db_session_id") or "") not in deleted_ids:
                return
            await _cancel_banter()
            await manager.abort_active_turn(reason="conversation_deleted")
            manager.clear_history()
            session_state["db_session_created"] = False
            ephemeral_records.clear()
            dreamed_ephemeral_ids.clear()
            _begin_conversation()
            await emit({"type": "history_cleared", "reason": "conversation_deleted"})

        async def _start_new_conversation(
            reason: str,
            *,
            next_character: LoadedCharacter | None = None,
            explicit_keys: Iterable[str] = (),
        ) -> None:
            """End the current conversation and start a fresh one, optionally as another character.

            The old conversation's database row is closed and its character gets its memory
            pass, as at the end of a call; the LLM history is cleared so nothing carries over.
            The connection (`session_id`, WebRTC) is untouched.
            """
            await manager.abort_active_turn(reason=reason)
            manager.clear_history()
            if session_recorded_turns > 0:
                _end_conversation()
                _begin_conversation()
            if next_character is not None:
                await _apply_character(next_character, explicit_keys=explicit_keys)
            await emit({"type": "history_cleared", "reason": reason})

        async def _apply_character_refresh(char_id: str) -> bool:
            """Re-apply the character on the call after a Workshop save, keeping the conversation."""
            if disconnected or session_state.get("character_id") != char_id:
                return False
            if banter_task is not None and not banter_task.done():
                return False
            load = await _load_character(char_id, model_id=manager.model)
            if load is None:
                return False
            await _apply_character(load, keep_overrides=True, portrait="if_changed")
            await _emit_config_updated()
            return True

        vad_cfg = config.vad.model_copy(deep=True)
        sil_sess = shared_vad.get("silero_session")
        sil_runner = SileroVADOnnx(sil_sess, sample_rate=16000) if sil_sess is not None else None
        st_runner = shared_vad.get("smart_turn")
        vad = TurnEndpointDetector(vad_cfg, silero_runner=sil_runner, smart_turn_runner=st_runner)
        bridge = MediaSyncBridge(
            target_fps=config.renderer.target_fps,
            default_sample_rate=config.tts.sample_rate,
        )
        ptt_active = False
        ptt_buf = bytearray()
        max_ptt_bytes = 16000 * 2 * 60
        cal_active = False
        cal_target_bytes = 48000
        cal_buf = bytearray()
        banter_task: asyncio.Task[None] | None = None
        reflex_revert_task: asyncio.Task[None] | None = None
        vision_inbox: dict[str, Any] = {"b64": None}
        vision_wakeup = asyncio.Event()
        vision_worker_task: asyncio.Task[None] | None = None

        def _cancel_reflex_revert() -> None:
            nonlocal reflex_revert_task
            if reflex_revert_task is not None and not reflex_revert_task.done():
                reflex_revert_task.cancel()
            reflex_revert_task = None

        vision_frame_failed = ThrottledWarning(logger, "Background vision classification failed")
        vision_step_failed = ThrottledWarning(logger, "Acting on a vision observation failed")

        async def _vision_worker() -> None:
            """1-slot latest-frame-wins background worker so Tier-1 never blocks WS audio/abort."""
            while not disconnected:
                await vision_wakeup.wait()
                vision_wakeup.clear()
                b64_next = vision_inbox["b64"]
                vision_inbox["b64"] = None
                if not b64_next or disconnected:
                    continue
                if not manager.vision_enabled or manager.vision_mode == "off":
                    continue
                if session_pause_classifier_during_speech and manager.is_audio_playing(grace_ms=0):
                    continue
                try:
                    obs = await vision_observer.process_frame(
                        b64_next,
                        mode=manager.vision_mode,
                        allow_video=bool(
                            manager.allow_video_bursts
                            and manager.vision_geometry.supports_video
                        ),
                        push_to_ring=False,
                    )
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    vision_frame_failed(exc)
                    continue
                if disconnected:
                    return
                # A failure acting on one observation (emit, pose swap, proactive turn) skips
                # that frame; it used to end the worker until the next frame restarted it.
                try:
                    await _act_on_vision(obs)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    vision_step_failed(exc)

        async def _act_on_vision(obs: Any) -> None:
            nonlocal reflex_revert_task
            vad.set_pause_scale(obs.vad_pause_scale)
            if obs.snapshot:
                await emit({"type": "vision_cues", **obs.snapshot})
            if (
                obs.reflex_pose_hint
                and not manager.is_busy
                and not manager.is_speaking_playback()
                and (banter_task is None or banter_task.done())
                and session_state.get("character_id")
                and not session_state.get("custom_portrait_b64")
            ):
                cur_char = repo.get_character(str(session_state["character_id"]))
                poses = (cur_char or {}).get("poses") or []
                match_pose = next(
                    (
                        p
                        for p in poses
                        if str(p.get("pose_key") or "").lower()
                        == obs.reflex_pose_hint.lower()
                        and str(p.get("pose_key") or "").lower()
                        not in ("default", "full_frame")
                    ),
                    None,
                )
                if match_pose and match_pose.get("blob_sha256"):
                    pose_bytes = blobs.read_bytes(str(match_pose["blob_sha256"]))
                    if pose_bytes is not None:
                        _cancel_reflex_revert()
                        expected_char_id = session_state.get("character_id")
                        default_p_sha = session_state.get("portrait_sha256")
                        await renderer.configure(
                            persona_id=manager.persona.id,
                            portrait_b64=base64.b64encode(pose_bytes).decode("ascii"),
                        )

                        async def _revert_reflex_pose(
                            char_id_snap: Any = expected_char_id,
                            sha_snap: Any = default_p_sha,
                        ) -> None:
                            try:
                                await asyncio.sleep(2.5)
                                if (
                                    disconnected
                                    or session_state.get("character_id") != char_id_snap
                                    or session_state.get("custom_portrait_b64")
                                ):
                                    return
                                def_b64 = None
                                if sha_snap:
                                    raw_def = blobs.read_bytes(str(sha_snap))
                                    if raw_def is not None:
                                        def_b64 = base64.b64encode(raw_def).decode("ascii")
                                await renderer.configure(
                                    persona_id=manager.persona.id,
                                    portrait_b64=def_b64,
                                )
                            except asyncio.CancelledError:
                                return
                            except Exception as exc:
                                # The reflex pose would stay up until the next pose change.
                                logger.warning("Reflex pose revert failed: %s", exc)

                        reflex_revert_task = spawn(
                            _revert_reflex_pose(), name="reflex-pose-revert"
                        )
            if (
                obs.should_trigger_proactive
                and not manager.is_busy
                and not manager.is_speaking_playback()
                and (banter_task is None or banter_task.done())
            ):
                await manager.start_proactive_vision_turn(
                    reason=obs.proactive_reason,
                    cues=obs.proactive_cues,
                    escalate_media=obs.escalate_media,
                )

        async def _cancel_banter() -> None:
            nonlocal banter_task
            if banter_task is not None and not banter_task.done():
                banter_task.cancel()
                try:
                    await banter_task
                except asyncio.CancelledError:
                    pass
            banter_task = None

        async def process_mic_pcm16(pcm: bytes) -> None:
            nonlocal cal_active, ptt_active
            if cal_active:
                cal_buf.extend(pcm)
                if pcm:
                    samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32) / 32768.0
                    if len(samples):
                        await emit({"type": "vad_rms", "rms": round(float(np.sqrt(np.mean(samples * samples))), 5), "speaking": False})
                if len(cal_buf) >= cal_target_bytes:
                    cal_active = False
                    raw_cal = bytes(cal_buf)
                    cal_buf.clear()
                    cal = calibrate_noise_floor(raw_cal, sample_rate=16000)
                    vad_cfg.rms_threshold = cal["rms_threshold"]
                    vad_cfg.barge_in_rms_multiplier = cal["barge_in_rms_multiplier"]
                    vad_cfg.silero_barge_in_threshold = cal["silero_barge_in_threshold"]
                    # A freshly measured room starts without the old room's speaker leak.
                    vad.forget_echo_level()
                    await emit({"type": "room_calibrated", **cal})
                return
            if ptt_active:
                if len(ptt_buf) < max_ptt_bytes:
                    ptt_buf.extend(pcm[: max(0, max_ptt_bytes - len(ptt_buf))])
                if pcm:
                    samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32) / 32768.0
                    if len(samples):
                        await emit({"type": "vad_rms", "rms": round(float(np.sqrt(np.mean(samples * samples))), 5), "speaking": True})
                return
            if session_state.get("audio_env") == "ptt":
                return

            # Stricter thresholds apply only while avatar audio is actually audible. While a
            # reply is still being transcribed or generated there is no echo to guard against,
            # and a caller who keeps talking must be heard at normal sensitivity.
            audible = manager.is_audio_playing(grace_ms=vad_cfg.barge_in_grace_ms)
            for vad_ev in vad.push_pcm16(pcm, speaking_playback=audible):
                if vad_ev.kind == "rms":
                    await emit({"type": "vad_rms", "rms": vad_ev.rms, "speaking": vad.is_speaking})
                elif vad_ev.kind == "soft_duck":
                    bridge.set_duck_gain(0.22)
                    await emit({"type": "soft_duck", "gain": 0.22, "rms": vad_ev.rms})
                elif vad_ev.kind == "soft_duck_release":
                    bridge.set_duck_gain(1.0)
                    await emit({"type": "soft_duck_release", "rms": vad_ev.rms})
                elif vad_ev.kind == "speech_start":
                    bridge.set_duck_gain(1.0)
                    await emit({"type": "vad_speech_start", "rms": vad_ev.rms})
                    if manager.is_audio_playing(grace_ms=0):
                        # Speech over audible playback has already cleared the sustained
                        # barge-in gate: stop talking now.
                        await _cancel_banter()
                        await manager.abort_active_turn(reason="vad_barge_in")
                elif vad_ev.kind == "speech_confirmed":
                    # Speech that starts while a reply is still being prepared interrupts it
                    # only once it has lasted long enough to be speech. A cough or a click in
                    # the thinking gap no longer throws the pending reply away.
                    await _cancel_banter()
                    if manager.is_busy or manager.is_audio_playing(grace_ms=0):
                        await manager.abort_active_turn(reason="vad_barge_in")
                elif vad_ev.kind == "speech_discarded":
                    await emit({"type": "vad_speech_discarded", "duration_ms": vad_ev.duration_ms})
                elif vad_ev.kind == "turn_incomplete":
                    await emit(
                        {
                            "type": "vad_turn_incomplete",
                            "duration_ms": vad_ev.duration_ms,
                            "smart_turn_prob": vad_ev.smart_turn_prob,
                        }
                    )
                elif vad_ev.kind == "utterance_ready":
                    await _cancel_banter()
                    await emit(
                        {
                            "type": "vad_utterance_ready",
                            "duration_ms": vad_ev.duration_ms,
                            "smart_turn_prob": vad_ev.smart_turn_prob,
                        }
                    )
                    await manager.start_audio_turn(
                        vad_ev.pcm16,
                        sample_rate=16000,
                        vad_endpoint_ms=vad_ev.trailing_silence_ms,
                    )

        active_sessions[session_id] = {
            "profile_id": str(profile["id"]),
            "manager": manager,
            "bridge": bridge,
            "on_mic_pcm16": process_mic_pcm16,
            "emit": emit,
            "emit_config": _emit_config_updated,
            "apply_character_refresh": _apply_character_refresh,
            "rotate_if_deleted": _rotate_if_deleted,
            "peek_ephemeral_turns": _peek_ephemeral_turns,
            "mark_ephemeral_turns_dreamed": _mark_ephemeral_turns_dreamed,
            "session_state": session_state,
        }

        try:
            await renderer.connect(
                manager.on_renderer_frame,
                on_idle_clip=manager.on_renderer_idle_clip,
            )
        except Exception as exc:
            active_sessions.pop(session_id, None)
            await emit({"type": "error", "message": f"Renderer connection failed: {exc}"})
            await ws.close()
            return

        # Only persist a session row when the user has opted into saving conversations.
        if session_state.get("save_conversations"):
            _ensure_db_session_created()

        prof: RuntimeProfile | None = runtime_state.get("profile")
        await emit(
            {
                "type": "session_ready",
                "session_id": session_id,
                "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
                "webrtc_video_encoder": webrtc.video_encoder_name,
                **_session_config_fields(),
                "loading_model": runtime_state.get("loading_model"),
                "drift_reasons": prof.drift_reasons if prof is not None else [],
                "backends": {
                    "llm": config.heylook.backend,
                    "stt": config.stt.backend,
                    "tts": config.tts.backend,
                    "vad": config.vad.backend,
                    "renderer": config.renderer.backend,
                },
            }
        )
        try:
            # Inside the try: a renderer that fails here must still get the cleanup below,
            # or the session is never closed and its renderer connection is left open.
            try:
                await renderer.configure(
                    persona_id=manager.persona.id,
                    portrait_b64=initial_portrait_b64,
                    show_inpaint_box=manager.show_inpaint_box,
                )
                manager.schedule_system_prewarm()
            except Exception as exc:
                await emit({"type": "error", "message": f"Renderer setup failed: {exc}"})
                await ws.close()
                return
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type")

                if mtype == "text_turn":
                    text = (msg.get("text") or "").strip()
                    if text:
                        await _cancel_banter()
                        await manager.start_text_turn(text)

                elif mtype == "banter_turn":
                    partner_id = str(msg.get("partner_character_id") or "").strip()
                    topic = str(msg.get("topic") or "").strip()
                    rounds = max(1, min(4, int(msg.get("rounds") or 2)))
                    partner_char = repo.get_character(partner_id) if partner_id else None
                    partner_persona = repo.to_persona(partner_char["id"]) if partner_char else None
                    host_id = session_state.get("character_id") or manager.persona.id
                    if partner_char is None or partner_persona is None:
                        await emit({"type": "error", "message": f"Banter partner not found: {partner_id}"})
                        continue
                    if partner_char["id"] == host_id or partner_char["slug"] == manager.persona.id:
                        await emit({"type": "error", "message": "Pick a different co-host character for banter"})
                        continue

                    await _cancel_banter()
                    partner_load = await _load_character(partner_char["id"], model_id=manager.model)
                    if partner_load is None:
                        await emit({"type": "error", "message": f"Banter partner not found: {partner_id}"})
                        continue
                    host_ver_id = session_state.get("character_version_id")
                    host_portrait_sha = session_state.get("portrait_sha256")
                    host_custom_portrait_b64 = session_state.get("custom_portrait_b64")
                    host_portrait_b64: str | None = host_custom_portrait_b64
                    if host_portrait_b64 is None and host_portrait_sha:
                        raw_hp = blobs.read_bytes(str(host_portrait_sha))
                        if raw_hp is not None:
                            host_portrait_b64 = base64.b64encode(raw_hp).decode("ascii")
                    # The host as saved, with the portrait it shows now. Its rounds and the
                    # restore afterwards re-apply the caller's tweaks on top, like any reload.
                    host_base: LoadedCharacter = session_state["base_load"]
                    host_snapshot = host_base.model_copy(
                        update={"portrait_sha256": host_portrait_sha, "portrait_b64": host_portrait_b64}
                    )
                    host_persona = host_snapshot.persona
                    partner_persona = partner_load.persona

                    async def _activate_banter_speaker(
                        load: LoadedCharacter,
                        role_label: str,
                        round_idx: int,
                    ) -> None:
                        # The host keeps the caller's session tweaks; the guest uses its own.
                        await _apply_character(
                            load, keep_overrides=role_label == "host", temporary=True
                        )
                        await emit(
                            {
                                "type": "banter_speaker",
                                "character_id": load.char_id,
                                "slug": load.persona.id,
                                "name": load.persona.name,
                                "role": role_label,
                                "round": round_idx + 1,
                                "rounds": rounds,
                            }
                        )

                    async def _wait_for_playback_drain(
                        mgr: TurnManager, *, max_wait_s: float = 15.0
                    ) -> None:
                        deadline = time.monotonic() + max_wait_s
                        while (
                            not disconnected
                            and mgr.is_speaking_playback(grace_ms=100)
                            and time.monotonic() < deadline
                        ):
                            await asyncio.sleep(0.05)

                    async def _run_banter_relay() -> None:
                        banter_cancelled = False
                        try:
                            for idx in range(rounds):
                                if idx % 2 == 0:
                                    await _activate_banter_speaker(partner_load, "partner", idx)
                                    prev = manager.last_assistant_reply.strip()
                                    cue = build_banter_cue(
                                        other_name=host_persona.name,
                                        previous_line="" if (idx == 0 and topic) else prev,
                                        topic=topic if idx == 0 else "",
                                    )
                                    await manager.start_banter_turn(
                                        cue,
                                        assistant_history_prefix=f"[{partner_persona.name}] ",
                                    )
                                else:
                                    await _activate_banter_speaker(host_snapshot, "host", idx)
                                    prev = manager.last_assistant_reply.strip()
                                    cue = build_banter_cue(
                                        other_name=partner_persona.name, previous_line=prev
                                    )
                                    await manager.start_banter_turn(
                                        cue,
                                        assistant_history_prefix=f"[{host_persona.name}] ",
                                    )
                                turn_metrics = await manager.wait_active_turn()
                                if turn_metrics is not None and turn_metrics.aborted:
                                    banter_cancelled = True
                                    break
                                await _wait_for_playback_drain(manager)
                        except asyncio.CancelledError:
                            banter_cancelled = True
                            await manager.abort_active_turn(reason="banter_cancelled")
                            raise
                        except Exception as exc:
                            # Nobody awaits this task: say so in the log and in the call,
                            # then fall through to restore the host.
                            banter_cancelled = True
                            logger.exception("Banter stopped by an error")
                            if not disconnected:
                                await emit({"type": "error", "message": f"Banter stopped: {exc}"})
                        finally:
                            # Restore in-memory host state synchronously first so a DB/TTS error
                            # never leaves the session stuck on the banter guest character.
                            session_state["custom_portrait_b64"] = host_custom_portrait_b64
                            _set_character_state(host_snapshot, keep_overrides=True, temporary=True)
                            restored: LoadedCharacter = host_snapshot

                            if not disconnected and not banter_cancelled:
                                try:
                                    await _wait_for_playback_drain(manager, max_wait_s=5.0)
                                except Exception as exc:
                                    logger.debug("Banter playback drain error: %s", exc)

                            if host_id:
                                try:
                                    refreshed_host = repo.get_character(str(host_id))
                                    if (
                                        refreshed_host is not None
                                        and refreshed_host["active_version_id"] != host_ver_id
                                    ):
                                        # The host was saved in the Workshop during the banter.
                                        fresh = await _load_character(str(host_id), model_id=manager.model)
                                        if fresh is not None:
                                            _set_character_state(fresh, keep_overrides=True)
                                            restored = fresh
                                except Exception as exc:
                                    logger.warning(
                                        "Failed to refresh edited host after banter char=%s: %s",
                                        host_id,
                                        exc,
                                    )

                            if not disconnected:
                                try:
                                    if host_custom_portrait_b64:
                                        await _show_portrait(
                                            manager.persona.id, host_custom_portrait_b64, host_portrait_sha
                                        )
                                    else:
                                        await _show_portrait(
                                            manager.persona.id, restored.portrait_b64, restored.portrait_sha256
                                        )
                                except Exception as exc:
                                    logger.warning(
                                        "Failed to restore host renderer pose after banter: %s",
                                        exc,
                                    )
                                await emit(
                                    {
                                        "type": "banter_complete",
                                        "restored_character_id": host_id,
                                        "restored_persona": manager.persona.id,
                                    }
                                )
                                await _emit_config_updated()

                    banter_task = spawn(_run_banter_relay(), name="banter-relay")

                elif mtype == "soundboard_sfx":
                    clean_sfx = str(msg.get("sfx") or "").strip().lower()[:32]
                    if clean_sfx:
                        await emit({"type": "soundboard_played", "sfx": clean_sfx})
                        if bool(msg.get("react")) and not manager.is_busy:
                            await manager.start_text_turn(
                                build_sfx_cue(clean_sfx)
                            )

                elif mtype == "audio_pcm":
                    pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=256 * 1024)
                    if pcm is None:
                        await emit({"type": "error", "message": "Invalid or oversized audio_pcm frame"})
                        continue
                    await process_mic_pcm16(pcm)

                elif mtype == "ptt_audio":
                    pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=max_ptt_bytes)
                    if pcm is None:
                        await emit({"type": "error", "message": "Invalid or oversized ptt_audio payload"})
                        continue
                    sr = int(msg.get("sample_rate") or 16000)
                    if pcm:
                        if sr != 16000:
                            pcm = resample_pcm16_bytes(pcm, sr, 16000)
                            sr = 16000
                        await manager.start_audio_turn(pcm, sample_rate=sr, trigger_kind="ptt")

                elif mtype == "ptt_start":
                    await _cancel_banter()
                    cal_active = False
                    cal_buf.clear()
                    ptt_active = True
                    ptt_buf.clear()
                    vad.reset()
                    if manager.is_busy or manager.is_speaking_playback(grace_ms=0):
                        await manager.abort_active_turn(reason="ptt_barge_in")

                elif mtype == "ptt_end":
                    ptt_active = False
                    pcm = bytes(ptt_buf)
                    ptt_buf.clear()
                    if len(pcm) >= 3200:
                        await manager.start_audio_turn(pcm, sample_rate=16000, trigger_kind="ptt")

                elif mtype == "start_calibrate_room":
                    dur_ms = max(400, min(5000, int(msg.get("duration_ms") or 1500)))
                    cal_target_bytes = int(16000 * 2 * (dur_ms / 1000.0))
                    cal_buf.clear()
                    cal_active = True
                    await emit({"type": "calibration_started", "duration_ms": dur_ms})

                elif mtype == "cancel_calibrate_room":
                    cal_active = False
                    cal_buf.clear()

                elif mtype == "calibrate_room":
                    pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=512 * 1024)
                    if pcm is None:
                        await emit({"type": "error", "message": "Invalid or oversized calibrate_room payload"})
                        continue
                    sr = int(msg.get("sample_rate") or 16000)
                    if pcm and sr != 16000:
                        pcm = resample_pcm16_bytes(pcm, sr, 16000)
                    cal = calibrate_noise_floor(pcm, sample_rate=16000)
                    vad_cfg.rms_threshold = cal["rms_threshold"]
                    vad_cfg.barge_in_rms_multiplier = cal["barge_in_rms_multiplier"]
                    vad_cfg.silero_barge_in_threshold = cal["silero_barge_in_threshold"]
                    # A freshly measured room starts without the old room's speaker leak.
                    vad.forget_echo_level()
                    logger.info(
                        "Room calibrated session=%s ambient_db=%.1f rms_threshold=%.5f mult=%.2f",
                        session_id,
                        cal["ambient_db"],
                        cal["rms_threshold"],
                        cal["barge_in_rms_multiplier"],
                    )
                    await emit({"type": "room_calibrated", **cal})

                elif mtype == "webcam_frame":
                    b64 = msg.get("jpeg_b64") or ""
                    manager.update_webcam_frame(b64, is_detail=bool(msg.get("detail")))
                    vision_observer.push_frame(b64)
                    if (
                        b64
                        and manager.vision_enabled
                        and manager.vision_mode != "off"
                        and not (
                            session_pause_classifier_during_speech
                            and manager.is_audio_playing(grace_ms=0)
                        )
                    ):
                        vision_inbox["b64"] = b64
                        vision_wakeup.set()
                        if vision_worker_task is None or vision_worker_task.done():
                            vision_worker_task = spawn(_vision_worker(), name="vision-worker")

                elif mtype == "show_and_tell":
                    b64 = msg.get("jpeg_b64") or ""
                    prompt_text = str(msg.get("text") or "").strip()
                    vision_changed = False
                    if not manager.vision_enabled:
                        manager.vision_enabled = True
                        vision_changed = True
                        if manager.vision_mode == "off":
                            manager.vision_mode = "smart_kv"
                    if vision_changed:
                        _update_db_session(vision_mode=manager.vision_mode)
                        await _emit_config_updated()
                    await _cancel_banter()
                    await manager.start_show_and_tell_turn(
                        jpeg_b64=b64 or None,
                        prompt_text=prompt_text,
                    )

                elif mtype == "abort":
                    await _cancel_banter()
                    await manager.abort_active_turn(reason="manual_interrupt")

                elif mtype == "client_turn_timing":
                    # The browser's own view of a reply: when its first spoken frame was shown
                    # and when its audio ended (WS-PTS), counted from its receipt of turn_start,
                    # and the receiver's jitter-buffer delay (WebRTC).
                    timing_turn = str(msg.get("turn_id") or "")
                    for key, field in (
                        ("first_frame_ms", "client_first_frame_ms"),
                        ("playback_end_ms", "client_playback_end_ms"),
                    ):
                        val = msg.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val < 600_000:
                            manager.record_client_timing(timing_turn, field, float(val))
                    for key, field in (
                        ("rtc_audio_jitter_ms", "client_rtc_audio_jitter_ms"),
                        ("rtc_video_jitter_ms", "client_rtc_video_jitter_ms"),
                    ):
                        val = msg.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val < 60_000:
                            manager.record_turn_value(timing_turn, field, float(val))

                elif mtype == "reset_history":
                    await _cancel_banter()
                    await _start_new_conversation("reset")

                elif mtype == "set_config":
                    config_error = False
                    prompt_baseline = _prompt_inputs()
                    try:
                        if "reset_samplers" in msg:
                            mode = msg["reset_samplers"]
                            if mode == "config":
                                manager.thinking_enabled = config.heylook.thinking_enabled
                                manager.thinking_budget_tokens = config.heylook.thinking_budget_tokens
                                manager.reasoning_effort = config.heylook.reasoning_effort
                                manager.thinking_max_wait_seconds = (
                                    config.heylook.thinking_max_wait_seconds
                                )
                                manager.max_tokens = config.heylook.max_tokens
                                manager.temperature = config.heylook.temperature
                                manager.top_p = config.heylook.top_p
                                manager.top_k = config.heylook.top_k
                                manager.min_p = config.heylook.min_p
                                manager.presence_penalty = config.heylook.presence_penalty
                                manager.layer_contrast = config.heylook.layer_contrast
                                manager.first_chunk_min_chars = (
                                    config.orchestrator.first_chunk_min_chars
                                )
                                manager.chunk_min_chars = config.orchestrator.chunk_min_chars
                                manager.chunk_max_chars = config.orchestrator.chunk_max_chars
                                session_vision_max_edge = config.orchestrator.vision_max_edge
                            elif mode:
                                # Clear optional sampler overrides -> let heylook's 4-layer cascade decide
                                manager.temperature = None
                                manager.top_p = None
                                manager.top_k = None
                                manager.min_p = None
                                manager.presence_penalty = None
                                manager.layer_contrast = None

                        if "thinking_enabled" in msg:
                            manager.thinking_enabled = bool(msg["thinking_enabled"])
                        if "thinking_budget_tokens" in msg:
                            val = _parse_opt_int(msg["thinking_budget_tokens"], lo=0, hi=8192)
                            if val is not None:
                                manager.thinking_budget_tokens = val
                        if "reasoning_effort" in msg:
                            val = msg["reasoning_effort"]
                            manager.reasoning_effort = str(val).strip() if val else None
                        if "thinking_max_wait_seconds" in msg:
                            manager.thinking_max_wait_seconds = _parse_opt_float(
                                msg["thinking_max_wait_seconds"], lo=0.1, hi=120.0
                            )
                        if "max_tokens" in msg:
                            manager.max_tokens = _parse_opt_int(msg["max_tokens"], lo=16, hi=8192)
                        if "temperature" in msg:
                            manager.temperature = _parse_opt_float(
                                msg["temperature"], lo=0.0, hi=2.0
                            )
                        if "top_p" in msg:
                            manager.top_p = _parse_opt_float(msg["top_p"], lo=0.0, hi=1.0)
                        if "top_k" in msg:
                            manager.top_k = _parse_opt_int(msg["top_k"], lo=0, hi=1000)
                        if "min_p" in msg:
                            manager.min_p = _parse_opt_float(msg["min_p"], lo=0.0, hi=1.0)
                        if "presence_penalty" in msg:
                            manager.presence_penalty = _parse_opt_float(
                                msg["presence_penalty"], lo=0.0, hi=2.0
                            )
                        if "layer_contrast" in msg:
                            manager.layer_contrast = _parse_opt_float(
                                msg["layer_contrast"], lo=0.0, hi=2.0
                            )
                        if "tts_prosody" in msg:
                            raw_p = msg["tts_prosody"]
                            if raw_p is None:
                                manager.tts_prosody = {}
                            elif isinstance(raw_p, dict):
                                _p_ok, p_axes, p_lo, p_hi, p_cap = _tts_prosody_policy(
                                    manager.tts_model
                                )
                                manager.tts_prosody = sanitize_prosody_weights(
                                    raw_p,
                                    allowed_axes=p_axes if p_axes else None,
                                    weight_min=p_lo,
                                    weight_max=p_hi,
                                    max_axes=p_cap,
                                )
                            else:
                                raise ValueError("tts_prosody must be an object or null")
                        if "vision_mode" in msg:
                            req_vm = str(msg["vision_mode"] or "off").strip().lower()
                            if req_vm == "smart":
                                req_vm = "smart_kv"
                            if req_vm not in VISION_MODES:
                                raise ValueError(f"Unsupported vision_mode: {req_vm}")
                            manager.vision_mode = req_vm
                            if "vision_enabled" not in msg:
                                manager.vision_enabled = req_vm != "off"
                            _update_db_session(vision_mode=req_vm)
                        if "vision_enabled" in msg:
                            manager.vision_enabled = bool(msg["vision_enabled"])
                            if manager.vision_enabled and manager.vision_mode == "off":
                                manager.vision_mode = "smart_kv"
                            elif not manager.vision_enabled and "vision_mode" not in msg:
                                manager.vision_mode = "off"
                            if not manager.vision_enabled:
                                vad.set_pause_scale(1.0)
                            _update_db_session(vision_mode=manager.vision_mode)
                        if "avatar_awareness_mode" in msg:
                            req_aa = str(msg["avatar_awareness_mode"] or "auto").strip().lower()
                            if req_aa not in ("auto", "system_media", "turn0_prefill", "mirror_pass", "off"):
                                raise ValueError(f"Unsupported avatar_awareness_mode: {req_aa}")
                            manager.avatar_awareness_mode = req_aa
                        if "pause_classifier_during_speech" in msg:
                            session_pause_classifier_during_speech = bool(
                                msg["pause_classifier_during_speech"]
                            )
                        if "vision_max_edge" in msg:
                            edge = _parse_opt_int(msg["vision_max_edge"], lo=128, hi=2048)
                            if edge is not None:
                                session_vision_max_edge = edge
                        if "chunking_enabled" in msg:
                            manager.chunking_enabled = bool(msg["chunking_enabled"])
                        if "first_chunk_min_chars" in msg:
                            val = _parse_opt_int(msg["first_chunk_min_chars"], lo=4, hi=400)
                            if val is not None:
                                manager.first_chunk_min_chars = val
                        if "chunk_min_chars" in msg:
                            val = _parse_opt_int(msg["chunk_min_chars"], lo=4, hi=600)
                            if val is not None:
                                manager.chunk_min_chars = val
                        if "chunk_max_chars" in msg:
                            val = _parse_opt_int(msg["chunk_max_chars"], lo=16, hi=1000)
                            if val is not None:
                                manager.chunk_max_chars = val
                        if manager.chunk_max_chars < max(
                            manager.first_chunk_min_chars, manager.chunk_min_chars
                        ):
                            manager.chunk_max_chars = max(
                                manager.first_chunk_min_chars, manager.chunk_min_chars
                            )
                        if "show_inpaint_box" in msg:
                            manager.show_inpaint_box = bool(msg["show_inpaint_box"])
                            await renderer.configure(show_inpaint_box=manager.show_inpaint_box)
                        if "audio_env" in msg and str(msg["audio_env"]) in _AUDIO_ENV_PRESETS:
                            env_name = str(msg["audio_env"])
                            session_state["audio_env"] = env_name
                            for k, v in _AUDIO_ENV_PRESETS[env_name].items():
                                if env_name == "speakers" and config.is_explicit("vad", k):
                                    setattr(vad_cfg, k, getattr(config.vad, k))
                                else:
                                    setattr(vad_cfg, k, v)
                            # What the mic picked up from the speakers belongs to the old setup.
                            vad.forget_echo_level()
                            _update_db_session(audio_env_preset=env_name)
                            logger.info("Updated audio_env=%s session=%s", env_name, session_id)
                        if "save_conversations" in msg:
                            want_save = bool(msg["save_conversations"])
                            prev_save = bool(session_state.get("save_conversations"))
                            session_state["save_conversations"] = want_save
                            if want_save and not prev_save:
                                _flush_ephemeral_to_db()
                        if "dumb_mode" in msg:
                            # Call-wide: it stays through character switches until changed.
                            call_modes.dumb_mode = bool(msg["dumb_mode"])
                            manager.dumb_mode = call_modes.dumb_mode
                        if "dynamic_emotion_instruct" in msg:
                            manager.dynamic_emotion_instruct = bool(msg["dynamic_emotion_instruct"])
                        char_lookup = msg.get("character_id") or msg.get("persona_id")
                        if char_lookup:
                            _cancel_reflex_revert()
                            await _cancel_banter()
                            next_load = await _load_character(str(char_lookup), model_id=manager.model)
                            if next_load is not None:
                                if next_load.char_id != session_state.get("character_id"):
                                    # A different character starts a new conversation from its
                                    # own saved settings. Keeping the history let the new
                                    # character answer the old one's last question.
                                    call_overrides.clear()
                                    session_state["custom_portrait_b64"] = None
                                    await _start_new_conversation(
                                        "character_switch",
                                        next_character=next_load,
                                        explicit_keys=msg.keys(),
                                    )
                                else:
                                    # Re-selecting the character already on the call ("Call
                                    # now", a save that activates) picks up its saved version
                                    # and keeps the conversation and the caller's tweaks,
                                    # like any other reload of the same character.
                                    await _apply_character(
                                        next_load,
                                        keep_overrides=True,
                                        explicit_keys=msg.keys(),
                                        portrait="if_changed",
                                    )
                                prompt_baseline = _prompt_inputs()
                        if "system_prompt" in msg and isinstance(msg["system_prompt"], str):
                            call_overrides.set("system_prompt", msg["system_prompt"])
                            updated = manager.persona.model_copy(
                                update={"system_prompt": msg["system_prompt"]}
                            )
                            manager.set_persona(updated)
                        if "tts_instruct" in msg:
                            val = msg["tts_instruct"]
                            clean_inst = str(val).strip() if val is not None else ""
                            call_overrides.set("tts_instruct", clean_inst)
                            updated = manager.persona.model_copy(
                                update={"tts_instruct": clean_inst}
                            )
                            manager.set_persona(updated)
                        if "tts_voice" in msg:
                            val = msg["tts_voice"]
                            clean_v = str(val).strip() if val else ""
                            manager.tts_voice = clean_v or None
                            if clean_v:
                                call_overrides.set("tts_voice", clean_v)
                            else:
                                # Back to the character's own voice, as checked when loaded.
                                call_overrides.unset("tts_voice")
                        if "speech_speed" in msg:
                            val = _parse_opt_float(msg["speech_speed"], lo=0.75, hi=1.35)
                            if val is not None:
                                call_overrides.set("speech_speed", val)
                                manager.set_persona(manager.persona.model_copy(update={"speech_speed": val}))
                        if "speech_pitch_semitones" in msg:
                            val = _parse_opt_float(msg["speech_pitch_semitones"], lo=-6.0, hi=6.0)
                            if val is not None:
                                call_overrides.set("speech_pitch_semitones", val)
                                manager.set_persona(
                                    manager.persona.model_copy(update={"speech_pitch_semitones": val})
                                )
                        if "voice_fx_preset" in msg:
                            fx_val = str(msg["voice_fx_preset"] or "none").strip().lower()
                            call_overrides.set("voice_fx_preset", fx_val)
                            manager.set_persona(
                                manager.persona.model_copy(update={"voice_fx_preset": fx_val})
                            )
                        if (
                            "tts_model" in msg
                            and isinstance(msg["tts_model"], str)
                            and msg["tts_model"].strip()
                        ):
                            if not _is_admin_profile(profile):
                                await emit(
                                    {
                                        "type": "error",
                                        "message": "Switching TTS models requires admin role",
                                    }
                                )
                            else:
                                new_tts = msg["tts_model"].strip()
                                manager.tts_model = new_tts
                                call_overrides.set("tts_model", new_tts)
                                _update_db_session(active_tts_model=new_tts)
                                if (
                                    isinstance(llm, HeylookMessagesClient)
                                    and config.tts.backend == "heylook_audio"
                                ):
                                    await emit(
                                        {"type": "model_loading", "model": new_tts, "kind": "tts"}
                                    )
                                    try:
                                        _, loaded_now, elapsed_ms = await llm.ensure_model_loaded(
                                            new_tts, warm=True
                                        )
                                        await emit(
                                            {
                                                "type": "model_ready",
                                                "model": new_tts,
                                                "kind": "tts",
                                                "loaded_now": loaded_now,
                                                "elapsed_ms": round(elapsed_ms, 1),
                                            }
                                        )
                                    except Exception as exc:
                                        await emit(
                                            {
                                                "type": "error",
                                                "message": f"Failed to load TTS model {new_tts}: {exc}",
                                            }
                                        )
                                    tts_info = llm.get_cached_model_info(new_tts)
                                    if tts_info is None:
                                        try:
                                            await llm.list_model_info()
                                            tts_info = llm.get_cached_model_info(new_tts)
                                        except Exception:
                                            tts_info = None
                                    if (
                                        tts_info is not None
                                        and manager.tts_voice
                                        and manager.tts_voice != "default"
                                        and manager.tts_voice not in tts_info.audio_voices
                                    ):
                                        # The new model lacks this voice; keep the
                                        # fallback for as long as the model override lasts.
                                        manager.tts_voice = "default"
                                        call_overrides.set("tts_voice", "default")
                        if "portrait_b64" in msg and isinstance(msg["portrait_b64"], str) and msg["portrait_b64"].strip():
                            _cancel_reflex_revert()
                            raw_p, _ = _decode_data_url(msg["portrait_b64"])
                            custom_b64 = base64.b64encode(raw_p).decode("ascii")
                            await renderer.configure(portrait_b64=custom_b64)
                            manager.set_avatar_portrait(custom_b64)
                            session_state["custom_portrait_b64"] = custom_b64
                        if (
                            "model" in msg
                            and isinstance(msg["model"], str)
                            and msg["model"].strip()
                        ):
                            if not _is_admin_profile(profile):
                                await emit(
                                    {
                                        "type": "error",
                                        "message": "Switching LLM models requires admin role",
                                    }
                                )
                            else:
                                new_model = msg["model"].strip()
                                manager.model = new_model
                                _update_db_session(active_llm_model=new_model)
                                if isinstance(llm, HeylookMessagesClient):
                                    await emit(
                                        {"type": "model_loading", "model": new_model, "kind": "llm"}
                                    )
                                    try:
                                        _, loaded_now, elapsed_ms = await llm.ensure_model_loaded(
                                            new_model, warm=True, warm_vision=_supports_vision_model(new_model)
                                        )
                                        sw_prof = await resolve_runtime_profile(
                                            config, llm=llm, model_override=new_model
                                        )
                                        runtime_state["profile"] = sw_prof
                                        if not config.is_explicit("heylook", "reasoning_effort"):
                                            manager.reasoning_effort = (
                                                sw_prof.recommended_reasoning_effort
                                            )
                                        if not config.is_explicit("orchestrator", "vision_max_edge"):
                                            session_vision_max_edge = (
                                                sw_prof.recommended_vision_max_edge
                                            )
                                        sw_geom = _active_vision_geometry(new_model)
                                        manager.set_vision_geometry(sw_geom)
                                        await emit(
                                            {
                                                "type": "model_ready",
                                                "model": new_model,
                                                "kind": "llm",
                                                "loaded_now": loaded_now,
                                                "elapsed_ms": round(elapsed_ms, 1),
                                                "vision_max_edge": session_vision_max_edge,
                                                "vision_patch_align_px": sw_geom.patch_align_px,
                                                "vision_min_pixels": sw_geom.min_pixels,
                                                "supports_system_media": sw_geom.supports_system_media,
                                                "supports_video": sw_geom.supports_video,
                                                "reasoning_effort": manager.reasoning_effort,
                                            }
                                        )
                                    except Exception as exc:
                                        await emit(
                                            {
                                                "type": "error",
                                                "message": f"Failed to load model {new_model}: {exc}",
                                            }
                                        )
                    except (TypeError, ValueError) as exc:
                        config_error = True
                        await emit({"type": "error", "message": f"Invalid config value: {exc}"})
                    # Remember live tweaks as overrides (after any character switch in the same
                    # message cleared the old ones), so reloading the same character (Workshop
                    # save, banter) keeps them instead of resetting to saved values.
                    # A message that failed validation records nothing: its values may not have
                    # reached the manager, and the old value must not become a "choice".
                    if not config_error:
                        reset_keys = ["temperature"] if msg.get("reset_samplers") else []
                        for live_key in reset_keys:
                            # A reset value is the caller's setting but not a number they picked,
                            # so dumb mode's temperature floor still applies to it.
                            call_overrides.set(live_key, getattr(manager, live_key), chosen=False)
                        for live_key in LIVE_OVERRIDE_FIELDS:
                            if live_key in msg:
                                call_overrides.set(live_key, getattr(manager, live_key))
                    # Re-resolve once from the base character so every rule (dumb mode, voice
                    # fallback, prosody re-checked against the TTS model that will speak) holds
                    # after any change, a switch in the same message included. During banter
                    # the guest is speaking, and the host restore picks the changes up.
                    banter_active = banter_task is not None and not banter_task.done()
                    if not banter_active:
                        if settings_keys(msg.keys()):
                            _apply_resolved(
                                _resolve_settings(session_state["base_load"], with_overrides=True),
                                persona="if_changed",
                            )
                        # Re-warm the prefix if anything shaping the system prompt or prefix
                        # changed since the start of set_config (or after any character switch).
                        if not config_error and _prompt_inputs() != prompt_baseline:
                            manager.schedule_system_prewarm()
                    await _emit_config_updated()
        except WebSocketDisconnect:
            pass
        finally:
            disconnected = True
            _cancel_reflex_revert()
            if vision_worker_task is not None and not vision_worker_task.done():
                vision_worker_task.cancel()
                try:
                    await vision_worker_task
                except asyncio.CancelledError:
                    pass
            active_sessions.pop(session_id, None)
            manager.set_media_bridge(None)
            # Each step runs even if an earlier one fails, and the conversation is closed
            # (row ended, memory pass) even if this cleanup is cancelled part-way, as happens
            # at server shutdown. One chain of awaits used to skip everything after the
            # first failure or cancellation, including the memory pass.
            try:
                for step_name, step in (
                    ("banter", _cancel_banter),
                    ("webrtc", lambda: webrtc.close_session(session_id)),
                    ("turn abort", lambda: manager.abort_active_turn(reason="disconnect", notify=False)),
                    ("renderer", renderer.aclose),
                ):
                    try:
                        await step()
                    except Exception:
                        logger.exception("Call cleanup step %r failed session=%s", step_name, session_id)
            finally:
                _end_conversation()

    return app


# Caddy's default reverse_proxy upstream keepalive idle timeout is 2m (120s); stay above
# it so uvicorn does not race Caddy closing an idle socket first.
UVICORN_TIMEOUT_KEEP_ALIVE = 130


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="talking-head Mac orchestrator + X-Ray UI")
    parser.add_argument("--config", type=str, default=None, help="Path to talking-head.toml")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fully offline with zero-GPU mock LLM, STT, TTS, and in-process mock renderer",
    )
    parser.add_argument(
        "--in-process-renderer",
        action="store_true",
        help="Host the configured renderer backend in-process instead of connecting over WS",
    )
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", type=str, default=None, help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument("--log-file", type=str, default=None, help="Optional rotating log file path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, mock=args.mock)
    lvl = normalize_log_level(args.log_level or getattr(cfg.logging, "level", None))
    log_file = args.log_file or getattr(cfg.logging, "log_file", None)
    configure_logging(level=lvl, log_file=log_file or None, component="orchestrator")

    if args.host:
        cfg.orchestrator.host = args.host
    if args.port:
        cfg.orchestrator.port = args.port

    # No explicit data_dir: create_orchestrator_app then gives `--mock` a throwaway directory
    # (unless [storage] data_dir is set in the config) instead of the real database. Passing
    # the configured value here made every mock run read and write the real one.
    app = create_orchestrator_app(
        cfg,
        in_process_renderer=(args.mock or args.in_process_renderer),
    )
    uvicorn.run(
        app,
        host=cfg.orchestrator.host,
        port=cfg.orchestrator.port,
        log_level=uvicorn_log_level(lvl),
        proxy_headers=False,
        timeout_keep_alive=UVICORN_TIMEOUT_KEEP_ALIVE,
    )


if __name__ == "__main__":
    main()
