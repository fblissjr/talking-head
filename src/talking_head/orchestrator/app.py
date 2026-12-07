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
import json
import logging
import math
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from talking_head.audio_utils import resample_pcm16_bytes
from talking_head.auth import AuthError, RequestAuthResolver
from talking_head.clients.heylook import UNSET, HeylookMessagesClient, create_llm_client
from talking_head.clients.renderer_client import (
    InProcessRendererClient,
    RendererClient,
    WebSocketRendererClient,
)
from talking_head.clients.stt import create_stt_client
from talking_head.clients.tts import create_tts_client
from talking_head.config import AppConfig, load_config
from talking_head.db import BlobStore, ConflictError, Database, NotFoundError, Repository
from talking_head.logging_setup import configure_logging, normalize_log_level, uvicorn_log_level
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vad import TurnEndpointDetector, calibrate_noise_floor
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.base import create_renderer_backend
from talking_head.transport.webrtc import MediaSyncBridge, WebRTCManager
from talking_head.tuner import (
    RuntimeProfile,
    apply_runtime_profile,
    resolve_runtime_profile,
    run_empirical_tune,
)

logger = logging.getLogger(__name__)

_AUDIO_ENV_PRESETS: dict[str, dict[str, Any]] = {
    "headphones": {
        "barge_in_rms_multiplier": 1.0,
        "barge_in_min_speech_ms": 100,
        "barge_in_grace_ms": 50,
        "silero_barge_in_threshold": 0.55,
        "silence_ms": 600,
    },
    "speakers": {
        "barge_in_rms_multiplier": 2.4,
        "barge_in_min_speech_ms": 220,
        "barge_in_grace_ms": 350,
        "silero_barge_in_threshold": 0.78,
        "silence_ms": 650,
    },
    "noisy": {
        "barge_in_rms_multiplier": 3.2,
        "barge_in_min_speech_ms": 360,
        "barge_in_grace_ms": 450,
        "silero_barge_in_threshold": 0.85,
        "silence_ms": 950,
    },
    "ptt": {
        "barge_in_rms_multiplier": 99.0,
        "barge_in_min_speech_ms": 1000,
        "barge_in_grace_ms": 500,
        "silero_barge_in_threshold": 0.99,
        "silence_ms": 650,
    },
}


class ProfileCreateRequest(BaseModel):
    display_name: str
    role: str = "member"


class CharacterCreateRequest(BaseModel):
    name: str
    system_prompt: str
    tagline: str = ""
    badge: str = "CUSTOM · LIVE"
    greeting: str = ""
    slug: str | None = None
    tags: list[str] = Field(default_factory=list)
    voice_mode: str = "custom_voice"
    voice_id: str = "default"
    tts_instruct: str = ""
    portrait_b64: str | None = None
    speech_speed: float = 1.0
    speech_pitch_semitones: float = 0.0
    voice_fx_preset: str = "none"
    starter_hooks: list[str] = Field(default_factory=list)
    raw_idea_text: str = ""
    change_note: str = "Created in Workshop"


class CharacterPatchRequest(BaseModel):
    row_version: int
    name: str | None = None
    tagline: str | None = None
    badge: str | None = None
    greeting: str | None = None
    system_prompt: str | None = None
    voice_mode: str | None = None
    voice_id: str | None = None
    tts_instruct: str | None = None
    portrait_b64: str | None = None
    speech_speed: float | None = None
    speech_pitch_semitones: float | None = None
    voice_fx_preset: str | None = None
    tags: list[str] | None = None
    memory_enabled: bool | None = None
    change_note: str = "Updated in Workshop"


class ActivateVersionRequest(BaseModel):
    row_version: int


class MemoryCreateRequest(BaseModel):
    fact_text: str
    profile_id: str = "family"
    category: str = "fact"
    pinned: bool = False


class MemoryPatchRequest(BaseModel):
    row_version: int
    fact_text: str | None = None
    pinned: bool | None = None
    active: bool | None = None


class WebRTCOfferRequest(BaseModel):
    session_id: str
    sdp: str
    type: str = "offer"


class TuneRequest(BaseModel):
    model: str | None = None
    probe_vision: bool = False
    probe_tts: bool = True
    dry_run: bool = False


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


def _decode_data_url(raw_b64: str) -> tuple[bytes, str]:
    header = ""
    payload = raw_b64
    if "," in raw_b64 and raw_b64.startswith("data:"):
        header, payload = raw_b64.split(",", 1)
    mime = "image/jpeg"
    ext = "jpg"
    if "image/png" in header:
        mime = "image/png"
        ext = "png"
    elif "image/webp" in header:
        mime = "image/webp"
        ext = "webp"
    return base64.b64decode(payload), mime if ext != "jpg" else "image/jpeg"


def _ext_for_mime(mime: str) -> str:
    if "png" in mime:
        return "png"
    if "webp" in mime:
        return "webp"
    return "jpg"


def create_orchestrator_app(
    config: AppConfig,
    *,
    in_process_renderer: bool = False,
    data_dir: str | Path | None = None,
) -> FastAPI:
    web_dir = _find_web_dir()
    temp_data_dir: Path | None = None
    if data_dir is not None:
        resolved_data_dir = Path(data_dir)
    elif config.heylook.backend == "mock" and not config.is_explicit("storage", "data_dir"):
        temp_data_dir = Path(tempfile.mkdtemp(prefix="talking_head_mock_"))
        resolved_data_dir = temp_data_dir
    else:
        resolved_data_dir = Path(config.storage.data_dir)

    db = Database(resolved_data_dir / "talking_head.db")
    blobs = BlobStore(resolved_data_dir, db)
    repo = Repository(db, blobs)
    auth_resolver = RequestAuthResolver(config.auth, repo)
    auth_resolver.validate_startup()

    llm = create_llm_client(config.heylook)
    clients: dict[str, Any] = {
        "stt": create_stt_client(config.stt),
        "tts": create_tts_client(config.tts),
    }
    webrtc = WebRTCManager()
    active_sessions: dict[str, dict[str, Any]] = {}
    runtime_state: dict[str, Any] = {
        "profile": None,
        "auto_applied": {},
        "profile_error": None,
        "loading_model": None,
        "preload_task": None,
    }

    async def _broadcast(event: dict[str, Any]) -> None:
        for sess in list(active_sessions.values()):
            emit_fn = sess.get("emit")
            if emit_fn is not None:
                try:
                    await emit_fn(event)
                except Exception as exc:
                    logger.debug("Broadcast error: %s", exc)

    def _supports_vision_model(model_id: str) -> bool:
        if not isinstance(llm, HeylookMessagesClient):
            return False
        info = llm.get_cached_model_info(model_id)
        return bool(info is not None and info.supports_vision)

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
            await _broadcast(
                {
                    "type": "model_ready",
                    "model": model_id,
                    "loaded_now": loaded_now,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "vision_max_edge": config.orchestrator.vision_max_edge,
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
        audio_preload_task: asyncio.Task[None] | None = None
        if config.heylook.backend != "mock" and config.orchestrator.auto_tune_runtime:
            try:
                hl_client = llm if isinstance(llm, HeylookMessagesClient) else None
                profile = await resolve_runtime_profile(config, llm=hl_client)
                applied = apply_runtime_profile(config, profile)
                runtime_state["profile"] = profile
                runtime_state["auto_applied"] = applied
                runtime_state["profile_error"] = None

                # If native heylook /v1/audio/* settings were auto-resolved, rebuild STT/TTS clients
                if any(k.startswith("stt.") for k in applied):
                    await clients["stt"].aclose()
                    clients["stt"] = create_stt_client(config.stt)
                if any(k.startswith("tts.") for k in applied):
                    await clients["tts"].aclose()
                    clients["tts"] = create_tts_client(config.tts)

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

        yield

        for task in (runtime_state.get("preload_task"), audio_preload_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        await webrtc.aclose()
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

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        prof: RuntimeProfile | None = runtime_state.get("profile")
        return {
            "status": "ok",
            "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
            "backends": {
                "llm": {
                    "backend": config.heylook.backend,
                    "base_url": config.heylook.base_url,
                    "model": config.heylook.model or (prof.selected_model if prof else "(auto)"),
                    "reasoning_effort": config.heylook.reasoning_effort,
                },
                "stt": {"backend": config.stt.backend, "base_url": config.stt.base_url, "model": config.stt.model},
                "tts": {
                    "backend": config.tts.backend,
                    "base_url": config.tts.base_url,
                    "model": config.tts.model,
                    "voice": config.tts.voice,
                },
                "vad": {"backend": config.vad.backend, "silence_ms": config.vad.silence_ms},
                "renderer": {
                    "mode": "in_process" if in_process_renderer else "remote_ws",
                    "backend": config.renderer.backend,
                    "ws_url": config.renderer.ws_url,
                },
            },
            "thinking_enabled": config.heylook.thinking_enabled,
            "vision_max_edge": config.orchestrator.vision_max_edge,
            "loading_model": runtime_state.get("loading_model"),
            "drift_reasons": prof.drift_reasons if prof is not None else [],
            "profile_error": runtime_state.get("profile_error"),
        }

    @app.get("/api/models")
    async def models() -> dict[str, Any]:
        resident: list[str] = []
        if hasattr(llm, "get_resident_models"):
            try:
                resident = await llm.get_resident_models()
            except Exception:
                resident = []
        chat_rows: list[dict[str, Any]] = []
        tts_rows: list[dict[str, Any]] = []
        stt_rows: list[dict[str, Any]] = []
        if hasattr(llm, "list_model_info"):
            infos = await llm.list_model_info()
            for m in infos:
                if m.supports_chat:
                    chat_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "capabilities": sorted(m.capabilities),
                            "supports_vision": m.supports_vision,
                            "supports_thinking": m.supports_thinking,
                            "supports_thinking_budget": m.supports_thinking_budget,
                            "supports_reasoning_effort": m.supports_reasoning_effort,
                            "supports_layer_contrast": m.supports_layer_contrast,
                            "thinking_depth_values": m.thinking_depth_values,
                            "thinking_depth_default": m.thinking_depth_default,
                            "thinking_depth_off": m.thinking_depth_off,
                            "off_rejects_depth": m.thinking_depth_off_rejects_depth,
                            "sampler_defaults": m.sampler_defaults,
                            "decoding_mode": m.decoding_mode,
                            "speculative_drafter": m.speculative_drafter,
                            "resident": m.id in resident,
                        }
                    )
                if m.supports_tts:
                    tts_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "voices": m.audio_voices,
                            "sample_rate": m.audio_sample_rate,
                            "tts_model_type": m.tts_model_type,
                            "supports_streaming": m.supports_tts_streaming,
                            "supports_ref_audio": bool(
                                (m.audio_engine or {}).get("supports_ref_audio")
                            ),
                            "supports_instruct": m.supports_tts_instruct,
                            "max_instruct_chars": m.tts_max_instruct_chars,
                            "resident": m.id in resident,
                        }
                    )
                if m.supports_stt:
                    stt_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "sample_rate": m.audio_sample_rate,
                            "resident": m.id in resident,
                        }
                    )
        else:
            chat_rows = [{"id": mid, "resident": mid in resident} for mid in await llm.list_models()]
        return {
            "active_model": config.heylook.model,
            "active_tts_model": config.tts.model,
            "active_tts_voice": config.tts.voice,
            "active_stt_model": config.stt.model,
            "resident": resident,
            "models": chat_rows,
            "tts_models": tts_rows,
            "stt_models": stt_rows,
        }

    @app.get("/api/profile")
    async def get_profile(refresh: bool = False) -> dict[str, Any]:
        prof: RuntimeProfile | None = runtime_state.get("profile")
        if prof is None or refresh:
            hl_client = llm if isinstance(llm, HeylookMessagesClient) else None
            prof = await resolve_runtime_profile(config, llm=hl_client)
            runtime_state["profile"] = prof
            runtime_state["profile_error"] = None
        return {
            "profile": prof.to_dict(),
            "auto_applied": runtime_state.get("auto_applied", {}),
            "tuned_path": str(config.tuned_path) if config.tuned_path else None,
            "tune_meta": config.tune_meta,
        }

    @app.post("/api/tune")
    async def trigger_tune(req: TuneRequest) -> dict[str, Any]:
        report = await run_empirical_tune(
            config,
            model_override=req.model,
            probe_vision=req.probe_vision,
            probe_tts=req.probe_tts,
            dry_run=req.dry_run,
        )
        runtime_state["profile"] = report.profile
        runtime_state["profile_error"] = None

        if not req.dry_run:
            # Propagate tuned non-explicit defaults into running config + active sessions
            orch_sec = report.tuned_sections.get("orchestrator", {})
            hl_sec = report.tuned_sections.get("heylook", {})
            if not config.is_explicit("orchestrator", "vision_max_edge") and "vision_max_edge" in orch_sec:
                config.orchestrator.vision_max_edge = int(orch_sec["vision_max_edge"])
            for key in ("first_chunk_min_chars", "chunk_min_chars", "chunk_max_chars"):
                if not config.is_explicit("orchestrator", key) and key in orch_sec:
                    setattr(config.orchestrator, key, int(orch_sec[key]))
            if not config.is_explicit("heylook", "model") and "model" in hl_sec:
                config.heylook.model = str(hl_sec["model"])
            if not config.is_explicit("heylook", "reasoning_effort") and "reasoning_effort" in hl_sec:
                config.heylook.reasoning_effort = str(hl_sec["reasoning_effort"])
            if (
                not config.is_explicit("heylook", "thinking_max_wait_seconds")
                and "thinking_max_wait_seconds" in hl_sec
            ):
                config.heylook.thinking_max_wait_seconds = float(hl_sec["thinking_max_wait_seconds"])
            config.tune_meta = dict(report.tuned_sections.get("tune_meta", {}))

            for sess in list(active_sessions.values()):
                mgr: TurnManager = sess["manager"]
                mgr.first_chunk_min_chars = config.orchestrator.first_chunk_min_chars
                mgr.chunk_min_chars = config.orchestrator.chunk_min_chars
                mgr.chunk_max_chars = config.orchestrator.chunk_max_chars
                mgr.reasoning_effort = config.heylook.reasoning_effort
                mgr.thinking_max_wait_seconds = config.heylook.thinking_max_wait_seconds
                sync_fn = sess.get("emit_config")
                if sync_fn is not None:
                    try:
                        await sync_fn()
                    except Exception:
                        pass

        return report.to_dict()

    @app.post("/api/webrtc/offer")
    async def webrtc_offer(req: WebRTCOfferRequest) -> dict[str, str]:
        if not (config.orchestrator.prefer_webrtc and webrtc.available):
            raise HTTPException(
                status_code=503,
                detail="WebRTC unavailable on server (install with `uv sync --extra webrtc`)",
            )
        sess = active_sessions.get(req.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Unknown session_id: {req.session_id}")

        bridge: MediaSyncBridge = sess["bridge"]
        manager: TurnManager = sess["manager"]
        on_mic_pcm16 = sess["on_mic_pcm16"]
        # Seed the idle frame immediately so the first WebRTC video frame shows the avatar,
        # but keep WS frames flowing until ICE actually reaches `connected` (critical for iOS Safari).
        manager.set_media_bridge(None)
        if manager._last_idle_frame is not None:
            bridge.push_frame(manager._last_idle_frame)

        def _on_connected() -> None:
            if active_sessions.get(req.session_id) is sess:
                manager.set_media_bridge(bridge)
                repo.update_session(req.session_id, transport_mode="webrtc")

        def _on_disconnected() -> None:
            if active_sessions.get(req.session_id) is sess:
                manager.set_media_bridge(None)
                repo.update_session(req.session_id, transport_mode="ws_pts")

        answer = await webrtc.handle_offer(
            session_id=req.session_id,
            sdp=req.sdp,
            offer_type=req.type,
            bridge=bridge,
            on_mic_pcm16=on_mic_pcm16,
            on_connected=_on_connected,
            on_disconnected=_on_disconnected,
        )
        return answer

    @app.delete("/api/webrtc/{session_id}")
    async def webrtc_close(session_id: str) -> dict[str, str]:
        sess = active_sessions.get(session_id)
        if sess is not None:
            sess["manager"].set_media_bridge(None)
        await webrtc.close_session(session_id)
        return {"status": "closed", "session_id": session_id}

    @app.get("/api/personas")
    async def personas() -> list[dict[str, Any]]:
        chars = repo.list_characters()
        if not chars:
            return [p.model_dump() for p in DEFAULT_PERSONAS.values()]
        out: list[dict[str, Any]] = []
        for c in chars:
            v = c.get("active_version") or {}
            out.append(
                {
                    "id": c["slug"],
                    "character_id": c["id"],
                    "name": v.get("name", c["display_name"]),
                    "tagline": v.get("tagline", ""),
                    "system_prompt": v.get("system_prompt", ""),
                    "voice": v.get("voice_id", "default"),
                    "tts_instruct": v.get("tts_instruct", ""),
                    "badge": v.get("badge", "LIVE"),
                    "portrait_url": c.get("portrait_url"),
                    "is_builtin": c.get("is_builtin", False),
                }
            )
        return out

    @app.get("/api/me")
    async def get_me(request: Request) -> dict[str, Any]:
        profile = getattr(request.state, "profile", None) or auth_resolver.resolve_profile(request)
        return {"profile": profile, "auth_mode": config.auth.mode}

    @app.get("/api/profiles")
    async def list_profiles() -> dict[str, Any]:
        return {"profiles": repo.list_profiles(), "auth_mode": config.auth.mode}

    @app.post("/api/profiles")
    async def create_profile(req: ProfileCreateRequest) -> dict[str, Any]:
        role = req.role if req.role in ("admin", "member", "kid") else "member"
        return repo.create_profile(display_name=req.display_name, role=role)

    @app.get("/api/characters")
    async def list_characters(include_archived: bool = False) -> dict[str, Any]:
        return {"characters": repo.list_characters(include_archived=include_archived)}

    @app.post("/api/characters")
    async def create_character(req: CharacterCreateRequest) -> dict[str, Any]:
        portrait_sha: str | None = None
        if req.portrait_b64:
            raw, mime = _decode_data_url(req.portrait_b64)
            portrait_sha = blobs.put_bytes(
                raw, kind="portrait", mime_type=mime, ext=_ext_for_mime(mime)
            )
        return repo.create_character(
            name=req.name,
            system_prompt=req.system_prompt,
            tagline=req.tagline,
            badge=req.badge,
            greeting=req.greeting,
            slug=req.slug,
            tags=req.tags,
            voice_mode=req.voice_mode,
            voice_id=req.voice_id,
            tts_instruct=req.tts_instruct,
            primary_portrait_sha256=portrait_sha,
            speech_speed=req.speech_speed,
            speech_pitch_semitones=req.speech_pitch_semitones,
            voice_fx_preset=req.voice_fx_preset,
            starter_hooks=req.starter_hooks,
            raw_idea_text=req.raw_idea_text,
            change_note=req.change_note,
        )

    @app.get("/api/characters/{character_id}")
    async def get_character(character_id: str) -> dict[str, Any]:
        char = repo.get_character(character_id)
        if char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        return char

    @app.patch("/api/characters/{character_id}")
    async def patch_character(character_id: str, req: CharacterPatchRequest) -> dict[str, Any]:
        updates = req.model_dump(exclude_none=True, exclude={"row_version", "change_note", "portrait_b64"})
        if req.portrait_b64:
            raw, mime = _decode_data_url(req.portrait_b64)
            updates["primary_portrait_sha256"] = blobs.put_bytes(
                raw, kind="portrait", mime_type=mime, ext=_ext_for_mime(mime)
            )
        try:
            return repo.patch_character(
                character_id,
                row_version=req.row_version,
                updates=updates,
                change_note=req.change_note,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/characters/{character_id}")
    async def archive_character(character_id: str, row_version: int) -> dict[str, Any]:
        try:
            repo.archive_character(character_id, row_version=row_version)
            return {"archived": True, "character_id": character_id}
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/characters/{character_id}/versions")
    async def list_character_versions(character_id: str) -> dict[str, Any]:
        try:
            return {"versions": repo.list_versions(character_id)}
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/characters/{character_id}/versions/{version_id}/activate")
    async def activate_character_version(
        character_id: str, version_id: str, req: ActivateVersionRequest
    ) -> dict[str, Any]:
        try:
            return repo.activate_version(character_id, version_id, row_version=req.row_version)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/characters/{character_id}/export")
    async def export_character(character_id: str) -> dict[str, Any]:
        try:
            char = repo.get_character(character_id)
            if char is None:
                raise NotFoundError(character_id)
            dest = resolved_data_dir / "exports" / char["slug"]
            out_dir = repo.export_character_bundle(character_id, dest)
            return {"exported_dir": str(out_dir), "slug": char["slug"]}
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/characters/{character_id}/memories")
    async def list_character_memories(character_id: str, profile_id: str = "family") -> dict[str, Any]:
        return {"memories": repo.list_memories(character_id, profile_id=profile_id)}

    @app.post("/api/characters/{character_id}/memories")
    async def create_character_memory(character_id: str, req: MemoryCreateRequest) -> dict[str, Any]:
        try:
            return repo.add_memory(
                character_id,
                fact_text=req.fact_text,
                profile_id=req.profile_id,
                category=req.category,
                pinned=req.pinned,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/memories/{memory_id}")
    async def patch_memory(memory_id: str, req: MemoryPatchRequest) -> dict[str, Any]:
        try:
            return repo.update_memory(
                memory_id,
                row_version=req.row_version,
                fact_text=req.fact_text,
                pinned=req.pinned,
                active=req.active,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/telemetry/turns")
    async def list_telemetry_turns(limit: int = 50, session_id: str | None = None) -> dict[str, Any]:
        capped = max(1, min(200, limit))
        return {"turns": repo.list_recent_turns(limit=capped, session_id=session_id)}

    @app.get("/api/blobs/{sha256}")
    async def get_blob(sha256: str) -> Response:
        meta = blobs.get_metadata(sha256)
        path = blobs.get_path(sha256)
        if meta is None or path is None:
            raise HTTPException(status_code=404, detail="Blob not found")
        return FileResponse(path, media_type=str(meta["mime_type"]))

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

        initial_char = repo.get_character(config.orchestrator.default_persona)
        default_persona = (
            repo.to_persona(config.orchestrator.default_persona)
            or DEFAULT_PERSONAS.get(
                config.orchestrator.default_persona, DEFAULT_PERSONAS["teacher"]
            ).model_copy(deep=True)
        )
        if config.tts.instruct.strip():
            default_persona.tts_instruct = config.tts.instruct.strip()

        session_state: dict[str, Any] = {
            "character_id": initial_char["id"] if initial_char else None,
            "character_version_id": initial_char["active_version_id"] if initial_char else None,
            "audio_env": "speakers",
        }

        repo.create_session(
            session_id=session_id,
            profile_id=str(profile["id"]),
            character_id=session_state["character_id"],
            character_version_id=session_state["character_version_id"],
            active_llm_model=config.heylook.model or "",
            active_tts_model=config.tts.model or "",
            active_renderer=config.renderer.backend,
        )

        if (
            isinstance(llm, HeylookMessagesClient)
            and config.tts.backend == "heylook_audio"
            and llm.get_cached_model_info(config.tts.model) is None
        ):
            try:
                await llm.list_model_info()
            except Exception:
                pass

        def _tts_instruct_policy(tts_model_id: str | None) -> tuple[bool, int]:
            if config.tts.backend == "mock":
                return True, 512
            if config.tts.backend != "heylook_audio":
                return False, 512
            if isinstance(llm, HeylookMessagesClient):
                mid = tts_model_id or config.tts.model
                info = llm.get_cached_model_info(mid)
                if info is None:
                    return False, 512
                return info.supports_tts_instruct, info.tts_max_instruct_chars
            return False, 512

        async def _persist_turn(record: dict[str, Any]) -> None:
            repo.record_turn(
                turn_id=record["turn_id"],
                session_id=session_id,
                seq_num=record["seq_num"],
                character_version_id=session_state.get("character_version_id"),
                trigger_kind=record["trigger_kind"],
                user_text=record["user_text"],
                assistant_text=record["assistant_text"],
                thinking_text=record["thinking_text"],
                status=record["status"],
                abort_reason=record["abort_reason"],
                metrics=record["metrics"],
            )

        def _memories_for_turn() -> list[str]:
            char_id = session_state.get("character_id")
            if not char_id:
                return []
            char = repo.get_character(str(char_id))
            if char is None or not char.get("memory_enabled", True):
                return []
            rows = repo.list_memories(str(char_id), profile_id=str(profile["id"]), active_only=True)
            return [str(r["fact_text"]) for r in rows[:12] if str(r.get("fact_text") or "").strip()]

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
            chunking_enabled=config.orchestrator.chunking_enabled,
            first_chunk_min_chars=config.orchestrator.first_chunk_min_chars,
            chunk_min_chars=config.orchestrator.chunk_min_chars,
            chunk_max_chars=config.orchestrator.chunk_max_chars,
            show_inpaint_box=config.renderer.show_inpaint_box,
            model=config.heylook.model or None,
            tts_model=config.tts.model or None,
            tts_voice=config.tts.voice or None,
            tts_instruct_policy=_tts_instruct_policy,
            max_tokens=config.heylook.max_tokens,
            temperature=config.heylook.temperature,
            top_p=config.heylook.top_p,
            top_k=config.heylook.top_k,
            min_p=config.heylook.min_p,
            presence_penalty=config.heylook.presence_penalty,
            layer_contrast=config.heylook.layer_contrast,
            on_turn_finished=_persist_turn,
            memories_provider=_memories_for_turn,
        )
        session_vision_max_edge = config.orchestrator.vision_max_edge

        def _session_config_fields() -> dict[str, Any]:
            prof_now: RuntimeProfile | None = runtime_state.get("profile")
            return {
                "profile": profile,
                "persona": manager.persona.model_dump(),
                "character_id": session_state.get("character_id"),
                "character_version_id": session_state.get("character_version_id"),
                "audio_env": session_state.get("audio_env", "speakers"),
                "model": manager.model or (prof_now.selected_model if prof_now else ""),
                "tts_model": manager.tts_model or config.tts.model,
                "tts_voice": manager.effective_voice(),
                "tts_instruct": manager.persona.tts_instruct,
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
                "vision_max_edge": session_vision_max_edge,
                "chunking_enabled": manager.chunking_enabled,
                "first_chunk_min_chars": manager.first_chunk_min_chars,
                "chunk_min_chars": manager.chunk_min_chars,
                "chunk_max_chars": manager.chunk_max_chars,
                "show_inpaint_box": manager.show_inpaint_box,
            }

        async def _emit_config_updated() -> None:
            await emit({"type": "config_updated", **_session_config_fields()})

        vad_cfg = config.vad.model_copy(deep=True)
        vad = TurnEndpointDetector(vad_cfg)
        bridge = MediaSyncBridge(target_fps=config.renderer.target_fps)
        ptt_active = False
        ptt_buf = bytearray()
        max_ptt_bytes = 16000 * 2 * 60
        cal_active = False
        cal_target_bytes = 48000
        cal_buf = bytearray()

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

            playing = manager.is_speaking_playback(grace_ms=vad_cfg.barge_in_grace_ms)
            for vad_ev in vad.push_pcm16(pcm, speaking_playback=playing):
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
                    if manager.is_busy:
                        await manager.abort_active_turn(reason="vad_barge_in")
                elif vad_ev.kind == "turn_incomplete":
                    await emit(
                        {
                            "type": "vad_turn_incomplete",
                            "duration_ms": vad_ev.duration_ms,
                            "smart_turn_prob": vad_ev.smart_turn_prob,
                        }
                    )
                elif vad_ev.kind == "utterance_ready":
                    await emit(
                        {
                            "type": "vad_utterance_ready",
                            "duration_ms": vad_ev.duration_ms,
                            "smart_turn_prob": vad_ev.smart_turn_prob,
                        }
                    )
                    await manager.start_audio_turn(vad_ev.pcm16, sample_rate=16000)

        active_sessions[session_id] = {
            "manager": manager,
            "bridge": bridge,
            "on_mic_pcm16": process_mic_pcm16,
            "emit": emit,
            "emit_config": _emit_config_updated,
        }

        try:
            await renderer.connect(manager.on_renderer_frame)
        except Exception as exc:
            active_sessions.pop(session_id, None)
            await emit({"type": "error", "message": f"Renderer connection failed: {exc}"})
            await ws.close()
            return

        prof: RuntimeProfile | None = runtime_state.get("profile")
        await emit(
            {
                "type": "session_ready",
                "session_id": session_id,
                "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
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
        await renderer.configure(
            persona_id=manager.persona.id,
            show_inpaint_box=manager.show_inpaint_box,
        )

        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type")

                if mtype == "text_turn":
                    text = (msg.get("text") or "").strip()
                    if text:
                        await manager.start_text_turn(text)

                elif mtype == "audio_pcm":
                    pcm = base64.b64decode(msg.get("pcm16_b64") or "")
                    await process_mic_pcm16(pcm)

                elif mtype == "ptt_audio":
                    pcm = base64.b64decode(msg.get("pcm16_b64") or "")
                    sr = int(msg.get("sample_rate") or 16000)
                    if pcm:
                        if sr != 16000:
                            pcm = resample_pcm16_bytes(pcm, sr, 16000)
                            sr = 16000
                        await manager.start_audio_turn(pcm, sample_rate=sr)

                elif mtype == "ptt_start":
                    ptt_active = True
                    ptt_buf.clear()
                    vad.reset()
                    if manager.is_busy:
                        await manager.abort_active_turn(reason="ptt_barge_in")

                elif mtype == "ptt_end":
                    ptt_active = False
                    pcm = bytes(ptt_buf)
                    ptt_buf.clear()
                    if len(pcm) >= 3200:
                        await manager.start_audio_turn(pcm, sample_rate=16000)

                elif mtype == "start_calibrate_room":
                    dur_ms = max(400, min(5000, int(msg.get("duration_ms") or 1500)))
                    cal_target_bytes = int(16000 * 2 * (dur_ms / 1000.0))
                    cal_buf.clear()
                    cal_active = True
                    await emit({"type": "calibration_started", "duration_ms": dur_ms})

                elif mtype == "calibrate_room":
                    pcm = base64.b64decode(msg.get("pcm16_b64") or "")
                    sr = int(msg.get("sample_rate") or 16000)
                    if pcm and sr != 16000:
                        pcm = resample_pcm16_bytes(pcm, sr, 16000)
                    cal = calibrate_noise_floor(pcm, sample_rate=16000)
                    vad_cfg.rms_threshold = cal["rms_threshold"]
                    vad_cfg.barge_in_rms_multiplier = cal["barge_in_rms_multiplier"]
                    logger.info(
                        "Room calibrated session=%s ambient_db=%.1f rms_threshold=%.5f mult=%.2f",
                        session_id,
                        cal["ambient_db"],
                        cal["rms_threshold"],
                        cal["barge_in_rms_multiplier"],
                    )
                    await emit({"type": "room_calibrated", **cal})

                elif mtype == "webcam_frame":
                    manager.update_webcam_frame(msg.get("jpeg_b64") or "")

                elif mtype == "abort":
                    await manager.abort_active_turn(reason="manual_interrupt")

                elif mtype == "reset_history":
                    await manager.abort_active_turn(reason="reset")
                    manager.clear_history()
                    await emit({"type": "history_cleared"})

                elif mtype == "set_config":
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
                        if "vision_enabled" in msg:
                            manager.vision_enabled = bool(msg["vision_enabled"])
                            repo.update_session(
                                session_id,
                                vision_mode="show_and_tell" if manager.vision_enabled else "off",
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
                                setattr(vad_cfg, k, v)
                            repo.update_session(session_id, audio_env_preset=env_name)
                            logger.info("Updated audio_env=%s session=%s", env_name, session_id)
                        char_lookup = msg.get("character_id") or msg.get("persona_id")
                        if char_lookup:
                            char_row = repo.get_character(str(char_lookup))
                            if char_row is not None:
                                next_persona = repo.to_persona(char_row["id"])
                                if next_persona is not None:
                                    manager.set_persona(next_persona)
                                    session_state["character_id"] = char_row["id"]
                                    session_state["character_version_id"] = char_row["active_version_id"]
                                    repo.update_session(
                                        session_id,
                                        character_id=char_row["id"],
                                        character_version_id=char_row["active_version_id"],
                                    )
                                    portrait_b64 = None
                                    p_sha = (char_row.get("active_version") or {}).get("primary_portrait_sha256")
                                    if p_sha:
                                        raw_p = blobs.read_bytes(p_sha)
                                        if raw_p is not None:
                                            portrait_b64 = base64.b64encode(raw_p).decode("ascii")
                                    await renderer.configure(
                                        persona_id=manager.persona.id,
                                        portrait_b64=portrait_b64,
                                    )
                            elif str(char_lookup) in DEFAULT_PERSONAS:
                                manager.set_persona(DEFAULT_PERSONAS[str(char_lookup)])
                                await renderer.configure(persona_id=manager.persona.id)
                        if "system_prompt" in msg and isinstance(msg["system_prompt"], str):
                            updated = manager.persona.model_copy(
                                update={"system_prompt": msg["system_prompt"]}
                            )
                            manager.set_persona(updated)
                        if "tts_instruct" in msg:
                            val = msg["tts_instruct"]
                            updated = manager.persona.model_copy(
                                update={"tts_instruct": str(val).strip() if val is not None else ""}
                            )
                            manager.set_persona(updated)
                        if "tts_voice" in msg:
                            val = msg["tts_voice"]
                            manager.tts_voice = str(val).strip() if val else None
                        if "speech_speed" in msg:
                            val = _parse_opt_float(msg["speech_speed"], lo=0.75, hi=1.35)
                            if val is not None:
                                manager.set_persona(manager.persona.model_copy(update={"speech_speed": val}))
                        if "speech_pitch_semitones" in msg:
                            val = _parse_opt_float(msg["speech_pitch_semitones"], lo=-6.0, hi=6.0)
                            if val is not None:
                                manager.set_persona(
                                    manager.persona.model_copy(update={"speech_pitch_semitones": val})
                                )
                        if "voice_fx_preset" in msg:
                            fx_val = str(msg["voice_fx_preset"] or "none").strip().lower()
                            manager.set_persona(
                                manager.persona.model_copy(update={"voice_fx_preset": fx_val})
                            )
                        if (
                            "tts_model" in msg
                            and isinstance(msg["tts_model"], str)
                            and msg["tts_model"].strip()
                        ):
                            new_tts = msg["tts_model"].strip()
                            manager.tts_model = new_tts
                            repo.update_session(session_id, active_tts_model=new_tts)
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
                                    manager.tts_voice = "default"
                        if "portrait_b64" in msg:
                            await renderer.configure(portrait_b64=msg["portrait_b64"])
                        if (
                            "model" in msg
                            and isinstance(msg["model"], str)
                            and msg["model"].strip()
                        ):
                            new_model = msg["model"].strip()
                            manager.model = new_model
                            repo.update_session(session_id, active_llm_model=new_model)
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
                                        config.orchestrator.vision_max_edge = (
                                            sw_prof.recommended_vision_max_edge
                                        )
                                        session_vision_max_edge = (
                                            sw_prof.recommended_vision_max_edge
                                        )
                                    await emit(
                                        {
                                            "type": "model_ready",
                                            "model": new_model,
                                            "kind": "llm",
                                            "loaded_now": loaded_now,
                                            "elapsed_ms": round(elapsed_ms, 1),
                                            "vision_max_edge": session_vision_max_edge,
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
                        await emit({"type": "error", "message": f"Invalid config value: {exc}"})
                    await _emit_config_updated()
        except WebSocketDisconnect:
            pass
        finally:
            disconnected = True
            active_sessions.pop(session_id, None)
            manager.set_media_bridge(None)
            await webrtc.close_session(session_id)
            await manager.abort_active_turn(reason="disconnect", notify=False)
            await renderer.aclose()
            repo.end_session(session_id)

    return app


def main() -> None:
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
    args = parser.parse_args()

    cfg = load_config(args.config, mock=args.mock)
    lvl = normalize_log_level(args.log_level or getattr(cfg.logging, "level", None))
    log_file = args.log_file or getattr(cfg.logging, "log_file", None)
    configure_logging(level=lvl, log_file=log_file or None, component="orchestrator")

    if args.host:
        cfg.orchestrator.host = args.host
    if args.port:
        cfg.orchestrator.port = args.port

    app = create_orchestrator_app(
        cfg,
        in_process_renderer=(args.mock or args.in_process_renderer),
        data_dir=cfg.storage.data_dir,
    )
    uvicorn.run(
        app,
        host=cfg.orchestrator.host,
        port=cfg.orchestrator.port,
        log_level=uvicorn_log_level(lvl),
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
