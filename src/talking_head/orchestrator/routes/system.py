"""Status, models, tuning, WebRTC signalling, profiles and stored blobs."""

from __future__ import annotations

import re
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse

from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.orchestrator.routes.schemas import (
    ProfileCreateRequest,
    TuneRequest,
    WebRTCOfferRequest,
)
from talking_head.orchestrator.services import AppServices
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.transport.webrtc import MediaSyncBridge
from talking_head.tuner import (
    RuntimeProfile,
    apply_tuned_sections_live,
    format_report_lines,
    render_tuned_toml,
    resolve_runtime_profile,
    run_empirical_tune,
)
from talking_head.version import code_version


def register(app: FastAPI, s: AppServices) -> None:
    config = s.config
    repo = s.repo
    blobs = s.blobs
    llm = s.llm
    app_presets = s.app_presets
    auth_resolver = s.auth_resolver
    webrtc = s.webrtc
    active_sessions = s.active_sessions
    runtime_state = s.runtime_state
    shared_vision_embedder = s.shared_vision_embedder
    in_process_renderer = s.in_process_renderer
    _active_vision_geometry = s.model_info._active_vision_geometry
    _require_admin = s.access._require_admin
    _is_admin_profile = s.access._is_admin_profile
    _request_profile = s.access._request_profile

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        prof: RuntimeProfile | None = runtime_state.get("profile")
        return {
            "status": "ok",
            "code_version": code_version(),
            "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
            "webrtc_video_encoder": webrtc.video_encoder_name,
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
            "vision": {
                "classifier_backend": (
                    shared_vision_embedder.backend_name
                    if shared_vision_embedder is not None
                    else "pixel_diff"
                ),
                "avatar_awareness_mode": config.vision.avatar_awareness_mode,
                "geometry": _active_vision_geometry().to_dict(),
            },
            "loading_model": runtime_state.get("loading_model"),
            "drift_reasons": prof.drift_reasons if prof is not None else [],
            "profile_error": runtime_state.get("profile_error"),
            "system_presets": app_presets.status_list(),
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
        embedding_rows: list[dict[str, Any]] = []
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
                            "supports_system_media": m.supports_system_media,
                            "supports_video": m.supports_video,
                            "vision_patch_align_px": m.vision_patch_align_px,
                            "vision_min_pixels": m.vision_min_pixels,
                            "vision_native_grid_px": m.vision_native_grid_px,
                            "vision_temporal_patch_size": m.vision_temporal_patch_size,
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
                    p_lo, p_hi, p_max = m.tts_prosody_bounds
                    tts_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "voices": m.audio_voices,
                            "builtin_voices": m.audio_builtin_voices,
                            "registered_voices": m.audio_registered_voices,
                            "sample_rate": m.audio_sample_rate,
                            "tts_model_type": m.tts_model_type,
                            "supports_streaming": m.supports_tts_streaming,
                            "supports_voice_cloning": m.supports_voice_cloning,
                            "supports_ref_audio": bool(
                                (m.audio_engine or {}).get("supports_ref_audio")
                            ),
                            "supports_instruct": m.supports_tts_instruct,
                            "max_instruct_chars": m.tts_max_instruct_chars,
                            "supports_prosody": m.supports_tts_prosody,
                            "prosody_axes": m.tts_prosody_axes,
                            "prosody_weight_min": p_lo,
                            "prosody_weight_max": p_hi,
                            "max_prosody_axes": p_max,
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
                if m.supports_embedding:
                    embedding_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "runtime": m.engine_runtime,
                            "compute": m.embedding_compute,
                            "is_ane_embedding": m.is_ane_embedding,
                            "modalities": sorted(m.embedding_modalities),
                            "prompts": sorted(m.embedding_prompts),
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
            "embedding_models": embedding_rows,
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
            "tuned_fields": {sec: sorted(keys) for sec, keys in config.tuned_fields().items()},
            "tuned_overlay_ignored": runtime_state.get("tuned_overlay_ignored", []),
        }

    @app.post("/api/tune")
    async def trigger_tune(request: Request, req: TuneRequest) -> dict[str, Any]:
        _require_admin(request, "Only admins may re-tune live server models")
        # Probes run on the same single generation slot as live turns: they would stall the
        # caller's reply, and the contention would be measured as if it were the server's speed.
        if any(s["manager"].is_busy for s in active_sessions.values()):
            raise HTTPException(
                status_code=409,
                detail="A live turn is in progress; re-tune when the call is idle",
            )
        report = await run_empirical_tune(
            config,
            model_override=req.model,
            probe_vision=req.probe_vision,
            probe_tts=req.probe_tts,
            dry_run=req.dry_run,
        )
        runtime_state["profile"] = report.profile
        runtime_state["profile_error"] = None
        payload = report.to_dict()
        payload["report_lines"] = format_report_lines(report)
        payload["rendered_toml"] = render_tuned_toml(report)

        # `written_path` is unset for a dry run and in mock mode, where nothing was measured.
        if report.written_path:
            # Knobs each open session copied from the config when it started.
            session_knobs: dict[str, str] = {
                "first_chunk_min_chars": "orchestrator",
                "chunk_min_chars": "orchestrator",
                "chunk_max_chars": "orchestrator",
                "reasoning_effort": "heylook",
                "thinking_max_wait_seconds": "heylook",
            }
            before = {k: getattr(getattr(config, sec), k) for k, sec in session_knobs.items()}

            # Make the running config match what a restart would load (new overlay + Layer 1).
            # `live_apply` tells the caller which changes are in force now, which reach only
            # new sessions, and which need a restart.
            payload["live_apply"] = apply_tuned_sections_live(
                config, report.tuned_sections, report.profile
            )
            runtime_state["tuned_overlay_ignored"] = []

            for sess in list(active_sessions.values()):
                mgr: TurnManager = sess["manager"]
                for knob, sec in session_knobs.items():
                    now_val = getattr(getattr(config, sec), knob)
                    # Follow the config only where the session never diverged from it, so
                    # a value the user set live in X-Ray survives a re-tune.
                    if now_val != before[knob] and getattr(mgr, knob) == before[knob]:
                        setattr(mgr, knob, now_val)
                sync_fn = sess.get("emit_config")
                if sync_fn is not None:
                    try:
                        await sync_fn()
                    except Exception:
                        pass

        return payload

    @app.post("/api/webrtc/offer")
    async def webrtc_offer(request: Request, req: WebRTCOfferRequest) -> dict[str, str]:
        sess = active_sessions.get(req.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Unknown session_id: {req.session_id}")
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if not _is_admin_profile(caller) and sess.get("profile_id") != str(caller["id"]):
                raise HTTPException(status_code=403, detail="Cannot access another caller's WebRTC session")
        if not (config.orchestrator.prefer_webrtc and webrtc.available):
            raise HTTPException(
                status_code=503,
                detail="WebRTC unavailable on server (install with `uv sync --extra webrtc`)",
            )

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
                sess["session_state"]["transport_mode"] = "webrtc"
                if sess["session_state"].get("db_session_created"):
                    repo.update_session(sess["session_state"]["db_session_id"], transport_mode="webrtc")

        def _on_disconnected() -> None:
            if active_sessions.get(req.session_id) is sess:
                manager.set_media_bridge(None)
                sess["session_state"]["transport_mode"] = "ws_pts"
                if sess["session_state"].get("db_session_created"):
                    repo.update_session(sess["session_state"]["db_session_id"], transport_mode="ws_pts")

        answer = await webrtc.handle_offer(
            session_id=req.session_id,
            sdp=req.sdp,
            offer_type=req.type,
            bridge=bridge,
            on_mic_pcm16=on_mic_pcm16,
            ice_servers=config.orchestrator.ice_servers,
            on_connected=_on_connected,
            on_disconnected=_on_disconnected,
        )
        return answer

    @app.delete("/api/webrtc/{session_id}")
    async def webrtc_close(session_id: str, request: Request) -> dict[str, str]:
        sess = active_sessions.get(session_id)
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if sess is not None and not _is_admin_profile(caller) and sess.get("profile_id") != str(caller["id"]):
                raise HTTPException(status_code=403, detail="Cannot close another caller's WebRTC session")
            if sess is None and not _is_admin_profile(caller):
                return {"status": "not_active", "session_id": session_id}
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
    async def list_profiles(request: Request) -> dict[str, Any]:
        rows = repo.list_profiles()
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if not _is_admin_profile(caller):
                caller_id = str(caller["id"])
                rows = [
                    row
                    if str(row["id"]) == caller_id
                    else {k: v for k, v in row.items() if k not in ("email", "external_sub")}
                    for row in rows
                ]
        return {"profiles": rows, "auth_mode": config.auth.mode}

    @app.post("/api/profiles")
    async def create_profile(request: Request, req: ProfileCreateRequest) -> dict[str, Any]:
        _require_admin(request, "Creating caller profiles requires admin role")
        role = req.role if req.role in ("admin", "member", "kid") else "member"
        return repo.create_profile(display_name=req.display_name, role=role)

    @app.get("/api/blobs/{sha256}")
    async def get_blob(sha256: str) -> Response:
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise HTTPException(status_code=400, detail="Invalid blob hash")
        meta = blobs.get_metadata(sha256)
        path = blobs.get_path(sha256)
        if meta is None or path is None:
            raise HTTPException(status_code=404, detail="Blob not found")
        mime_type = str(meta["mime_type"])
        headers = (
            {"Content-Disposition": f'attachment; filename="{sha256}"'}
            if mime_type == "application/octet-stream"
            else None
        )
        return FileResponse(path, media_type=mime_type, headers=headers)
