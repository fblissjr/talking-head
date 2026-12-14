"""FastAPI + WebSocket orchestrator server (`talking-head`).

Run locally in zero-GPU demo mode (orchestrator + in-process mock renderer + X-Ray UI):
    uv run talking-head --mock

Run connected to your Mac heylookitsanllm + RTX 4090 renderer:
    uv run talking-head --config talking-head.toml
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from talking_head.auth import AuthError, RequestAuthResolver
from talking_head.background import spawn
from talking_head.clients.heylook import (
    build_heylook_headers,
    create_llm_client,
)
from talking_head.clients.stt import create_stt_client
from talking_head.clients.tts import create_tts_client
from talking_head.config import AppConfig, StorageConfig, load_config
from talking_head.db import BlobStore, Database, Repository
from talking_head.db.cleanup import cleanup_stored_media, delete_remote_voices
from talking_head.logging_setup import configure_logging, normalize_log_level, uvicorn_log_level
from talking_head.orchestrator.app_presets import AppPresetRegistry
from talking_head.orchestrator.call_registry import CallRegistry
from talking_head.orchestrator.call_session import CallSession
from talking_head.orchestrator.decisions_audio import (
    DecisionsAudioObserver,
    load_audio_probe_catalog,
)
from talking_head.orchestrator.decisions_vision import (
    FailoverVisionEmbedder,
    HeylookAneEmbeddingAdapter,
    LocalCudaEmbeddingGemma2,
    VisionEmbedder,
    load_probe_catalog,
)
from talking_head.orchestrator.dreamer import MemoryDreamer
from talking_head.orchestrator.routes import admin_sql as admin_sql_routes
from talking_head.orchestrator.routes import characters as characters_routes
from talking_head.orchestrator.routes import history as history_routes
from talking_head.orchestrator.routes import system as system_routes
from talking_head.orchestrator.routes import voices as voices_routes
from talking_head.orchestrator.routes import workshop as workshop_routes
from talking_head.orchestrator.services import (
    AppServices,
    access,
    characters,
    live_sessions,
    model_info,
    presets,
    voices,
)
from talking_head.orchestrator.vad import load_shared_vad_sessions
from talking_head.transport.webrtc import WebRTCManager
from talking_head.tuner import (
    apply_runtime_profile,
    discard_tuned_overlay,
    overlay_stale_reasons,
    resolve_runtime_profile,
)
from talking_head.version import code_version

logger = logging.getLogger(__name__)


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
    calls = CallRegistry()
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
                vision_tokens=config.vision.embedding_vision_tokens,
                min_free_vram_mb=config.vision.classifier_min_free_vram_mb,
                enable_audio_tower=config.vision.embedding_enable_audio_tower,
            )
            if llm.supports_remote_embeddings:
                ane_emb = HeylookAneEmbeddingAdapter(
                    llm,
                    prompt_name=config.vision.embedding_prompt_name,
                    dimensions=config.vision.embedding_dimensions,
                    preferred_vision_tokens=config.vision.embedding_vision_tokens,
                )
                shared_vision_embedder = FailoverVisionEmbedder(local_emb, ane_emb)
            else:
                shared_vision_embedder = local_emb
        elif config.vision.classifier_backend == "heylook_ane" and llm.supports_remote_embeddings:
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
    app_presets = AppPresetRegistry()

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
            and llm.supports_presets
        ):
            await app_presets.ensure_synced(llm, seed_missing=True, timeout_seconds=3.0)

    dreamer = MemoryDreamer(
        repo=repo,
        llm=llm,
        model_getter=lambda: config.heylook.model or None,
        is_busy_fn=calls.any_busy,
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
        calls=calls,
        runtime_state=runtime_state,
        shared_vision_embedder=shared_vision_embedder,
        resolved_data_dir=resolved_data_dir,
        in_process_renderer=in_process_renderer,
        dreamer=dreamer,
        ensure_system_presets_synced=_ensure_system_presets_synced,
        probe_catalog=probe_catalog,
        shared_audio_observer=shared_audio_observer,
        dream_tasks=dream_tasks,
        shared_vad=shared_vad,
    )
    services.access = access.build(services)
    services.live_sessions = live_sessions.build(services)
    services.model_info = model_info.build(services)
    services.voices = voices.build(services)
    services.characters = characters.build(services)
    services.presets = presets.build(services)
    _supports_vision_model = services.model_info._supports_vision_model
    _active_vision_geometry = services.model_info._active_vision_geometry

    async def _preload_model_bg(model_id: str) -> None:
        if not llm.supports_model_preload:
            return
        runtime_state["loading_model"] = model_id
        await calls.broadcast({"type": "model_loading", "model": model_id})
        try:
            _, loaded_now, elapsed_ms = await llm.ensure_model_loaded(
                model_id, warm=True, warm_vision=_supports_vision_model(model_id)
            )
            profile = await resolve_runtime_profile(config, llm=llm, model_override=model_id)
            applied = apply_runtime_profile(config, profile)
            runtime_state["profile"] = profile
            runtime_state["auto_applied"].update(applied)
            geom = _active_vision_geometry(model_id)
            calls.set_vision_geometry(geom)
            await calls.broadcast(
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
            await calls.broadcast(
                {"type": "error", "message": f"Model preload failed ({model_id}): {exc}"}
            )
        finally:
            if runtime_state["loading_model"] == model_id:
                runtime_state["loading_model"] = None

    async def _preload_audio_models_bg(model_ids: list[str]) -> None:
        """Warm-load heylook STT/TTS models into the isolated non-evicting audio worker."""
        if not llm.supports_model_preload:
            return
        for mid in model_ids:
            try:
                await llm.ensure_model_loaded(mid, warm=True)
            except Exception as exc:
                await calls.broadcast(
                    {"type": "error", "message": f"Audio model preload failed ({mid}): {exc}"}
                )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.migrate()
        repo.seed_defaults()
        reaped = repo.reap_stale_workflows()
        if reaped["reaped_dream_jobs"] or reaped["abandoned_guided_sessions"]:
            logger.info(
                "Startup workflow reaper: dream_jobs=%d guided_sessions=%d",
                reaped["reaped_dream_jobs"],
                reaped["abandoned_guided_sessions"],
            )
        purged = repo.purge_ephemeral_sessions()
        if purged["purged_sessions"] or purged["purged_turns"]:
            logger.info(
                "Startup ephemeral purge: sessions=%d turns=%d wal_busy=%d",
                purged["purged_sessions"],
                purged["purged_turns"],
                purged["wal_busy"],
            )
        closed_orphans = repo.close_orphaned_sessions()
        if closed_orphans:
            logger.info("Startup closed %d orphaned open session(s)", closed_orphans)
        if config.storage.cleanup_on_start:
            try:
                plan = await asyncio.to_thread(cleanup_stored_media, db, blobs.blobs_dir)
                if plan.remote_voices:
                    await delete_remote_voices(llm, plan.remote_voices)
            except Exception:
                logger.exception("Stored media cleanup failed; startup continues")
        if config.vad.backend == "silero_smart_turn":
            sil_sess, st_runner = await asyncio.to_thread(load_shared_vad_sessions, config.vad)
            shared_vad["silero_session"] = sil_sess
            shared_vad["smart_turn"] = st_runner
        audio_preload_task: asyncio.Task[None] | None = None
        if config.heylook.backend != "mock" and config.orchestrator.auto_tune_runtime:
            try:
                hl_client = llm if llm.supports_model_catalog else None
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

                if config.heylook.preload_on_start and llm.supports_model_preload:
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
                        audio_preload_task = asyncio.create_task(
                            _preload_audio_models_bg(cold_audio)
                        )
            except Exception as exc:
                logger.warning("Runtime profile startup error: %s", exc)
                runtime_state["profile_error"] = str(exc)

        if (
            config.heylook.backend != "mock"
            and _want_system_presets_sync()
            and llm.supports_presets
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
        await calls.close_all(code=1012, reason="server_shutdown")
        for task in (
            runtime_state.get("preload_task"),
            audio_preload_task,
            vision_warm_task,
        ):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        try:
            await dreamer.abort_active()
        except Exception as exc:
            logger.debug("Shutdown dreamer.abort_active failed: %s", exc)
        for _ in range(3):
            if not dream_tasks:
                break
            batch = list(dream_tasks)
            dream_tasks.clear()
            for task in batch:
                if not task.done():
                    task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(*batch, return_exceptions=True),
                    timeout=3.0,
                )
            except TimeoutError:
                logger.warning(
                    "Timed out waiting for %d background dream task(s) on shutdown",
                    len(batch),
                )
                break
        await calls.wait_all_closed(timeout=1.5)
        await webrtc.aclose()
        if shared_vision_embedder is not None:
            try:
                await shared_vision_embedder.aclose()
            except Exception as exc:
                logger.debug("shared_vision_embedder.aclose failed: %s", exc)
        await llm.aclose()
        await clients["stt"].aclose()
        await clients["tts"].aclose()
        try:
            purged = repo.purge_ephemeral_sessions()
            if purged["purged_sessions"] or purged["purged_turns"]:
                logger.info(
                    "Shutdown ephemeral purge: sessions=%d turns=%d wal_busy=%d",
                    purged["purged_sessions"],
                    purged["purged_turns"],
                    purged["wal_busy"],
                )
        except Exception as exc:
            logger.warning("Shutdown ephemeral purge failed: %s", exc)
        db.close()
        if temp_data_dir is not None and temp_data_dir.exists():
            shutil.rmtree(temp_data_dir, ignore_errors=True)

    app = FastAPI(title="talking-head", lifespan=lifespan)
    app.state.services = services
    app.state.calls = calls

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
        if (
            request.method.upper() not in ("GET", "HEAD", "OPTIONS")
            and not auth_resolver.is_same_origin(request)
        ):
            return _apply_security_headers(
                JSONResponse({"detail": "Cross-origin request rejected"}, status_code=403),
                request.url.path,
            )
        response = await call_next(request)
        return _apply_security_headers(response, request.url.path)

    system_routes.register(app, services)
    history_routes.register(app, services)
    services.voice_catalog = voices_routes.register(app, services)
    workshop_routes.register(app, services)
    characters_routes.register(app, services)
    admin_sql_routes.register(app, services)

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

        if not auth_resolver.is_same_origin(ws):
            logger.warning("Rejected cross-origin WebSocket session")
            await ws.close(code=4403)
            return

        await ws.accept()
        await CallSession(ws, profile, services).run()

    return app


# Caddy's default reverse_proxy upstream keepalive idle timeout is 2m (120s); stay above
# it so uvicorn does not race Caddy closing an idle socket first.
UVICORN_TIMEOUT_KEEP_ALIVE = 130
UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN = 8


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
        timeout_graceful_shutdown=UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN,
    )


if __name__ == "__main__":
    main()
