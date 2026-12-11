"""Standalone RTX 4090 renderer microservice (`talking-head-renderer`).

Run this on your CUDA box:
    uv run talking-head-renderer --config talking-head.toml

Exposes:
- GET  /health    -> active backend, GPU info, allocated VRAM
- WS   /ws/render -> accepts RenderConfigureRequest / RenderChunkRequest / RenderAbortRequest,
                     streams back RenderedFrameEvent JSON frames with synced PCM16 slices.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from talking_head.config import RendererConfig, load_config
from talking_head.logging_setup import configure_logging, normalize_log_level, uvicorn_log_level
from talking_head.protocol import (
    BoundedIdSet,
    RenderAbortRequest,
    RenderChunkRequest,
    RenderConfigureRequest,
    RenderedIdleClipEvent,
)
from talking_head.renderer.base import AvatarBackend, create_renderer_backend, query_cuda_vram_mb

logger = logging.getLogger(__name__)


# How long a new connection waits for its own `configure` before it is shown the renderer's
# startup face. The orchestrator configures right after connecting, so it never waits this out.
UNCONFIGURED_GRACE_S = 2.0

# Queued by the grace timer: show the startup face to a connection that never configured.
_SHOW_DEFAULT_FACE = object()


def create_renderer_app(config: RendererConfig) -> FastAPI:
    backend: AvatarBackend = create_renderer_backend(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await backend.warmup()
        yield
        await backend.aclose()

    app = FastAPI(title="talking-head-renderer", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "ok",
            "backend": backend.name,
            "target_fps": config.target_fps,
            "vram_mb": query_cuda_vram_mb(),
        }
        if hasattr(backend, "pose_bank_stats"):
            payload["pose_bank"] = backend.pose_bank_stats()
        return payload

    @app.websocket("/ws/render")
    async def ws_render(ws: WebSocket) -> None:
        await ws.accept()
        send_lock = asyncio.Lock()
        chunk_queue: asyncio.Queue[Any] = asyncio.Queue()
        aborted_turns = BoundedIdSet(256)
        speaking_turns: set[str] = set()
        current_turn_id: str | None = None
        current_render_task: asyncio.Task[None] | None = None
        configuring = False
        disconnected = False
        conn_pose_key: str | None = None
        # Nothing is drawn for a connection until it has a face of its own (or, if it never
        # names one, the startup face). Drawing straight away used the pose another connection
        # configured last, so a new call showed someone else's face until its own was ready.
        has_face = False
        configure_seen = False
        pose_gen = 0
        sent_idle_clip_key = ""
        idle_clip_lock = asyncio.Lock()

        def _adopt_pose(key: str | None) -> None:
            nonlocal conn_pose_key, pose_gen
            if key is None or key == conn_pose_key:
                return
            backend.pin_pose_key(key)
            if conn_pose_key is not None:
                backend.unpin_pose_key(conn_pose_key)
            conn_pose_key = key
            pose_gen += 1

        async def _default_face_after_grace() -> None:
            await asyncio.sleep(UNCONFIGURED_GRACE_S)
            if not configure_seen and not disconnected:
                await chunk_queue.put(_SHOW_DEFAULT_FACE)

        def _pose_kwargs() -> dict[str, str]:
            return {"pose_key": conn_pose_key} if conn_pose_key is not None else {}

        async def send_json_safe(payload: str) -> None:
            nonlocal disconnected
            if disconnected:
                return
            async with send_lock:
                if disconnected:
                    return
                try:
                    await ws.send_text(payload)
                except (WebSocketDisconnect, RuntimeError):
                    disconnected = True

        async def sync_idle_clip() -> None:
            nonlocal sent_idle_clip_key
            async with idle_clip_lock:
                if disconnected:
                    return
                clip = backend.get_idle_clip(**_pose_kwargs())
                cur_key = clip.pose_key if (clip is not None and clip.frames_b64) else ""
                if cur_key != sent_idle_clip_key:
                    payload = (
                        clip
                        if cur_key
                        else RenderedIdleClipEvent(pose_key="", frames_b64=[], backend=backend.name)
                    )
                    await send_json_safe(payload.model_dump_json())
                    if not disconnected:
                        sent_idle_clip_key = cur_key

        async def render_one_chunk(req: RenderChunkRequest) -> None:
            pcm = base64.b64decode(req.pcm16_b64) if req.pcm16_b64 else b""
            async for frame in backend.render_audio_chunk(
                turn_id=req.turn_id,
                chunk_index=req.chunk_index,
                pcm16=pcm,
                sample_rate=req.sample_rate,
                text=req.text,
                is_final=req.is_final,
                **_pose_kwargs(),
            ):
                if req.turn_id in aborted_turns or disconnected:
                    break
                await send_json_safe(frame.model_dump_json())

        async def _show_own_or_default_face() -> None:
            frame = await backend.render_idle_frame(0, **_pose_kwargs())
            await send_json_safe(frame.model_dump_json())
            await sync_idle_clip()

        async def _handle_request(req: Any) -> None:
            nonlocal current_turn_id, current_render_task, configuring, has_face, pose_gen
            if req is _SHOW_DEFAULT_FACE:
                if not has_face:
                    _adopt_pose(backend.default_pose_key())
                    has_face = True
                    await _show_own_or_default_face()
                return
            if isinstance(req, RenderConfigureRequest):
                configuring = True
                pose_gen += 1
                try:
                    new_key = await backend.configure(
                        portrait_b64=req.portrait_b64,
                        persona_id=req.persona_id,
                        show_inpaint_box=req.show_inpaint_box,
                    )
                    if new_key is not None:
                        _adopt_pose(new_key)
                    elif conn_pose_key is None:
                        # A configure that named no portrait (only the inpaint overlay,
                        # say) still must not fall through to another call's face.
                        _adopt_pose(backend.default_pose_key())
                    has_face = True
                    await _show_own_or_default_face()
                finally:
                    configuring = False
                return
            if req.turn_id in aborted_turns:
                speaking_turns.discard(req.turn_id)
                return

            current_turn_id = req.turn_id
            speaking_turns.add(req.turn_id)
            current_render_task = asyncio.create_task(render_one_chunk(req))
            failed = False
            try:
                await current_render_task
            except asyncio.CancelledError:
                if disconnected:
                    raise
            except Exception:
                failed = True
                raise
            finally:
                current_render_task = None
                current_turn_id = None
                # A failed chunk ends its turn: left in `speaking_turns`, the idle loop would
                # wait on a turn that never finishes and the face would freeze.
                if failed or req.is_final or req.turn_id in aborted_turns:
                    speaking_turns.discard(req.turn_id)

        async def worker_loop() -> None:
            """Strict FIFO consumer: guarantees in-order frames and zero CUDA races.

            One failing request is logged and skipped. Letting it end this task stopped the
            connection's frames for good, with nothing in the log to say why.
            """
            nonlocal has_face
            try:
                while True:
                    req = await chunk_queue.get()
                    if req is None:
                        break
                    try:
                        await _handle_request(req)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception(
                            "Renderer request failed (%s); connection continues",
                            "configure" if isinstance(req, RenderConfigureRequest)
                            else "startup face" if req is _SHOW_DEFAULT_FACE
                            else f"audio chunk turn={getattr(req, 'turn_id', '?')}",
                        )
                        if not has_face and not disconnected:
                            # A connection whose first configure failed would otherwise stay
                            # blank; show the startup face rather than nothing.
                            try:
                                _adopt_pose(backend.default_pose_key())
                                has_face = True
                                await _show_own_or_default_face()
                            except Exception:
                                logger.exception("Renderer startup-face fallback failed")
            except asyncio.CancelledError:
                if current_render_task is not None and not current_render_task.done():
                    current_render_task.cancel()
                raise

        async def idle_loop() -> None:
            frame_idx = 1
            last_err_s = 0.0
            last_err_msg = ""
            suppressed_errs = 0
            try:
                while not disconnected:
                    await asyncio.sleep(0.25)
                    if has_face and not speaking_turns and chunk_queue.empty() and not configuring:
                        try:
                            gen_before = pose_gen
                            pose_kw = _pose_kwargs()
                            await backend.step_idle_bake(**pose_kw)
                            if pose_gen != gen_before or configuring:
                                continue
                            await sync_idle_clip()
                            idle_frame = await backend.render_idle_frame(frame_idx, **pose_kw)
                            if pose_gen != gen_before or configuring:
                                continue
                            frame_idx += 1
                            await send_json_safe(idle_frame.model_dump_json())
                            last_err_msg = ""
                            suppressed_errs = 0
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            now_err = time.monotonic()
                            err_msg = str(exc)
                            if err_msg != last_err_msg or (now_err - last_err_s) >= 30.0:
                                logger.warning(
                                    "Renderer idle tick failed (suppressed=%d): %s",
                                    suppressed_errs,
                                    exc,
                                    exc_info=True,
                                )
                                last_err_s = now_err
                                last_err_msg = err_msg
                                suppressed_errs = 0
                            else:
                                suppressed_errs += 1
            except asyncio.CancelledError:
                raise

        # The first frame is sent once this connection has a face (its configure, or the
        # startup face after the grace period), not immediately with whatever face is current.
        worker_task = asyncio.create_task(worker_loop())
        idle_task = asyncio.create_task(idle_loop())
        grace_task = asyncio.create_task(_default_face_after_grace())

        try:
            while True:
                raw = await ws.receive_text()
                data = json.loads(raw)
                msg_type = data.get("type")

                if msg_type == "configure":
                    cfg_req = RenderConfigureRequest.model_validate(data)
                    configure_seen = True
                    await chunk_queue.put(cfg_req)
                elif msg_type == "audio_chunk":
                    chunk_req = RenderChunkRequest.model_validate(data)
                    if chunk_req.turn_id not in aborted_turns:
                        speaking_turns.add(chunk_req.turn_id)
                        await chunk_queue.put(chunk_req)
                elif msg_type == "abort":
                    abort_req = RenderAbortRequest.model_validate(data)
                    logger.info("Renderer WS abort turn=%s", abort_req.turn_id)
                    aborted_turns.add(abort_req.turn_id)
                    speaking_turns.discard(abort_req.turn_id)
                    await backend.abort(abort_req.turn_id, **_pose_kwargs())
                    if (
                        current_turn_id == abort_req.turn_id
                        and current_render_task is not None
                        and not current_render_task.done()
                    ):
                        current_render_task.cancel()
        except WebSocketDisconnect:
            pass
        finally:
            disconnected = True
            grace_task.cancel()
            idle_task.cancel()
            worker_task.cancel()
            for t in (grace_task, idle_task, worker_task):
                try:
                    await t
                except asyncio.CancelledError:
                    pass
            if conn_pose_key is not None:
                backend.unpin_pose_key(conn_pose_key)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="talking-head RTX 4090 renderer worker")
    parser.add_argument("--config", type=str, default=None, help="Path to talking-head.toml")
    parser.add_argument("--backend", type=str, default=None, choices=["mock", "musetalk", "flashhead_lite"])
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", type=str, default=None, help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument("--log-file", type=str, default=None, help="Optional rotating log file path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    lvl = normalize_log_level(args.log_level or getattr(cfg.logging, "level", None))
    log_file = args.log_file or getattr(cfg.logging, "log_file", None)
    if lvl == "DEBUG":
        os.environ.setdefault("TORCH_LOGS", "recompiles")
    configure_logging(level=lvl, log_file=log_file or None, component="renderer")

    rcfg = cfg.renderer
    if args.backend:
        rcfg.backend = args.backend  # type: ignore[assignment]
    if args.host:
        rcfg.host = args.host
    if args.port:
        rcfg.port = args.port

    app = create_renderer_app(rcfg)
    uvicorn.run(
        app,
        host=rcfg.host,
        port=rcfg.port,
        log_level=uvicorn_log_level(lvl),
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
