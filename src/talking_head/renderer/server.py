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
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from talking_head.config import RendererConfig, load_config
from talking_head.logging_setup import configure_logging, normalize_log_level, uvicorn_log_level
from talking_head.protocol import (
    RenderAbortRequest,
    RenderChunkRequest,
    RenderConfigureRequest,
    RenderedFrameEvent,
    RenderedIdleClipEvent,
)
from talking_head.renderer.base import AvatarBackend, create_renderer_backend, query_cuda_vram_mb
from talking_head.renderer.connection import UNCONFIGURED_GRACE_S, RenderConnection

logger = logging.getLogger(__name__)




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
        conn: RenderConnection

        async def send_json_safe(payload: str) -> None:
            if conn.closed:
                return
            async with send_lock:
                if conn.closed:
                    return
                try:
                    await ws.send_text(payload)
                except (WebSocketDisconnect, RuntimeError):
                    conn.mark_disconnected()

        async def send_event(event: RenderedFrameEvent | RenderedIdleClipEvent) -> None:
            await send_json_safe(event.model_dump_json())

        conn = RenderConnection(
            backend, send_frame=send_event, send_idle_clip=send_event, grace_s=UNCONFIGURED_GRACE_S
        )
        conn.start()
        try:
            while True:
                data = json.loads(await ws.receive_text())
                msg_type = data.get("type")
                if msg_type == "configure":
                    conn.configure(RenderConfigureRequest.model_validate(data))
                elif msg_type == "audio_chunk":
                    conn.audio_chunk(RenderChunkRequest.model_validate(data))
                elif msg_type == "abort":
                    abort_req = RenderAbortRequest.model_validate(data)
                    logger.info("Renderer WS abort turn=%s", abort_req.turn_id)
                    await conn.abort(abort_req.turn_id)
        except WebSocketDisconnect:
            pass
        finally:
            await conn.close()

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="talking-head RTX 4090 renderer worker")
    parser.add_argument("--config", type=str, default=None, help="Path to talking-head.toml")
    parser.add_argument("--backend", type=str, default=None, choices=["mock", "flashhead_lite"])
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
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
