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
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from talking_head.clients.heylook import create_llm_client
from talking_head.clients.renderer_client import (
    InProcessRendererClient,
    RendererClient,
    WebSocketRendererClient,
)
from talking_head.clients.stt import create_stt_client
from talking_head.clients.tts import create_tts_client
from talking_head.config import AppConfig, load_config
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vad import TurnEndpointDetector
from talking_head.protocol import DEFAULT_PERSONAS, Persona
from talking_head.renderer.base import create_renderer_backend
from talking_head.transport.webrtc import MediaSyncBridge, WebRTCManager


class WebRTCOfferRequest(BaseModel):
    session_id: str
    sdp: str
    type: str = "offer"


def _find_web_dir() -> Path:
    here = Path(__file__).resolve()
    for candidate in (
        here.parents[3] / "web",  # editable checkout: repo/web
        Path.cwd() / "web",
    ):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Could not locate web/ directory")


def create_orchestrator_app(config: AppConfig, *, in_process_renderer: bool = False) -> FastAPI:
    web_dir = _find_web_dir()
    llm = create_llm_client(config.heylook)
    stt = create_stt_client(config.stt)
    tts = create_tts_client(config.tts)
    webrtc = WebRTCManager()
    active_sessions: dict[str, dict[str, Any]] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await webrtc.aclose()
        await llm.aclose()
        await stt.aclose()
        await tts.aclose()

    app = FastAPI(title="talking-head", lifespan=lifespan)

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return {
            "status": "ok",
            "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
            "backends": {
                "llm": {"backend": config.heylook.backend, "base_url": config.heylook.base_url, "model": config.heylook.model or "(auto)"},
                "stt": {"backend": config.stt.backend, "base_url": config.stt.base_url, "model": config.stt.model},
                "tts": {"backend": config.tts.backend, "base_url": config.tts.base_url, "model": config.tts.model},
                "vad": {"backend": config.vad.backend, "silence_ms": config.vad.silence_ms},
                "renderer": {
                    "mode": "in_process" if in_process_renderer else "remote_ws",
                    "backend": config.renderer.backend,
                    "ws_url": config.renderer.ws_url,
                },
            },
            "thinking_enabled": config.heylook.thinking_enabled,
        }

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
        answer = await webrtc.handle_offer(
            session_id=req.session_id,
            sdp=req.sdp,
            offer_type=req.type,
            bridge=bridge,
            on_mic_pcm16=on_mic_pcm16,
        )
        manager.set_media_bridge(bridge)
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
        return [p.model_dump() for p in DEFAULT_PERSONAS.values()]

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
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

        default_persona = DEFAULT_PERSONAS.get(
            config.orchestrator.default_persona, DEFAULT_PERSONAS["teacher"]
        )
        manager = TurnManager(
            llm=llm,
            stt=stt,
            tts=tts,
            renderer=renderer,
            emit=emit,
            persona=default_persona,
            thinking_enabled=config.heylook.thinking_enabled,
            thinking_budget_tokens=config.heylook.thinking_budget_tokens,
            vision_enabled=False,
            chunking_enabled=config.orchestrator.chunking_enabled,
            show_inpaint_box=config.renderer.show_inpaint_box,
            model=config.heylook.model or None,
        )
        vad = TurnEndpointDetector(config.vad)
        bridge = MediaSyncBridge(target_fps=config.renderer.target_fps)

        async def process_mic_pcm16(pcm: bytes) -> None:
            playing = manager.is_speaking_playback(grace_ms=config.vad.barge_in_grace_ms)
            for vad_ev in vad.push_pcm16(pcm, speaking_playback=playing):
                if vad_ev.kind == "rms":
                    await emit({"type": "vad_rms", "rms": vad_ev.rms, "speaking": vad.is_speaking})
                elif vad_ev.kind == "speech_start":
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
        }

        try:
            await renderer.connect(manager.on_renderer_frame)
        except Exception as exc:
            active_sessions.pop(session_id, None)
            await emit({"type": "error", "message": f"Renderer connection failed: {exc}"})
            await ws.close()
            return

        await emit(
            {
                "type": "session_ready",
                "session_id": session_id,
                "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
                "persona": manager.persona.model_dump(),
                "thinking_enabled": manager.thinking_enabled,
                "vision_enabled": manager.vision_enabled,
                "chunking_enabled": manager.chunking_enabled,
                "show_inpaint_box": manager.show_inpaint_box,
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
                        await manager.start_audio_turn(pcm, sample_rate=sr)

                elif mtype == "webcam_frame":
                    manager.update_webcam_frame(msg.get("jpeg_b64") or "")

                elif mtype == "abort":
                    await manager.abort_active_turn(reason="manual_interrupt")

                elif mtype == "reset_history":
                    await manager.abort_active_turn(reason="reset")
                    manager.clear_history()
                    await emit({"type": "history_cleared"})

                elif mtype == "set_config":
                    if "thinking_enabled" in msg:
                        manager.thinking_enabled = bool(msg["thinking_enabled"])
                    if "vision_enabled" in msg:
                        manager.vision_enabled = bool(msg["vision_enabled"])
                    if "chunking_enabled" in msg:
                        manager.chunking_enabled = bool(msg["chunking_enabled"])
                    if "show_inpaint_box" in msg:
                        manager.show_inpaint_box = bool(msg["show_inpaint_box"])
                        await renderer.configure(show_inpaint_box=manager.show_inpaint_box)
                    if "persona_id" in msg and msg["persona_id"] in DEFAULT_PERSONAS:
                        manager.set_persona(DEFAULT_PERSONAS[msg["persona_id"]])
                        await renderer.configure(persona_id=manager.persona.id)
                    if "system_prompt" in msg and isinstance(msg["system_prompt"], str):
                        updated = manager.persona.model_copy(
                            update={"system_prompt": msg["system_prompt"]}
                        )
                        manager.set_persona(updated)
                    if "portrait_b64" in msg:
                        await renderer.configure(portrait_b64=msg["portrait_b64"])
                    await emit(
                        {
                            "type": "config_updated",
                            "persona": manager.persona.model_dump(),
                            "thinking_enabled": manager.thinking_enabled,
                            "vision_enabled": manager.vision_enabled,
                            "chunking_enabled": manager.chunking_enabled,
                            "show_inpaint_box": manager.show_inpaint_box,
                        }
                    )
        except WebSocketDisconnect:
            pass
        finally:
            disconnected = True
            active_sessions.pop(session_id, None)
            manager.set_media_bridge(None)
            await webrtc.close_session(session_id)
            await manager.abort_active_turn(reason="disconnect", notify=False)
            await renderer.aclose()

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
    args = parser.parse_args()

    cfg = load_config(args.config, mock=args.mock)
    if args.host:
        cfg.orchestrator.host = args.host
    if args.port:
        cfg.orchestrator.port = args.port

    app = create_orchestrator_app(
        cfg,
        in_process_renderer=(args.mock or args.in_process_renderer),
    )
    uvicorn.run(app, host=cfg.orchestrator.host, port=cfg.orchestrator.port)


if __name__ == "__main__":
    main()
