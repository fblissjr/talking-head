import base64
import json

import numpy as np
from fastapi.testclient import TestClient

from talking_head.config import AppConfig, RendererConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.renderer.server import create_renderer_app


def test_renderer_ws_streams_frames_and_health() -> None:
    app = create_renderer_app(RendererConfig(backend="mock", target_fps=15))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["backend"] == "mock"

        with client.websocket_connect("/ws/render") as ws:
            # Initial idle frame on connect
            idle = json.loads(ws.receive_text())
            assert idle["type"] == "frame"
            assert idle["is_idle"] is True
            assert idle["jpeg_b64"]

            # Send 0.2s PCM16 chunk at 24 kHz
            pcm = (np.ones(4800, dtype="<i2") * 4000).tobytes()
            ws.send_text(
                json.dumps(
                    {
                        "type": "audio_chunk",
                        "turn_id": "t1",
                        "chunk_index": 0,
                        "sample_rate": 24000,
                        "pcm16_b64": base64.b64encode(pcm).decode("ascii"),
                        "text": "hello",
                        "is_final": True,
                    }
                )
            )
            frames = []
            while True:
                msg = json.loads(ws.receive_text())
                if msg["type"] == "frame" and not msg["is_idle"]:
                    frames.append(msg)
                    if msg["is_chunk_final"]:
                        break
            assert len(frames) >= 2
            assert frames[0]["turn_id"] == "t1"
            assert frames[0]["pcm16_b64"]


def test_orchestrator_status_and_ws_text_turn() -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True)
    with TestClient(app) as client:
        status = client.get("/api/status")
        assert status.status_code == 200
        body = status.json()
        assert body["backends"]["llm"]["backend"] == "mock"
        assert body["backends"]["renderer"]["mode"] == "in_process"

        with client.websocket_connect("/ws/session") as ws:
            ready = json.loads(ws.receive_text())
            assert ready["type"] == "session_ready"

            ws.send_text(json.dumps({"type": "text_turn", "text": "Hello Babushka"}))
            seen_types = set()
            for _ in range(200):
                ev = json.loads(ws.receive_text())
                seen_types.add(ev["type"])
                if ev["type"] == "turn_complete":
                    assert ev["metrics"]["e2e_first_frame_ms"] is not None
                    break
            assert "turn_start" in seen_types
            assert "llm_text" in seen_types
            assert "tts_clause" in seen_types
            assert "turn_complete" in seen_types


def test_orchestrator_clean_disconnect_mid_turn() -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True)
    with TestClient(app) as client:
        assert client.get("/favicon.ico").status_code == 204
        with client.websocket_connect("/ws/session") as ws:
            ready = json.loads(ws.receive_text())
            assert ready["type"] == "session_ready"
            ws.send_text(json.dumps({"type": "text_turn", "text": "Interrupt by closing tab"}))
            # Receive just the start of the turn and immediately close the socket
            ev = json.loads(ws.receive_text())
            assert ev["type"] in {"frame", "turn_start", "stt_result"}

