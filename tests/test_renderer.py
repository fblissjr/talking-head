import base64
import io
import json
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from talking_head.config import AppConfig, RendererConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.renderer.server import create_renderer_app


def test_renderer_ws_streams_frames_and_health(monkeypatch: Any) -> None:
    monkeypatch.setattr("talking_head.renderer.server.UNCONFIGURED_GRACE_S", 0.02)
    monkeypatch.setattr("talking_head.renderer.connection.IDLE_TICK_S", 0.02)
    app = create_renderer_app(RendererConfig(backend="mock", target_fps=15))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["backend"] == "mock"

        with client.websocket_connect("/ws/render") as ws:
            # A client that never configures still gets the startup face after the grace period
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
            assert frames[0]["pts_ms"] == 0.0
            assert frames[-1]["pts_ms"] > frames[0]["pts_ms"]
            assert frames[-1]["is_turn_final"] is True


def test_renderer_ws_preserves_fifo_order_and_inpaint_box_overlay() -> None:
    app = create_renderer_app(RendererConfig(backend="mock", target_fps=25))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws:
            # The first frame waits for the connection's configure, so it already carries it.
            ws.send_text(json.dumps({"type": "configure", "show_inpaint_box": True}))
            cfg_idle = json.loads(ws.receive_text())
            assert cfg_idle["inpaint_bbox"] is not None
            assert len(cfg_idle["inpaint_bbox"]) == 4

            pcm = (np.ones(2400, dtype="<i2") * 5000).tobytes()  # 0.1s at 24 kHz
            b64 = base64.b64encode(pcm).decode("ascii")
            for idx in range(3):
                ws.send_text(
                    json.dumps(
                        {
                            "type": "audio_chunk",
                            "turn_id": "fifo1",
                            "chunk_index": idx,
                            "sample_rate": 24000,
                            "pcm16_b64": b64,
                            "is_final": (idx == 2),
                        }
                    )
                )

            frames = []
            while True:
                msg = json.loads(ws.receive_text())
                if msg["type"] == "frame" and not msg["is_idle"]:
                    frames.append(msg)
                    if msg["is_turn_final"]:
                        break

            chunk_indices = [f["chunk_index"] for f in frames]
            pts_values = [f["pts_ms"] for f in frames]
            assert chunk_indices == sorted(chunk_indices)
            assert pts_values == sorted(pts_values)
            assert pts_values[-1] > pts_values[0]
            assert all(f["inpaint_bbox"] is not None for f in frames)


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
            assert len(app.state.calls.all()) == 1
            ws.send_text(json.dumps({"type": "text_turn", "text": "Interrupt by closing tab"}))
            ev = json.loads(ws.receive_text())
            assert ev["type"] in {"frame", "turn_start", "stt_result"}
        # Closing the socket mid-turn must cleanly unregister the live call session.
        assert app.state.calls.all() == []



def _solid_b64(rgb: tuple[int, int, int]) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), rgb).save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _first_frame_rgb(ws: Any) -> tuple[int, int, int]:
    from PIL import Image

    while (msg := ws.receive_json()).get("type") != "frame":
        pass
    img = Image.open(io.BytesIO(base64.b64decode(msg["jpeg_b64"]))).convert("RGB")
    r, g, b = np.asarray(img).reshape(-1, 3).mean(0)
    return int(r), int(g), int(b)


def test_new_connection_never_shows_another_connections_face(monkeypatch: Any) -> None:
    """The renderer is shared: one call's portrait must not leak into the next call's video."""
    monkeypatch.setattr("talking_head.renderer.server.UNCONFIGURED_GRACE_S", 0.2)
    app = create_renderer_app(RendererConfig(backend="mock", target_fps=25))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as a:
            a.send_text(json.dumps({"type": "configure", "persona_id": "red", "portrait_b64": _solid_b64((220, 20, 20))}))
            assert _first_frame_rgb(a)[0] > 200, "A's first frame is already A's own face"

            with client.websocket_connect("/ws/render") as b:
                b.send_text(json.dumps({"type": "configure", "persona_id": "green", "portrait_b64": _solid_b64((20, 200, 20))}))
                r, g, _ = _first_frame_rgb(b)
                assert g > 180 and r < 60, "B's first frame is B's face, not A's"

            # A connection that never configures gets the startup face, not the last one used.
            with client.websocket_connect("/ws/render") as d:
                r, g, b_ = _first_frame_rgb(d)
                assert max(r, g, b_) - min(r, g, b_) < 40, f"expected the grey startup face, got {(r, g, b_)}"


def test_a_failing_request_is_logged_and_the_connection_keeps_going(
    monkeypatch: Any, caplog: Any
) -> None:
    from talking_head.renderer.mock_backend import MockAvatarBackend

    monkeypatch.setattr("talking_head.renderer.server.UNCONFIGURED_GRACE_S", 30.0)
    real_configure = MockAvatarBackend.configure
    calls = {"n": 0}

    async def flaky_configure(self: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("portrait encode blew up")
        return await real_configure(self, **kwargs)

    monkeypatch.setattr(MockAvatarBackend, "configure", flaky_configure)
    app = create_renderer_app(RendererConfig(backend="mock", target_fps=25))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws:
            ws.send_text(json.dumps({"type": "configure", "persona_id": "red", "portrait_b64": _solid_b64((220, 20, 20))}))
            # The failure is logged and the connection shows the startup face, not nothing
            # (the 30 s grace timer cannot be what produced this frame).
            r, g, b = _first_frame_rgb(ws)
            assert max(r, g, b) - min(r, g, b) < 40
            assert any("Renderer request failed (configure)" in rec.getMessage() for rec in caplog.records)

            # The worker is still alive: the next configure is applied.
            ws.send_text(json.dumps({"type": "configure", "persona_id": "green", "portrait_b64": _solid_b64((20, 200, 20))}))
            while True:
                r, g, _ = _first_frame_rgb(ws)
                if g > 180 and r < 60:
                    break
