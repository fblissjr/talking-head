"""Tests for the Tighten-the-Bolts pass: server PTT, live stream calibrate, memories, TTS overrides, session updates, Silero context."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from talking_head.clients.heylook import MockHeylookClient
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.prompts import MEMORY_HEADER, VOICE_CALL_RULES
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vad import SileroVADOnnx
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend


def test_ws_server_ptt_start_end_buffers_and_runs_turn(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )
    # 200ms loud speech chunk (would normally trigger VAD if not inside ptt_start/ptt_end)
    loud_b64 = base64.b64encode((np.ones(3200, dtype="<i2") * 5000).tobytes()).decode("ascii")
    sil_b64 = base64.b64encode(np.zeros(12800, dtype="<i2").tobytes()).decode("ascii")

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session?profile_id=family") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            ws.send_json({"type": "ptt_start"})
            ws.send_json({"type": "audio_pcm", "pcm16_b64": loud_b64})
            ws.send_json({"type": "audio_pcm", "pcm16_b64": sil_b64})

            # Pump immediate events: should get vad_rms, never vad_speech_start or turn_start before ptt_end
            for _ in range(2):
                ev = ws.receive_json()
                assert ev["type"] not in ("vad_speech_start", "turn_start")

            ws.send_json({"type": "ptt_end"})
            seen_types: list[str] = []
            for _ in range(2500):
                ev = ws.receive_json()
                seen_types.append(ev["type"])
                if ev["type"] == "turn_complete":
                    break
            assert "turn_start" in seen_types
            assert "turn_complete" in seen_types


def test_ws_start_calibrate_room_accumulates_audio_pcm(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )
    chunk_b64 = base64.b64encode((np.ones(3200, dtype="<i2") * 120).tobytes()).decode("ascii")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "start_calibrate_room", "duration_ms": 400})
            for _ in range(5):  # 5 * 3200 bytes = 16000 bytes > 12800 target (400ms @ 16kHz)
                ws.send_json({"type": "audio_pcm", "pcm16_b64": chunk_b64})

            got_started = False
            got_cal = None
            for _ in range(200):
                ev = ws.receive_json()
                if ev.get("type") == "calibration_started":
                    got_started = True
                elif ev.get("type") == "room_calibrated":
                    got_cal = ev
                    break
            assert got_started
            assert got_cal is not None
            assert got_cal["rms_threshold"] >= 0.008


def test_turn_manager_injects_memories_and_forwards_tts_overrides() -> None:
    async def run() -> None:
        captured_systems: list[str] = []

        class SpyLLM(MockHeylookClient):
            async def stream_turn(self, **kwargs: Any):  # type: ignore[override]
                captured_systems.append(kwargs["system_prompt"])
                async for ev in super().stream_turn(**kwargs):
                    yield ev

        async def emit(_ev: dict[str, Any]) -> None:
            return None

        persona = DEFAULT_PERSONAS["teacher"].model_copy(
            update={
                "system_prompt": "Base prompt.",
                "tts_overrides": {
                    "language": "en",
                    "temperature": 0.65,
                    "top_p": 0.85,
                    "repetition_penalty": 1.1,
                    "streaming_interval": 0.16,
                },
            }
        )
        tts = MockTTSClient(sample_rate=24000, chunk_ms=160)
        renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
        mgr = TurnManager(
            llm=SpyLLM(token_delay_s=0.002),
            stt=MockSTTClient(),
            tts=tts,
            renderer=renderer,
            emit=emit,
            persona=persona,
            memories_provider=lambda: ["Loves space rockets", "Allergic to peanuts"],
        )
        await renderer.connect(mgr.on_renderer_frame)

        await mgr.start_text_turn("Hello!")
        await mgr.wait_active_turn()

        assert len(captured_systems) == 1
        assert "Base prompt." in captured_systems[0]
        assert MEMORY_HEADER in captured_systems[0]
        assert VOICE_CALL_RULES in captured_systems[0]
        assert "- Loves space rockets" in captured_systems[0]
        assert mgr.persona.system_prompt == "Base prompt."  # never mutated

        assert tts.last_call["language"] == "en"
        assert tts.last_call["temperature"] == 0.65
        assert tts.last_call["top_p"] == 0.85
        assert tts.last_call["repetition_penalty"] == 1.1
        assert tts.last_call["streaming_interval"] == 0.16
        await renderer.aclose()

    asyncio.run(run())


def test_repository_update_session_persists_fields(tmp_path: Path) -> None:
    db = Database(tmp_path / "sess.db")
    db.migrate()
    repo = Repository(db, BlobStore(tmp_path, db))
    repo.ensure_default_profile()
    repo.seed_defaults()
    char = repo.list_characters()[0]

    repo.create_session(session_id="s-upd", character_id=char["id"], character_version_id=char["active_version_id"])
    repo.update_session(
        "s-upd",
        transport_mode="webrtc",
        audio_env_preset="headphones",
        vision_mode="show_and_tell",
        active_llm_model="qwen4-35b",
    )
    with db.read_conn() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", ("s-upd",)).fetchone()
    assert row is not None
    assert row["transport_mode"] == "webrtc"
    assert row["audio_env_preset"] == "headphones"
    assert row["vision_mode"] == "show_and_tell"
    assert row["active_llm_model"] == "qwen4-35b"
    db.close()


def test_silero_vad_context_samples_64_and_reset() -> None:
    seen_inputs: list[np.ndarray] = []

    class FakeV5Session:
        def run(self, _outputs, inputs):
            arr = inputs["input"].copy()
            seen_inputs.append(arr)
            return np.array([[0.8]], dtype=np.float32), inputs["state"]

    silero = SileroVADOnnx(FakeV5Session(), sample_rate=16000, context_samples=64)
    win1 = np.arange(512, dtype=np.float32) * 0.001
    win2 = np.ones(512, dtype=np.float32) * 0.5
    silero.score_chunk(np.concatenate([win1, win2]))

    assert len(seen_inputs) == 2
    assert seen_inputs[0].shape == (1, 576)
    assert np.allclose(seen_inputs[0][0, :64], 0.0)
    assert seen_inputs[1].shape == (1, 576)
    assert np.allclose(seen_inputs[1][0, :64], win1[-64:])

    silero.reset()
    assert float(silero._context.sum()) == 0.0
