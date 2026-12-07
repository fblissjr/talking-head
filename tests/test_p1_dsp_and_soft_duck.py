"""Unit + integration tests for Wave 2 P1: PyAV Audio DSP, 2-stage Soft-Duck, and Room Calibrate."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from talking_head.audio_dsp import AudioDSPConfig, AudioDSPProcessor, VALID_VOICE_FX, apply_audio_dsp
from talking_head.clients.heylook import MockHeylookClient
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, VADConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vad import TurnEndpointDetector, calibrate_noise_floor
from talking_head.protocol import DEFAULT_PERSONAS, RenderedFrameEvent
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.transport.webrtc import MediaSyncBridge


def _sine_pcm16(sr: int = 24000, seconds: float = 0.6, freq: float = 220.0) -> bytes:
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / float(sr)
    return (np.sin(2.0 * np.pi * freq * t) * 12000.0).astype("<i2").tobytes()


def test_audio_dsp_identity_bypass_and_presets() -> None:
    dry = _sine_pcm16(sr=24000, seconds=0.5)
    ident = AudioDSPConfig()
    assert ident.is_identity() is True
    assert apply_audio_dsp(dry, 24000, ident) == dry

    # Streaming chunks through speed-up (1.25x) and slow-down (0.80x)
    fast = apply_audio_dsp(dry, 24000, AudioDSPConfig(speech_speed=1.25))
    slow = apply_audio_dsp(dry, 24000, AudioDSPConfig(speech_speed=0.80))
    assert len(fast) > 0 and len(slow) > 0
    assert len(fast) < len(dry) * 0.90
    assert len(slow) > len(dry) * 1.12

    # Pitch shifts +/-3 semitones preserve approximate duration
    for semi in (3.0, -3.0):
        shifted = apply_audio_dsp(dry, 24000, AudioDSPConfig(speech_pitch_semitones=semi))
        assert 0.80 * len(dry) < len(shifted) < 1.25 * len(dry)

    # All voice FX presets produce non-empty valid int16 mono audio
    for fx in VALID_VOICE_FX:
        out = apply_audio_dsp(dry, 24000, AudioDSPConfig(voice_fx_preset=fx))
        assert len(out) > len(dry) * 0.85
        assert len(out) % 2 == 0

    # Chunked streaming processor + flush tail
    proc = AudioDSPProcessor(24000, AudioDSPConfig(speech_speed=1.15, voice_fx_preset="warm"))
    mid = len(dry) // 2
    mid -= mid % 2
    chunked = proc.process(dry[:mid]) + proc.process(dry[mid:]) + proc.flush()
    assert len(chunked) > 0
    assert proc.flush() == b""  # idempotent


def test_turn_manager_applies_persona_dsp_before_renderer() -> None:
    async def run() -> None:
        raw_tts_bytes = 0
        rendered_pcm_bytes = 0

        class MeasuringTTS(MockTTSClient):
            async def synthesize_stream(self, text: str, **kwargs):  # type: ignore[override]
                nonlocal raw_tts_bytes
                async for ch in super().synthesize_stream(text, **kwargs):
                    raw_tts_bytes += len(ch.pcm16)
                    yield ch

        class SpyRenderer(InProcessRendererClient):
            async def send_audio_chunk(self, *, pcm16: bytes, **kwargs) -> None:  # type: ignore[override]
                nonlocal rendered_pcm_bytes
                rendered_pcm_bytes += len(pcm16)
                await super().send_audio_chunk(pcm16=pcm16, **kwargs)

        async def emit(_ev: dict) -> None:
            return None

        persona = DEFAULT_PERSONAS["teacher"].model_copy(
            update={"speech_speed": 1.30, "voice_fx_preset": "warm"}
        )
        renderer = SpyRenderer(MockAvatarBackend(target_fps=15))
        mgr = TurnManager(
            llm=MockHeylookClient(token_delay_s=0.002),
            stt=MockSTTClient(),
            tts=MeasuringTTS(sample_rate=24000, chunk_ms=160),
            renderer=renderer,
            emit=emit,
            persona=persona,
        )
        await renderer.connect(mgr.on_renderer_frame)

        await mgr.start_text_turn("Give me a quick fact.")
        metrics = await mgr.wait_active_turn()
        assert metrics is not None and not metrics.aborted
        assert raw_tts_bytes > 0 and rendered_pcm_bytes > 0
        # 1.30x speedup before renderer -> significantly fewer PCM bytes delivered to renderer
        assert rendered_pcm_bytes < raw_tts_bytes * 0.86
        await renderer.aclose()

    asyncio.run(run())


def test_vad_two_stage_soft_duck_and_release() -> None:
    cfg = VADConfig(
        backend="energy",
        rms_threshold=0.02,
        barge_in_rms_multiplier=2.0,
        barge_in_min_speech_ms=200,
        silence_ms=100,
        min_speech_ms=100,
    )
    vad = TurnEndpointDetector(cfg, sample_rate=16000)

    loud_80ms = (np.ones(1280, dtype="<i2") * 4000).tobytes()
    silence_80ms = np.zeros(1280, dtype="<i2").tobytes()

    # Transient during playback -> emits soft_duck, then soft_duck_release on silence (no speech_start)
    ev1 = vad.push_pcm16(loud_80ms, speaking_playback=True)
    assert any(e.kind == "soft_duck" for e in ev1)
    assert not any(e.kind == "speech_start" for e in ev1)

    ev2 = vad.push_pcm16(silence_80ms, speaking_playback=True)
    assert any(e.kind == "soft_duck_release" for e in ev2)
    assert vad.is_speaking is False

    # Sustained human interruption >= 200ms -> emits soft_duck then speech_start (without soft_duck_release)
    ev3 = vad.push_pcm16(loud_80ms, speaking_playback=True)
    assert any(e.kind == "soft_duck" for e in ev3)
    vad.push_pcm16(loud_80ms, speaking_playback=True)
    ev5 = vad.push_pcm16(loud_80ms, speaking_playback=True)
    assert any(e.kind == "speech_start" for e in ev5)
    assert not any(e.kind == "soft_duck_release" for e in ev5)
    assert vad.is_speaking is True


def test_calibrate_noise_floor_quiet_vs_noisy() -> None:
    quiet = (np.random.default_rng(1).normal(0.0, 50.0, size=16000)).astype("<i2").tobytes()
    noisy = (np.random.default_rng(2).normal(0.0, 500.0, size=16000)).astype("<i2").tobytes()

    cal_q = calibrate_noise_floor(quiet, sample_rate=16000)
    cal_n = calibrate_noise_floor(noisy, sample_rate=16000)
    assert cal_q["ambient_db"] < cal_n["ambient_db"]
    assert cal_n["rms_threshold"] > cal_q["rms_threshold"]
    assert cal_n["barge_in_rms_multiplier"] > cal_q["barge_in_rms_multiplier"]


def test_media_sync_bridge_soft_duck_gain_and_abort_reset() -> None:
    bridge = MediaSyncBridge(target_fps=25, default_size=(32, 32))
    pcm40 = base64.b64encode((np.ones(960, dtype="<i2") * 10000).tobytes()).decode("ascii")
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t-duck",
            chunk_index=0,
            frame_index=0,
            pts_ms=0.0,
            duration_ms=40.0,
            jpeg_b64="",
            pcm16_b64=pcm40,
            sample_rate=24000,
            render_ms=2.0,
            fps=25.0,
            is_idle=False,
        )
    )
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t-duck",
            chunk_index=0,
            frame_index=1,
            pts_ms=40.0,
            duration_ms=40.0,
            jpeg_b64="",
            pcm16_b64=pcm40,
            sample_rate=24000,
            render_ms=2.0,
            fps=25.0,
            is_idle=False,
            is_turn_final=True,
        )
    )
    bridge.set_duck_gain(0.22)
    pkt1, speaking1 = bridge.pop_audio_20ms()
    assert speaking1 is True
    assert abs(int(pkt1[-1])) < 3000

    bridge.set_duck_gain(1.0)
    pkt2, speaking2 = bridge.pop_audio_20ms()
    assert speaking2 is True
    assert abs(int(pkt2[-1])) > 8000

    bridge.abort("t-duck")
    assert bridge._duck_gain == 1.0 and bridge._target_duck_gain == 1.0


def test_ws_calibrate_room_event(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )
    silence = (np.ones(16000, dtype="<i2") * 150).tobytes()
    b64 = base64.b64encode(silence).decode("ascii")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            ws.send_json({"type": "calibrate_room", "pcm16_b64": b64, "sample_rate": 16000})
            got_cal = None
            for _ in range(200):
                ev = ws.receive_json()
                if ev.get("type") == "room_calibrated":
                    got_cal = ev
                    break
            assert got_cal is not None
            assert got_cal["rms_threshold"] >= 0.008
            assert got_cal["barge_in_rms_multiplier"] >= 2.2
