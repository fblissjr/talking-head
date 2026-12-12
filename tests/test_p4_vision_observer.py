"""Tests for Wave 2 Track P4 (CPU half): SmartVisionObserver, [PASS] proactive vision, and WS config."""

from __future__ import annotations

import base64
import sqlite3
from pathlib import Path
from typing import AsyncIterator

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vision_observer import VISION_MODES, SmartVisionObserver
from talking_head.renderer.mock_backend import MockAvatarBackend


def _make_jpeg_b64(luma: int, *, stripe: bool = False) -> str:
    img = np.full((64, 64, 3), luma, dtype=np.uint8)
    if stripe:
        img[:, :32, :] = 240
        img[:, 32:, :] = 15
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(enc.tobytes()).decode("ascii")


class _ChunkedTextLLM:
    """Minimal scripted LLM client emitting arbitrary text chunks for [PASS] testing."""

    def __init__(self, script_deltas: list[str]) -> None:
        self._script = script_deltas
        self.calls: list[dict] = []

    async def stream_turn(self, **kwargs) -> AsyncIterator[LLMStreamEvent]:
        self.calls.append(kwargs)
        req_id = kwargs.get("request_id") or "mock-req"
        yield LLMStreamEvent(kind="request_id", request_id=req_id)
        for delta in self._script:
            yield LLMStreamEvent(kind="text", text=delta)
        yield LLMStreamEvent(
            kind="usage",
            usage={"input_tokens": 120, "output_tokens": 6, "cache_read_input_tokens": 100},
        )
        yield LLMStreamEvent(
            kind="performance",
            performance={"generation_tps": 90.0, "cache": {"outcome": "hit"}},
        )

    async def abort_request(self, request_id: str) -> None:
        return None


class _CountingTTSClient(MockTTSClient):
    def __init__(self) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.synth_calls: list[str] = []

    async def synthesize_stream(self, text: str, **kwargs):
        self.synth_calls.append(text)
        async for chunk in super().synthesize_stream(text, **kwargs):
            yield chunk


class _CountingRenderer(InProcessRendererClient):
    def __init__(self) -> None:
        super().__init__(MockAvatarBackend(target_fps=15))
        self.audio_chunks: list[dict] = []

    async def send_audio_chunk(self, **kwargs) -> None:
        self.audio_chunks.append(kwargs)
        await super().send_audio_chunk(**kwargs)


@pytest.mark.asyncio
async def test_smart_vision_observer_modes_and_kv_reuse() -> None:
    observer = SmartVisionObserver(
        diff_threshold=0.06,
        heartbeat_s=30.0,
        proactive_cooldown_s=12.0,
        min_proactive_diff=0.10,
    )
    frame_dark = _make_jpeg_b64(30)
    frame_near = _make_jpeg_b64(32)
    frame_bright = _make_jpeg_b64(220)

    # Off / disabled
    d_off = await observer.inspect_turn(latest_jpeg_b64=frame_dark, vision_enabled=False, mode="smart_kv")
    assert d_off.attach_image_b64 is None
    assert d_off.reason == "vision_off"

    # Show & tell always attaches
    d_st1 = await observer.inspect_turn(latest_jpeg_b64=frame_dark, vision_enabled=True, mode="show_and_tell")
    d_st2 = await observer.inspect_turn(latest_jpeg_b64=frame_dark, vision_enabled=True, mode="show_and_tell")
    assert d_st1.attach_image_b64 == frame_dark
    assert d_st2.attach_image_b64 == frame_dark

    # Smart KV Reuse: first frame attaches, static skips, changed attaches, heartbeat attaches
    observer.reset()
    d1 = await observer.inspect_turn(latest_jpeg_b64=frame_dark, vision_enabled=True, mode="smart_kv", now=100.0)
    assert d1.attach_image_b64 == frame_dark
    assert d1.reason == "first_frame"

    d2 = await observer.inspect_turn(latest_jpeg_b64=frame_near, vision_enabled=True, mode="smart_kv", now=105.0)
    assert d2.attach_image_b64 is None
    assert d2.reason.startswith("kv_reuse_unchanged:")

    d3 = await observer.inspect_turn(latest_jpeg_b64=frame_bright, vision_enabled=True, mode="smart_kv", now=110.0)
    assert d3.attach_image_b64 == frame_bright
    assert d3.reason.startswith("diff:")

    d4 = await observer.inspect_turn(latest_jpeg_b64=frame_bright, vision_enabled=True, mode="smart_kv", now=145.0)
    assert d4.attach_image_b64 == frame_bright
    assert d4.reason.startswith("heartbeat:")

    # Non-JPEG unit-test placeholder passes through safely
    d_fake = await observer.inspect_turn(latest_jpeg_b64="ZmFrZWpwZWc=", vision_enabled=True, mode="smart_kv", now=150.0)
    assert d_fake.attach_image_b64 == "ZmFrZWpwZWc="
    assert d_fake.reason == "unparseable_passthrough"


def test_smart_vision_observer_proactive_observe_frame() -> None:
    observer = SmartVisionObserver(proactive_cooldown_s=10.0, min_proactive_diff=0.10)
    frame_a = _make_jpeg_b64(40)
    frame_b = _make_jpeg_b64(42)
    frame_c = _make_jpeg_b64(210, stripe=True)

    # Non-proactive modes short-circuit
    assert observer.observe_frame(frame_a, mode="smart_kv", now=1.0) == (False, 0.0, "mode_not_proactive")

    # First proactive frame sets baseline
    assert observer.observe_frame(frame_a, mode="proactive", now=10.0) == (False, 0.0, "proactive_baseline")

    # Inside cooldown blocks even large visual jumps
    assert observer.observe_frame(frame_c, mode="proactive", now=15.0) == (False, 0.0, "proactive_cooldown")

    # Static outside cooldown stays quiet
    trig_static, _, reason_static = observer.observe_frame(frame_b, mode="proactive", now=25.0)
    assert trig_static is False
    assert reason_static.startswith("static_scene:")

    # Large delta outside cooldown fires proactive check
    trig_fire, diff_fire, reason_fire = observer.observe_frame(frame_c, mode="proactive", now=26.0)
    assert trig_fire is True
    assert diff_fire >= 0.10
    assert reason_fire.startswith("scene_change:")


@pytest.mark.asyncio
async def test_turn_manager_proactive_pass_skips_tts_renderer_and_history() -> None:
    events: list[dict] = []
    finished: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    async def on_finished(rec: dict) -> None:
        finished.append(rec)

    # Split [PASS] across multiple tokens with leading whitespace to verify prefix buffering
    llm = _ChunkedTextLLM(["  ", "[", "PA", "SS", "]\n"])
    tts = _CountingTTSClient()
    renderer = _CountingRenderer()

    manager = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=tts,
        renderer=renderer,
        emit=emit,
        vision_enabled=True,
        vision_mode="proactive",
        on_turn_finished=on_finished,
    )
    frame_b64 = _make_jpeg_b64(100, stripe=True)
    manager.update_webcam_frame(frame_b64)
    await renderer.connect(manager.on_renderer_frame)

    try:
        turn_id = await manager.start_proactive_vision_turn(reason="scene_change:0.350")
        assert turn_id is not None
        await manager.wait_active_turn()

        assert tts.synth_calls == []
        assert renderer.audio_chunks == []
        assert manager.history == []
        assert llm.calls[0]["image_b64"] == frame_b64

        ev_types = [e["type"] for e in events]
        assert "vision_passed" in ev_types
        assert "turn_complete" not in ev_types
        assert "llm_text" not in ev_types
        assert "tts_clause" not in ev_types

        assert len(finished) == 1
        assert finished[0]["status"] == "passed"
        assert finished[0]["trigger_kind"] == "proactive_vision"
        assert finished[0]["assistant_text"] == ""
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_turn_manager_proactive_spoken_speaks_and_updates_history() -> None:
    events: list[dict] = []
    finished: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    async def on_finished(rec: dict) -> None:
        finished.append(rec)

    # Start with '[P' (a prefix of '[PASS]') to verify non-[PASS] bracketed prefix buffering & flush.
    llm = _ChunkedTextLLM(["[P", "erfect! ", "Nice coffee mug!"])
    tts = _CountingTTSClient()
    renderer = _CountingRenderer()

    manager = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=tts,
        renderer=renderer,
        emit=emit,
        vision_enabled=True,
        vision_mode="proactive",
        on_turn_finished=on_finished,
    )
    manager.update_webcam_frame(_make_jpeg_b64(180))
    await renderer.connect(manager.on_renderer_frame)

    try:
        # Guard check: wrong mode returns None
        manager.vision_mode = "smart_kv"
        assert await manager.start_proactive_vision_turn(reason="ignored") is None
        manager.vision_mode = "proactive"

        turn_id = await manager.start_proactive_vision_turn(reason="scene_change:0.420")
        assert turn_id is not None
        await manager.wait_active_turn()

        assert len(tts.synth_calls) >= 1
        assert len(renderer.audio_chunks) >= 1
        assert len(manager.history) == 2
        assert manager.history[0]["role"] == "user"
        assert manager.history[1]["role"] == "assistant"
        assert "Nice coffee mug!" in manager.history[1]["content"]
        assert "[Perfect!" in manager.history[1]["content"]

        ev_types = [e["type"] for e in events]
        assert "turn_complete" in ev_types
        assert "vision_passed" not in ev_types
        assert finished[0]["status"] == "completed"
        assert finished[0]["trigger_kind"] == "proactive_vision"
    finally:
        await renderer.aclose()


def test_ws_set_config_vision_mode_persists_to_sqlite(tmp_path: Path) -> None:
    from talking_head.config import StorageConfig

    app = create_orchestrator_app(
        AppConfig(storage=StorageConfig(save_conversations=True)).with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            session_id = ready["session_id"]
            assert ready["vision_mode"] == "off"
            assert ready["vision_enabled"] is False

            ws.send_json({"type": "set_config", "vision_mode": "smart_kv"})
            updated = ws.receive_json()
            while updated["type"] != "config_updated":
                updated = ws.receive_json()
            assert updated["vision_mode"] == "smart_kv"
            assert updated["vision_enabled"] is True

            with sqlite3.connect(str(tmp_path / "data" / "talking_head.db")) as conn:
                row = conn.execute(
                    "SELECT vision_mode FROM sessions WHERE id = ?",
                    (session_id,),
                ).fetchone()
            assert row is not None
            assert row[0] == "smart_kv"

            # Verify proactive mode accepts baseline + frame cleanly over WS
            ws.send_json({"type": "set_config", "vision_mode": "proactive"})
            updated2 = ws.receive_json()
            while updated2["type"] != "config_updated":
                updated2 = ws.receive_json()
            assert updated2["vision_mode"] == "proactive"
            assert updated2["vision_enabled"] is True

            ws.send_json({"type": "webcam_frame", "jpeg_b64": _make_jpeg_b64(25)})
            ws.send_json({"type": "set_config", "vision_mode": "off"})
            updated3 = ws.receive_json()
            while updated3["type"] != "config_updated":
                updated3 = ws.receive_json()
            assert updated3["vision_mode"] == "off"
            assert updated3["vision_enabled"] is False


def test_ws_proactive_suppresses_trigger_while_turn_busy(tmp_path: Path) -> None:
    """Proactive vision must not fire a proactive turn while an active turn is running."""
    import asyncio
    from types import SimpleNamespace

    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            ws.send_json({"type": "set_config", "vision_mode": "proactive"})
            while ws.receive_json()["type"] != "config_updated":
                pass

            session = app.state.calls.all()[0]
            proactive_calls: list[str] = []

            async def _fake_proactive(*, reason: str = "", **_kw: Any) -> str:
                proactive_calls.append(reason)
                return "p1"

            session.manager.start_proactive_vision_turn = _fake_proactive  # type: ignore[method-assign]

            # 1. Establish baseline frame, then trigger while manager reports busy.
            triggering_obs = SimpleNamespace(
                vad_pause_scale=1.0,
                snapshot={"presence": "present"},
                reflex_pose_hint=None,
                should_trigger_proactive=True,
                proactive_reason="scene_change:0.42",
                proactive_cues=(),
                escalate_media=None,
            )

            async def _check() -> None:
                # Simulate active turn in flight: proactive trigger must be suppressed.
                orig_busy = type(session.manager).is_busy
                try:
                    session.manager._active_task = asyncio.create_task(asyncio.sleep(10.0))
                    await session._act_on_vision(triggering_obs)
                    assert proactive_calls == []
                finally:
                    if session.manager._active_task is not None:
                        session.manager._active_task.cancel()
                        try:
                            await session.manager._active_task
                        except asyncio.CancelledError:
                            pass
                        session.manager._active_task = None
                    _ = orig_busy

                # Once idle (and not speaking), the same observation DOES trigger proactive turn.
                await session._act_on_vision(triggering_obs)
                assert proactive_calls == ["scene_change:0.42"]

            # Run on the TestClient portal loop so session.emit() reaches the live WS cleanly.
            assert client.portal is not None
            client.portal.call(_check)
