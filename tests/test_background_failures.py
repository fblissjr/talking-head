"""Failures in background work are logged and survived, not lost (FOUNDATION_PLAN F1 to F6),
plus the per-conversation turn numbering (B8)."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
import websockets
from fastapi.testclient import TestClient
from test_call_settings import _manager
from test_character_switch_session import _app, _drain_until, _the_session

from talking_head.background import ThrottledWarning, spawn
from talking_head.clients.renderer_client import WebSocketRendererClient
from talking_head.protocol import RenderedFrameEvent


def test_spawn_logs_a_failed_task_with_its_name(caplog: pytest.LogCaptureFixture) -> None:
    async def _boom() -> None:
        raise RuntimeError("kaput")

    async def _run() -> None:
        task = spawn(_boom(), name="the-job")
        with pytest.raises(RuntimeError):
            await task

    with caplog.at_level(logging.ERROR, logger="talking_head.background"):
        asyncio.run(_run())
    rec = next(r for r in caplog.records if "the-job" in r.getMessage())
    assert rec.exc_info is not None and "kaput" in str(rec.exc_info[1])


def test_spawn_keeps_a_reference_until_the_task_ends() -> None:
    from talking_head import background

    async def _run() -> None:
        gate = asyncio.Event()

        async def _wait() -> None:
            await gate.wait()

        task = spawn(_wait(), name="held")
        assert task in background._live
        gate.set()
        await task
        await asyncio.sleep(0)
        assert task not in background._live

    asyncio.run(_run())


def test_throttled_warning_reports_first_then_counts(caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("test.throttle")
    warn = ThrottledWarning(log, "Thing failed", interval_s=0.2)
    with caplog.at_level(logging.WARNING, logger="test.throttle"):
        for _ in range(5):
            warn(ValueError("x"))
        time.sleep(0.25)
        warn(ValueError("y"))
    lines = [r for r in caplog.records if r.name == "test.throttle"]
    assert len(lines) == 2
    assert lines[0].exc_info is not None, "the first report carries the traceback"
    assert "4 more since the last report" in lines[1].getMessage()
    assert lines[1].exc_info is None


class _FakeRendererWs:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __aiter__(self) -> Any:
        return self._gen()

    async def _gen(self) -> Any:
        for item in self._items:
            if isinstance(item, BaseException):
                raise item
            yield item


def _frame_json(turn_id: str) -> str:
    return RenderedFrameEvent(
        turn_id=turn_id, chunk_index=0, frame_index=0, jpeg_b64="", render_ms=1.0, fps=25.0
    ).model_dump_json()


def test_renderer_client_survives_a_bad_message_and_a_failing_callback() -> None:
    got: list[str] = []

    async def _on_frame(frame: RenderedFrameEvent) -> None:
        if frame.turn_id == "explodes":
            raise RuntimeError("callback bug")
        got.append(frame.turn_id)

    async def _run() -> None:
        client = WebSocketRendererClient("ws://unused")
        client._on_frame = _on_frame
        client._ws = _FakeRendererWs(  # type: ignore[assignment]
            ["{not json", _frame_json("explodes"), _frame_json("after")]
        )
        await client._recv_loop()

    asyncio.run(_run())
    assert got == ["after"], "frames after a bad message still arrive"


def test_renderer_client_reports_a_lost_connection(caplog: pytest.LogCaptureFixture) -> None:
    async def _on_frame(_frame: RenderedFrameEvent) -> None:
        return None

    async def _run() -> None:
        client = WebSocketRendererClient("ws://renderer", reconnect=False)
        client._on_frame = _on_frame
        client._ws = _FakeRendererWs([websockets.ConnectionClosedError(None, None)])  # type: ignore[assignment]
        await client._recv_loop()

    with caplog.at_level(logging.ERROR, logger="talking_head.clients.renderer_client"):
        asyncio.run(_run())
    assert any("no more frames" in r.getMessage() for r in caplog.records)


def test_renderer_client_reconnects_replays_face_configure_and_resumes_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from talking_head.clients import renderer_client as rc_mod

    sent_after_reconnect: list[dict[str, Any]] = []
    got: list[str] = []

    class _ReconnectedWs(_FakeRendererWs):
        async def send(self, payload: str) -> None:
            sent_after_reconnect.append(json.loads(payload))

        async def close(self) -> None:
            return None

    async def _on_frame(frame: RenderedFrameEvent) -> None:
        got.append(frame.turn_id)

    attempts = 0

    async def _fake_connect(_url: str, **_kw: Any) -> _ReconnectedWs:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("renderer still restarting")
        return _ReconnectedWs([_frame_json("after-reconnect")])

    monkeypatch.setattr(rc_mod.websockets, "connect", _fake_connect)

    async def _run() -> None:
        client = WebSocketRendererClient(
            "ws://renderer",
            reconnect=True,
            reconnect_delays=(0.0,),
            max_reconnect_attempts=3,
        )
        client._on_frame = _on_frame
        # Remember active face + debug box before drop.
        await client.configure(persona_id="char-abc", portrait_b64="BASE64FACE", show_inpaint_box=True)
        client._ws = _FakeRendererWs([_frame_json("before-drop"), websockets.ConnectionClosedError(None, None)])  # type: ignore[assignment]
        await client._recv_loop()

    asyncio.run(_run())
    assert attempts == 2
    assert got == ["before-drop", "after-reconnect"]
    assert len(sent_after_reconnect) == 1
    assert sent_after_reconnect[0]["persona_id"] == "char-abc"
    assert sent_after_reconnect[0]["portrait_b64"] == "BASE64FACE"
    assert sent_after_reconnect[0]["show_inpaint_box"] is True


def test_renderer_client_reconnects_on_graceful_server_close_and_unblocks_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Graceful renderer restarts send close code 1001; websockets.__aiter__ exits normally."""
    import json
    from talking_head.clients import renderer_client as rc_mod

    sent_after_reconnect: list[dict[str, Any]] = []
    got: list[str] = []

    class _GracefullyClosedWs(_FakeRendererWs):
        close_code = 1001

    class _ReconnectedWs(_FakeRendererWs):
        def __init__(self) -> None:
            super().__init__([])
            self._done = asyncio.Event()

        async def send(self, payload: str) -> None:
            msg = json.loads(payload)
            sent_after_reconnect.append(msg)
            if msg.get("type") == "audio_chunk":
                self._done.set()

        async def _gen(self) -> Any:
            yield _frame_json("after-graceful-restart")
            await self._done.wait()

        async def close(self) -> None:
            self._done.set()

    async def _on_frame(frame: RenderedFrameEvent) -> None:
        got.append(frame.turn_id)

    async def _fake_connect(_url: str, **_kw: Any) -> _ReconnectedWs:
        await asyncio.sleep(0.02)
        return _ReconnectedWs()

    monkeypatch.setattr(rc_mod.websockets, "connect", _fake_connect)

    async def _run() -> None:
        client = WebSocketRendererClient(
            "ws://renderer",
            reconnect=True,
            reconnect_delays=(0.01,),
            max_reconnect_attempts=2,
        )
        client._on_frame = _on_frame
        await client.configure(persona_id="dirk", portrait_b64="FACE2")
        client._ws = _GracefullyClosedWs([_frame_json("before-restart")])  # type: ignore[assignment]
        recv_task = asyncio.create_task(client._recv_loop())
        await asyncio.sleep(0.005)
        # Send audio while disconnected during reconnect; it waits for reconnect and delivers.
        await client.send_audio_chunk(
            turn_id="t1", chunk_index=0, pcm16=b"\x00\x00" * 160, sample_rate=16000
        )
        await recv_task

    asyncio.run(_run())
    assert got == ["before-restart", "after-graceful-restart"]
    types = [m["type"] for m in sent_after_reconnect]
    assert types == ["configure", "audio_chunk"]
    assert sent_after_reconnect[0]["persona_id"] == "dirk"
    assert sent_after_reconnect[1]["turn_id"] == "t1"


def test_a_failed_memory_read_is_logged_and_the_turn_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mgr = _manager(prosody=True, instruct=True)

    def _broken() -> list[str]:
        raise OSError("database locked")

    mgr._memories_provider = _broken
    with caplog.at_level(logging.WARNING, logger="talking_head.orchestrator.turn_manager"):
        assert mgr._read_memories() == []
    assert any("Reading memories failed" in r.getMessage() for r in caplog.records)


def test_a_banter_error_is_reported_and_the_host_comes_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "session_ready"
            manager = _the_session(app).manager

            async def _broken_turn(*_a: Any, **_k: Any) -> None:
                raise RuntimeError("banter turn exploded")

            manager.start_banter_turn = _broken_turn
            with caplog.at_level(logging.ERROR, logger="talking_head.orchestrator.call_session"):
                ws.send_json({"type": "banter_turn", "partner_character_id": "teacher", "rounds": 1})
                err, _ = _drain_until(ws, "error")
                done, _ = _drain_until(ws, "banter_complete")
    assert "Banter stopped" in err["message"]
    assert done["restored_persona"] == "dirk"
    assert any("Banter stopped by an error" in r.getMessage() for r in caplog.records)


def test_turn_numbers_restart_with_each_conversation(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "session_ready"
            for text in ("One.", "Two."):
                ws.send_json({"type": "text_turn", "text": text})
                _drain_until(ws, "turn_complete")
            ws.send_json({"type": "reset_history"})
            _drain_until(ws, "history_cleared")
            ws.send_json({"type": "text_turn", "text": "Three."})
            _drain_until(ws, "turn_complete")
            # Let the last turn's row be written.
            time.sleep(0.3)
    conn = sqlite3.connect(tmp_path / "data" / "talking_head.db")
    try:
        rows = conn.execute(
            "SELECT s.id, t.seq_num FROM turns t JOIN sessions s ON s.id = t.session_id "
            "ORDER BY t.rowid"
        ).fetchall()
    finally:
        conn.close()
    sessions: dict[str, list[int]] = {}
    for sid, seq in rows:
        sessions.setdefault(sid, []).append(seq)
    assert list(sessions.values()) == [[1, 2], [1]]


def test_vision_worker_failure_is_logged_and_the_next_frame_still_works(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F1: an error after classification ended the worker without a word, and the next frame
    quietly started a new one. Now the failure is logged and the next frame still works."""
    app = _app(tmp_path)

    class _Obs:
        def __init__(self, fail: bool) -> None:
            self.fail = fail
            self.snapshot = {"marker": "second"}
            self.reflex_pose_hint = None
            self.should_trigger_proactive = False

        @property
        def vad_pause_scale(self) -> float:
            if self.fail:
                raise RuntimeError("acting on this frame failed")
            return 1.0

    calls: list[int] = []

    async def _process_frame(_b64: str, **_kw: Any) -> _Obs:
        calls.append(1)
        return _Obs(fail=len(calls) == 1)

    with TestClient(app) as client, caplog.at_level(
        logging.WARNING, logger="talking_head.orchestrator.call_session"
    ):
        with client.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "session_ready"
            session = _the_session(app)
            manager = session.manager
            manager.vision_observer.process_frame = _process_frame
            ws.send_json({"type": "set_config", "vision_enabled": True, "vision_mode": "smart_kv"})
            _drain_until(ws, "config_updated")
            ws.send_json({"type": "webcam_frame", "jpeg_b64": "AAAA"})
            deadline = time.monotonic() + 5
            while not calls and time.monotonic() < deadline:
                time.sleep(0.02)
            ws.send_json({"type": "webcam_frame", "jpeg_b64": "BBBB"})
            cues, _ = _drain_until(ws, "vision_cues")
    assert cues["marker"] == "second"
    assert len(calls) == 2
    assert any(
        "Acting on a vision observation failed" in r.getMessage() for r in caplog.records
    )
