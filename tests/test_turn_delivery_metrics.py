"""Delivery timings per turn: the end-of-turn wait, when the first spoken frame left for the
browser, when its audio ended, and what the browser reports (docs/FOUNDATION_PLAN.md, section M).
"""

from __future__ import annotations

import base64
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head.config import AppConfig, OrchestratorConfig
from talking_head.db.database import Database
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import _TurnClock
from talking_head.protocol import RenderedFrameEvent, TurnMetrics
from talking_head.telemetry import latency_summary
from talking_head.transport.webrtc import MediaSyncBridge


def _app(tmp_path: Path) -> Any:
    cfg = AppConfig(orchestrator=OrchestratorConfig(default_persona="dirk")).with_mock_mode()
    # Rows are only written for saved conversations.
    cfg.storage.save_conversations = True
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def _drain_until(ws: Any, kind: str) -> dict[str, Any]:
    while True:
        msg = ws.receive_json()
        if msg["type"] == kind:
            return msg


def _metrics_row(tmp_path: Path, turn_id: str) -> dict[str, Any] | None:
    conn = sqlite3.connect(tmp_path / "data" / "talking_head.db")
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM turn_metrics WHERE turn_id = ?", (turn_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def _wait_for(pred: Any, timeout_s: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        got = pred()
        if got:
            return got
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def test_a_ws_turn_stores_delivery_and_browser_timings(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "text_turn", "text": "Say something short."})
            start = _drain_until(ws, "turn_start")
            turn_id = start["turn_id"]
            done = _drain_until(ws, "turn_complete")
            # The first spoken frame went out over this WS, so its send time is on the turn.
            sent_ms = done["metrics"]["delivery_first_frame_ms"]
            assert sent_ms is not None
            assert sent_ms >= done["metrics"]["renderer_first_frame_ms"]

            ws.send_json(
                {
                    "type": "client_turn_timing",
                    "turn_id": turn_id,
                    "first_frame_ms": 120.0,
                    "playback_end_ms": 2500.0,
                }
            )
            row = _wait_for(
                lambda: (r := _metrics_row(tmp_path, turn_id)) and r["client_playback_end_ms"] and r
            )
    assert row["delivery_first_frame_ms"] == pytest.approx(sent_ms)
    # Browser times count from its receipt of turn_start, stored ones from the turn's start. A
    # text turn sends turn_start at once, so the offset here is near zero; the arithmetic is
    # checked in test_turn_manager_routes_timings_before_and_after_the_save.
    assert row["client_first_frame_ms"] >= 120.0
    assert row["client_playback_end_ms"] - row["client_first_frame_ms"] == pytest.approx(2380.0)


def test_timings_for_unknown_turns_or_fields_are_ignored(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "session_ready"
            ws.send_json({"type": "text_turn", "text": "Hello."})
            turn_id = _drain_until(ws, "turn_start")["turn_id"]
            _drain_until(ws, "turn_complete")
            for bad in (
                {"turn_id": "not-a-turn", "first_frame_ms": 50.0},
                {"turn_id": turn_id, "first_frame_ms": -5.0},
                {"turn_id": turn_id, "first_frame_ms": "soon"},
                {"turn_id": turn_id, "first_frame_ms": True},
                {"turn_id": turn_id, "llm_ttft_ms": 1.0},
            ):
                ws.send_json({"type": "client_turn_timing", **bad})
            # Something the server answers, so the messages above have been handled.
            ws.send_json({"type": "text_turn", "text": "Again."})
            _drain_until(ws, "turn_complete")
    row = _metrics_row(tmp_path, turn_id)
    assert row is not None
    assert row["client_first_frame_ms"] is None
    assert row["llm_ttft_ms"] != 1.0


def test_late_timing_updates_the_saved_row_once(tmp_path: Path) -> None:
    db = Database(tmp_path / "t.db")
    db.migrate()
    from talking_head.db.blobs import BlobStore
    from talking_head.db.repository import Repository

    repo = Repository(db, BlobStore(tmp_path / "blobs", db))
    # A bare metrics row: a plain connection has foreign keys off, unlike the app's.
    raw = sqlite3.connect(tmp_path / "t.db")
    raw.execute("INSERT INTO turn_metrics(turn_id, extra_perf_json) VALUES ('t1', '{}')")
    raw.commit()
    raw.close()
    repo.update_turn_delivery("t1", {"delivery_playback_end_ms": 900.0, "llm_ttft_ms": 1.0})
    repo.update_turn_delivery("t1", {"delivery_playback_end_ms": 1500.0})
    with db.read_conn() as conn:
        row = conn.execute(
            "SELECT delivery_playback_end_ms, llm_ttft_ms FROM turn_metrics WHERE turn_id='t1'"
        ).fetchone()
    assert row["delivery_playback_end_ms"] == 900.0, "the first report wins"
    assert row["llm_ttft_ms"] is None, "only delivery columns can be set late"


def test_bridge_reports_first_frame_sent_and_playback_end() -> None:
    bridge = MediaSyncBridge(target_fps=25, default_size=(16, 16))
    events: list[tuple[str, str]] = []
    bridge.on_turn_event = lambda turn_id, field, _at: events.append((turn_id, field))
    jpeg = base64.b64encode(_tiny_jpeg()).decode("ascii")
    pcm40ms = base64.b64encode((np.ones(960, dtype="<i2") * 3000).tobytes()).decode("ascii")
    for i in range(2):
        bridge.push_frame(
            RenderedFrameEvent(
                turn_id="t1",
                chunk_index=0,
                frame_index=i,
                pts_ms=40.0 * i,
                jpeg_b64=jpeg,
                pcm16_b64=pcm40ms,
                render_ms=1.0,
                fps=25.0,
                is_turn_final=i == 1,
            )
        )
    assert events == []
    bridge.pop_video_rgb()
    assert events == [("t1", "delivery_first_frame_ms")]
    bridge.pop_video_rgb()
    sent = 0
    while bridge.pop_audio_20ms()[1]:
        sent += 1
    assert sent > 0
    assert events[-1] == ("t1", "delivery_playback_end_ms")
    # Silence after the end reports nothing more.
    bridge.pop_audio_20ms()
    assert len(events) == 2


def test_playback_end_when_the_turn_ends_on_a_settle_frame() -> None:
    """FlashHead's default: the final frame is the last settle (mouth-closing) frame."""
    bridge = MediaSyncBridge(target_fps=25, default_size=(16, 16))
    events: list[str] = []
    bridge.on_turn_event = lambda _t, field, _at: events.append(field)
    jpeg = base64.b64encode(_tiny_jpeg()).decode("ascii")
    pcm = base64.b64encode((np.ones(960, dtype="<i2") * 3000).tobytes()).decode("ascii")
    common = {"turn_id": "t1", "chunk_index": 0, "jpeg_b64": jpeg, "render_ms": 1.0, "fps": 25.0}
    bridge.push_frame(RenderedFrameEvent(frame_index=0, pcm16_b64=pcm, **common))
    bridge.push_frame(RenderedFrameEvent(frame_index=1, is_settle=True, **common))
    bridge.push_frame(
        RenderedFrameEvent(frame_index=2, is_settle=True, is_turn_final=True, **common)
    )
    while bridge.pop_audio_20ms()[1]:
        pass
    assert events.count("delivery_playback_end_ms") == 1


def test_aborted_turn_reports_no_playback_end() -> None:
    bridge = MediaSyncBridge(target_fps=25, default_size=(16, 16))
    events: list[str] = []
    bridge.on_turn_event = lambda _t, field, _at: events.append(field)
    pcm = base64.b64encode((np.ones(960, dtype="<i2") * 3000).tobytes()).decode("ascii")
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t1",
            chunk_index=0,
            frame_index=0,
            jpeg_b64=base64.b64encode(_tiny_jpeg()).decode("ascii"),
            pcm16_b64=pcm,
            render_ms=1.0,
            fps=25.0,
            is_turn_final=True,
        )
    )
    bridge.abort("t1")
    bridge.pop_audio_20ms()
    assert "delivery_playback_end_ms" not in events


def test_turn_manager_routes_timings_before_and_after_the_save() -> None:
    from test_call_settings import _manager

    late: list[tuple[str, dict[str, float]]] = []
    mgr = _manager(prosody=True, instruct=True)
    mgr._on_turn_metrics_late = lambda turn_id, values: late.append((turn_id, values))
    clock = _TurnClock(100.0)
    clock.turn_start_at = 100.2
    mgr._turn_clocks["t1"] = clock
    mgr._active_metrics = TurnMetrics(turn_id="t1", started_at_ms=0.0)

    mgr.record_turn_timing("t1", "delivery_first_frame_ms", 100.5)
    mgr.record_client_timing("t1", "client_first_frame_ms", 50.0)
    assert mgr._active_metrics.delivery_first_frame_ms == pytest.approx(500.0)
    assert mgr._active_metrics.client_first_frame_ms == pytest.approx(250.0)
    # Only the first value counts.
    mgr.record_turn_timing("t1", "delivery_first_frame_ms", 101.0)
    assert mgr._active_metrics.delivery_first_frame_ms == pytest.approx(500.0)
    assert late == []

    clock.saved = True
    mgr.record_turn_timing("t1", "delivery_playback_end_ms", 103.0)
    assert late == [("t1", {"delivery_playback_end_ms": pytest.approx(3000.0)})]
    mgr.record_turn_timing("t1", "llm_ttft_ms", 103.0)
    mgr.record_turn_timing("unknown", "delivery_playback_end_ms", 103.0)
    assert len(late) == 1


def test_latency_summary_percentiles() -> None:
    rows = [{"llm_ttft_ms": float(v)} for v in range(1, 101)] + [{"llm_ttft_ms": None}]
    out = latency_summary(rows)
    assert set(out) == {"llm_ttft_ms"}
    assert out["llm_ttft_ms"]["n"] == 100
    assert out["llm_ttft_ms"]["p50"] == pytest.approx(50.5)
    assert out["llm_ttft_ms"]["p90"] == pytest.approx(90.1)
    assert latency_summary([{"llm_ttft_ms": 7.0}])["llm_ttft_ms"]["p90"] == 7.0


def _tiny_jpeg() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()
