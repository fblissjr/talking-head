"""Switching characters in a call: fresh conversation, and the session starts as the right one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from talking_head.config import AppConfig, OrchestratorConfig
from talking_head.orchestrator.app import create_orchestrator_app


def _app(tmp_path: Path) -> Any:
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(default_persona="dirk", auto_dream_on_close=False),
    ).with_mock_mode()
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def _active_sessions(app: Any) -> dict[str, Any]:
    for route in app.routes:
        for cell in getattr(getattr(route, "endpoint", None), "__closure__", None) or ():
            obj = cell.cell_contents
            if isinstance(obj, dict) and obj and all(
                isinstance(v, dict) and "manager" in v for v in obj.values()
            ):
                return obj
    raise AssertionError("no live session found in the app's closures")


def _drain_until(ws: Any, kind: str) -> tuple[dict[str, Any], list[str]]:
    seen: list[str] = []
    while True:
        msg = ws.receive_json()
        seen.append(msg["type"])
        if msg["type"] == kind:
            return msg, seen


def _talk(ws: Any) -> None:
    ws.send_json({"type": "text_turn", "text": "Remember the word pineapple."})
    _drain_until(ws, "turn_complete")


def test_switching_character_starts_a_fresh_conversation(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            manager = next(iter(_active_sessions(app).values()))["manager"]

            _talk(ws)
            assert manager.history, "the mock turn should have left history behind"

            # Re-sending the current character (Workshop save, "Call now") keeps the conversation.
            ws.send_json({"type": "set_config", "character_id": "dirk"})
            _, seen = _drain_until(ws, "config_updated")
            assert "history_cleared" not in seen
            assert manager.history

            ws.send_json({"type": "set_config", "character_id": "teacher"})
            cleared, _ = _drain_until(ws, "history_cleared")
            assert cleared["reason"] == "character_switch"
            updated, _ = _drain_until(ws, "config_updated")
            assert updated["persona"]["id"] == "teacher"
            assert manager.history == []


def test_session_starts_as_the_character_the_browser_names(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session?character_id=teacher") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["persona"]["id"] == "teacher"
            sess = next(iter(_active_sessions(app).values()))
            assert sess["session_state"]["character_id"] == "teacher"

        # A character that no longer exists falls back to the configured default.
        with client.websocket_connect("/ws/session?character_id=deleted-long-ago") as ws:
            ready = ws.receive_json()
            assert ready["persona"]["id"] == "dirk"
