"""Switching characters in a call: fresh conversation, its own session row, and the right start."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from talking_head.config import AppConfig, OrchestratorConfig, StorageConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.dreamer import MemoryDreamer


def _app(tmp_path: Path, *, auto_dream: bool = False, save_conversations: bool = True) -> Any:
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(default_persona="dirk", auto_dream_on_close=auto_dream),
        storage=StorageConfig(save_conversations=save_conversations),
    ).with_mock_mode()
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def _closure_values(app: Any) -> list[Any]:
    out: list[Any] = []
    for route in app.routes:
        for cell in getattr(getattr(route, "endpoint", None), "__closure__", None) or ():
            out.append(cell.cell_contents)
    return out


def _active_sessions(app: Any) -> dict[str, Any]:
    for obj in _closure_values(app):
        if isinstance(obj, dict) and obj and all(
            isinstance(v, dict) and "manager" in v for v in obj.values()
        ):
            return obj
    raise AssertionError("no live session found in the app's closures")


def _the_session(app: Any) -> dict[str, Any]:
    return next(iter(_active_sessions(app).values()))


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


def _switch(ws: Any, char_key: str) -> list[str]:
    ws.send_json({"type": "set_config", "character_id": char_key})
    _, seen = _drain_until(ws, "config_updated")
    return seen


def _db_rows(tmp_path: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(tmp_path / "data" / "talking_head.db")
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def test_switching_character_starts_a_fresh_conversation(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            manager = _the_session(app)["manager"]

            _talk(ws)
            assert manager.history, "the mock turn should have left history behind"

            # Re-sending the current character (Workshop save, "Call now") keeps the conversation.
            assert "history_cleared" not in _switch(ws, "dirk")
            assert manager.history

            ws.send_json({"type": "set_config", "character_id": "teacher"})
            cleared, _ = _drain_until(ws, "history_cleared")
            assert cleared["reason"] == "character_switch"
            updated, _ = _drain_until(ws, "config_updated")
            assert updated["persona"]["id"] == "teacher"
            assert manager.history == []


def test_each_character_gets_its_own_session_row(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            state = _the_session(app)["session_state"]
            first_row = state["db_session_id"]
            assert first_row == ready["session_id"]

            _talk(ws)
            _switch(ws, "dirk")
            assert state["db_session_id"] == first_row, "same character, same conversation"

            _switch(ws, "teacher")
            second_row = state["db_session_id"]
            assert second_row != first_row
            _talk(ws)

            # A switch before anything was said reuses the empty row instead of piling up rows.
            _switch(ws, "dirk")
            third_row = state["db_session_id"]
            assert third_row != second_row
            _switch(ws, "teacher")
            assert state["db_session_id"] == third_row

            # "New conversation" closes the row too, once something was said.
            _talk(ws)
            ws.send_json({"type": "reset_history"})
            cleared, _ = _drain_until(ws, "history_cleared")
            assert cleared["reason"] == "reset"
            fourth_row = state["db_session_id"]
            assert fourth_row != third_row

        rows = dict(
            (row[0], row[1:])
            for row in _db_rows(
                tmp_path,
                "SELECT id, character_id, ended_at IS NOT NULL FROM sessions WHERE id IN (?, ?, ?, ?)",
                (first_row, second_row, third_row, fourth_row),
            )
        )
        assert rows[first_row] == ("dirk", 1)
        assert rows[second_row] == ("teacher", 1)
        assert rows[third_row] == ("teacher", 1)
        assert rows[fourth_row] == ("teacher", 1), "the last row is closed when the call ends"

        def turn_chars(row_id: str) -> set[str]:
            return {
                r[0]
                for r in _db_rows(
                    tmp_path,
                    "SELECT v.character_id FROM turns t "
                    "JOIN character_versions v ON v.id = t.character_version_id "
                    "WHERE t.session_id = ?",
                    (row_id,),
                )
            }

        assert turn_chars(first_row) == {"dirk"}
        assert turn_chars(second_row) == {"teacher"}


def test_memory_pass_runs_for_each_character_not_only_the_last(tmp_path: Path) -> None:
    app = _app(tmp_path, auto_dream=True)
    dreamed: list[str] = []
    with TestClient(app) as client:
        dreamer = next(o for o in _closure_values(app) if isinstance(o, MemoryDreamer))
        cfg = next(o for o in _closure_values(app) if isinstance(o, AppConfig))

        async def _record(character_id: str, **_: Any) -> None:
            dreamed.append(character_id)

        dreamer.dream = _record  # type: ignore[method-assign]
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            # The memory pass is skipped for a mock LLM. Its gate reads the config only when a
            # conversation ends, so flip it after the session (and its mock clients) started.
            cfg.heylook.backend = "heylook_messages"
            _talk(ws)
            _switch(ws, "teacher")
            _talk(ws)
        # The call's own cleanup runs after the socket closes; wait for it before shutting the
        # app down, or shutdown can win the race and (correctly) skip the memory pass.
        deadline = time.monotonic() + 10.0
        while len(dreamed) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
    cfg.heylook.backend = "mock"
    # Before, only the character on the call when it ended ("teacher") got a memory pass.
    assert dreamed == ["dirk", "teacher"]


def test_session_starts_as_the_character_the_browser_names(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session?character_id=teacher") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["persona"]["id"] == "teacher"
            assert _the_session(app)["session_state"]["character_id"] == "teacher"

        # A character that no longer exists falls back to the configured default.
        with client.websocket_connect("/ws/session?character_id=deleted-long-ago") as ws:
            ready = ws.receive_json()
            assert ready["persona"]["id"] == "dirk"


def test_live_tweaks_survive_workshop_save_and_banter_but_not_a_switch(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_session(app)["manager"]
            ws.send_json({"type": "set_config", "temperature": 0.33, "dynamic_emotion_instruct": True})
            _drain_until(ws, "config_updated")
            assert manager.temperature == 0.33

            # A Workshop save of the character on the call reloads it and keeps the tweaks.
            current = next(c for c in client.get("/api/characters").json()["characters"] if c["id"] == "dirk")
            saved = client.patch(
                "/api/characters/dirk",
                json={"tagline": "Saved mid-call", "row_version": current["row_version"]},
            )
            assert saved.status_code == 200, saved.text
            assert manager.persona.tagline == "Saved mid-call", "the save reached the call"
            assert manager.temperature == 0.33
            assert manager.dynamic_emotion_instruct is True

            # Banter swaps the guest in and the host back; the host's tweaks come back with it.
            ws.send_json({"type": "banter_turn", "partner_character_id": "teacher", "rounds": 1})
            _drain_until(ws, "banter_complete")
            _drain_until(ws, "config_updated")
            assert manager.persona.id == "dirk"
            assert manager.temperature == 0.33
            assert manager.dynamic_emotion_instruct is True

            # A different character starts from its own saved settings.
            _switch(ws, "teacher")
            assert manager.temperature != 0.33


def test_reselecting_the_current_character_keeps_the_callers_tweaks(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_session(app)["manager"]
            ws.send_json(
                {
                    "type": "set_config",
                    "temperature": 0.33,
                    "system_prompt": "Tweaked mid-call",
                    "speech_speed": 1.2,
                }
            )
            _drain_until(ws, "config_updated")
            _talk(ws)

            # "Call now" / activate-on-save re-send the character that is already on the call.
            assert "history_cleared" not in _switch(ws, "dirk")
            assert manager.temperature == 0.33
            assert manager.persona.system_prompt == "Tweaked mid-call"
            assert manager.persona.speech_speed == 1.2
            assert manager.history, "the conversation continues"


def test_a_failing_cleanup_step_still_closes_the_conversation(tmp_path: Path, monkeypatch: Any) -> None:
    from talking_head.transport.webrtc import WebRTCManager

    async def broken_close(self: Any, session_id: str) -> None:
        raise RuntimeError("peer connection teardown failed")

    monkeypatch.setattr(WebRTCManager, "close_session", broken_close)
    app = _app(tmp_path, auto_dream=True)
    dreamed: list[str] = []
    with TestClient(app) as client:
        dreamer = next(o for o in _closure_values(app) if isinstance(o, MemoryDreamer))
        cfg = next(o for o in _closure_values(app) if isinstance(o, AppConfig))

        async def _record(character_id: str, **_: Any) -> None:
            dreamed.append(character_id)

        dreamer.dream = _record  # type: ignore[method-assign]
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            row_id = _the_session(app)["session_state"]["db_session_id"]
            cfg.heylook.backend = "heylook_messages"
            _talk(ws)
        deadline = time.monotonic() + 10.0
        while not dreamed and time.monotonic() < deadline:
            time.sleep(0.05)
    cfg.heylook.backend = "mock"
    assert dreamed == ["dirk"]
    assert _db_rows(tmp_path, "SELECT ended_at IS NOT NULL FROM sessions WHERE id = ?", (row_id,)) == [(1,)]
