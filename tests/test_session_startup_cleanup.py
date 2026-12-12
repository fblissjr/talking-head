"""A session whose renderer setup fails must still be closed and cleaned up."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.config import AppConfig
from talking_head.orchestrator.app import create_orchestrator_app


def test_session_is_closed_when_the_first_renderer_configure_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []
    real_aclose = InProcessRendererClient.aclose

    async def failing_configure(self: Any, **_kw: Any) -> None:
        raise RuntimeError("renderer went away")

    async def tracking_aclose(self: Any) -> None:
        closed.append(True)
        await real_aclose(self)

    monkeypatch.setattr(InProcessRendererClient, "configure", failing_configure)
    monkeypatch.setattr(InProcessRendererClient, "aclose", tracking_aclose)

    cfg = AppConfig().with_mock_mode()
    # A session row only exists for a saved conversation.
    cfg.storage.save_conversations = True
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    seen: list[dict[str, Any]] = []
    with TestClient(app) as client:
        try:
            with client.websocket_connect("/ws/session?profile_id=family") as ws:
                for _ in range(20):
                    seen.append(ws.receive_json())
        except Exception:  # the server closes the socket (old code: the handler crashed)
            pass

    assert any(e.get("type") == "session_ready" for e in seen)
    assert any(
        e.get("type") == "error" and "Renderer setup failed" in e.get("message", "") for e in seen
    ), "the page must be told why the call did not start"
    assert closed, "the renderer connection must be closed"
    db = next((tmp_path / "data").rglob("*.db"))
    rows = sqlite3.connect(db).execute("select ended_at from sessions").fetchall()
    assert rows and all(r[0] is not None for r in rows), "the session must be recorded as ended"
