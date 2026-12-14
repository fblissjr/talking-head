"""Unit and integration tests for CallRegistry, Conversation, and P12 memory revision caching."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from talking_head.config import AppConfig, OrchestratorConfig, StorageConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.call_registry import CallRegistry
from talking_head.orchestrator.conversation import Conversation, SessionSnapshot
from talking_head.orchestrator.turn_manager import TurnMetrics


def _make_turn_record(
    turn_id: str,
    seq_num: int,
    *,
    user_text: str = "hello",
    assistant_text: str = "hi there",
    status: str = "completed",
    trigger_kind: str = "text",
) -> dict[str, Any]:
    return {
        "turn_id": turn_id,
        "seq_num": seq_num,
        "trigger_kind": trigger_kind,
        "user_text": user_text,
        "assistant_text": assistant_text,
        "thinking_text": "",
        "status": status,
        "abort_reason": None,
        "metrics": TurnMetrics(turn_id=turn_id, started_at_ms=1000.0, e2e_turn_ms=120.0),
        "vocal_cues": None,
    }


def test_call_registry_busy_and_tuned_knobs_warns_on_emit_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reg = CallRegistry()
    assert not reg.any_busy()

    class _Mgr:
        def __init__(self, busy: bool, chunk: int) -> None:
            self.is_busy = busy
            self.chunk_min_chars = chunk

    pushed: list[str] = []

    class _Sess:
        def __init__(self, sid: str, mgr: _Mgr, fail_emit: bool = False) -> None:
            self.sid = sid
            self.manager = mgr
            self._fail = fail_emit

        async def emit_config(self) -> None:
            if self._fail:
                raise RuntimeError("socket closed")
            pushed.append(self.sid)

    s_default = _Sess("s1", _Mgr(busy=False, chunk=60), fail_emit=False)
    s_override = _Sess("s2", _Mgr(busy=True, chunk=99), fail_emit=True)
    reg.register("s1", s_default)
    reg.register("s2", s_override)

    assert len(reg) == 2
    assert "s1" in reg
    assert reg.any_busy() is True

    cfg = AppConfig().with_mock_mode()
    before = {"chunk_min_chars": 60}
    cfg.orchestrator.chunk_min_chars = 42

    with caplog.at_level(logging.WARNING, logger="talking_head.orchestrator.call_registry"):
        asyncio.run(reg.apply_tuned_knobs({"chunk_min_chars": "orchestrator"}, before, cfg))

    # Session using old default updates; caller-overridden session keeps its value.
    assert s_default.manager.chunk_min_chars == 42
    assert s_override.manager.chunk_min_chars == 99
    assert pushed == ["s1"]
    assert any("Failed to push tuned config" in r.getMessage() for r in caplog.records)

    reg.unregister("s2")
    assert reg.any_busy() is False


def test_conversation_ephemeral_flush_rotate_and_dream(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = Database(data_dir / "talking_head.db")
    blobs = BlobStore(data_dir, db)
    repo = Repository(db, blobs)
    db.migrate()
    repo.seed_defaults()
    try:
        cfg = AppConfig().with_mock_mode()
        cfg.orchestrator.auto_dream_on_close = True

        dream_calls: list[dict[str, Any]] = []

        class _FakeDreamer:
            async def dream(self, character_id: str, **kwargs: Any) -> None:
                dream_calls.append({"character_id": character_id, **kwargs})

        new_row_count = 0

        def _on_new_row() -> None:
            nonlocal new_row_count
            new_row_count += 1

        char = repo.get_character("dirk")
        assert char is not None
        snap = SessionSnapshot(
            character_id="dirk",
            character_version_id=char.get("active_version_id"),
            audio_env="speakers",
            vision_mode="off",
            transport_mode="ws_pts",
            active_llm_model="test-llm",
            active_tts_model="test-tts",
        )
        dream_tasks: set[asyncio.Task[Any]] = set()
        conv = Conversation(
            db_session_id="sess-ephem-1",
            profile_id="family",
            save_conversations=False,
            repo=repo,
            config=cfg,
            dreamer=_FakeDreamer(),  # type: ignore[arg-type]
            runtime_state={"shutting_down": False},
            dream_tasks=dream_tasks,
            snapshot_provider=lambda: snap,
            on_new_row=_on_new_row,
        )

        async def _exercise() -> None:
            await conv.record_turn(_make_turn_record("t1", 1, user_text="My dog is Pixel."))
            assert conv.db_session_created is True
            assert conv.completed_turns == 1
            assert len(conv.peek_ephemeral_turns("dirk")) == 1
            assert conv.peek_ephemeral_turns("teacher") == []
            assert repo.list_sessions(profile_id="family") == []

            # End ephemeral conversation -> closes row (still ephemeral) and dreams from SQLite.
            conv.end()
            if dream_tasks:
                await asyncio.gather(*list(dream_tasks))
            assert repo.list_sessions(profile_id="family") == []
            assert len(dream_calls) == 1
            assert dream_calls[0]["character_id"] == "dirk"
            assert dream_calls[0]["turns_override"][0]["user_text"] == "My dog is Pixel."

            # Rotate to a new conversation, record one ephemeral turn, then promote mid-call.
            conv.begin(new_db_session_id="sess-saved-2")
            assert new_row_count == 1
            assert conv.db_session_id == "sess-saved-2"
            await conv.record_turn(_make_turn_record("t2", 1, user_text="Remember coffee."))
            assert conv.db_session_created is True
            assert repo.list_sessions(profile_id="family") == []
            conv.set_save_conversations(True)
            sessions = repo.list_sessions(profile_id="family")
            assert len(sessions) == 1 and sessions[0]["id"] == "sess-saved-2"
            turns = repo.list_recent_turns(session_id="sess-saved-2")
            assert len(turns) == 1 and turns[0]["user_text"] == "Remember coffee."

            # Purging removes only remaining ephemeral sessions while keeping saved sessions.
            purged = repo.purge_ephemeral_sessions()
            assert purged["purged_sessions"] == 1
            assert len(repo.list_sessions(profile_id="family")) == 1

        asyncio.run(_exercise())
    finally:
        db.close()


def test_call_session_p12_memory_cache_and_revision_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
        storage=StorageConfig(save_conversations=False),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    repo = app.state.services.repo

    list_memories_calls = 0
    orig_list_memories = repo.list_memories

    def _counting_list_memories(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal list_memories_calls
        list_memories_calls += 1
        return orig_list_memories(*args, **kwargs)

    monkeypatch.setattr(repo, "list_memories", _counting_list_memories)

    def _drain_turn(ws: Any) -> None:
        while True:
            if ws.receive_json().get("type") == "turn_complete":
                return

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            sess = app.state.calls.get(ready["session_id"])
            assert sess is not None

            # Reset count after startup prewarm so we measure per-turn queries directly.
            list_memories_calls = 0
            ws.send_json({"type": "text_turn", "text": "First turn."})
            _drain_turn(ws)
            calls_after_first = list_memories_calls
            # Cache was already populated by startup prewarm (0 calls) or populated once (1 call).
            assert calls_after_first <= 1

            # Second turn with unchanged memories_revision hits the cache: zero SQLite queries.
            ws.send_json({"type": "text_turn", "text": "Second turn."})
            _drain_turn(ws)
            assert list_memories_calls == calls_after_first

            # Spy on prewarm re-trigger when a memory is added via HTTP route.
            prewarm_calls: list[int] = []
            orig_prewarm = sess.manager.schedule_system_prewarm

            def _spy_prewarm() -> None:
                prewarm_calls.append(1)
                orig_prewarm()

            sess.manager.schedule_system_prewarm = _spy_prewarm

            rev_before = repo.memories_revision
            resp = client.post(
                "/api/characters/dirk/memories",
                json={"category": "fact", "fact_text": "Loves espresso"},
            )
            assert resp.status_code in (200, 201), resp.text
            assert repo.memories_revision == rev_before + 1
            assert prewarm_calls, "Adding a memory should notify idle live calls to re-warm"

            # Next turn sees the new memory cleanly.
            facts = sess._memories_for_turn()
            assert "Loves espresso" in facts
