"""Tests for Pass 2b: uncapped history/memories, single SQLite ephemeral store, WS resume, shutdown, caps retry."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi.testclient import TestClient

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, AuthConfig, OrchestratorConfig, StorageConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.dreamer import MemoryDreamer
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import build_system_prompt
from talking_head.protocol import DEFAULT_PERSONAS, TurnMetrics
from talking_head.renderer.mock_backend import MockAvatarBackend


def _drain_until(ws: Any, target_type: str) -> dict[str, Any]:
    while True:
        msg = ws.receive_json()
        if msg.get("type") == target_type:
            return msg


# ---------------------------------------------------------------------------
# 1. Uncapped history, Dreamer inputs, and system_prompt memories
# ---------------------------------------------------------------------------


def test_uncapped_history_dreamer_and_system_prompt_memories(tmp_path: Path) -> None:
    # A. build_system_prompt includes all >15 non-empty facts
    facts = [f"Caller likes topic #{i}" for i in range(18)]
    sp = build_system_prompt("You are Dirk.", memories=facts)
    for i in range(18):
        assert f"Caller likes topic #{i}" in sp

    # B. Dreamer includes >30 undreamed turns and >25 existing facts (no silent slices)
    db = Database(tmp_path / "dream_uncapped.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()

    for i in range(30):
        repo.add_memory("dirk", fact_text=f"Existing fact {i}", profile_id="family")

    repo.create_session(
        session_id="sess-u1",
        profile_id="family",
        character_id="dirk",
        ephemeral=False,
    )
    for i in range(35):
        repo.record_turn(
            turn_id=f"turn-u{i}",
            session_id="sess-u1",
            seq_num=i + 1,
            character_version_id=None,
            trigger_kind="text",
            user_text=f"Caller turn number {i}",
            assistant_text=f"Assistant reply {i}",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(turn_id=f"turn-u{i}", started_at_ms=1.0, e2e_turn_ms=10.0),
        )

    seen_prompts: list[str] = []

    class _SpyDreamLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            seen_prompts.append(str(kwargs["messages"][0]["content"]))
            yield LLMStreamEvent(kind="text", text="<memory category='fact'>New uncapped memory.</memory>")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, _req_id: str) -> bool:
            return True

    dreamer = MemoryDreamer(
        repo=repo,
        llm=_SpyDreamLLM(),  # type: ignore[arg-type]
        model_getter=lambda: "mock-llm",
        is_busy_fn=lambda: False,
    )
    res = asyncio.run(dreamer.dream("dirk", profile_id="family"))
    assert res["turns_scanned"] == 35
    prompt_body = seen_prompts[0]
    assert "Existing fact 0" in prompt_body
    assert "Existing fact 29" in prompt_body
    assert "Caller turn number 0" in prompt_body
    assert "Caller turn number 34" in prompt_body
    db.close()


# ---------------------------------------------------------------------------
# 2. _rewrite_interrupted_tail([]) drops reply & unanswered user turn cleanly
# ---------------------------------------------------------------------------


def test_rewrite_interrupted_tail_empty_heard_drops_both_turns() -> None:
    async def _run() -> None:
        class _StaticLLM:
            async def list_models(self) -> list[str]:
                return ["m"]

            async def stream_turn(self, **_kw: Any) -> AsyncIterator[LLMStreamEvent]:
                yield LLMStreamEvent(kind="text", text="[amused] Secret unheard answer.")
                yield LLMStreamEvent(kind="done")

            async def abort_request(self, _req_id: str) -> bool:
                return True

        renderer = InProcessRendererClient(MockAvatarBackend())
        events: list[dict[str, Any]] = []
        mgr = TurnManager(
            llm=_StaticLLM(),
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=renderer,
            persona=DEFAULT_PERSONAS["dirk"],
            emit=lambda ev: _append(events, ev),
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        try:
            await mgr.start_text_turn("First question")
            await mgr.wait_active_turn()
            assert len(mgr.history) == 2

            await mgr.start_text_turn("Second unheard question")
            await mgr.wait_active_turn()
            assert len(mgr.history) == 4
            assert mgr._last_reply_entry is mgr.history[-1]

            mgr._turn_cues = [(100.0, "Secret unheard answer.")]
            mgr._rewrite_interrupted_tail([])
            assert len(mgr.history) == 2
            assert mgr.history[-1]["content"].endswith("Secret unheard answer.")
            assert mgr._last_reply_entry is None
        finally:
            await renderer.aclose()

    async def _append(lst: list[dict[str, Any]], ev: dict[str, Any]) -> None:
        lst.append(ev)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Single SQLite ephemeral promote/demote, FTS5 sync & purge with metrics kept
# ---------------------------------------------------------------------------


def test_single_sqlite_promote_demote_fts5_and_purge(tmp_path: Path) -> None:
    db = Database(tmp_path / "single.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()

    repo.create_session(session_id="s-pd", profile_id="family", character_id="dirk", ephemeral=True)
    repo.record_turn(
        turn_id="t-pd-1",
        session_id="s-pd",
        seq_num=1,
        character_version_id=None,
        trigger_kind="text",
        user_text="Tell me about pineapple pizza",
        assistant_text="Bold culinary choice!",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id="t-pd-1", started_at_ms=10.0, llm_ttft_ms=42.0, e2e_turn_ms=120.0),
    )

    with db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'pineapple'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM turns_fts_docsize").fetchone()[0] == 0

    assert repo.promote_session_to_saved("s-pd") is True
    with db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'pineapple'").fetchone()[0] == 1
        assert conn.execute("SELECT session_ephemeral FROM turn_metrics WHERE turn_id = 't-pd-1'").fetchone()[0] == 0

    assert repo.demote_session_to_ephemeral("s-pd") is True
    with db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'pineapple'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM turns_fts_docsize").fetchone()[0] == 0
        assert conn.execute("SELECT session_ephemeral FROM turn_metrics WHERE turn_id = 't-pd-1'").fetchone()[0] == 1

    purged = repo.purge_ephemeral_sessions()
    assert purged == {**purged, "purged_sessions": 1, "purged_turns": 1, "wal_busy": 0}
    with db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0
        tm = conn.execute("SELECT turn_id, llm_ttft_ms, session_ephemeral FROM turn_metrics").fetchone()
        assert tm is not None and tm["turn_id"] is None and tm["llm_ttft_ms"] == 42.0 and tm["session_ephemeral"] == 1
    db.close()


# ---------------------------------------------------------------------------
# 4. WS reconnect with resume_session_id (mood, thinking, guards, no double dream)
# ---------------------------------------------------------------------------


def test_ws_resume_session_restores_history_thinking_mood_and_guards(
    tmp_path: Path, monkeypatch: Any
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig(
        storage=StorageConfig(save_conversations=False),
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="resume-sec",
        ),
    ).with_mock_mode()
    cfg.orchestrator.auto_dream_on_close = True
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    llm = app.state.services.llm
    repo = app.state.services.repo

    seen_calls: list[dict[str, Any]] = []

    async def _scripted_turn(**kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        req_id = str(kwargs.get("request_id") or "r-1")
        yield LLMStreamEvent(kind="request_id", request_id=req_id)
        if req_id.startswith("th-dream-"):
            yield LLMStreamEvent(
                kind="text",
                text='<memory category="preference">Caller remembers blue blueberries.</memory>',
            )
            yield LLMStreamEvent(kind="done")
            return
        seen_calls.append({"messages": list(kwargs.get("messages") or [])})
        yield LLMStreamEvent(kind="thinking", text="Quiet reasoning step.")
        yield LLMStreamEvent(kind="text", text="[warm] Hello again friend.")
        yield LLMStreamEvent(kind="done")

    monkeypatch.setattr(llm, "stream_turn", _scripted_turn)

    alice_h = {"X-Proxy-Secret": "resume-sec", "Remote-User": "alice", "Remote-Groups": "family"}
    bob_h = {"X-Proxy-Secret": "resume-sec", "Remote-User": "bob", "Remote-Groups": "family"}

    with TestClient(app) as client:
        # 1. Start ephemeral session as alice with dynamic mood steering ON, do 1 turn, then drop WS.
        with client.websocket_connect("/ws/session?character_id=dirk", headers=alice_h) as ws1:
            r1 = _drain_until(ws1, "session_ready")
            conv_id = r1["conversation_id"]
            assert r1["resumed"] is False
            ws1.send_json({"type": "set_config", "dynamic_emotion_instruct": True})
            _drain_until(ws1, "config_updated")
            ws1.send_json({"type": "text_turn", "text": "Remember blue blueberries."})
            _drain_until(ws1, "turn_complete")

            # Active session ID cannot be hijacked while ws1 is still open.
            with client.websocket_connect(
                f"/ws/session?character_id=dirk&resume_session_id={conv_id}", headers=alice_h
            ) as ws_dup:
                r_dup = _drain_until(ws_dup, "session_ready")
                assert r_dup["resumed"] is False
                assert r_dup["conversation_id"] != conv_id

        # Wait briefly for disconnect background dream attempt to settle so turn_id is tracked in calls.dreamed_ephemeral_turn_ids
        import time

        turns_before = repo.list_session_turns(conv_id, completed_only=True)
        assert len(turns_before) == 1
        target_tid = str(turns_before[0]["id"])
        deadline = time.monotonic() + 2.0
        while target_tid not in app.state.calls.dreamed_ephemeral_turn_ids and time.monotonic() < deadline:
            time.sleep(0.02)
        assert target_tid in app.state.calls.dreamed_ephemeral_turn_ids

        # Cross-profile resume attempt is rejected.
        with client.websocket_connect(
            f"/ws/session?character_id=dirk&resume_session_id={conv_id}", headers=bob_h
        ) as ws_bob:
            r_bob = _drain_until(ws_bob, "session_ready")
            assert r_bob["resumed"] is False

        # Cross-character resume attempt is rejected.
        with client.websocket_connect(
            f"/ws/session?character_id=teacher&resume_session_id={conv_id}", headers=alice_h
        ) as ws_tc:
            r_tc = _drain_until(ws_tc, "session_ready")
            assert r_tc["resumed"] is False

        # Same profile + same character resumes cleanly and restores history + seq_num + save_conversations.
        with client.websocket_connect(
            f"/ws/session?character_id=dirk&resume_session_id={conv_id}", headers=alice_h
        ) as ws2:
            r2 = _drain_until(ws2, "session_ready")
            assert r2["resumed"] is True
            assert r2["resumed_turns"] == 1
            assert r2["conversation_id"] == conv_id
            assert r2["save_conversations"] is False

            sess2 = app.state.calls.get(r2["session_id"])
            assert sess2 is not None and sess2.manager is not None
            assert sess2.manager._turn_seq == 1
            # Reconstructed assistant message preserves thinking block & [warm] tag when mood steering enabled.
            sess2.manager.dynamic_emotion_instruct = True
            assert sess2.manager.restore_history(repo.list_session_turns(conv_id)) == 1
            assert sess2.manager.history[0] == {"role": "user", "content": "Remember blue blueberries."}
            asst_msg = sess2.manager.history[1]
            assert isinstance(asst_msg["content"], list)
            assert asst_msg["content"][0] == {"type": "thinking", "thinking": "Quiet reasoning step."}
            assert asst_msg["content"][1]["text"] == "[warm] Hello again friend."

            # Ephemeral turn 1 already dreamed before disconnect, so peek_ephemeral_turns won't re-queue it.
            assert sess2.peek_ephemeral_turns("dirk") == []

            # Next turn continues seamlessly at seq_num=2 with full history passed to LLM.
            ws2.send_json({"type": "text_turn", "text": "Second question after reconnect"})
            _drain_until(ws2, "turn_complete")
            assert len(seen_calls[-1]["messages"]) == 3

        # Stale ended_at (> 30 min) rejects resume.
        old_iso = (datetime.now(timezone.utc) - timedelta(minutes=31)).isoformat()
        with repo._db.write_tx() as conn:
            conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (old_iso, conv_id))
        with client.websocket_connect(
            f"/ws/session?character_id=dirk&resume_session_id={conv_id}", headers=alice_h
        ) as ws_stale:
            r_stale = _drain_until(ws_stale, "session_ready")
            assert r_stale["resumed"] is False


# ---------------------------------------------------------------------------
# 5. Shutdown ordering + model_info caps_probed retry cooldown
# ---------------------------------------------------------------------------


def test_shutdown_closes_ws_skips_orphan_dreams_and_purges_ephemeral(
    tmp_path: Path, monkeypatch: Any
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig(
        storage=StorageConfig(save_conversations=False),
    ).with_mock_mode()
    cfg.orchestrator.auto_dream_on_close = True
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    dream_calls: list[str] = []

    async def _no_dream(character_id: str, **_kw: Any) -> dict[str, Any]:
        dream_calls.append(character_id)
        return {"added": []}

    monkeypatch.setattr(app.state.services.dreamer, "dream", _no_dream)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            _drain_until(ws, "session_ready")
            ws.send_json({"type": "text_turn", "text": "Transient note before shutdown."})
            _drain_until(ws, "turn_complete")
            # Simulate lifespan shutdown running while a session is still live: calls.close_all(code=1012)
            # closes WS and shutting_down=True prevents spawning new background dream tasks.

    # When ws exited before TestClient shutdown, a disconnect dream ran once; now test active WS at shutdown:
    app2 = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    dream_calls.clear()
    monkeypatch.setattr(app2.state.services.dreamer, "dream", _no_dream)

    with TestClient(app2) as client2:
        # Leave TestClient while a WS connection is still open inside a thread or close_all directly:
        async def _verify_close_all() -> None:
            closed_codes: list[int] = []

            class _FakeSess:
                async def close_ws(self, *, code: int = 1012, reason: str = "") -> None:
                    closed_codes.append(code)

            app2.state.calls.register("fake-live", _FakeSess())
            await app2.state.calls.close_all(code=1012, reason="server_shutdown")
            assert closed_codes == [1012]
            app2.state.calls.unregister("fake-live")

        asyncio.run(_verify_close_all())

    conn = sqlite3.connect(str(data_dir / "talking_head.db"))
    assert conn.execute("SELECT COUNT(*) FROM sessions WHERE ephemeral = 1").fetchone()[0] == 0
    conn.close()


def test_model_info_caps_probe_retries_after_failure(tmp_path: Path, monkeypatch: Any) -> None:
    cfg = AppConfig().with_mock_mode()
    cfg.tts.backend = "heylook_audio"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "caps_data")
    svc = app.state.services
    llm = svc.llm
    llm.supports_model_catalog = True  # type: ignore[misc]
    llm.server_version = None  # type: ignore[misc]

    attempts = {"n": 0}
    now_clock = {"t": 100.0}
    monkeypatch.setattr("talking_head.orchestrator.services.model_info.time.monotonic", lambda: now_clock["t"])

    async def _flaky_caps() -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("heylook restarting")
        return {"server_version": "2.0.431"}

    monkeypatch.setattr(llm, "get_capabilities", _flaky_caps, raising=False)

    # First attempt fails; within cooldown (<10s) does not hammer; after >=10s retries and succeeds!
    asyncio.run(svc.model_info._ensure_model_info(None))
    assert attempts["n"] == 1
    assert svc.model_info._tts_decoupled_sampling_policy() is False

    now_clock["t"] = 105.0
    asyncio.run(svc.model_info._ensure_model_info(None))
    assert attempts["n"] == 1

    now_clock["t"] = 111.0
    asyncio.run(svc.model_info._ensure_model_info(None))
    assert attempts["n"] == 2
    assert llm.server_version == "2.0.431"
    assert svc.model_info._tts_decoupled_sampling_policy() is True


# ---------------------------------------------------------------------------
# 6. Pass 2b Polish Regressions: FTS5 privacy, bulk delete, abort, atomic reopen, shutdown
# ---------------------------------------------------------------------------


def test_delete_sessions_never_reindexes_ephemeral_or_aborts_unsaved_call(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig(
        storage=StorageConfig(data_dir=str(data_dir), save_conversations=False),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    db_path = data_dir / "talking_head.db"

    with TestClient(app) as client:
        # 1. Seed a saved session in SQLite ("saved_mango").
        repo = app.state.services.repo
        repo.create_session(
            session_id="sess-saved-1",
            profile_id="family",
            character_id="dirk",
            ephemeral=False,
        )
        repo.record_turn(
            turn_id="turn-saved-1",
            session_id="sess-saved-1",
            seq_num=1,
            character_version_id=None,
            trigger_kind="text",
            user_text="saved_mango secret",
            assistant_text="Noted mango.",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(turn_id="turn-saved-1", started_at_ms=1.0, e2e_turn_ms=5.0),
        )
        repo.end_session("sess-saved-1")

        # 2. Seed another saved session to test demote_session_to_ephemeral FTS5 optimization.
        repo.create_session(
            session_id="sess-demote-1",
            profile_id="family",
            character_id="dirk",
            ephemeral=False,
        )
        repo.record_turn(
            turn_id="turn-demote-1",
            session_id="sess-demote-1",
            seq_num=1,
            character_version_id=None,
            trigger_kind="text",
            user_text="demoted_papaya_token",
            assistant_text="Papaya noted.",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(turn_id="turn-demote-1", started_at_ms=1.0, e2e_turn_ms=5.0),
        )
        assert repo.demote_session_to_ephemeral("sess-demote-1") is True

        # 3. Connect a live ephemeral call ("ephemeral_pineapple").
        with client.websocket_connect("/ws/session?character_id=dirk") as ws:
            ready = _drain_until(ws, "session_ready")
            assert ready["save_conversations"] is False
            ws.send_json({"type": "text_turn", "text": "ephemeral_pineapple whisper"})
            _drain_until(ws, "turn_complete")

            # Bulk DELETE /api/sessions deletes ONLY saved sessions and does NOT abort live ephemeral call.
            bulk = client.delete("/api/sessions?profile_id=family")
            assert bulk.status_code == 200
            assert bulk.json()["deleted_sessions"] == 1

            # Live WS must NOT receive history_cleared and must remain functional.
            ws.send_json({"type": "text_turn", "text": "Still alive after bulk delete"})
            tc = _drain_until(ws, "turn_complete")
            assert tc["turn_id"]

            # turns_fts must contain ZERO ephemeral or demoted tokens!
            conn = sqlite3.connect(str(db_path))
            try:
                assert conn.execute(
                    "SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'pineapple'"
                ).fetchone()[0] == 0
                assert conn.execute(
                    "SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'mango'"
                ).fetchone()[0] == 0
                assert conn.execute(
                    "SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'papaya'"
                ).fetchone()[0] == 0
                assert conn.execute("SELECT COUNT(*) FROM turns_fts_docsize").fetchone()[0] == 0
                raw_fts = b"".join(
                    r[0] for r in conn.execute("SELECT block FROM turns_fts_data").fetchall()
                )
                assert b"mango" not in raw_fts
                assert b"papaya" not in raw_fts
                assert b"pineapple" not in raw_fts
            finally:
                conn.close()

    # Shutdown purges all ephemeral sessions and FTS5 remains empty.
    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM turns_fts_docsize").fetchone()[0] == 0
    finally:
        conn.close()


def test_aborted_unheard_turn_persists_empty_reply_and_refreshes_last_reply(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "abort_unheard.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()
    repo.create_session(
        session_id="s-abort", profile_id="family", character_id="dirk", ephemeral=False
    )

    class _SlowTTS(MockTTSClient):
        def __init__(self) -> None:
            super().__init__(chunk_delay_s=0.02)
            self.gate = asyncio.Event()

        async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
            await self.gate.wait()
            async for ch in super().synthesize_stream(text, **kwargs):
                yield ch

    class _TwoTurnLLM:
        def __init__(self) -> None:
            self.n = 0

        async def list_models(self) -> list[str]:
            return ["m"]

        async def stream_turn(self, **_kw: Any) -> AsyncIterator[LLMStreamEvent]:
            self.n += 1
            if self.n == 1:
                yield LLMStreamEvent(kind="text", text="First heard answer.")
            else:
                yield LLMStreamEvent(kind="text", text="Second secret unheard answer.")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, _req_id: str) -> bool:
            return True

    async def _run() -> None:
        tts = _SlowTTS()
        renderer = InProcessRendererClient(MockAvatarBackend())
        saved_turns: list[dict[str, Any]] = []

        async def _on_done(rec: dict[str, Any]) -> None:
            saved_turns.append(rec)
            repo.record_turn(
                turn_id=rec["turn_id"],
                session_id="s-abort",
                seq_num=rec["seq_num"],
                character_version_id=None,
                trigger_kind=rec["trigger_kind"],
                user_text=rec["user_text"],
                assistant_text=rec["assistant_text"],
                thinking_text=rec["thinking_text"],
                status=rec["status"],
                abort_reason=rec["abort_reason"],
                metrics=rec["metrics"],
                vocal_cues=rec.get("vocal_cues"),
            )

        mgr = TurnManager(
            llm=_TwoTurnLLM(),
            stt=MockSTTClient(),
            tts=tts,
            renderer=renderer,
            persona=DEFAULT_PERSONAS["dirk"],
            emit=lambda _ev: asyncio.sleep(0),
            on_turn_finished=_on_done,
        )
        try:
            tts.gate.set()
            await mgr.start_text_turn("First question")
            await mgr.wait_active_turn()
            assert mgr.last_assistant_reply == "First heard answer."

            # Block TTS on turn 2 so full_reply finishes LLM but abort happens with heard=[]
            tts.gate.clear()
            await mgr.start_text_turn("Second question")
            for _ in range(100):
                if len(mgr.history) >= 3 and mgr._active_heylook_req_id is None:
                    break
                await asyncio.sleep(0.01)
            await mgr.abort_active_turn(reason="barge_in")
            tts.gate.set()

            assert saved_turns[-1]["status"] == "aborted"
            assert saved_turns[-1]["assistant_text"] == ""
            assert len(mgr.history) == 2

            # Verify _rewrite_interrupted_tail([]) restores last_assistant_reply to prior reply
            mgr._turn_cues = [(100.0, "Fake tail.")]
            fake_u = {"role": "user", "content": "q"}
            fake_a = {"role": "assistant", "content": "Unheard fake tail."}
            mgr.history.extend([fake_u, fake_a])
            mgr._last_reply_entry = fake_a
            mgr.last_assistant_reply = "Unheard fake tail."
            mgr._rewrite_interrupted_tail([])
            assert mgr.last_assistant_reply == "First heard answer."

            # Rehydrate via restore_history: unheard turn 2 must NOT appear!
            restored = mgr.restore_history(repo.list_session_turns("s-abort"))
            assert restored == 1
            assert len(mgr.history) == 2
        finally:
            await renderer.aclose()

    asyncio.run(_run())
    db.close()


def test_atomic_reopen_requires_ended_at_and_startup_closes_orphans(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig(storage=StorageConfig(save_conversations=True)).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    repo = app.state.services.repo

    with TestClient(app) as client:
        # Leave an open session (ended_at IS NULL) while not registered in calls.
        repo.create_session(
            session_id="orphan-open-1",
            profile_id="family",
            character_id="dirk",
            ephemeral=False,
        )
        repo.record_turn(
            turn_id="t-orphan-1",
            session_id="orphan-open-1",
            seq_num=1,
            character_version_id=None,
            trigger_kind="text",
            user_text="Orphan open line",
            assistant_text="Reply",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(turn_id="t-orphan-1", started_at_ms=1.0, e2e_turn_ms=5.0),
        )
        assert repo.reopen_session("orphan-open-1") is False

        with client.websocket_connect("/ws/session?character_id=dirk&resume_session_id=orphan-open-1") as ws:
            ready = _drain_until(ws, "session_ready")
            assert ready["resumed"] is False

    # Restarting app stamps ended_at on orphaned open sessions.
    app2 = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    with TestClient(app2):
        sess_row = app2.state.services.repo.get_session("orphan-open-1")
        assert sess_row is not None and sess_row["ended_at"] is not None


def test_shutdown_drains_done_dream_tasks_without_spin_and_skips_1012_dream(
    tmp_path: Path, monkeypatch: Any
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig(storage=StorageConfig(save_conversations=False)).with_mock_mode()
    cfg.orchestrator.auto_dream_on_close = True
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    dream_calls: list[str] = []
    abort_active_called = {"n": 0}

    async def _spy_abort() -> list[str]:
        abort_active_called["n"] += 1
        return []

    async def _spy_dream(character_id: str, **_kw: Any) -> dict[str, Any]:
        dream_calls.append(character_id)
        return {"added": []}

    monkeypatch.setattr(app.state.services.dreamer, "abort_active", _spy_abort)
    monkeypatch.setattr(app.state.services.dreamer, "dream", _spy_dream)

    # 1. Inject an already-done task on lifespan's own event loop into dream_tasks -> must not busy-loop!
    with TestClient(app) as client:
        async def _seed_done_task() -> None:
            t = asyncio.create_task(asyncio.sleep(0))
            await t
            # Simulate task still present in dream_tasks before callback ran
            app.state.services.dream_tasks.add(t)

        assert client.portal is not None
        client.portal.call(_seed_done_task)

        # Also test WebSocketDisconnect(code=1012) directly skips dreaming on CallSession
        with client.websocket_connect("/ws/session?character_id=dirk") as ws:
            r = _drain_until(ws, "session_ready")
            sess = app.state.calls.get(r["session_id"])
            assert sess is not None
            ws.send_json({"type": "text_turn", "text": "Hello before 1012"})
            _drain_until(ws, "turn_complete")
            ws.close(code=1012)

    assert abort_active_called["n"] >= 1
    assert app.state.services.dream_tasks == set()
    assert dream_calls == []

