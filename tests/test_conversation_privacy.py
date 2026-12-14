"""Privacy invariants: ephemeral-by-default conversations, zero webcam storage, and deletion."""

from __future__ import annotations

import base64
import io
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.config import AppConfig, AuthConfig, StorageConfig, load_config
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.dreamer import MemoryDreamer
from talking_head.clients.heylook import LLMStreamEvent


def _recv_until(ws: Any, target_type: str, limit: int = 500) -> dict[str, Any]:
    for _ in range(limit):
        msg = ws.receive_json()
        if msg.get("type") == target_type:
            return msg
    raise AssertionError(f"Did not receive {target_type!r} within {limit} frames")


def _tiny_jpeg_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 80, 200)).save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _db_scalar(db_path: Path, sql: str, params: tuple[Any, ...] = ()) -> Any:
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(sql, params).fetchone()
        return row[0] if row is not None else None
    finally:
        conn.close()


def test_secure_delete_pragma_is_enabled(tmp_path: Path) -> None:
    db = Database(tmp_path / "secure.db")
    try:
        with db.write_tx() as conn:
            val = conn.execute("PRAGMA secure_delete;").fetchone()[0]
        assert int(val) == 1
    finally:
        db.close()


def test_retired_store_vision_snapshots_is_ignored_and_never_persists_webcam_media(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    toml_path = tmp_path / "old.toml"
    toml_path.write_text(
        '[storage]\nstore_vision_snapshots = true\nsave_conversations = true\n',
        encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        cfg = load_config(toml_path, mock=True, load_tuned=False)
    assert not hasattr(cfg.storage, "store_vision_snapshots")
    assert cfg.storage.save_conversations is True
    assert any("store_vision_snapshots" in r.message for r in caplog.records)

    data_dir = tmp_path / "data"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = _recv_until(ws, "session_ready")
            assert ready["save_conversations"] is True
            ws.send_json(
                {
                    "type": "show_and_tell",
                    "jpeg_b64": _tiny_jpeg_b64(),
                    "text": "What am I holding?",
                }
            )
            _recv_until(ws, "turn_complete")

    db_path = data_dir / "talking_head.db"
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns") == 1
    with sqlite3.connect(str(db_path)) as conn:
        turn_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(turns)").fetchall()}
    assert "vision_blob_sha256" not in turn_cols
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM media_blobs WHERE kind = 'webcam_snap'") == 0


def test_conversations_are_ephemeral_by_default_and_opt_in_flushes_current_chat(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig().with_mock_mode()
    assert cfg.storage.save_conversations is False
    db_path = data_dir / "talking_head.db"

    app1 = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    with TestClient(app1) as client:
        # 1. Default call: multi-turn history stays in SQLite as ephemeral=1 while live
        #    (hidden from /api/sessions, turns_fts, and telemetry text) and purged on shutdown.
        with client.websocket_connect("/ws/session") as ws:
            ready = _recv_until(ws, "session_ready")
            assert ready["save_conversations"] is False
            ws.send_json({"type": "text_turn", "text": "Keep this off the record please."})
            _recv_until(ws, "turn_complete")
            ws.send_json({"type": "text_turn", "text": "What did I just ask you to do?"})
            _recv_until(ws, "turn_complete")

            sess = app1.state.calls.get(ready["session_id"])
            assert sess is not None
            active_mgr = sess.manager
            assert len(active_mgr.history) == 4
            assert "off the record" in str(active_mgr.history[0]["content"])
            assert "What did I just ask" in str(active_mgr.history[2]["content"])

            assert client.get("/api/sessions").json()["sessions"] == []
            assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'record'") == 0
            assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns_fts_docsize") == 0
            telem = client.get("/api/telemetry/turns").json()["turns"]
            assert telem and all(t["user_text"] == "" and t["assistant_text"] == "" for t in telem)

    # Shutdown purges ephemeral transcripts while preserving anonymous decoupled turn_metrics.
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM sessions") == 0
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns") == 0
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM turn_metrics WHERE session_ephemeral = 1") == 2

    # 2. Opting in mid-call atomically promotes the ephemeral session + turns to saved (ephemeral=0).
    app2 = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    with TestClient(app2) as client:
        with client.websocket_connect("/ws/session") as ws:
            _recv_until(ws, "session_ready")
            ws.send_json({"type": "text_turn", "text": "First unsaved line."})
            _recv_until(ws, "turn_complete")
            assert _db_scalar(db_path, "SELECT COUNT(*) FROM sessions WHERE ephemeral = 0") == 0

            ws.send_json({"type": "set_config", "save_conversations": True})
            upd = _recv_until(ws, "config_updated")
            assert upd["save_conversations"] is True

            ws.send_json({"type": "text_turn", "text": "Second saved line."})
            _recv_until(ws, "turn_complete")

        saved = client.get("/api/sessions").json()["sessions"]
        assert len(saved) == 1
        assert saved[0]["turn_count"] == 2
        assert "First unsaved line" in saved[0]["preview_text"]

    assert _db_scalar(db_path, "SELECT COUNT(*) FROM sessions") == 1
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns") == 2


@pytest.mark.asyncio
async def test_ram_only_dreaming_extracts_memories_without_saving_conversation(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "dream.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()
    repo.seed_defaults()

    class _FakeLLM:
        async def stream_turn(self, **_kwargs: Any):
            yield LLMStreamEvent(
                kind="text",
                text='<memory category="preference">Loves dark roast coffee.</memory>',
            )
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, _req_id: str) -> bool:
            return True

    dreamer = MemoryDreamer(
        repo=repo,
        llm=_FakeLLM(),  # type: ignore[arg-type]
        model_getter=lambda: "mock-llm",
        is_busy_fn=lambda: False,
    )
    res = await dreamer.dream(
        "dirk",
        profile_id="family",
        job_type="session_close",
        turns_override=[
            {
                "id": "ram-turn-1",
                "session_id": "ram-sess-1",
                "user_text": "I love dark roast coffee every morning.",
                "assistant_text": "Solid choice!",
            }
        ],
    )
    assert len(res["added"]) == 1
    assert res["added"][0]["fact_text"] == "Loves dark roast coffee."
    assert res["added"][0]["source_session_id"] is None
    assert res["added"][0]["source_turn_id"] is None

    # Zero sessions/turns stored, while memory is persisted and deletable.
    with db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0
    mems = repo.list_memories("dirk", profile_id="family")
    assert len(mems) == 1
    assert repo.delete_memory(str(mems[0]["id"]), profile_id="family") is True
    assert repo.list_memories("dirk", profile_id="family") == []
    with db.read_conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM character_memories").fetchone()[0] == 0
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'coffee'"
            ).fetchone()[0]
            == 0
        )
    db.close()


def test_delete_sessions_and_memories_enforce_profile_privacy_and_rotate_active_call(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig(
        storage=StorageConfig(data_dir=str(data_dir), save_conversations=True),
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["127.0.0.1/32", "testclient"],
            proxy_secret="test-secret",
        ),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)

    alice_h = {
        "X-Proxy-Secret": "test-secret",
        "Remote-User": "alice",
        "Remote-Name": "Alice",
        "Remote-Groups": "family",
    }
    bob_h = {
        "X-Proxy-Secret": "test-secret",
        "Remote-User": "bob",
        "Remote-Name": "Bob",
        "Remote-Groups": "family",
    }

    with TestClient(app) as client:
        # Alice has a saved conversation and a memory.
        with client.websocket_connect("/ws/session", headers=alice_h) as ws_a:
            _recv_until(ws_a, "session_ready")
            ws_a.send_json({"type": "text_turn", "text": "Alice secret xylophone note."})
            _recv_until(ws_a, "turn_complete")

        alice_mem = client.post(
            "/api/characters/dirk/memories",
            headers=alice_h,
            json={"fact_text": "Alice plays xylophone."},
        ).json()

        # Bob has his own saved conversation (and stays connected while we delete it!).
        with client.websocket_connect("/ws/session", headers=bob_h) as ws_b:
            _recv_until(ws_b, "session_ready")
            ws_b.send_json({"type": "text_turn", "text": "Bob private mango chat."})
            _recv_until(ws_b, "turn_complete")

            alice_sessions = client.get("/api/sessions", headers=alice_h).json()["sessions"]
            bob_sessions = client.get("/api/sessions", headers=bob_h).json()["sessions"]
            assert len(alice_sessions) == 1
            assert len(bob_sessions) == 1
            alice_sid = alice_sessions[0]["id"]
            bob_sid = bob_sessions[0]["id"]
            assert alice_sid != bob_sid

            # Bob cannot delete Alice's session or memory (gets 404, no cross-profile leak).
            assert client.delete(f"/api/sessions/{alice_sid}", headers=bob_h).status_code == 404
            assert client.delete(f"/api/memories/{alice_mem['id']}", headers=bob_h).status_code == 404

            # Deleting Bob's live active session rotates his call cleanly and erases SQLite + FTS5.
            del_res = client.delete(f"/api/sessions/{bob_sid}", headers=bob_h)
            assert del_res.status_code == 200
            assert del_res.json()["deleted_sessions"] == 1
            assert del_res.json()["deleted_turns"] == 1

            cleared = _recv_until(ws_b, "history_cleared")
            assert cleared["reason"] == "conversation_deleted"

            # Bob can continue talking on the rotated session without any FK error.
            ws_b.send_json({"type": "text_turn", "text": "Fresh turn after delete."})
            _recv_until(ws_b, "turn_complete")

        # Bob's deleted mango text is completely gone from SQLite and FTS5; Alice's is intact.
        assert client.get("/api/telemetry/turns?q=mango", headers=bob_h).json()["turns"] == []
        assert len(client.get("/api/sessions", headers=alice_h).json()["sessions"]) == 1

        # Alice deletes her own memory and all her saved conversations.
        assert client.delete(f"/api/memories/{alice_mem['id']}", headers=alice_h).status_code == 200
        assert client.get("/api/characters/dirk/memories", headers=alice_h).json()["memories"] == []
        bulk_del = client.delete("/api/sessions", headers=alice_h)
        assert bulk_del.status_code == 200
        assert bulk_del.json()["deleted_sessions"] == 1
        assert client.get("/api/sessions", headers=alice_h).json()["sessions"] == []


def test_live_call_learn_from_chat_dreams_from_ram_without_saving_transcript(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)

    # Swap dreamer's LLM to emit one memory tag deterministically.
    dreamer = app.state.services.dreamer
    assert isinstance(dreamer, MemoryDreamer)

    class _MemLLM:
        async def stream_turn(self, **_kwargs: Any):
            yield LLMStreamEvent(
                kind="text",
                text='<memory category="fact">Has a golden retriever named Sunny.</memory>',
            )
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, _req_id: str) -> bool:
            return True

    dreamer._llm = _MemLLM()  # type: ignore[assignment]

    db_path = data_dir / "talking_head.db"
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = _recv_until(ws, "session_ready")
            assert ready["save_conversations"] is False
            ws.send_json({"type": "text_turn", "text": "My golden retriever is named Sunny!"})
            _recv_until(ws, "turn_complete")

            assert client.get("/api/sessions").json()["sessions"] == []
            assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH 'Sunny'") == 0
            assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns_fts_docsize") == 0

            # Click "Learn from chat" while the unsaved call is still open.
            res = client.post("/api/characters/dirk/dream", json={"profile_id": "family"})
            assert res.status_code == 200
            body = res.json()
            assert len(body["added"]) == 1
            assert body["added"][0]["fact_text"] == "Has a golden retriever named Sunny."

            # Clicking a second time with no new turns doesn't re-scan the same turn.
            res2 = client.post("/api/characters/dirk/dream", json={"profile_id": "family"})
            assert res2.status_code == 200
            assert res2.json().get("skipped") is True
            assert res2.json().get("reason") == "no_new_turns"

        mems = client.get("/api/characters/dirk/memories?profile_id=family").json()["memories"]
        assert any("Sunny" in m["fact_text"] for m in mems)

    # On shutdown, the ephemeral transcript is purged while the extracted memory remains.
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM sessions") == 0
    assert _db_scalar(db_path, "SELECT COUNT(*) FROM turns") == 0
