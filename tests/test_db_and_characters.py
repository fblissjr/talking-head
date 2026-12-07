"""Unit + API integration tests for SQLite3 repository, blobs, auth, and REST/WS endpoints."""

from __future__ import annotations

import base64
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from talking_head.auth import RequestAuthResolver
from talking_head.config import AppConfig, AuthConfig
from talking_head.db import BlobStore, ConflictError, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.protocol import TurnMetrics

# Minimal 1x1 transparent PNG
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
_PNG_1X1_DATA_URL = "data:image/png;base64," + base64.b64encode(_PNG_1X1).decode("ascii")


def test_sqlite_database_pragmas_strict_checks_and_reader_isolation(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    applied = db.migrate()
    assert applied == [1]
    assert db.migrate() == []  # idempotent

    with db.read_conn() as rconn:
        mode = rconn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"
        fk = rconn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert int(fk) == 1
        with pytest.raises(sqlite3.OperationalError):
            rconn.execute("DELETE FROM schema_migrations;")

    # Malformed JSON must fail CHECK(json_valid(prefs_json))
    with pytest.raises(sqlite3.IntegrityError):
        with db.write_tx() as wconn:
            wconn.execute(
                """
                INSERT INTO profiles(id, display_name, role, prefs_json, created_at, updated_at)
                VALUES ('bad', 'Bad', 'member', '{not-json', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                """
            )

    with db.write_tx() as wconn:
        assert wconn.execute("PRAGMA foreign_key_check;").fetchall() == []

    db.close()


def test_repository_versioning_optimistic_lock_fts_and_bundle_roundtrip(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)

    repo.ensure_default_profile()
    repo.seed_defaults()
    chars = repo.list_characters()
    assert len(chars) >= 5

    # Blob deduplication
    sha1 = blobs.put_bytes(_PNG_1X1, kind="portrait", mime_type="image/png", ext="png")
    sha2 = blobs.put_bytes(_PNG_1X1, kind="portrait", mime_type="image/png", ext="png")
    assert sha1 == sha2
    assert blobs.read_bytes(sha1) == _PNG_1X1

    # Create custom character
    created = repo.create_character(
        name="Nova",
        tagline="Orbital navigator",
        system_prompt="You are Nova, crisp and calm.",
        voice_id="serena",
        tts_instruct="Calm mission control voice.",
        primary_portrait_sha256=sha1,
    )
    assert created["row_version"] == 1
    assert created["active_version"]["version_num"] == 1
    assert created["portrait_url"] == f"/api/blobs/{sha1}"

    # Patch -> creates immutable v2 and increments row_version
    v2 = repo.patch_character(
        created["id"],
        row_version=1,
        updates={"tagline": "Deep-space navigator", "speech_speed": 1.1},
        change_note="Bump speed",
    )
    assert v2["row_version"] == 2
    assert v2["active_version"]["version_num"] == 2
    assert v2["active_version"]["speech_speed"] == 1.1

    # Stale row_version must raise ConflictError
    with pytest.raises(ConflictError):
        repo.patch_character(created["id"], row_version=1, updates={"tagline": "Stale"})

    # Rollback to v1
    versions = repo.list_versions(created["id"])
    assert [v["version_num"] for v in versions] == [2, 1]
    v1_id = versions[1]["id"]
    rolled = repo.activate_version(created["id"], v1_id, row_version=2)
    assert rolled["active_version"]["id"] == v1_id
    assert rolled["row_version"] == 3

    # Memories + FTS5 search
    mem = repo.add_memory(created["id"], fact_text="Prefers orbital diagrams before math.", pinned=True)
    assert mem["row_version"] == 1
    mem_hits = repo.search_memories("orbital", character_id=created["id"])
    assert len(mem_hits) == 1
    assert mem_hits[0]["id"] == mem["id"]

    # Sessions + Turns + FTS5 search
    repo.create_session(session_id="sess-1", character_id=created["id"], character_version_id=v1_id)
    repo.record_turn(
        turn_id="turn-1",
        session_id="sess-1",
        seq_num=1,
        character_version_id=v1_id,
        trigger_kind="text",
        user_text="What is apogee?",
        assistant_text="Apogee is the farthest point in orbit.",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id="turn-1", started_at_ms=1000.0, e2e_turn_ms=420.0),
    )
    turn_hits = repo.search_turns("apogee")
    assert len(turn_hits) == 1
    assert turn_hits[0]["id"] == "turn-1"

    # Export / import character.toml round-trip into a fresh DB
    bundle_dir = tmp_path / "export_nova"
    repo.export_character_bundle(created["id"], bundle_dir)
    assert (bundle_dir / "character.toml").is_file()
    assert (bundle_dir / "memory.md").is_file()

    db2 = Database(tmp_path / "th2.db")
    db2.migrate()
    repo2 = Repository(db2, BlobStore(tmp_path / "d2", db2))
    repo2.ensure_default_profile()
    imported = repo2.import_character_bundle(bundle_dir)
    assert imported["active_version"]["name"] == "Nova"
    assert len(repo2.list_memories(imported["id"])) == 1

    db2.close()
    db.close()


def test_request_auth_resolver_trusted_proxy_headers(tmp_path: Path) -> None:
    db = Database(tmp_path / "auth.db")
    db.migrate()
    repo = Repository(db, BlobStore(tmp_path, db))
    resolver = RequestAuthResolver(AuthConfig(mode="trusted_proxy", admin_group="homelab-admins"), repo)

    conn_admin = SimpleNamespace(
        headers={
            "Remote-User": "admin-sub-123",
            "Remote-Email": "admin@example.com",
            "Remote-Name": "Admin",
            "Remote-Groups": "family, homelab-admins",
        },
        query_params={},
    )
    prof = resolver.resolve_profile(conn_admin)  # type: ignore[arg-type]
    assert prof["external_sub"] == "admin-sub-123"
    assert prof["display_name"] == "Admin"
    assert prof["email"] == "admin@example.com"
    assert prof["role"] == "admin"

    conn_member = SimpleNamespace(
        headers={"Remote-User": "kid-sub-9", "Remote-Name": "Kiddo", "Remote-Groups": "family"},
        query_params={},
    )
    prof2 = resolver.resolve_profile(conn_member)  # type: ignore[arg-type]
    assert prof2["role"] == "member"
    db.close()


def test_orchestrator_rest_and_ws_persistence_end_to_end(tmp_path: Path) -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    with TestClient(app) as client:
        # Static ES-module UI & CSS
        home = client.get("/")
        assert home.status_code == 200
        assert "/static/js/main.js" in home.text
        assert client.get("/static/js/main.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200

        # Profiles / auth
        me = client.get("/api/me")
        assert me.status_code == 200
        assert me.json()["profile"]["id"] == "family"
        assert client.post("/api/profiles", json={"display_name": "Alex", "role": "member"}).status_code == 200
        assert len(client.get("/api/profiles").json()["profiles"]) >= 2

        # Characters CRUD + optimistic locking + blob serving
        chars = client.get("/api/characters").json()["characters"]
        assert len(chars) >= 5

        created = client.post(
            "/api/characters",
            json={
                "name": "Ada",
                "tagline": "Systems tutor",
                "system_prompt": "Be concise and warm.",
                "voice_id": "serena",
                "portrait_b64": _PNG_1X1_DATA_URL,
            },
        )
        assert created.status_code == 200
        ada = created.json()
        assert ada["portrait_url"].startswith("/api/blobs/")
        assert client.get(ada["portrait_url"]).status_code == 200

        # Stale patch -> 409; valid patch -> 200
        assert (
            client.patch(
                f"/api/characters/{ada['id']}",
                json={"row_version": 99, "tagline": "Nope"},
            ).status_code
            == 409
        )
        patched = client.patch(
            f"/api/characters/{ada['id']}",
            json={"row_version": 1, "tagline": "Updated tutor"},
        )
        assert patched.status_code == 200
        assert patched.json()["row_version"] == 2

        versions = client.get(f"/api/characters/{ada['id']}/versions").json()["versions"]
        assert len(versions) == 2
        old_v = versions[1]["id"]
        rb = client.post(
            f"/api/characters/{ada['id']}/versions/{old_v}/activate",
            json={"row_version": 2},
        )
        assert rb.status_code == 200
        assert rb.json()["active_version"]["id"] == old_v

        exp = client.post(f"/api/characters/{ada['id']}/export")
        assert exp.status_code == 200
        assert Path(exp.json()["exported_dir"], "character.toml").is_file()

        # WebSocket session -> audio_env switch + text turn -> SQLite telemetry persistence
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            ws.send_json({"type": "set_config", "audio_env": "headphones", "character_id": ada["id"]})
            cfg_ev = ws.receive_json()
            while cfg_ev.get("type") != "config_updated":
                cfg_ev = ws.receive_json()
            assert cfg_ev["audio_env"] == "headphones"
            assert cfg_ev["persona"]["name"] == "Ada"

            ws.send_json({"type": "text_turn", "text": "Hi Ada, say hello!"})
            saw_metrics = False
            for _ in range(2000):
                msg = ws.receive_json()
                if msg.get("type") == "turn_complete":
                    m = msg.get("metrics") or {}
                    assert m.get("e2e_turn_ms") is not None
                    saw_metrics = True
                    break
            assert saw_metrics

        turns = client.get("/api/telemetry/turns").json()["turns"]
        assert len(turns) >= 1
        assert turns[0]["user_text"] == "Hi Ada, say hello!"
        assert turns[0]["status"] == "completed"
