"""Unit + API integration tests for SQLite3 repository, blobs, auth, and REST/WS endpoints."""

from __future__ import annotations

import base64
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from talking_head.auth import AuthError, RequestAuthResolver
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
    # Every numbered migration on disk, in order: a fresh database applies them all.
    migrations_dir = Path(__file__).resolve().parents[1] / "src" / "talking_head" / "db" / "migrations"
    on_disk = sorted(int(p.stem.split("_", 1)[0]) for p in migrations_dir.glob("[0-9]*_*.sql"))
    assert on_disk == [200, 201]
    assert applied == on_disk
    assert db.migrate() == []  # idempotent

    with db.read_conn() as rconn:
        user_ver = int(rconn.execute("PRAGMA user_version;").fetchone()[0])
        assert user_ver == 2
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
    conn_admin = SimpleNamespace(
        client=SimpleNamespace(host="192.168.1.10"),
        headers={
            "X-Proxy-Secret": "proxy-secret-xyz",
            "Remote-User": "admin-sub-123",
            "Remote-Email": "admin@example.com",
            "Remote-Name": "Admin",
            "Remote-Groups": "family, homelab-admins",
        },
        query_params={},
    )
    resolver = RequestAuthResolver(
        AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["192.168.1.10/32"],
            proxy_secret="proxy-secret-xyz",
            admin_group="homelab-admins",
        ),
        repo,
    )
    resolver.validate_startup()
    prof = resolver.resolve_profile(conn_admin)  # type: ignore[arg-type]
    assert prof["external_sub"] == "admin-sub-123"
    assert prof["display_name"] == "Admin"
    assert prof["email"] == "admin@example.com"
    assert prof["role"] == "admin"

    conn_member = SimpleNamespace(
        client=SimpleNamespace(host="192.168.1.10"),
        headers={
            "X-Proxy-Secret": "proxy-secret-xyz",
            "Remote-User": "kid-sub-9",
            "Remote-Name": "Kiddo",
            "Remote-Groups": "family",
        },
        query_params={},
    )
    prof2 = resolver.resolve_profile(conn_member)  # type: ignore[arg-type]
    assert prof2["role"] == "member"
    db.close()


def test_trusted_proxy_refuses_empty_secret_and_empty_ips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "auth_val.db")
    db.migrate()
    repo = Repository(db, BlobStore(tmp_path, db))

    monkeypatch.delenv("TALKING_HEAD_PROXY_SECRET", raising=False)
    monkeypatch.delenv("TALKING_HEAD_PROXY_SECRET_FILE", raising=False)

    # Empty secret -> ValueError
    with pytest.raises(ValueError, match="proxy secret"):
        create_orchestrator_app(
            AppConfig(auth=AuthConfig(mode="trusted_proxy", trusted_proxy_ips=["127.0.0.1/32"])).with_mock_mode(),
            in_process_renderer=True,
            data_dir=tmp_path / "d1",
        )

    # Empty trusted_proxy_ips -> ValueError
    with pytest.raises(ValueError, match="trusted_proxy_ips"):
        RequestAuthResolver(
            AuthConfig(mode="trusted_proxy", proxy_secret="secret-abc", trusted_proxy_ips=[]),
            repo,
        ).validate_startup()

    # Secret resolved from proxy_secret_file -> succeeds
    sec_file = tmp_path / "proxy_secret"
    sec_file.write_text("file-secret-789\n", encoding="utf-8")
    resolver_file = RequestAuthResolver(
        AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["10.0.0.0/8"],
            proxy_secret_file=str(sec_file),
        ),
        repo,
    )
    resolver_file.validate_startup()

    # IPv4-mapped IPv6 proxy client matches IPv4 CIDR
    mapped_conn = SimpleNamespace(
        client=SimpleNamespace(host="::ffff:10.1.2.3"),
        headers={"X-Proxy-Secret": "file-secret-789", "Remote-User": "alice"},
        query_params={},
    )
    assert resolver_file.resolve_profile(mapped_conn)["external_sub"] == "alice"  # type: ignore[arg-type]

    # Env secret override works
    monkeypatch.setenv("TALKING_HEAD_PROXY_SECRET", "env-secret-456")
    resolver_env = RequestAuthResolver(
        AuthConfig(mode="trusted_proxy", trusted_proxy_ips=["127.0.0.1/32"]),
        repo,
    )
    resolver_env.validate_startup()
    db.close()


def test_trusted_proxy_fail_closed_http_and_ws(tmp_path: Path) -> None:
    cfg = AppConfig(
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="caddy-shared-secret",
            admin_group="admins",
        )
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    with TestClient(app) as client:
        # Unauthenticated or missing secret -> 401 across API routes & static/root, never falls back to family
        for path in ("/api/me", "/api/characters", "/api/telemetry/turns"):
            r = client.get(path)
            assert r.status_code == 401
            assert r.headers.get("x-content-type-options") == "nosniff"
            assert r.headers.get("referrer-policy") == "same-origin"
            assert r.headers.get("x-frame-options") == "SAMEORIGIN"

        # Wrong secret -> 401
        assert (
            client.get(
                "/api/me",
                headers={"X-Proxy-Secret": "wrong", "Remote-User": "alice"},
            ).status_code
            == 401
        )

        # Missing Remote-User even with right secret -> 401
        assert (
            client.get(
                "/api/me",
                headers={"X-Proxy-Secret": "caddy-shared-secret"},
            ).status_code
            == 401
        )

        # Unauthenticated WS /ws/session rejected before accept()
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/session"):
                pass

        # Valid proxy secret + identity headers -> 200 & WS connects under SSO profile
        ok_headers = {
            "X-Proxy-Secret": "caddy-shared-secret",
            "Remote-User": "kiddo-1",
            "Remote-Email": "kiddo@example.com",
            "Remote-Name": "Kiddo",
            "Remote-Groups": "family",
        }
        me = client.get("/api/me", headers=ok_headers)
        assert me.status_code == 200
        assert me.json()["profile"]["external_sub"] == "kiddo-1"
        assert me.json()["profile"]["role"] == "member"
        assert client.get("/api/characters", headers=ok_headers).status_code == 200

        with client.websocket_connect("/ws/session", headers=ok_headers) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

    # Untrusted source IP -> 401 even when secret + user headers match
    cfg_bad_ip = AppConfig(
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["10.99.99.99/32"],
            proxy_secret="caddy-shared-secret",
        )
    ).with_mock_mode()
    app_bad_ip = create_orchestrator_app(cfg_bad_ip, in_process_renderer=True, data_dir=tmp_path / "data2")
    with TestClient(app_bad_ip) as client_bad_ip:
        r = client_bad_ip.get(
            "/api/me",
            headers={"X-Proxy-Secret": "caddy-shared-secret", "Remote-User": "alice"},
        )
        assert r.status_code == 401
        with pytest.raises(WebSocketDisconnect):
            with client_bad_ip.websocket_connect(
                "/ws/session",
                headers={"X-Proxy-Secret": "caddy-shared-secret", "Remote-User": "alice"},
            ):
                pass


def test_orchestrator_rest_and_ws_persistence_end_to_end(tmp_path: Path) -> None:
    from talking_head.config import StorageConfig

    cfg = AppConfig(storage=StorageConfig(save_conversations=True)).with_mock_mode()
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

        exp = client.get(f"/api/characters/{ada['id']}/export.zip")
        assert exp.status_code == 200
        assert exp.content[:2] == b"PK"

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


def test_loopback_xff_refused_and_uvicorn_proxy_headers_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import sys

    import httpx

    from talking_head.config import RendererConfig
    from talking_head.orchestrator import app as orch_mod
    from talking_head.renderer import server as ren_mod

    # 1. Renderer default binds to loopback (because /ws/render is unauthenticated)
    assert RendererConfig().host == "127.0.0.1"

    # 2. Loopback client spoofing X-Forwarded-For: 192.0.2.251 must be refused (401)
    cfg = AppConfig(
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["192.0.2.251/32"],
            proxy_secret="caddy-shared-secret",
        )
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "xff_data")

    async def probe_loopback_xff() -> int:
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as ac:
            resp = await ac.get(
                "/api/me",
                headers={
                    "X-Forwarded-For": "192.0.2.251",
                    "X-Proxy-Secret": "caddy-shared-secret",
                    "Remote-User": "alice",
                },
            )
            return resp.status_code

    assert asyncio.run(probe_loopback_xff()) == 401

    # 3. Both orchestrator.main() and renderer.main() pass proxy_headers=False to uvicorn.run
    monkeypatch.chdir(tmp_path)
    uv_calls: list[dict] = []
    monkeypatch.setattr(orch_mod.uvicorn, "run", lambda _app, **kw: uv_calls.append(kw))

    monkeypatch.setattr(sys, "argv", ["talking-head", "--mock"])
    orch_mod.main()
    assert len(uv_calls) == 1
    assert uv_calls[0].get("proxy_headers") is False

    uv_calls.clear()
    monkeypatch.setattr(sys, "argv", ["talking-head-renderer", "--backend", "mock"])
    ren_mod.main()
    assert len(uv_calls) == 1
    assert uv_calls[0].get("proxy_headers") is False
    assert uv_calls[0].get("host") == "127.0.0.1"


def test_a_replaced_portrait_does_not_keep_the_old_full_frame(tmp_path: Path) -> None:
    """The full frame is what a re-framing cuts from, so it must belong to the current portrait."""
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()

    old, new, full = (
        blobs.put_bytes(_PNG_1X1 + tag, kind="portrait", mime_type="image/png", ext="png")
        for tag in (b"old", b"new", b"full")
    )
    char = repo.create_character(name="Framed", system_prompt="Hi.", primary_portrait_sha256=old)
    repo.upsert_character_pose(char["active_version_id"], "full_frame", full, sort_order=1)

    def pose_keys(c: dict) -> set[str]:
        return {p["pose_key"] for p in repo.get_character(c["id"])["poses"]}

    same = repo.patch_character(char["id"], row_version=char["row_version"], updates={"tagline": "x"})
    assert pose_keys(same) == {"default", "full_frame"}

    changed = repo.patch_character(
        char["id"], row_version=same["row_version"], updates={"primary_portrait_sha256": new}
    )
    assert pose_keys(changed) == {"default"}
    db.close()
