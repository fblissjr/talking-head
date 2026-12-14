"""Tests for isolated Admin SQL sandbox, NL-to-SQL, and Layer 1 origin/privacy hardening."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from talking_head.config import AppConfig, AuthConfig, StorageConfig
from talking_head.orchestrator.app import create_orchestrator_app


def _make_local_app(tmp_path: Path, *, allow_write: bool = False):
    cfg = AppConfig(
        storage=StorageConfig(
            save_conversations=True,
            admin_sql_allow_write=allow_write,
        )
    ).with_mock_mode()
    cfg._tuned_path = tmp_path / "talking-head.tuned.toml"
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def _make_trusted_app(tmp_path: Path, *, allow_write: bool = False):
    cfg = AppConfig(
        storage=StorageConfig(
            save_conversations=True,
            admin_sql_allow_write=allow_write,
        ),
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="caddy-secret-sql",
            admin_group="admins",
        ),
    ).with_mock_mode()
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def _proxy_headers(user: str, *, admin: bool = False) -> dict[str, str]:
    return {
        "X-Proxy-Secret": "caddy-secret-sql",
        "Remote-User": user,
        "Remote-Name": user.title(),
        "Remote-Groups": "admins,family" if admin else "family",
    }


def test_admin_sql_schema_and_all_examples_execute_cleanly(tmp_path: Path) -> None:
    app = _make_local_app(tmp_path, allow_write=False)
    with TestClient(app) as client:
        res = client.get("/api/admin/sql/schema")
        assert res.status_code == 200
        schema = res.json()

        assert schema["allow_write_enabled"] is False
        assert schema["max_rows_limit"] == 500
        assert "/" not in schema["db_name"] and "\\" not in schema["db_name"]

        view_names = {v["name"] for v in schema["views"]}
        assert view_names == {
            "v_active_characters",
            "v_character_version_history",
            "v_turn_perf",
            "v_storage_footprint",
            "v_active_memories",
        }
        table_names = {t["name"] for t in schema["tables"]}
        assert "characters" in table_names
        assert "turn_metrics" in table_names
        assert "turns_fts_data" not in table_names
        assert "turns_fts_idx" not in table_names
        assert "v_active_characters" in schema["cm6_schema"]
        assert "turn_metrics" in schema["cm6_schema"]

        examples = schema["examples"]
        example_ids = {ex["id"] for ex in examples}
        assert {
            "tts_delivery_audit",
            "audio_probe_calibration",
            "vision_wire_alignment",
            "voice_blob_health",
            "active_characters",
            "last_5_versions_diff",
            "model_latency_breakdown",
            "storage_footprint",
        }.issubset(example_ids)

        for ex in examples:
            q_res = client.post("/api/admin/sql/query", json={"sql": ex["sql"]})
            assert q_res.status_code == 200, f"Preset {ex['id']} failed: {q_res.text}"
            body = q_res.json()
            assert body["read_only"] is True


def test_admin_sql_readonly_fts5_truncation_blobs_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talking_head.db import admin_sql as admin_sql_mod

    app = _make_local_app(tmp_path, allow_write=False)
    with TestClient(app) as client:
        svc = app.state.services
        prof = svc.repo.ensure_default_profile()
        ch = svc.repo.list_characters()[0]
        svc.repo.create_session(
            session_id="sess-sql-ro",
            profile_id=prof["id"],
            character_id=ch["id"],
            ephemeral=False,
        )
        with svc.repo._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO turns(
                    id, session_id, seq_num, ephemeral, character_version_id,
                    trigger_kind, user_text, assistant_text, status, created_at
                ) VALUES ('turn-fts-1', ?, 1, 0, ?, 'text', 'hello sunshine', 'hi there', 'completed', '2026-12-14T00:00:00Z')
                """,
                ("sess-sql-ro", ch["active_version_id"]),
            )

        # FTS5 MATCH internally invokes PRAGMA data_version -> must succeed read-only
        fts_res = client.post(
            "/api/admin/sql/query",
            json={"sql": "SELECT rowid FROM turns_fts WHERE turns_fts MATCH 'sunshine';"},
        )
        assert fts_res.status_code == 200, fts_res.text
        assert len(fts_res.json()["rows"]) == 1

        # Semicolon inside string literal succeeds; multi-statement injection fails (400)
        lit_res = client.post(
            "/api/admin/sql/query",
            json={"sql": "SELECT 'a;b' AS literal_semi, X'DEADBEEF' AS raw_blob;"},
        )
        assert lit_res.status_code == 200
        assert lit_res.json()["rows"] == [["a;b", "<BLOB 4 bytes>"]]

        multi_res = client.post(
            "/api/admin/sql/query",
            json={"sql": "SELECT 1; DELETE FROM profiles;"},
        )
        assert multi_res.status_code == 400

        # Long strings truncate cleanly at 4096 chars; max_rows truncates cleanly
        trunc_res = client.post(
            "/api/admin/sql/query",
            json={
                "sql": "SELECT printf('%.*c', 5000, 'x') AS long_txt FROM characters;",
                "max_rows": 2,
            },
        )
        assert trunc_res.status_code == 200
        trunc_body = trunc_res.json()
        assert trunc_body["row_count"] == 2
        assert trunc_body["truncated"] is True
        assert trunc_body["rows"][0][0].endswith("… [truncated]")
        assert len(trunc_body["rows"][0][0]) < 4120

        # Read-only blocks DML and server double-gate blocks allow_writes=True when config=False
        ro_dml = client.post(
            "/api/admin/sql/query",
            json={"sql": "DELETE FROM profiles WHERE id = 'nonexistent';"},
        )
        assert ro_dml.status_code == 403

        gated = client.post(
            "/api/admin/sql/query",
            json={"sql": "SELECT 1;", "allow_writes": True},
        )
        assert gated.status_code == 403

        # Infinite recursive CTE hits progress-handler wall-clock timeout -> 408
        monkeypatch.setattr(admin_sql_mod, "QUERY_TIMEOUT_SECONDS", 0.05)
        timeout_res = client.post(
            "/api/admin/sql/query",
            json={
                "sql": (
                    "WITH RECURSIVE cnt(x) AS ("
                    "SELECT 1 UNION ALL SELECT x + 1 FROM cnt"
                    ") SELECT COUNT(*) FROM cnt;"
                )
            },
        )
        assert timeout_res.status_code == 408


def test_admin_sql_write_mode_fts5_triggers_and_permanent_denials(tmp_path: Path) -> None:
    app = _make_local_app(tmp_path, allow_write=True)
    with TestClient(app) as client:
        svc = app.state.services
        assert client.get("/api/admin/sql/schema").json()["allow_write_enabled"] is True

        # Safe DML works when both server config and request allow_writes are True
        ins = client.post(
            "/api/admin/sql/query",
            json={
                "sql": (
                    "INSERT INTO profiles(id, display_name, role, created_at, updated_at) "
                    "VALUES ('prof-sql-1', 'SQL Tester', 'member', '2026-12-14T00:00:00Z', '2026-12-14T00:00:00Z')"
                ),
                "allow_writes": True,
            },
        )
        assert ins.status_code == 200, ins.text
        assert ins.json()["rows_affected"] == 1
        assert ins.json()["read_only"] is False

        upd = client.post(
            "/api/admin/sql/query",
            json={
                "sql": "UPDATE profiles SET display_name = 'SQL Edited' WHERE id = 'prof-sql-1'",
                "allow_writes": True,
            },
        )
        assert upd.status_code == 200 and upd.json()["rows_affected"] == 1

        # Cascading & FTS5-triggered writes work cleanly and bump memories_revision
        ch = svc.repo.list_characters()[0]
        svc.repo.create_session(
            session_id="sess-sql-w",
            profile_id="prof-sql-1",
            character_id=ch["id"],
            ephemeral=False,
        )
        with svc.repo._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO turns(
                    id, session_id, seq_num, ephemeral, character_version_id,
                    trigger_kind, user_text, assistant_text, status, created_at
                ) VALUES ('turn-w-1', ?, 1, 0, ?, 'text', 'banana bread', 'yum', 'completed', '2026-12-14T00:00:00Z')
                """,
                ("sess-sql-w", ch["active_version_id"]),
            )
        svc.repo.add_memory(character_id=ch["id"], profile_id="prof-sql-1", fact_text="bakes bread")
        rev_before = svc.repo.memories_revision

        mem_upd = client.post(
            "/api/admin/sql/query",
            json={
                "sql": "UPDATE character_memories SET fact_text = 'bakes sourdough' WHERE profile_id = 'prof-sql-1'",
                "allow_writes": True,
            },
        )
        assert mem_upd.status_code == 200, mem_upd.text
        assert svc.repo.memories_revision == rev_before + 1

        turn_upd = client.post(
            "/api/admin/sql/query",
            json={
                "sql": "UPDATE turns SET user_text = 'sourdough loaf' WHERE id = 'turn-w-1'",
                "allow_writes": True,
            },
        )
        assert turn_upd.status_code == 200, turn_upd.text

        del_sess = client.post(
            "/api/admin/sql/query",
            json={
                "sql": "DELETE FROM sessions WHERE id = 'sess-sql-w'",
                "allow_writes": True,
            },
        )
        assert del_sess.status_code == 200, del_sess.text

        # Permanently forbidden statements even with allow_write=True & allow_writes=True
        forbidden_sqls = [
            "ATTACH DATABASE ':memory:' AS aux",
            "PRAGMA journal_mode",
            "PRAGMA table_info(profiles)",
            "VACUUM",
            f"VACUUM INTO '{tmp_path / 'leak.db'}'",
            "DROP TABLE profiles",
            "CREATE TABLE evil(x INT)",
            "ALTER TABLE profiles ADD COLUMN evil TEXT",
            "BEGIN",
            "COMMIT",
            "SELECT load_extension('evil')",
            "DELETE FROM schema_migrations",
            "INSERT INTO turns_fts(turns_fts) VALUES('rebuild')",
            "DELETE FROM turns_fts_data",
            "DELETE FROM memories_fts_data",
        ]
        for bad_sql in forbidden_sqls:
            bad = client.post(
                "/api/admin/sql/query",
                json={"sql": bad_sql, "allow_writes": True},
            )
            assert bad.status_code == 403, f"Expected 403 for {bad_sql!r}, got {bad.status_code}: {bad.text}"

        # Clean up test profile via write mode
        dl = client.post(
            "/api/admin/sql/query",
            json={"sql": "DELETE FROM profiles WHERE id = 'prof-sql-1'", "allow_writes": True},
        )
        assert dl.status_code == 200 and dl.json()["rows_affected"] == 1


def test_admin_sql_generate_params_schema_only_and_busy_409(tmp_path: Path) -> None:
    app = _make_local_app(tmp_path, allow_write=False)
    with TestClient(app) as client:
        svc = app.state.services
        prof = svc.repo.ensure_default_profile()
        ch = svc.repo.list_characters()[0]
        svc.repo.add_memory(
            character_id=ch["id"],
            profile_id=prof["id"],
            fact_text="SECRET_CANARY_MEMORY_STRING",
        )

        gen = client.post(
            "/api/admin/sql/generate",
            json={"prompt": "Show active characters", "allow_writes": True},
        )
        assert gen.status_code == 200, gen.text
        body = gen.json()
        assert "FROM v_active_characters" in body["sql"]
        assert not body["sql"].startswith("```")
        assert body["read_only_hint"] is True

        last = svc.llm.last_call
        assert last["thinking_enabled"] is False
        assert last["reasoning_effort"] is None
        assert last["temperature"] == 0.1
        assert last["presence_penalty"] == 0.0
        assert last["max_tokens"] == 768
        assert last["request_id"].startswith("th-admin-sql-")
        user_msg = last["messages"][0]["content"]
        assert "v_active_characters" in user_msg
        assert "SECRET_CANARY_MEMORY_STRING" not in user_msg

        # Live call busy guard -> 409
        dummy_sess = SimpleNamespace(manager=SimpleNamespace(is_busy=True))
        svc.calls.register("busy-ws-1", dummy_sess)
        try:
            busy = client.post("/api/admin/sql/generate", json={"prompt": "Count turns"})
            assert busy.status_code == 409
        finally:
            svc.calls.unregister("busy-ws-1")


def test_layer1_origin_csrf_cswsh_rbac_and_privacy_masks(tmp_path: Path) -> None:
    app = _make_trusted_app(tmp_path, allow_write=True)
    member_h = _proxy_headers("alice", admin=False)
    admin_h = _proxy_headers("parent", admin=True)

    with TestClient(app) as client:
        # Touch /api/me for both
        member_prof = client.get("/api/me", headers=member_h).json()["profile"]
        client.get("/api/me", headers=admin_h)

        # Trusted-proxy RBAC blocks member from Admin SQL endpoints
        assert client.get("/api/admin/sql/schema", headers=member_h).status_code == 403
        assert (
            client.post("/api/admin/sql/query", headers=member_h, json={"sql": "SELECT 1"}).status_code
            == 403
        )
        assert (
            client.post("/api/admin/sql/generate", headers=member_h, json={"prompt": "hi"}).status_code
            == 403
        )
        assert client.get("/api/admin/sql/schema", headers=admin_h).status_code == 200

        # HTTP Origin / Sec-Fetch-Site CSRF guard
        assert (
            client.post(
                "/api/admin/sql/query",
                headers={**admin_h, "Origin": "https://evil.example"},
                json={"sql": "SELECT 1"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/admin/sql/query",
                headers={**admin_h, "Origin": "null"},
                json={"sql": "SELECT 1"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/admin/sql/query",
                headers={**admin_h, "Sec-Fetch-Site": "cross-site"},
                json={"sql": "SELECT 1"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/admin/sql/query",
                headers={**admin_h, "Host": "testserver", "Origin": "http://testserver"},
                json={"sql": "SELECT 1"},
            ).status_code
            == 200
        )

        # WebSocket Cross-Site Hijacking (CSWSH) -> 4403
        with pytest.raises(WebSocketDisconnect) as exc_origin:
            with client.websocket_connect(
                "/ws/session", headers={**member_h, "Origin": "https://evil.example"}
            ):
                pass
        assert exc_origin.value.code == 4403

        with pytest.raises(WebSocketDisconnect) as exc_fetch:
            with client.websocket_connect(
                "/ws/session", headers={**member_h, "Sec-Fetch-Site": "cross-site"}
            ):
                pass
        assert exc_fetch.value.code == 4403

        # Status URL disclosure: non-admin in trusted_proxy gets no internal URLs; admin keeps them
        mem_status = client.get("/api/status", headers=member_h).json()
        assert "base_url" not in mem_status["backends"]["llm"]
        assert "base_url" not in mem_status["backends"]["stt"]
        assert "base_url" not in mem_status["backends"]["tts"]
        assert "ws_url" not in mem_status["backends"]["renderer"]

        adm_status = client.get("/api/status", headers=admin_h).json()
        assert "base_url" in adm_status["backends"]["llm"]
        assert "ws_url" in adm_status["backends"]["renderer"]

        # Ephemeral session_id masked in list_recent_turns, and DELETE /api/sessions/{eph} -> 404
        svc = app.state.services
        ch = svc.repo.list_characters()[0]
        svc.repo.create_session(
            session_id="sess-eph-mask",
            profile_id=member_prof["id"],
            character_id=ch["id"],
            ephemeral=True,
        )
        svc.repo.create_session(
            session_id="sess-saved-mask",
            profile_id=member_prof["id"],
            character_id=ch["id"],
            ephemeral=False,
        )
        with svc.repo._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO turns(
                    id, session_id, seq_num, ephemeral, character_version_id,
                    trigger_kind, user_text, assistant_text, status, created_at
                ) VALUES
                    ('t-eph-mask', 'sess-eph-mask', 1, 1, ?, 'text', 'secret eph', 'reply eph', 'completed', '2026-12-14T00:00:01Z'),
                    ('t-sav-mask', 'sess-saved-mask', 1, 0, ?, 'text', 'saved msg', 'reply sav', 'completed', '2026-12-14T00:00:02Z')
                """,
                (ch["active_version_id"], ch["active_version_id"]),
            )
            conn.execute(
                """
                INSERT INTO turn_metrics(
                    turn_id, session_id, profile_id, character_id, character_version_id,
                    seq_num, trigger_kind, status, session_ephemeral, created_at
                ) VALUES
                    ('t-eph-mask', ?, ?, ?, ?, 1, 'text', 'completed', 1, '2026-12-14T00:00:01Z'),
                    ('t-sav-mask', ?, ?, ?, ?, 1, 'text', 'completed', 0, '2026-12-14T00:00:02Z')
                """,
                (
                    "sess-eph-mask",
                    member_prof["id"],
                    ch["id"],
                    ch["active_version_id"],
                    "sess-saved-mask",
                    member_prof["id"],
                    ch["id"],
                    ch["active_version_id"],
                ),
            )
        recent = svc.repo.list_recent_turns(profile_id=member_prof["id"], limit=10)
        by_id = {row["id"]: row for row in recent}
        assert by_id["t-eph-mask"]["session_id"] is None
        assert by_id["t-eph-mask"]["user_text"] == ""
        assert by_id["t-sav-mask"]["session_id"] == "sess-saved-mask"
        assert by_id["t-sav-mask"]["user_text"] == "saved msg"

        assert client.delete("/api/sessions/sess-eph-mask", headers=admin_h).status_code == 404

    # Basename-only tuned_path check
    local_app = _make_local_app(tmp_path / "local")
    with TestClient(local_app) as client:
        prof_body = client.get("/api/profile").json()
        assert prof_body["tuned_path"] == "talking-head.tuned.toml"


def test_is_same_origin_allows_tls_reverse_proxy_in_local_mode_and_blocks_bad_ports(
    tmp_path: Path,
) -> None:
    app = _make_local_app(tmp_path)
    with TestClient(app) as client:
        # TLS-terminating reverse proxy forwarding plain HTTP with Host=<host> and Origin=https://<host>
        ok_http = client.post(
            "/api/admin/sql/query",
            headers={"Host": "app.example.test", "Origin": "https://app.example.test"},
            json={"sql": "SELECT 1"},
        )
        assert ok_http.status_code == 200

        with client.websocket_connect(
            "/ws/session",
            headers={"Host": "app.example.test", "Origin": "https://app.example.test"},
        ) as ws:
            hello = ws.receive_json()
            assert hello["type"] == "session_ready"

        # Non-standard port on Origin -> 403
        assert (
            client.post(
                "/api/admin/sql/query",
                headers={"Host": "app.example.test", "Origin": "https://app.example.test:9999"},
                json={"sql": "SELECT 1"},
            ).status_code
            == 403
        )

        # Explicit Host port must still match Origin port -> 403 on mismatch
        assert (
            client.post(
                "/api/admin/sql/query",
                headers={"Host": "app.example.test:8765", "Origin": "https://app.example.test"},
                json={"sql": "SELECT 1"},
            ).status_code
            == 403
        )

        # Foreign hostname -> 403
        assert (
            client.post(
                "/api/admin/sql/query",
                headers={"Host": "app.example.test", "Origin": "https://evil.example.test"},
                json={"sql": "SELECT 1"},
            ).status_code
            == 403
        )

        # WebSocket non-standard port -> 4403
        with pytest.raises(WebSocketDisconnect) as exc_bad_port:
            with client.websocket_connect(
                "/ws/session",
                headers={"Host": "app.example.test", "Origin": "https://app.example.test:9999"},
            ):
                pass
        assert exc_bad_port.value.code == 4403
