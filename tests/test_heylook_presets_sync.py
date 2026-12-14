from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import talking_head.db.repository as repo_mod
from talking_head.clients.heylook import HeylookHTTPStatusError, HeylookMessagesClient
from talking_head.config import AppConfig, AuthConfig, HeylookConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app


def _make_mock_preset_transport(
    initial_presets: list[dict[str, Any]] | None = None,
) -> tuple[httpx.MockTransport, dict[str, Any]]:
    state: dict[str, Any] = {
        "presets": {p["id"]: dict(p) for p in (initial_presets or [])},
        "put_bodies": [],
        "post_bodies": [],
        "deleted_ids": [],
        "list_calls": 0,
        "offline": False,
        "seq": 0,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if state["offline"]:
            raise httpx.ConnectError("mock heylook offline", request=request)

        path = request.url.path
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"server_version": "2.0.342"})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [], "models": []})

        if path == "/v1/presets" and request.method == "GET":
            state["list_calls"] += 1
            items = list(state["presets"].values())
            return httpx.Response(200, json={"presets": items, "total": len(items)})

        if path == "/v1/presets" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["post_bodies"].append(body)
            name = str(body.get("name") or "").strip()
            if not name:
                return httpx.Response(400, json={"error": {"message": "blank name"}})
            if any(p["name"] == name for p in state["presets"].values()):
                return httpx.Response(409, json={"error": {"message": "duplicate name"}})
            state["seq"] += 1
            pid = f"preset_{state['seq']}"
            item = {
                "id": pid,
                "name": name,
                "system_prompt": body.get("system_prompt"),
                "params": dict(body.get("params") or {}),
                "created_at": "2026-12-08T15:00:00Z",
                "updated_at": "2026-12-08T15:00:00Z",
            }
            state["presets"][pid] = item
            return httpx.Response(201, json=item)

        if path.startswith("/v1/presets/") and request.method == "PUT":
            pid = path.rsplit("/", 1)[-1]
            body = json.loads(request.content.decode("utf-8"))
            state["put_bodies"].append({"id": pid, "body": body})
            if pid not in state["presets"]:
                return httpx.Response(404, json={"error": {"message": "not found"}})
            item = dict(state["presets"][pid])
            if "name" in body:
                item["name"] = body["name"]
            if "system_prompt" in body:
                item["system_prompt"] = body["system_prompt"]
            if "params" in body:
                item["params"] = body["params"]
            state["presets"][pid] = item
            return httpx.Response(200, json=item)

        if path.startswith("/v1/presets/") and request.method == "DELETE":
            pid = path.rsplit("/", 1)[-1]
            state["deleted_ids"].append(pid)
            if pid not in state["presets"]:
                return httpx.Response(404, json={"error": {"message": "not found"}})
            del state["presets"][pid]
            return httpx.Response(200, json={"status": "deleted", "id": pid})

        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}"}})

    return httpx.MockTransport(_handler), state


def _create_app_with_mock_presets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_presets: list[dict[str, Any]] | None = None,
    *,
    auth: AuthConfig | None = None,
) -> tuple[Any, dict[str, Any]]:
    transport, state = _make_mock_preset_transport(initial_presets)

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig(auth=auth or AuthConfig()).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.default_persona = "dirk"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    return app, state


@pytest.mark.asyncio
async def test_heylook_client_preset_crud_omits_params_and_supports_delete() -> None:
    transport, state = _make_mock_preset_transport(
        [
            {
                "id": "p1",
                "name": "Storyteller",
                "system_prompt": "Old prompt",
                "params": {"enable_thinking": False, "temperature": 0.8},
            }
        ]
    )
    client = HeylookMessagesClient(HeylookConfig(base_url="http://heylook.test"))
    client._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
    try:
        listed = await client.list_presets()
        assert len(listed) == 1 and listed[0]["id"] == "p1"

        created = await client.create_preset(name="Captain", system_prompt="Arr!")
        assert created["id"] == "preset_1"

        with pytest.raises(HeylookHTTPStatusError) as exc_dup:
            await client.create_preset(name="Captain", system_prompt="Duplicate")
        assert exc_dup.value.status_code == 409

        updated = await client.update_preset("p1", system_prompt="New prompt")
        assert updated["system_prompt"] == "New prompt"
        assert state["put_bodies"][-1]["body"] == {"system_prompt": "New prompt"}
        assert "params" not in state["put_bodies"][-1]["body"]
        assert state["presets"]["p1"]["params"] == {"enable_thinking": False, "temperature": 0.8}

        deleted = await client.delete_preset("preset_1")
        assert deleted["status"] == "deleted"
        assert "preset_1" not in state["presets"]

        with pytest.raises(HeylookHTTPStatusError) as exc_missing:
            await client.update_preset("missing_id", system_prompt="No-op")
        assert exc_missing.value.status_code == 404
    finally:
        await client.aclose()


def test_migration_003_repository_and_seed_defaults_guard_and_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "th.db")
    applied = db.migrate()
    assert applied == [200, 201]
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()

    # Linked built-in 'dirk' keeps custom prompt across seed_defaults().
    dirk = repo.get_character("dirk")
    assert dirk is not None
    assert dirk["heylook_preset_id"] is None
    assert dirk["heylook_preset_name"] is None
    assert dirk["heylook_preset_synced_sha256"] is None

    linked = repo.patch_character(
        "dirk",
        row_version=dirk["row_version"],
        updates={
            "heylook_preset_id": "preset_dirk",
            "heylook_preset_name": "Dirk Preset",
            "heylook_preset_synced_sha256": "abc123",
            "system_prompt": "Custom synced Dirk prompt",
        },
        change_note="Seeded built-in persona",
        origin="builtin_seed",
    )
    assert linked["heylook_preset_id"] == "preset_dirk"
    assert linked["heylook_preset_name"] == "Dirk Preset"
    assert linked["heylook_preset_synced_sha256"] == "abc123"

    repo.seed_defaults()
    after = repo.get_character("dirk")
    assert after is not None
    assert after["active_version"]["system_prompt"] == "Custom synced Dirk prompt"

    # Retirement check still archives a linked built-in dropped from DEFAULT_PERSONAS.
    reduced = {k: v for k, v in repo_mod.DEFAULT_PERSONAS.items() if k != "dirk"}
    monkeypatch.setattr(repo_mod, "DEFAULT_PERSONAS", reduced)
    repo.seed_defaults()
    retired_dirk = repo.get_character("dirk")
    assert retired_dirk is not None and retired_dirk["archived_at"] is not None

    # Export/import preserves preset ID & name, leaving synced_sha256 cleared across machines.
    custom = repo.create_character(
        name="Synced Buddy",
        system_prompt="Hello synced world.",
        heylook_preset_id="preset_buddy",
        heylook_preset_name="Talking Head: Synced Buddy",
        heylook_preset_synced_sha256="deadbeef",
    )
    bundle_dir = repo.export_character_bundle(custom["id"], tmp_path / "bundle")
    imported = repo.import_character_bundle(bundle_dir)
    assert imported["heylook_preset_id"] == "preset_buddy"
    assert imported["heylook_preset_name"] == "Talking Head: Synced Buddy"
    assert imported["heylook_preset_synced_sha256"] is None
    db.close()


def test_three_way_sync_read_only_get_and_non_prompt_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [
            {
                "id": "p_ext",
                "name": "Pirate Guide",
                "system_prompt": "You speak like a friendly lighthouse pirate.",
                "params": {"enable_thinking": True, "temperature": 0.77},
            },
            {
                "id": "p_empty",
                "name": "Blank Prompt Preset",
                "system_prompt": "",
                "params": {"temperature": 0.5},
            },
        ],
    )

    with TestClient(app) as client:
        quill = client.post(
            "/api/characters",
            json={"name": "Captain Quill", "system_prompt": "Initial Quill prompt."},
        ).json()

        # Link without pulling while prompts differ -> no baseline hash -> status == 'conflict'
        no_pull_link = client.post(
            f"/api/characters/{quill['id']}/preset/link",
            json={"row_version": quill["row_version"], "preset_id": "p_ext", "pull": False},
        ).json()
        assert no_pull_link["heylook_preset_synced_sha256"] is None
        chk_missing_hash = client.get(f"/api/characters/{quill['id']}?check_preset=true").json()
        assert chk_missing_hash["preset_sync"]["status"] == "conflict"
        assert chk_missing_hash["active_version"]["system_prompt"] == "Initial Quill prompt."

        # Link with pull=True records matching synced baseline
        quill = client.post(
            f"/api/characters/{quill['id']}/preset/link",
            json={"row_version": no_pull_link["row_version"], "preset_id": "p_ext", "pull": True},
        ).json()
        assert quill["heylook_preset_synced_sha256"] is not None
        v_num_before = quill["active_version"]["version_num"]

        # Remote edit -> GET ?check_preset=true MUST stay read-only (never write DB!)
        state["presets"]["p_ext"]["system_prompt"] = "Remote edit v2"
        chk = client.get(f"/api/characters/{quill['id']}?check_preset=true").json()
        assert chk["preset_sync"]["status"] == "remote_ahead"
        assert chk["active_version"]["version_num"] == v_num_before
        assert chk["active_version"]["system_prompt"] == "You speak like a friendly lighthouse pirate."

        # Non-prompt PATCH (e.g. Studio saving speed while echoing unchanged prompt) MUST NOT PUT to heylook!
        put_count_before = len(state["put_bodies"])
        speed_patch = client.patch(
            f"/api/characters/{quill['id']}",
            json={
                "row_version": quill["row_version"],
                "speech_speed": 1.1,
                "system_prompt": quill["active_version"]["system_prompt"],
            },
        )
        assert speed_patch.status_code == 200
        quill = speed_patch.json()
        assert len(state["put_bodies"]) == put_count_before
        assert state["presets"]["p_ext"]["system_prompt"] == "Remote edit v2"

        # Auto sync when remote_ahead pulls cleanly without losing speed
        pulled = client.post(f"/api/characters/{quill['id']}/preset/sync", json={"direction": "auto"})
        assert pulled.status_code == 200
        p_body = pulled.json()
        assert p_body["preset_sync"]["action"] == "pulled"
        assert p_body["active_version"]["system_prompt"] == "Remote edit v2"
        assert p_body["active_version"]["speech_speed"] == 1.1

        # UI rename on heylook keeps link by ID and refreshes name cleanly
        state["presets"]["p_ext"]["name"] = "Pirate Guide (Renamed)"
        renamed_sync = client.post(f"/api/characters/{p_body['id']}/preset/sync", json={"direction": "auto"})
        assert renamed_sync.status_code == 200
        assert renamed_sync.json()["heylook_preset_name"] == "Pirate Guide (Renamed)"

        # Conflict: both sides change -> PATCH refuses silent overwrite, GET stays read-only conflict, explicit pull/push resolves
        quill = renamed_sync.json()
        state["presets"]["p_ext"]["system_prompt"] = "Remote edit v3"
        conflict_patch = client.patch(
            f"/api/characters/{quill['id']}",
            json={"row_version": quill["row_version"], "system_prompt": "Local edit v3"},
        )
        assert conflict_patch.status_code == 200
        c_body = conflict_patch.json()
        assert c_body["preset_conflict"] is True
        assert c_body["active_version"]["system_prompt"] == "Local edit v3"
        assert state["presets"]["p_ext"]["system_prompt"] == "Remote edit v3"

        # Auto sync refuses to overwrite on conflict
        auto_noop = client.post(f"/api/characters/{c_body['id']}/preset/sync", json={"direction": "auto"}).json()
        assert auto_noop["preset_sync"]["status"] == "conflict"
        assert auto_noop["active_version"]["system_prompt"] == "Local edit v3"

        # Explicit push resolves conflict -> updates preset & baseline hash (params intact)
        pushed = client.post(f"/api/characters/{c_body['id']}/preset/sync", json={"direction": "push"}).json()
        assert pushed["preset_sync"]["status"] == "in_sync"
        assert pushed["preset_sync"]["action"] == "pushed"
        assert state["presets"]["p_ext"]["system_prompt"] == "Local edit v3"
        assert state["presets"]["p_ext"]["params"] == {"enable_thinking": True, "temperature": 0.77}

        # Linking empty prompt obeys override-box rule (leaves local intact, marks in_sync)
        blank_linked = client.post(
            f"/api/characters/{pushed['id']}/preset/link",
            json={"row_version": pushed["row_version"], "preset_id": "p_empty", "pull": True},
        ).json()
        assert blank_linked["active_version"]["system_prompt"] == "Local edit v3"
        assert client.get(f"/api/characters/{blank_linked['id']}?check_preset=true").json()["preset_sync"]["status"] == "in_sync"


def test_offline_save_version_restore_missing_relink_and_orphan_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [
            {
                "id": "p_restore",
                "name": "Talking Head: Restore Bot",
                "system_prompt": "Version 1 prompt",
                "params": {"temperature": 0.7},
            }
        ],
    )

    with TestClient(app) as client:
        bot = client.post(
            "/api/characters",
            json={"name": "Restore Bot", "system_prompt": "Version 1 prompt"},
        ).json()

        # Stale row_version on preset/create must fail 409 BEFORE calling POST /v1/presets
        post_count = len(state["post_bodies"])
        stale_create = client.post(
            f"/api/characters/{bot['id']}/preset/create",
            json={"row_version": 999, "name": "Should Not Be Created"},
        )
        assert stale_create.status_code == 409
        assert len(state["post_bodies"]) == post_count

        # Create preset & edit locally (v2)
        bot = client.post(
            f"/api/characters/{bot['id']}/preset/link",
            json={"row_version": bot["row_version"], "preset_id": "p_restore", "pull": True},
        ).json()
        v1_id = bot["active_version_id"]
        bot = client.patch(
            f"/api/characters/{bot['id']}",
            json={"row_version": bot["row_version"], "system_prompt": "Version 2 prompt"},
        ).json()
        assert state["presets"]["p_restore"]["system_prompt"] == "Version 2 prompt"

        # Restore v1 -> pushes v1 back to heylook & keeps restored prompt on reload
        restored = client.post(
            f"/api/characters/{bot['id']}/versions/{v1_id}/activate",
            json={"row_version": bot["row_version"]},
        )
        assert restored.status_code == 200
        bot = restored.json()
        assert bot["active_version"]["system_prompt"] == "Version 1 prompt"
        assert state["presets"]["p_restore"]["system_prompt"] == "Version 1 prompt"
        assert client.get(f"/api/characters/{bot['id']}?check_preset=true").json()["preset_sync"]["status"] == "in_sync"

        # Offline save keeps local edit as 'local_ahead' (NEVER reverts on reload)
        state["offline"] = True
        off_save = client.patch(
            f"/api/characters/{bot['id']}",
            json={"row_version": bot["row_version"], "system_prompt": "Offline saved prompt"},
        )
        assert off_save.status_code == 200
        bot = off_save.json()
        assert bot.get("preset_notice")
        assert bot["active_version"]["system_prompt"] == "Offline saved prompt"

        state["offline"] = False
        reloaded = client.get(f"/api/characters/{bot['id']}?check_preset=true").json()
        assert reloaded["active_version"]["system_prompt"] == "Offline saved prompt"
        assert reloaded["preset_sync"]["status"] == "local_ahead"

        # Deleted preset ID + new preset sharing the name MUST NOT auto-rebind; suggests explicit relink
        del state["presets"]["p_restore"]
        state["presets"]["p_recreated"] = {
            "id": "p_recreated",
            "name": "Talking Head: Restore Bot",
            "system_prompt": "Different preset with same name",
            "params": {},
        }
        missing_chk = client.get(f"/api/characters/{bot['id']}?check_preset=true").json()
        assert missing_chk["heylook_preset_id"] == "p_restore"
        assert missing_chk["preset_sync"]["status"] == "missing"
        assert missing_chk["preset_sync"]["suggested_preset"] == {
            "id": "p_recreated",
            "name": "Talking Head: Restore Bot",
        }
        assert missing_chk["active_version"]["system_prompt"] == "Offline saved prompt"

        # Explicit relink adopts the new preset
        relinked = client.post(
            f"/api/characters/{bot['id']}/preset/link",
            json={"row_version": bot["row_version"], "preset_id": "p_recreated", "pull": True},
        )
        assert relinked.status_code == 200
        assert relinked.json()["heylook_preset_id"] == "p_recreated"
        assert relinked.json()["active_version"]["system_prompt"] == "Different preset with same name"


def test_call_paths_skip_auto_pull_and_enforce_builtin_rbac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [
            {"id": "p_dirk", "name": "Dirk Sheet", "system_prompt": "Dirk synced v1", "params": {}},
            {"id": "p_barry", "name": "Barry Sheet", "system_prompt": "Barry synced v1", "params": {}},
        ],
    )

    with TestClient(app) as client:
        dirk = client.get("/api/characters/dirk").json()
        dirk = client.post(
            f"/api/characters/{dirk['id']}/preset/link",
            json={"row_version": dirk["row_version"], "preset_id": "p_dirk", "pull": True},
        ).json()
        barry = client.post(
            "/api/characters",
            json={"name": "Barry", "system_prompt": "Barry initial"},
        ).json()
        barry = client.post(
            f"/api/characters/{barry['id']}/preset/link",
            json={"row_version": barry["row_version"], "preset_id": "p_barry", "pull": True},
        ).json()

        # Remote ahead on Dirk and conflict on Barry -> calls NEVER auto-pull or push; zero preset lookups.
        state["presets"]["p_dirk"]["system_prompt"] = "Dirk synced v2 (remote ahead)"
        state["offline"] = True
        barry = client.patch(
            f"/api/characters/{barry['id']}",
            json={"row_version": barry["row_version"], "system_prompt": "Barry local edit"},
        ).json()
        state["offline"] = False
        state["presets"]["p_barry"]["system_prompt"] = "Barry competing remote edit"

        state["list_calls"] = 0
        puts_before = len(state["put_bodies"])
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["persona"]["system_prompt"] == "Dirk synced v1"

            ws.send_json({"type": "set_config", "character_id": barry["id"]})
            ev = ws.receive_json()
            while ev["type"] != "config_updated":
                ev = ws.receive_json()
            assert ev["persona"]["system_prompt"] == "Barry local edit"
        assert state["list_calls"] == 0
        assert len(state["put_bodies"]) == puts_before

    # Admin RBAC check on built-in sync / link / create and unlinked check_preset
    app_rbac, _ = _create_app_with_mock_presets(
        tmp_path / "rbac_root",
        monkeypatch,
        [{"id": "p1", "name": "Test", "system_prompt": "Hi", "params": {}}],
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="secret-preset",
            admin_group="admins",
        ),
    )
    admin_h = {"X-Proxy-Secret": "secret-preset", "Remote-User": "dad", "Remote-Groups": "admins"}
    member_h = {"X-Proxy-Secret": "secret-preset", "Remote-User": "kid", "Remote-Groups": "family"}
    with TestClient(app_rbac) as c_rbac:
        assert (
            c_rbac.post(
                "/api/characters/dirk/preset/link",
                headers=member_h,
                json={"row_version": 1, "preset_id": "p1"},
            ).status_code
            == 403
        )
        assert (
            c_rbac.post(
                "/api/characters/dirk/preset/create",
                headers=member_h,
                json={"row_version": 1, "name": "Blocked"},
            ).status_code
            == 403
        )
        assert (
            c_rbac.post(
                "/api/characters/dirk/preset/sync",
                headers=member_h,
                json={"direction": "pull"},
            ).status_code
            == 403
        )
        chk_member = c_rbac.get("/api/characters/dirk?check_preset=true", headers=member_h)
        assert chk_member.status_code == 200
        assert chk_member.json()["preset_sync"]["status"] == "unlinked"
        assert chk_member.json()["preset_sync"]["can_sync"] is False
        chk_admin = c_rbac.get("/api/characters/dirk?check_preset=true", headers=admin_h)
        assert chk_admin.status_code == 200
        assert chk_admin.json()["preset_sync"]["status"] == "unlinked"
        assert chk_admin.json()["preset_sync"]["can_sync"] is True


def test_create_character_ignores_forged_synced_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_app_with_mock_presets(tmp_path, monkeypatch, [])
    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Converge Bot",
                "system_prompt": "Prompt A",
                "heylook_preset_synced_sha256": "forged_sha",
            },
        ).json()
        assert created["heylook_preset_synced_sha256"] is None


def test_stale_baseline_convergence_on_patch_and_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [{"id": "p_conv", "name": "Converge Bot", "system_prompt": "Prompt A", "params": {}}],
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={"name": "Converge Bot", "system_prompt": "Prompt A"},
        ).json()
        bot = client.post(
            f"/api/characters/{created['id']}/preset/link",
            json={"row_version": created["row_version"], "preset_id": "p_conv", "pull": True},
        ).json()
        sha_a = bot["heylook_preset_synced_sha256"]
        assert sha_a

        # Bring both sides to Prompt B without syncing, then edit B -> C -> no false conflict
        state["offline"] = True
        bot = client.patch(
            f"/api/characters/{bot['id']}",
            json={"row_version": bot["row_version"], "system_prompt": "Prompt B"},
        ).json()
        assert bot["heylook_preset_synced_sha256"] == sha_a
        state["offline"] = False
        state["presets"]["p_conv"]["system_prompt"] = "Prompt B"

        pushed_c = client.patch(
            f"/api/characters/{bot['id']}",
            json={"row_version": bot["row_version"], "system_prompt": "Prompt C"},
        ).json()
        assert "preset_conflict" not in pushed_c
        assert state["presets"]["p_conv"]["system_prompt"] == "Prompt C"
        sha_c = pushed_c["heylook_preset_synced_sha256"]
        assert sha_c and sha_c != sha_a

        # Move both to Prompt D -> POST /preset/sync on in_sync advances stale baseline to hash(D)
        state["offline"] = True
        bot_d = client.patch(
            f"/api/characters/{pushed_c['id']}",
            json={"row_version": pushed_c["row_version"], "system_prompt": "Prompt D"},
        ).json()
        assert bot_d["heylook_preset_synced_sha256"] == sha_c
        state["offline"] = False
        state["presets"]["p_conv"]["system_prompt"] = "Prompt D"
        conv_sync = client.post(
            f"/api/characters/{bot_d['id']}/preset/sync",
            json={"direction": "auto", "row_version": bot_d["row_version"]},
        ).json()
        assert conv_sync["preset_sync"]["status"] == "in_sync"
        assert conv_sync["heylook_preset_synced_sha256"] != sha_c


def test_preset_sync_stale_row_version_returns_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [{"id": "p_rv", "name": "RV Bot", "system_prompt": "Prompt A", "params": {}}],
    )
    with TestClient(app) as client:
        bot = client.post(
            "/api/characters",
            json={"name": "RV Bot", "system_prompt": "Prompt A"},
        ).json()
        bot = client.post(
            f"/api/characters/{bot['id']}/preset/link",
            json={"row_version": bot["row_version"], "preset_id": "p_rv", "pull": True},
        ).json()
        stale_sync = client.post(
            f"/api/characters/{bot['id']}/preset/sync",
            json={"direction": "auto", "row_version": 999},
        )
        assert stale_sync.status_code == 409


def test_restore_voice_only_preserves_remote_ahead_and_refreshes_preset_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [{"id": "p_vo", "name": "Voice Bot", "system_prompt": "Shared prompt", "params": {}}],
    )
    with TestClient(app) as client:
        bot = client.post(
            "/api/characters",
            json={"name": "Voice Bot", "system_prompt": "Shared prompt", "speech_speed": 1.0},
        ).json()
        bot = client.post(
            f"/api/characters/{bot['id']}/preset/link",
            json={"row_version": bot["row_version"], "preset_id": "p_vo", "pull": True},
        ).json()
        v1_id = bot["active_version_id"]
        sha_baseline = bot["heylook_preset_synced_sha256"]

        # Create v2 that only changes speech speed (prompt identical)
        bot_v2 = client.patch(
            f"/api/characters/{bot['id']}",
            json={"row_version": bot["row_version"], "speech_speed": 1.2},
        ).json()

        # Remote renames preset and moves prompt ahead while v2 is active
        state["presets"]["p_vo"]["name"] = "Voice Bot (Renamed)"
        state["presets"]["p_vo"]["system_prompt"] = "Remote ahead prompt"

        # Restore v1 (voice/speed only): keeps baseline + remote_ahead (no false conflict) AND updates preset name
        restored = client.post(
            f"/api/characters/{bot_v2['id']}/versions/{v1_id}/activate",
            json={"row_version": bot_v2["row_version"]},
        )
        assert restored.status_code == 200
        r_body = restored.json()
        assert r_body["active_version"]["speech_speed"] == pytest.approx(1.0)
        assert r_body["active_version"]["system_prompt"] == "Shared prompt"
        assert r_body["heylook_preset_synced_sha256"] == sha_baseline
        assert r_body["heylook_preset_name"] == "Voice Bot (Renamed)"
        assert r_body["preset_sync"]["status"] == "remote_ahead"
        assert state["presets"]["p_vo"]["system_prompt"] == "Remote ahead prompt"


def test_restore_while_offline_not_overwritten_on_reconnect_or_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [{"id": "p_off", "name": "Offline Restore", "system_prompt": "Version 1 prompt", "params": {}}],
    )
    with TestClient(app) as client:
        bot = client.post(
            "/api/characters",
            json={"name": "Offline Restore", "system_prompt": "Version 1 prompt"},
        ).json()
        bot = client.post(
            f"/api/characters/{bot['id']}/preset/link",
            json={"row_version": bot["row_version"], "preset_id": "p_off", "pull": True},
        ).json()
        v1_id = bot["active_version_id"]

        # Create local v2 while offline, and remote moves to v3 in parallel
        state["offline"] = True
        bot = client.patch(
            f"/api/characters/{bot['id']}",
            json={"row_version": bot["row_version"], "system_prompt": "Version 2 local"},
        ).json()
        state["presets"]["p_off"]["system_prompt"] = "Version 3 remote"

        # Restore v1 while heylook is offline -> local matches synced baseline (v1) while remote is v3
        restored = client.post(
            f"/api/characters/{bot['id']}/versions/{v1_id}/activate",
            json={"row_version": bot["row_version"]},
        )
        assert restored.status_code == 200
        r_body = restored.json()
        assert r_body["active_version"]["system_prompt"] == "Version 1 prompt"

        # Reconnect: status is remote_ahead, yet GET ?check_preset=true and WS call NEVER overwrite restored v1
        state["offline"] = False
        chk = client.get(f"/api/characters/{r_body['id']}?check_preset=true").json()
        assert chk["active_version"]["system_prompt"] == "Version 1 prompt"
        assert chk["preset_sync"]["status"] == "remote_ahead"

        with client.websocket_connect("/ws/session") as ws:
            _ = ws.receive_json()
            ws.send_json({"type": "set_config", "character_id": r_body["id"]})
            ev = ws.receive_json()
            while ev["type"] != "config_updated":
                ev = ws.receive_json()
            assert ev["persona"]["system_prompt"] == "Version 1 prompt"

        # Explicit Push updates heylook cleanly to Version 1 prompt
        pushed = client.post(
            f"/api/characters/{r_body['id']}/preset/sync",
            json={"direction": "push", "row_version": r_body["row_version"]},
        ).json()
        assert pushed["preset_sync"]["status"] == "in_sync"
        assert state["presets"]["p_off"]["system_prompt"] == "Version 1 prompt"


def test_call_start_and_switch_skip_preset_lookup_and_never_pull_or_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [
            {"id": "p_dirk", "name": "Dirk", "system_prompt": "Dirk Prompt V1", "params": {}},
            {"id": "p_local", "name": "Local Ahead", "system_prompt": "Remote Old", "params": {}},
        ],
    )
    with TestClient(app) as client:
        dirk = client.get("/api/characters/dirk").json()
        client.post(
            f"/api/characters/{dirk['id']}/preset/link",
            json={"row_version": dirk["row_version"], "preset_id": "p_dirk", "pull": True},
        )
        state["presets"]["p_dirk"]["system_prompt"] = "Remote Ahead Should Not Pull"

        other = client.post(
            "/api/characters",
            json={"name": "Local Ahead", "system_prompt": "Remote Old"},
        ).json()
        other = client.post(
            f"/api/characters/{other['id']}/preset/link",
            json={"row_version": other["row_version"], "preset_id": "p_local", "pull": True},
        ).json()
        state["offline"] = True
        other = client.patch(
            f"/api/characters/{other['id']}",
            json={"row_version": other["row_version"], "system_prompt": "Local Ahead Should Not Push"},
        ).json()
        state["offline"] = False

        state["list_calls"] = 0
        puts_before = len(state["put_bodies"])
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["persona"]["system_prompt"] == "Dirk Prompt V1"
            ws.send_json({"type": "set_config", "character_id": other["id"]})
            ev = ws.receive_json()
            while ev["type"] != "config_updated":
                ev = ws.receive_json()
            assert ev["persona"]["system_prompt"] == "Local Ahead Should Not Push"
        assert state["list_calls"] == 0
        assert len(state["put_bodies"]) == puts_before
        assert state["presets"]["p_local"]["system_prompt"] == "Remote Old"


def test_prompt_crlf_normalization_and_relink_without_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [
            {"id": "p_crlf", "name": "CRLF Bot", "system_prompt": "Line 1\nLine 2", "params": {}},
            {"id": "p_other", "name": "Other Bot", "system_prompt": "Completely Different", "params": {}},
        ],
    )
    with TestClient(app) as client:
        crlf_bot = client.post(
            "/api/characters",
            json={"name": "CRLF Bot", "system_prompt": "Line 1\r\nLine 2\n\n"},
        ).json()
        crlf_linked = client.post(
            f"/api/characters/{crlf_bot['id']}/preset/link",
            json={"row_version": crlf_bot["row_version"], "preset_id": "p_crlf", "pull": False},
        ).json()
        assert crlf_linked["heylook_preset_synced_sha256"] is not None
        assert (
            client.get(f"/api/characters/{crlf_linked['id']}?check_preset=true").json()["preset_sync"]["status"]
            == "in_sync"
        )

        # Relink with pull=False preserves local text and registers conflict when prompts differ
        relink_no_pull = client.post(
            f"/api/characters/{crlf_linked['id']}/preset/link",
            json={"row_version": crlf_linked["row_version"], "preset_id": "p_other", "pull": False},
        ).json()
        assert relink_no_pull["active_version"]["system_prompt"] == "Line 1\r\nLine 2\n\n"
        assert (
            client.get(f"/api/characters/{relink_no_pull['id']}?check_preset=true").json()["preset_sync"]["status"]
            == "conflict"
        )


def test_builtin_check_preset_can_sync_rbac_linked_and_unlinked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_rbac, _ = _create_app_with_mock_presets(
        tmp_path,
        monkeypatch,
        [{"id": "p_admin", "name": "BuiltIn", "system_prompt": "Remote built-in", "params": {}}],
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="secret-preset",
            admin_group="admins",
        ),
    )
    admin_h = {"X-Proxy-Secret": "secret-preset", "Remote-User": "dad", "Remote-Groups": "admins"}
    member_h = {"X-Proxy-Secret": "secret-preset", "Remote-User": "kid", "Remote-Groups": "family"}
    with TestClient(app_rbac) as c_rbac:
        unlinked_member = c_rbac.get("/api/characters/dirk?check_preset=true", headers=member_h).json()
        assert unlinked_member["preset_sync"]["status"] == "unlinked"
        assert unlinked_member["preset_sync"]["can_sync"] is False

        d = c_rbac.get("/api/characters/dirk", headers=admin_h).json()
        assert (
            c_rbac.post(
                "/api/characters/dirk/preset/link",
                headers=admin_h,
                json={"row_version": d["row_version"], "preset_id": "p_admin", "pull": False},
            ).status_code
            == 200
        )
        member_chk = c_rbac.get("/api/characters/dirk?check_preset=true", headers=member_h).json()
        assert member_chk["preset_sync"]["can_sync"] is False
        admin_chk = c_rbac.get("/api/characters/dirk?check_preset=true", headers=admin_h).json()
        assert admin_chk["preset_sync"]["can_sync"] is True


def test_preset_create_cleans_up_orphan_on_any_local_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_err, err_state = _create_app_with_mock_presets(tmp_path, monkeypatch, [])
    with TestClient(app_err, raise_server_exceptions=False) as c_err:
        c0 = c_err.post(
            "/api/characters",
            json={"name": "Orphan Guard", "system_prompt": "Prompt"},
        ).json()
        monkeypatch.setattr(
            Repository,
            "patch_character",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated sqlite failure")),
        )
        res_err = c_err.post(
            f"/api/characters/{c0['id']}/preset/create",
            json={"row_version": c0["row_version"], "name": "Should Be Cleaned Up"},
        )
        assert res_err.status_code == 500
        assert err_state["presets"] == {}
        assert err_state["deleted_ids"] == ["preset_1"]
