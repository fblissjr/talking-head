from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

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

        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}"}})

    return httpx.MockTransport(_handler), state


@pytest.mark.asyncio
async def test_heylook_client_preset_crud_and_omits_params_on_update() -> None:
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

        with pytest.raises(HeylookHTTPStatusError) as exc_missing:
            await client.update_preset("missing_id", system_prompt="No-op")
        assert exc_missing.value.status_code == 404
    finally:
        await client.aclose()


def test_migration_002_repository_and_seed_defaults_guard(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    applied = db.migrate()
    assert 2 in applied
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()

    # Link built-in 'dirk' to a preset and customize prompt; restart seed_defaults must NOT clobber it.
    dirk = repo.get_character("dirk")
    assert dirk is not None
    assert dirk["heylook_preset_id"] is None

    linked = repo.patch_character(
        "dirk",
        row_version=dirk["row_version"],
        updates={"heylook_preset_id": "preset_dirk", "system_prompt": "Custom synced Dirk prompt"},
        change_note="Seeded built-in persona",
    )
    assert linked["heylook_preset_id"] == "preset_dirk"

    repo.seed_defaults()
    after = repo.get_character("dirk")
    assert after is not None
    assert after["heylook_preset_id"] == "preset_dirk"
    assert after["active_version"]["system_prompt"] == "Custom synced Dirk prompt"

    # Unlinking clears the column while keeping the local prompt.
    unlinked = repo.patch_character(
        "dirk",
        row_version=after["row_version"],
        updates={"heylook_preset_id": None},
        change_note="Unlinked preset",
    )
    assert unlinked["heylook_preset_id"] is None
    assert unlinked["active_version"]["system_prompt"] == "Custom synced Dirk prompt"

    # Export/import preserves heylook_preset_id.
    custom = repo.create_character(
        name="Synced Buddy",
        system_prompt="Hello synced world.",
        heylook_preset_id="preset_buddy",
    )
    bundle_dir = repo.export_character_bundle(custom["id"], tmp_path / "bundle")
    imported = repo.import_character_bundle(bundle_dir)
    assert imported["heylook_preset_id"] == "preset_buddy"
    db.close()


def test_orchestrator_preset_sync_lifecycle_and_ws_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, state = _make_mock_preset_transport(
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
        ]
    )

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig().with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.default_persona = "dirk"

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        # 1. List presets
        plist = client.get("/api/heylook/presets")
        assert plist.status_code == 200
        assert plist.json()["available"] is True
        assert [p["id"] for p in plist.json()["presets"]] == ["p_ext", "p_empty"]

        # 2. Create character & save as new preset + duplicate 409 check
        created = client.post(
            "/api/characters",
            json={"name": "Captain Quill", "system_prompt": "Initial Quill prompt."},
        ).json()
        res_dup = client.post(
            f"/api/characters/{created['id']}/preset/create",
            json={"row_version": created["row_version"], "name": "Pirate Guide"},
        )
        assert res_dup.status_code == 409

        res_new = client.post(
            f"/api/characters/{created['id']}/preset/create",
            json={"row_version": created["row_version"], "name": "Talking Head: Captain Quill"},
        )
        assert res_new.status_code == 200
        quill = res_new.json()
        new_pid = quill["heylook_preset_id"]
        assert new_pid == "preset_1"
        assert state["presets"][new_pid]["system_prompt"] == "Initial Quill prompt."

        # 3. Studio PATCH pushes ONLY {"system_prompt": ...} (no _SPOKEN_RULE, no params)
        patched = client.patch(
            f"/api/characters/{quill['id']}",
            json={"row_version": quill["row_version"], "system_prompt": "Updated Quill prompt from Studio."},
        )
        assert patched.status_code == 200
        quill = patched.json()
        assert state["presets"][new_pid]["system_prompt"] == "Updated Quill prompt from Studio."
        assert state["put_bodies"][-1]["body"] == {"system_prompt": "Updated Quill prompt from Studio."}
        assert "params" not in state["put_bodies"][-1]["body"]

        # 4. Link to existing preset pulls prompt & preserves preset's params; empty prompt preserves local (override-box rule)
        linked = client.post(
            f"/api/characters/{quill['id']}/preset/link",
            json={"row_version": quill["row_version"], "preset_id": "p_ext", "pull": True},
        )
        assert linked.status_code == 200
        quill = linked.json()
        assert quill["heylook_preset_id"] == "p_ext"
        assert quill["active_version"]["system_prompt"] == "You speak like a friendly lighthouse pirate."

        linked_blank = client.post(
            f"/api/characters/{quill['id']}/preset/link",
            json={"row_version": quill["row_version"], "preset_id": "p_empty", "pull": True},
        )
        assert linked_blank.status_code == 200
        quill = linked_blank.json()
        assert quill["heylook_preset_id"] == "p_empty"
        assert quill["active_version"]["system_prompt"] == "You speak like a friendly lighthouse pirate."

        # Relink to p_ext for sync/WS checks
        quill = client.post(
            f"/api/characters/{quill['id']}/preset/link",
            json={"row_version": quill["row_version"], "preset_id": "p_ext", "pull": True},
        ).json()

        # 5. Remote edit on heylook is pulled on GET ?sync_preset=true without duplicate versions when unchanged
        v_before = quill["active_version"]["version_num"]
        unchanged = client.get(f"/api/characters/{quill['id']}?sync_preset=true").json()
        assert unchanged["preset_sync"]["changed"] is False
        assert unchanged["active_version"]["version_num"] == v_before

        state["presets"]["p_ext"]["system_prompt"] = "Remote edit from heylook UI!"
        pulled = client.get(f"/api/characters/{quill['id']}?sync_preset=true").json()
        assert pulled["preset_sync"]["changed"] is True
        assert pulled["active_version"]["system_prompt"] == "Remote edit from heylook UI!"
        assert state["presets"]["p_ext"]["params"] == {"enable_thinking": True, "temperature": 0.77}

        # 6. Active WS session startup + set_config character switch pull latest preset prompt;
        # and if heylook is offline, call still starts with cached prompt.
        dirk = client.get("/api/characters/dirk").json()
        dirk = client.post(
            f"/api/characters/{dirk['id']}/preset/link",
            json={"row_version": dirk["row_version"], "preset_id": "p_ext", "pull": True},
        ).json()
        state["presets"]["p_ext"]["system_prompt"] = "Fresh Dirk prompt at WS startup!"
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["persona"]["system_prompt"] == "Fresh Dirk prompt at WS startup!"

            # Live character switch pulls remote update
            state["presets"]["p_ext"]["system_prompt"] = "Fresh Quill prompt on switch!"
            ws.send_json({"type": "set_config", "character_id": quill["id"]})
            cfg_ev = ws.receive_json()
            while cfg_ev["type"] != "config_updated":
                cfg_ev = ws.receive_json()
            assert cfg_ev["persona"]["system_prompt"] == "Fresh Quill prompt on switch!"

            # Manual POST /preset/sync pushes updated prompt to active WS session
            state["presets"]["p_ext"]["system_prompt"] = "Fresh Quill prompt via manual sync!"
            sync_res = client.post(f"/api/characters/{quill['id']}/preset/sync")
            assert sync_res.status_code == 200
            assert sync_res.json()["preset_sync"]["changed"] is True
            ws_sync = ws.receive_json()
            while ws_sync["type"] != "config_updated":
                ws_sync = ws.receive_json()
            assert ws_sync["persona"]["system_prompt"] == "Fresh Quill prompt via manual sync!"

        # Refresh local state after pulls before deleting/offline tests
        quill = client.get(f"/api/characters/{quill['id']}").json()

        # 7. Deleted preset on heylook -> Studio PATCH still succeeds locally with warning notice
        del state["presets"]["p_ext"]
        missing_save = client.patch(
            f"/api/characters/{quill['id']}",
            json={"row_version": quill["row_version"], "system_prompt": "Saved even with missing remote."},
        )
        assert missing_save.status_code == 200
        ms_body = missing_save.json()
        assert ms_body["active_version"]["system_prompt"] == "Saved even with missing remote."
        assert ms_body["preset_missing"] is True
        assert "not found" in ms_body["preset_notice"].lower()

        # 8. Unlink clears heylook_preset_id
        unlinked = client.post(
            f"/api/characters/{ms_body['id']}/preset/link",
            json={"row_version": ms_body["row_version"], "preset_id": None},
        )
        assert unlinked.status_code == 200
        assert unlinked.json()["heylook_preset_id"] is None

        # 9. Offline fallback: WS startup & Studio PATCH still succeed cleanly when heylook is down
        state["offline"] = True
        with client.websocket_connect("/ws/session") as ws_off:
            ready_off = ws_off.receive_json()
            assert ready_off["type"] == "session_ready"
            assert ready_off["persona"]["system_prompt"] == "Fresh Dirk prompt at WS startup!"

        dirk_cur = client.get("/api/characters/dirk").json()
        off_patch = client.patch(
            f"/api/characters/{dirk_cur['id']}",
            json={"row_version": dirk_cur["row_version"], "system_prompt": "Offline local Dirk prompt."},
        )
        assert off_patch.status_code == 200
        off_body = off_patch.json()
        assert off_body["active_version"]["system_prompt"] == "Offline local Dirk prompt."
        assert off_body.get("preset_notice")


def test_preset_endpoints_enforce_admin_rbac_on_builtins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, _ = _make_mock_preset_transport(
        [{"id": "p1", "name": "Test", "system_prompt": "Hi", "params": {}}]
    )

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)
    cfg = AppConfig(
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="secret-preset",
            admin_group="admins",
        )
    ).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.orchestrator.auto_tune_runtime = False

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "rbac")
    member_h = {"X-Proxy-Secret": "secret-preset", "Remote-User": "kid", "Remote-Groups": "family"}
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/characters/dirk/preset/link",
                headers=member_h,
                json={"row_version": 1, "preset_id": "p1"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/characters/dirk/preset/create",
                headers=member_h,
                json={"row_version": 1, "name": "Blocked"},
            ).status_code
            == 403
        )
