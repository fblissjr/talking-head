from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from talking_head.clients.heylook import (
    HeylookHTTPStatusError,
    HeylookMessagesClient,
    build_messages_payload,
)
from talking_head.config import AppConfig, AuthConfig, HeylookConfig
from talking_head.db import Repository
from talking_head.db.admin_sql import ADMIN_SQL_EXAMPLES, execute_admin_sql
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.app_presets import AppPresetRegistry
from talking_head.protocol import TurnMetrics


def _make_v2_458_transport(
    *,
    server_version: str = "2.0.458",
    initial_presets: list[dict[str, Any]] | None = None,
) -> tuple[httpx.MockTransport, dict[str, Any]]:
    state: dict[str, Any] = {
        "server_version": server_version,
        "presets": {p["id"]: dict(p) for p in (initial_presets or [])},
        "sync_bodies": [],
        "post_bodies": [],
        "put_requests": [],
        "delete_paths": [],
        "seq": 0,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"server_version": state["server_version"]})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [], "models": []})
        if path == "/v1/presets/sync" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["sync_bodies"].append(body)
            results = []
            for item in body.get("presets") or []:
                ext_key = item.get("external_key")
                match = next(
                    (p for p in state["presets"].values() if ext_key and p.get("external_key") == ext_key),
                    None,
                )
                if match is None:
                    state["seq"] += 1
                    pid = f"p_{state['seq']}"
                    match = {
                        "id": pid,
                        "name": item["name"],
                        "external_key": ext_key,
                        "system_prompt": item.get("system_prompt"),
                        "tags": list(item.get("tags") or []),
                        "params": {},
                    }
                    state["presets"][pid] = match
                    results.append({"id": pid, "status": "created"})
                else:
                    results.append({"id": match["id"], "status": "unchanged"})
            return httpx.Response(200, json={"results": results})
        if path == "/v1/presets" and request.method == "GET":
            items = list(state["presets"].values())
            return httpx.Response(200, json={"presets": items, "total": len(items)})
        if path == "/v1/presets" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["post_bodies"].append(body)
            name = str(body.get("name") or "").strip()
            ext_key = (body.get("external_key") or "").strip() or None
            if any(p["name"] == name for p in state["presets"].values()):
                return httpx.Response(409, json={"error": {"message": "duplicate name"}})
            if ext_key and any(p.get("external_key") == ext_key for p in state["presets"].values()):
                return httpx.Response(409, json={"error": {"message": "duplicate external_key"}})
            state["seq"] += 1
            pid = f"preset_{state['seq']}"
            item = {
                "id": pid,
                "name": name,
                "external_key": ext_key,
                "system_prompt": body.get("system_prompt"),
                "tags": list(body.get("tags") or []),
                "params": dict(body.get("params") or {}),
            }
            state["presets"][pid] = item
            return httpx.Response(201, json=item)
        if path.startswith("/v1/presets/") and request.method == "PUT":
            raw_id = path[len("/v1/presets/"):]
            body = json.loads(request.content.decode("utf-8"))
            state["put_requests"].append({"path": path, "id": raw_id, "body": body})
            if "/" in raw_id or raw_id not in state["presets"]:
                return httpx.Response(404, json={"error": {"message": "not found"}})
            cur = dict(state["presets"][raw_id])
            new_name = body.get("name")
            if new_name and any(
                p["id"] != raw_id and p["name"] == new_name for p in state["presets"].values()
            ):
                return httpx.Response(409, json={"error": {"message": "duplicate name"}})
            for k in ("name", "system_prompt", "tags"):
                if k in body:
                    cur[k] = body[k]
            state["presets"][raw_id] = cur
            return httpx.Response(200, json=cur)
        if path.startswith("/v1/presets/") and request.method == "DELETE":
            raw_id = path[len("/v1/presets/"):]
            state["delete_paths"].append(path)
            state["presets"].pop(raw_id, None)
            return httpx.Response(200, json={"status": "deleted", "id": raw_id})
        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}"}})

    return httpx.MockTransport(_handler), state


def _make_app_for_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: httpx.MockTransport,
) -> Any:
    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)
    cfg = AppConfig(auth=AuthConfig()).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = True
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def test_build_messages_payload_trims_blank_images_and_media_type() -> None:
    payload = build_messages_payload(
        model="Qwen4-test",
        system_prompt="Hello",
        messages=[
            {"role": "user", "content": "turn 1", "image_b64": "   "},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "turn 2"},
        ],
        thinking_enabled=False,
        thinking_budget_tokens=None,
        image_b64=" \n\t ",
        image_media_type="   ",
        avatar_portrait_b64="   ",
        avatar_portrait_mode="system_media",
        supports_system_media=True,
        allow_images=True,
        video_frames_b64=["   ", "frameA", ""],
        allow_video=True,
    )
    assert payload["system"] == "Hello"
    assert payload["messages"] == [
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "turn 2"},
    ]

    valid = build_messages_payload(
        model="Qwen4-test",
        system_prompt="Hello",
        messages=[{"role": "user", "content": "look"}],
        thinking_enabled=False,
        thinking_budget_tokens=None,
        image_b64="  abc123  ",
        image_media_type="",
        avatar_portrait_b64=" port999 ",
        avatar_portrait_mode="system_media",
        supports_system_media=True,
        allow_images=True,
    )
    sys_blocks = valid["system"]
    assert isinstance(sys_blocks, list)
    assert sys_blocks[1]["source"] == {
        "type": "base64",
        "media_type": "image/jpeg",
        "data": "port999",
    }
    user_blocks = valid["messages"][0]["content"]
    assert user_blocks[0]["source"] == {
        "type": "base64",
        "media_type": "image/jpeg",
        "data": "abc123",
    }


@pytest.mark.parametrize("status_code", [413, 409, 422])
def test_register_character_clone_voice_propagates_413_409_422(
    tmp_path: Path, status_code: int
) -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app):
        svc = app.state.services
        llm = svc.llm
        llm.supports_model_catalog = False  # type: ignore[misc]
        llm.supports_voice_registry = True  # type: ignore[misc]

        async def _raise_err(*_a: Any, **_kw: Any) -> dict[str, Any]:
            raise HeylookHTTPStatusError(
                "upstream error",
                status_code=status_code,
                path="/v1/audio/voices",
                body="upstream error",
            )

        llm.register_voice = _raise_err  # type: ignore[method-assign]
        svc.model_info._resolve_tts_model_for_mode = lambda _mode: asyncio.sleep(0, result="tts-model")  # type: ignore[method-assign]

        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                svc.voices._register_character_clone_voice(
                    {"id": "c_1", "slug": "bot"},
                    safe_name="bot_voice",
                    voice_sha="a" * 64,
                    wav_bytes=b"RIFFfake",
                    ref_text="hi",
                    origin="upload",
                )
            )
    assert exc_info.value.status_code == status_code
    if status_code == 413:
        assert "quota" in exc_info.value.detail.lower()


def test_app_preset_sync_gates_tags_on_v2_458() -> None:
    async def _run(ver: str) -> list[dict[str, Any]]:
        transport, state = _make_v2_458_transport(server_version=ver)
        client = HeylookMessagesClient(HeylookConfig(base_url="http://heylook.test"))
        await client._client.aclose()
        client._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        reg = AppPresetRegistry()
        await reg.sync_all(client)
        await client.aclose()
        return state["sync_bodies"]

    old_bodies = asyncio.run(_run("2.0.457"))
    assert all("tags" not in item for item in old_bodies[0]["presets"])

    new_bodies = asyncio.run(_run("2.0.458"))
    by_key = {item["external_key"]: item for item in new_bodies[0]["presets"]}
    assert by_key["talking-head/system/character_draft"]["tags"] == ["talking-head", "system", "workshop"]
    assert by_key["talking-head/system/memory_dream"]["tags"] == ["talking-head", "system", "memory"]


def test_character_preset_create_external_key_tags_and_409_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, state = _make_v2_458_transport(server_version="2.0.458")
    app = _make_app_for_transport(tmp_path, monkeypatch, transport)

    with TestClient(app) as client:
        bot = client.post(
            "/api/characters",
            json={"name": "Nova Pilot", "slug": "nova-pilot", "system_prompt": "Prompt v1"},
        ).json()

        # First create sends external_key + tags
        r1 = client.post(
            f"/api/characters/{bot['id']}/preset/create",
            json={"row_version": bot["row_version"], "name": "Nova Preset v1"},
        )
        assert r1.status_code == 200, r1.text
        created_post = state["post_bodies"][-1]
        assert created_post["external_key"] == "talking-head/character/nova-pilot"
        assert created_post["tags"] == ["talking-head", "character"]
        preset_id = r1.json()["heylook_preset_id"]

        # Unlink locally so user triggers preset/create again for same character
        unlinked = client.post(
            f"/api/characters/{bot['id']}/preset/link",
            json={"row_version": r1.json()["row_version"], "preset_id": None},
        ).json()

        # Re-create hits 409 on duplicate external_key -> updates existing preset via internal `id`
        r2 = client.post(
            f"/api/characters/{bot['id']}/preset/create",
            json={
                "row_version": unlinked["row_version"],
                "name": "Nova Preset v2",
                "system_prompt": "Prompt v2",
            },
        )
        assert r2.status_code == 200, r2.text
        assert r2.json()["heylook_preset_id"] == preset_id
        assert len(state["put_requests"]) == 1
        put_req = state["put_requests"][0]
        assert put_req["path"] == f"/v1/presets/{preset_id}"
        assert "/" not in put_req["id"]
        assert put_req["body"]["tags"] == ["talking-head", "character"]
        assert state["presets"][preset_id]["system_prompt"] == "Prompt v2"

        # Unrelated preset holding the requested name still returns 409
        other = client.post(
            "/api/characters",
            json={"name": "Other Bot", "slug": "other-bot", "system_prompt": "Other"},
        ).json()
        r_dup = client.post(
            f"/api/characters/{other['id']}/preset/create",
            json={"row_version": other["row_version"], "name": "Nova Preset v2"},
        )
        assert r_dup.status_code == 409

        # Local DB failure during reused preset update must NOT delete the pre-existing preset
        unlinked2 = client.post(
            f"/api/characters/{bot['id']}/preset/link",
            json={"row_version": r2.json()["row_version"], "preset_id": None},
        ).json()
        monkeypatch.setattr(
            Repository,
            "patch_character",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db write failed")),
        )
        with TestClient(app, raise_server_exceptions=False) as err_client:
            r_err = err_client.post(
                f"/api/characters/{bot['id']}/preset/create",
                json={"row_version": unlinked2["row_version"], "name": "Nova Preset v3"},
            )
            assert r_err.status_code == 500
        assert preset_id in state["presets"]
        assert state["delete_paths"] == []


def test_admin_sql_llm_sampling_receipt_example_executes(tmp_path: Path) -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app):
        repo = app.state.services.repo
        repo.create_session(
            session_id="sess_sample_1",
            profile_id="family",
            character_id="dirk",
            active_llm_model="Qwen4-test",
        )
        metrics = TurnMetrics(
            turn_id="t_sample_1",
            started_at_ms=1000.0,
            heylook_perf={
                "generation_tps": 72.5,
                "sampling": {
                    "values": {"temperature": 0.8, "top_p": 0.95, "top_k": 0},
                    "sources": {"temperature": "model", "top_p": "vendor", "top_k": "default"},
                    "dropped": ["min_p"],
                },
            },
        )
        repo.record_turn(
            turn_id="t_sample_1",
            session_id="sess_sample_1",
            seq_num=1,
            character_version_id=None,
            trigger_kind="text",
            user_text="hi",
            assistant_text="hello",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=metrics,
        )

        ex = next(e for e in ADMIN_SQL_EXAMPLES if e["id"] == "llm_sampling_receipt")
        res = execute_admin_sql(repo._db, ex["sql"], allow_writes=False)
    assert res["row_count"] == 1
    row = res["rows"][0]
    assert row[2] == "Qwen4-test"
    assert json.loads(row[3]) == {"temperature": 0.8, "top_p": 0.95, "top_k": 0}
    assert json.loads(row[4]) == {"temperature": "model", "top_p": "vendor", "top_k": "default"}
    assert json.loads(row[5]) == ["min_p"]
