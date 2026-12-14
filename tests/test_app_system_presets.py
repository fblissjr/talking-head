from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import talking_head.orchestrator.app_presets as app_presets_mod
from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.config import AppConfig, AuthConfig, HeylookConfig
from talking_head.db import Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.app_presets import (
    APP_PRESET_PREFIX,
    MAX_APP_PRESET_CHARS,
    preset_prompt_sha256,
)
from talking_head.prompts import (
    CHARACTER_DRAFT_MIN_TOKENS,
    CHARACTER_DRAFT_SYSTEM,
    CHARACTER_GUIDED_QUESTION_SYSTEM,
    CHARACTER_GUIDED_SYNTHESIZE_SYSTEM,
    MEMORY_DREAM_SYSTEM,
)
from talking_head.protocol import TurnMetrics


def _sse_reply(text: str) -> bytes:
    frames = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant"}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 12}}),
        ("message_stop", {"type": "message_stop", "performance": {"generation_tps": 60.0}}),
    ]
    out = []
    for ev, payload in frames:
        out.append(f"event: {ev}\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
    return b"".join(out)


def _make_system_preset_transport(
    initial_presets: list[dict[str, Any]] | None = None,
) -> tuple[httpx.MockTransport, dict[str, Any]]:
    state: dict[str, Any] = {
        "presets": {p["id"]: dict(p) for p in (initial_presets or [])},
        "put_bodies": [],
        "post_bodies": [],
        "sync_bodies": [],
        "messages_bodies": [],
        "list_calls": 0,
        "offline": False,
        "seq": 0,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if state["offline"]:
            raise httpx.ConnectError("mock heylook offline", request=request)

        path = request.url.path
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"server_version": "2.0.428"})
        if path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen4-test",
                            "provider": "mlx",
                            "capabilities": [
                                "chat",
                                "thinking",
                                "thinking_budget",
                                "reasoning_effort",
                                "layer_contrast",
                            ],
                            "engine": {
                                "thinking": {
                                    "depth": {
                                        "values": ["low", "medium", "high"],
                                        "off": ["none"],
                                        "off_rejects_depth": True,
                                    }
                                }
                            },
                        }
                    ],
                    "models": [],
                },
            )

        if path == "/v1/presets/sync" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["sync_bodies"].append(body)
            auto_update = bool(body.get("auto_update", True))
            overwrite = bool(body.get("overwrite", False))
            sync_params = bool(body.get("sync_params", False))
            results: list[dict[str, Any]] = []
            for item in body.get("presets") or []:
                ext_key = (str(item.get("external_key") or "").strip() or None)
                name = str(item.get("name") or "").strip()
                sys_prompt = item.get("system_prompt")
                new_hash = preset_prompt_sha256(sys_prompt) if sys_prompt else None
                match = next(
                    (
                        p
                        for p in state["presets"].values()
                        if ext_key and str(p.get("external_key") or "") == ext_key
                    ),
                    None,
                )
                if match is None and name:
                    match = next(
                        (p for p in state["presets"].values() if str(p.get("name") or "").strip() == name),
                        None,
                    )
                if match is None:
                    state["seq"] += 1
                    pid = f"sys_preset_{state['seq']}"
                    match = {
                        "id": pid,
                        "name": name,
                        "external_key": ext_key,
                        "seeded_sha256": new_hash,
                        "system_prompt": sys_prompt,
                        "params": dict(item.get("params") or {}) if sync_params else {},
                    }
                    state["presets"][pid] = match
                    results.append({"id": pid, "status": "created"})
                    continue

                pid = match["id"]
                if ext_key and not match.get("external_key"):
                    match["external_key"] = ext_key
                cur_seeded = match.get("seeded_sha256")
                cur_hash = preset_prompt_sha256(match.get("system_prompt")) if match.get("system_prompt") else None
                unedited_seeded = bool(cur_seeded and cur_hash == cur_seeded)
                if overwrite or (auto_update and unedited_seeded):
                    if sys_prompt is not None:
                        match["system_prompt"] = sys_prompt
                        match["seeded_sha256"] = new_hash
                    if sync_params and "params" in item:
                        match["params"] = dict(item.get("params") or {})
                    results.append({"id": pid, "status": "updated"})
                else:
                    results.append({"id": pid, "status": "unchanged"})
            return httpx.Response(200, json={"results": results})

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
            pid = f"sys_preset_{state['seq']}"
            item = {
                "id": pid,
                "name": name,
                "system_prompt": body.get("system_prompt"),
                "params": dict(body.get("params") or {}),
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

        if path == "/v1/messages" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["messages_bodies"].append(body)
            sys_text = str(body.get("system") or "")
            if "dream" in sys_text.lower() or "memory" in sys_text.lower() or "<memory" in str(body.get("messages")):
                reply = '<memory category="preference">Likes dark-roast espresso.</memory>'
            else:
                reply = (
                    "<name>Harbor Jack</name><tagline>Harbor guide</tagline>"
                    "<badge>HARBOR · LIVE</badge><greeting>Ahoy there!</greeting>"
                    "<tts_instruct>Warm salty bark.</tts_instruct>"
                    "<system_prompt>You are Harbor Jack.</system_prompt>"
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_reply(reply),
            )

        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}"}})

    return httpx.MockTransport(_handler), state


def _create_app_with_system_presets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_presets: list[dict[str, Any]] | None = None,
    *,
    auth: AuthConfig | None = None,
    offline: bool = False,
) -> tuple[Any, dict[str, Any]]:
    transport, state = _make_system_preset_transport(initial_presets)
    state["offline"] = offline

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig(auth=auth or AuthConfig()).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.heylook.model = "Qwen4-test"
    cfg.heylook.preload_on_start = False
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = True
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    return app, state


def _find_repo(app: Any) -> Repository:
    return app.state.services.repo


def test_startup_seeds_system_presets_and_reports_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_system_presets(tmp_path, monkeypatch, [])

    with TestClient(app) as client:
        names = {p["name"] for p in state["presets"].values()}
        assert f"{APP_PRESET_PREFIX}Character Draft" in names
        assert f"{APP_PRESET_PREFIX}Character Edit" in names
        assert f"{APP_PRESET_PREFIX}Character Guided Question" in names
        assert f"{APP_PRESET_PREFIX}Character Guided Synthesize" in names
        assert f"{APP_PRESET_PREFIX}Memory Dream" in names

        by_ext = {p.get("external_key"): p for p in state["presets"].values()}
        assert by_ext["talking-head/system/character_draft"]["seeded_sha256"] == preset_prompt_sha256(CHARACTER_DRAFT_SYSTEM)
        assert by_ext["talking-head/system/character_edit"]["seeded_sha256"] is not None
        assert by_ext["talking-head/system/character_guided_question"]["seeded_sha256"] == preset_prompt_sha256(CHARACTER_GUIDED_QUESTION_SYSTEM)
        assert by_ext["talking-head/system/character_guided_synthesize"]["seeded_sha256"] == preset_prompt_sha256(CHARACTER_GUIDED_SYNTHESIZE_SYSTEM)
        assert by_ext["talking-head/system/memory_dream"]["seeded_sha256"] == preset_prompt_sha256(MEMORY_DREAM_SYSTEM)
        assert len(state["sync_bodies"]) >= 1
        with app.state.services.repo._db.read_conn() as conn:
            tbls = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }
        assert "app_preset_seeds" not in tbls

        sys_res = client.get("/api/heylook/system-presets").json()
        assert sys_res["available"] is True
        assert {p["source"] for p in sys_res["presets"]} == {"heylook_seeded"}

        visible_presets = client.get("/api/heylook/presets").json()
        assert visible_presets["presets"] == []

        st = client.get("/api/status").json()
        assert len(st["system_presets"]) == 5
        assert {p["source"] for p in st["system_presets"]} == {"heylook_seeded"}


def test_repo_prompt_update_updates_unedited_preset_only_never_user_edited_or_manual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pre-seed a manually created custom Character Draft preset with no row in app_preset_seeds
    # and let Memory Dream be seeded normally first.
    app, state = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [
            {
                "id": "manual_draft",
                "name": f"{APP_PRESET_PREFIX}Character Draft",
                "system_prompt": "User manual draft rules.",
                "params": {"temperature": 0.65},
            }
        ],
    )
    with TestClient(app) as client:
        sys_res = client.get("/api/heylook/system-presets").json()
        by_key = {p["key"]: p for p in sys_res["presets"]}
        assert by_key["character_draft"]["source"] == "heylook_custom"
        assert by_key["memory_dream"]["source"] == "heylook_seeded"

        # Attach params to seeded Memory Dream preset, keep its seeded text
        dream_id = by_key["memory_dream"]["preset_id"]
        state["presets"][dream_id]["params"] = {"temperature": 0.3}

        # Simulate repo code changing MEMORY_DREAM_SYSTEM and CHARACTER_DRAFT_SYSTEM
        updated_specs = tuple(
            app_presets_mod.AppPresetSpec(
                key=s.key,
                name=s.name,
                default_text=(
                    "Updated repo Memory Dream system v2."
                    if s.key == "memory_dream"
                    else "Updated repo Character Draft system v2."
                ),
                allow_params=s.allow_params,
            )
            if s.key in ("memory_dream", "character_draft")
            else s
            for s in app_presets_mod.APP_PRESET_SPECS
        )
        monkeypatch.setattr(app_presets_mod, "APP_PRESET_SPECS", updated_specs)

        reloaded = client.post("/api/heylook/system-presets/reload").json()
        reloaded_by_key = {p["key"]: p for p in reloaded["presets"]}
        # Unedited seeded preset advances cleanly, omitting params so temperature=0.3 survives
        assert reloaded_by_key["memory_dream"]["source"] == "heylook_seeded"
        assert state["presets"][dream_id]["system_prompt"] == "Updated repo Memory Dream system v2."
        assert state["presets"][dream_id]["params"] == {"temperature": 0.3}
        assert state["sync_bodies"][-1]["auto_update"] is True
        assert state["sync_bodies"][-1]["sync_params"] is False

        # Pre-existing manual preset is untouched!
        assert reloaded_by_key["character_draft"]["source"] == "heylook_custom"
        assert state["presets"]["manual_draft"]["system_prompt"] == "User manual draft rules."

        # User edits Memory Dream on heylook -> next repo update preserves user edit
        state["presets"][dream_id]["system_prompt"] = "User customized Memory Dream."
        reloaded2 = client.post("/api/heylook/system-presets/reload").json()
        assert {p["key"]: p for p in reloaded2["presets"]}["memory_dream"]["source"] == "heylook_custom"

        updated_specs_v3 = tuple(
            app_presets_mod.AppPresetSpec(
                key=s.key,
                name=s.name,
                default_text="Updated repo Memory Dream system v3.",
                allow_params=s.allow_params,
            )
            if s.key == "memory_dream"
            else s
            for s in updated_specs
        )
        monkeypatch.setattr(app_presets_mod, "APP_PRESET_SPECS", updated_specs_v3)
        reloaded3 = client.post("/api/heylook/system-presets/reload").json()
        assert {p["key"]: p for p in reloaded3["presets"]}["memory_dream"]["source"] == "heylook_custom"
        assert state["presets"][dream_id]["system_prompt"] == "User customized Memory Dream."


def test_empty_and_oversized_system_presets_fall_back_to_builtin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [
            {
                "id": "p_empty_sys",
                "name": f"{APP_PRESET_PREFIX}Character Draft",
                "system_prompt": "",
                "params": {},
            },
            {
                "id": "p_big_sys",
                "name": f"{APP_PRESET_PREFIX}Memory Dream",
                "system_prompt": "x" * (MAX_APP_PRESET_CHARS + 1),
                "params": {},
            },
        ],
    )
    with TestClient(app) as client:
        res = client.get("/api/heylook/system-presets").json()
        by_key = {p["key"]: p for p in res["presets"]}
        assert by_key["character_draft"]["source"] == "builtin_fallback_empty"
        assert by_key["character_draft"]["char_count"] == len(CHARACTER_DRAFT_SYSTEM)
        assert by_key["memory_dream"]["source"] == "builtin_fallback_oversized"
        assert by_key["memory_dream"]["char_count"] == len(MEMORY_DREAM_SYSTEM)


def test_studio_hides_system_presets_and_refuses_link_or_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [{"id": "p_char", "name": "Talking Head: Dirk Custom", "system_prompt": "Hi", "params": {}}],
    )
    with TestClient(app) as client:
        listed = client.get("/api/heylook/presets").json()
        names = [p["name"] for p in listed["presets"]]
        assert names == ["Talking Head: Dirk Custom"]

        draft_id = next(
            p["preset_id"]
            for p in client.get("/api/heylook/system-presets").json()["presets"]
            if p["key"] == "character_draft"
        )
        link_bad = client.post(
            "/api/characters/dirk/preset/link",
            json={"row_version": 1, "preset_id": draft_id, "pull": False},
        )
        assert link_bad.status_code == 400

        create_bad = client.post(
            "/api/characters/dirk/preset/create",
            json={"row_version": 1, "name": f"{APP_PRESET_PREFIX}Hijack"},
        )
        assert create_bad.status_code == 400

        create_bad_lower = client.post(
            "/api/characters/dirk/preset/create",
            json={"row_version": 1, "name": "talking head system: hijack"},
        )
        assert create_bad_lower.status_code == 400


def test_draft_and_dream_apply_custom_system_prompt_and_allowlisted_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="talking_head.orchestrator.app_presets")
    app, state = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [
            {
                "id": "p_draft",
                "name": f"{APP_PRESET_PREFIX}Character Draft",
                "system_prompt": "Custom Draft Persona Writer Rules.",
                "params": {
                    "enable_thinking": True,
                    "thinking_budget_tokens": 1024,
                    "reasoning_effort": "medium",
                    "max_tokens": 300,  # Below CHARACTER_DRAFT_MIN_TOKENS -> clamped up to floor
                    "temperature": 0.61,
                    "top_p": 0.91,
                    "top_k": 35,
                    "min_p": 0.04,
                    "presence_penalty": 0.25,
                    "layer_contrast": 0.35,
                    # Unsupported keys that must be dropped & logged (never forwarded to /v1/messages)
                    "seed": 42,
                    "repetition_penalty": 1.15,
                    "repetition_context_size": 32,
                    "loop_contrast": 0.5,
                },
            },
            {
                "id": "p_dream",
                "name": f"{APP_PRESET_PREFIX}Memory Dream",
                "system_prompt": "Custom Dream Curator Rules.",
                "params": {
                    "enable_thinking": False,
                    "temperature": 0.15,
                    "max_tokens": 512,
                    "seed": 7,
                },
            },
        ],
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        draft_res = client.post("/api/workshop/draft", json={"idea": "Salty harbor guide"})
        assert draft_res.status_code == 200
        assert draft_res.json()["draft"]["name"] == "Harbor Jack"

        draft_wire = state["messages_bodies"][-1]
        assert draft_wire["system"] == "Custom Draft Persona Writer Rules."
        for bad_key in ("enable_thinking", "seed", "repetition_penalty", "repetition_context_size", "loop_contrast"):
            assert bad_key not in draft_wire
        assert draft_wire["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        assert draft_wire["reasoning_effort"] == "medium"
        assert draft_wire["max_tokens"] == 1024 + CHARACTER_DRAFT_MIN_TOKENS
        assert draft_wire["temperature"] == pytest.approx(0.61)
        assert draft_wire["top_p"] == pytest.approx(0.91)
        assert draft_wire["top_k"] == 35
        assert draft_wire["min_p"] == pytest.approx(0.04)
        assert draft_wire["presence_penalty"] == pytest.approx(0.25)
        assert draft_wire["layer_contrast"] == pytest.approx(0.35)

        # Record one undreamed turn for dirk and invoke MemoryDreamer endpoint
        repo.create_session(session_id="sess-dream-preset", profile_id="family", character_id="dirk")
        repo.record_turn(
            turn_id="turn-dream-1",
            session_id="sess-dream-preset",
            seq_num=1,
            character_version_id=client.get("/api/characters/dirk").json()["active_version_id"],
            trigger_kind="text",
            user_text="I love dark-roast espresso every morning.",
            assistant_text="Great taste!",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(turn_id="turn-dream-1", started_at_ms=0.0),
        )
        dream_res = client.post("/api/characters/dirk/dream", json={"profile_id": "family"})
        assert dream_res.status_code == 200
        assert dream_res.json()["added"][0]["fact_text"] == "Likes dark-roast espresso."

        dream_wire = state["messages_bodies"][-1]
        assert dream_wire["system"] == "Custom Dream Curator Rules."
        assert "enable_thinking" not in dream_wire
        assert "seed" not in dream_wire
        assert dream_wire["thinking"] == {"type": "disabled"}
        assert dream_wire["max_tokens"] == 512
        assert dream_wire["temperature"] == pytest.approx(0.15)
        assert "Ignoring unsupported heylook preset param(s)" in caplog.text
        for dropped in ("loop_contrast", "repetition_context_size", "repetition_penalty", "seed"):
            assert dropped in caplog.text


def test_reload_picks_up_edits_enforces_admin_rbac_and_calls_make_zero_preset_lookups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [],
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="sec-sys",
            admin_group="admins",
        ),
    )
    admin_h = {"X-Proxy-Secret": "sec-sys", "Remote-User": "dad", "Remote-Groups": "admins"}
    member_h = {"X-Proxy-Secret": "sec-sys", "Remote-User": "kid", "Remote-Groups": "family"}
    with TestClient(app) as client:
        state["list_calls"] = 0
        with client.websocket_connect("/ws/session", headers=admin_h) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
        assert state["list_calls"] == 0

        assert (
            client.get("/api/heylook/system-presets", headers=member_h).json()["can_reload"] is False
        )
        assert (
            client.get("/api/heylook/system-presets", headers=admin_h).json()["can_reload"] is True
        )

        forbidden = client.post("/api/heylook/system-presets/reload", headers=member_h)
        assert forbidden.status_code == 403

        draft_id = next(
            p["preset_id"]
            for p in client.get("/api/heylook/system-presets", headers=admin_h).json()["presets"]
            if p["key"] == "character_draft"
        )
        state["presets"][draft_id]["system_prompt"] = "Edited live on heylook."
        reloaded = client.post("/api/heylook/system-presets/reload", headers=admin_h)
        assert reloaded.status_code == 200
        by_key = {p["key"]: p for p in reloaded.json()["presets"]}
        assert by_key["character_draft"]["source"] == "heylook_custom"

        client.post("/api/workshop/draft", headers=admin_h, json={"idea": "Friendly baker"})
        assert state["messages_bodies"][-1]["system"] == "Edited live on heylook."


def test_thinking_budget_headroom_prevents_draft_and_dream_starvation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [
            {
                "id": "p_draft_think",
                "name": f"{APP_PRESET_PREFIX}Character Draft",
                "system_prompt": "Custom draft with thinking.",
                "params": {"enable_thinking": True, "thinking_budget_tokens": 700},
            },
            {
                "id": "p_dream_think",
                "name": f"{APP_PRESET_PREFIX}Memory Dream",
                "system_prompt": "Custom dream with thinking.",
                "params": {"enable_thinking": True, "thinking_budget_tokens": 256},
            },
        ],
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        r_draft = client.post("/api/workshop/draft", json={"idea": "Clockmaker"})
        assert r_draft.status_code == 200
        draft_wire = state["messages_bodies"][-1]
        assert draft_wire["thinking"] == {"type": "enabled", "budget_tokens": 700}
        # 900 output floor + 700 thinking budget = 1600 (no starvation, no double-add)
        assert draft_wire["max_tokens"] == CHARACTER_DRAFT_MIN_TOKENS + 700

        repo.create_session(session_id="sess-think", profile_id="family", character_id="dirk")
        repo.record_turn(
            turn_id="turn-think-1",
            session_id="sess-think",
            seq_num=1,
            character_version_id=client.get("/api/characters/dirk").json()["active_version_id"],
            trigger_kind="text",
            user_text="I built a telescope last winter.",
            assistant_text="Amazing!",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(turn_id="turn-think-1", started_at_ms=0.0),
        )
        r_dream = client.post("/api/characters/dirk/dream", json={"profile_id": "family"})
        assert r_dream.status_code == 200
        dream_wire = state["messages_bodies"][-1]
        assert dream_wire["thinking"] == {"type": "enabled", "budget_tokens": 256}
        assert dream_wire["max_tokens"] == 256 + 256


def test_renamed_system_preset_remains_hidden_and_refused_on_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [{"id": "p_char", "name": "Talking Head: Dirk", "system_prompt": "Hi", "params": {}}],
    )
    with TestClient(app) as client:
        draft_id = next(
            p["preset_id"]
            for p in client.get("/api/heylook/system-presets").json()["presets"]
            if p["key"] == "character_draft"
        )
        state["presets"][draft_id]["name"] = "My Custom Draft Name"

        listed_ids = [p["id"] for p in client.get("/api/heylook/presets").json()["presets"]]
        assert draft_id not in listed_ids

        link_res = client.post(
            "/api/characters/dirk/preset/link",
            json={"row_version": 1, "preset_id": draft_id, "pull": False},
        )
        assert link_res.status_code == 400


def test_offline_startup_retries_on_first_draft_and_applies_edited_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, state = _create_app_with_system_presets(
        tmp_path,
        monkeypatch,
        [
            {
                "id": "p_draft_ed",
                "name": f"{APP_PRESET_PREFIX}Character Draft",
                "system_prompt": "Edited Draft Prompt From Server.",
                "params": {},
            }
        ],
        offline=True,
    )
    with TestClient(app) as client:
        st0 = client.get("/api/heylook/system-presets").json()
        assert st0["last_error"] is not None
        assert {p["source"] for p in st0["presets"]} == {"builtin"}

        state["offline"] = False
        draft_res = client.post("/api/workshop/draft", json={"idea": "Radio operator"})
        assert draft_res.status_code == 200
        assert state["messages_bodies"][-1]["system"] == "Edited Draft Prompt From Server."

        st1 = client.get("/api/heylook/system-presets").json()
        assert st1["last_error"] is None
        assert {p["key"]: p["source"] for p in st1["presets"]}["character_draft"] == "heylook_custom"


def test_reload_respects_sync_system_presets_false_and_clamps_out_of_range_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="talking_head.orchestrator.app_presets")
    transport, state = _make_system_preset_transport(
        [
            {
                "id": "p_bad_bounds",
                "name": f"{APP_PRESET_PREFIX}Character Draft",
                "system_prompt": "Bounds check prompt.",
                "params": {
                    "temperature": 9.9,
                    "top_p": -0.5,
                    "min_p": 2.0,
                    "presence_penalty": 5.0,
                    "layer_contrast": -1.0,
                    "top_k": -3,
                    "thinking_budget_tokens": -1,
                    "enable_thinking": True,
                },
            }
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
    cfg.heylook.model = "Qwen4-test"
    cfg.heylook.temperature = 0.72
    cfg.heylook.preload_on_start = False
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "no_seed")

    with TestClient(app) as client:
        posts_before = len(state["post_bodies"])
        rel = client.post("/api/heylook/system-presets/reload")
        assert rel.status_code == 200
        # sync_system_presets = False must NOT create missing Memory Dream preset on reload
        assert len(state["post_bodies"]) == posts_before
        assert f"{APP_PRESET_PREFIX}Memory Dream" not in {p["name"] for p in state["presets"].values()}

        r_draft = client.post("/api/workshop/draft", json={"idea": "Baker"})
        assert r_draft.status_code == 200
        wire = state["messages_bodies"][-1]
        assert wire["temperature"] == pytest.approx(0.72)
        for dropped in ("top_p", "min_p", "presence_penalty", "layer_contrast", "top_k"):
            assert dropped not in wire
        assert "Ignoring out-of-range preset param" in caplog.text


def test_system_preset_thinking_budget_zero_uncaps_instead_of_falling_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, state = _make_system_preset_transport(
        [
            {
                "id": "p_uncap",
                "name": f"{APP_PRESET_PREFIX}Character Draft",
                "system_prompt": "Uncapped draft prompt.",
                "params": {
                    "enable_thinking": True,
                    "thinking_budget_tokens": 0,
                },
            }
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
    cfg.heylook.model = "Qwen4-test"
    cfg.heylook.thinking_budget_tokens = 128
    cfg.heylook.preload_on_start = False
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "uncap")

    with TestClient(app) as client:
        assert client.post("/api/heylook/system-presets/reload").status_code == 200
        assert client.post("/api/workshop/draft", json={"idea": "Baker"}).status_code == 200
        wire = state["messages_bodies"][-1]
        assert wire["thinking"] == {"type": "enabled", "budget_tokens": 0}


def test_list_heylook_presets_queries_seed_table_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = [
        {"id": f"p_{i}", "name": f"User Preset {i}", "system_prompt": "Prompt", "params": {}}
        for i in range(6)
    ]
    initial.append(
        {
            "id": "p_sys_renamed",
            "name": "Renamed System Draft",
            "system_prompt": CHARACTER_DRAFT_SYSTEM,
            "params": {},
        }
    )
    transport, _state = _make_system_preset_transport(initial_presets=initial)

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig().with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.heylook.model = "Qwen4-test"
    cfg.heylook.preload_on_start = False
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "presets_once")

    with TestClient(app) as client:
        app.state.services.app_presets._state["character_draft"]["preset_id"] = "p_sys_renamed"
        with app.state.services.repo._db.read_conn() as conn:
            tbls = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }
        assert "app_preset_seeds" not in tbls

        resp = client.get("/api/heylook/presets")
        assert resp.status_code == 200
        body = resp.json()
        assert body["available"] is True
        assert {p["id"] for p in body["presets"]} == {f"p_{i}" for i in range(6)}
