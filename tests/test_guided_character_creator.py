from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.config import AppConfig, AuthConfig, HeylookConfig
from talking_head.db import Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.app_presets import APP_PRESET_PREFIX
from talking_head.orchestrator.guided_creator import parse_guided_question, parse_guided_synthesis


def _tiny_png_data_url() -> str:
    img = Image.new("RGB", (64, 64), (110, 160, 210))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _sse_reply(text: str) -> bytes:
    frames = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_g1", "role": "assistant"}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 42}}),
        ("message_stop", {"type": "message_stop", "performance": {"generation_tps": 72.0}}),
    ]
    return b"".join(
        f"event: {ev}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
        for ev, payload in frames
    )


def _find_repo(app: Any) -> Repository:
    return app.state.services.repo


def _make_guided_transport(
    *,
    vision_enabled: bool = True,
    initial_presets: list[dict[str, Any]] | None = None,
    question_replies: list[str] | None = None,
    synthesize_reply: str | None = None,
) -> tuple[httpx.MockTransport, dict[str, Any]]:
    q_queue = list(question_replies or [])
    state: dict[str, Any] = {
        "presets": {p["id"]: dict(p) for p in (initial_presets or [])},
        "messages_bodies": [],
        "seq": 0,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"server_version": "2.0.373"})
        if path == "/v1/models":
            caps = ["chat", "thinking", "thinking_budget"]
            if vision_enabled:
                caps.append("vision")
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen4-VL-test" if vision_enabled else "Qwen4-Text-test",
                            "provider": "mlx",
                            "capabilities": caps,
                        },
                        {
                            "id": "Qwen3-TTS-CustomVoice",
                            "capabilities": ["tts", "tts_streaming", "tts_instruct", "voice_cloning"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "custom_voice",
                                    "builtin_voices": ["ryan", "serena", "vivian", "aiden"],
                                    "supports_instruct": True,
                                    "supports_ref_audio": True,
                                }
                            },
                        },
                        {
                            "id": "Qwen3-TTS-VoiceDesign",
                            "capabilities": ["tts", "tts_instruct"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "voice_design",
                                    "supports_instruct": True,
                                }
                            },
                        },
                    ],
                    "models": [],
                },
            )
        if path == "/v1/presets" and request.method == "GET":
            return httpx.Response(200, json={"presets": list(state["presets"].values())})
        if path == "/v1/presets" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["seq"] += 1
            pid = f"gp_{state['seq']}"
            item = {
                "id": pid,
                "name": body.get("name"),
                "system_prompt": body.get("system_prompt"),
                "params": dict(body.get("params") or {}),
            }
            state["presets"][pid] = item
            return httpx.Response(201, json=item)
        if path == "/v1/messages" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["messages_bodies"].append(body)
            req_id = request.headers.get("x-request-id", "")
            if req_id.startswith("th-guided-q-"):
                if q_queue:
                    reply = q_queue.pop(0)
                else:
                    reply = (
                        "<status>ask</status>\n"
                        "<dimension>persona_and_dynamic</dimension>\n"
                        "<lead>Let's shape their energy.</lead>\n"
                        "<question>How do they greet a caller?</question>\n"
                        "<option_1_label>Warm & Curious</option_1_label>\n"
                        "<option_1_detail>Asks a playful opening question right away</option_1_detail>\n"
                        "<option_2_label>Dry & Witty</option_2_label>\n"
                        "<option_2_detail>Drops a deadpan remark before smiling</option_2_detail>\n"
                        "<option_3_label>Theatrical Host</option_3_label>\n"
                        "<option_3_detail>Welcomes the caller like a late-night guest</option_3_detail>"
                    )
            else:
                reply = synthesize_reply or (
                    "<name>Captain Owl</name>\n"
                    "<tagline>Clockwork librarian with crisp wit and brass goggles.</tagline>\n"
                    "<badge>CLOCKWORK · LIVE</badge>\n"
                    "<greeting>Hoo—mind the gears, what rare story are we checking out today?</greeting>\n"
                    "<system_prompt>You are Captain Owl, an inventive clockwork owl librarian who hoards impossible recipes and midnight trivia.\n\n"
                    "You speak briskly with warm curiosity and tiny mechanical clicks of delight.\n\n"
                    "You sound like this:\n"
                    "\"Wait, say that again—I'm filing it under brilliant.\"\n"
                    "\"Careful, that bookshelf ticks back.\"\n"
                    "\"Deal, let's test the wild version first.\"</system_prompt>\n"
                    "<appearance_summary>You wear brass-rimmed spectacles perched above bright amber feathers and a stitched tweed vest.</appearance_summary>\n"
                    "<show_own_portrait>true</show_own_portrait>\n"
                    "<dumb_mode>false</dumb_mode>\n"
                    "<voice_source>design</voice_source>\n"
                    "<voice>aiden</voice>\n"
                    "<voice_design_description>Crisp, cheerful older gentleman with a bright theatrical cadence and mild British lilt.</voice_design_description>\n"
                    "<tts_instruct>Brisk, curious, and warmly theatrical with clean articulation.</tts_instruct>\n"
                    "<speech_speed>1.08</speech_speed>\n"
                    "<speech_pitch_semitones>1.5</speech_pitch_semitones>\n"
                    "<voice_fx_preset>warm</voice_fx_preset>\n"
                    "<tags>guided, owl, clockwork, librarian</tags>\n"
                    "<starter_hooks>Ask about the strangest recipe in the vault\nTrade a midnight riddle\nInspect the ticking bookshelf</starter_hooks>\n"
                    "<summary>Built Captain Owl with brass library flair and a crisp theatrical voice.</summary>"
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_reply(reply),
            )
        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}"}})

    return httpx.MockTransport(_handler), state


def _make_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    vision_enabled: bool = True,
    initial_presets: list[dict[str, Any]] | None = None,
    question_replies: list[str] | None = None,
    synthesize_reply: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    transport, state = _make_guided_transport(
        vision_enabled=vision_enabled,
        initial_presets=initial_presets,
        question_replies=question_replies,
        synthesize_reply=synthesize_reply,
    )

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)
    cfg = AppConfig().with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.heylook.model = "Qwen4-VL-test" if vision_enabled else "Qwen4-Text-test"
    cfg.heylook.preload_on_start = False
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = True
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    return app, state


def test_guided_start_vision_vs_non_vision_and_turn0_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q1 = (
        "<status>ask</status><dimension>world_and_quirks</dimension>"
        "<lead>Ooh, I see those brass goggles!</lead>"
        "<question>What is inside their leather satchel?</question>"
        "<option_1_label>Pocket Constellations</option_1_label><option_1_detail>Tiny glowing star jars</option_1_detail>"
        "<option_2_label>Forbidden Spices</option_2_label><option_2_detail>Smoky bazaar tins</option_2_detail>"
        "<option_3_label>Clockwork Tools</option_3_label><option_3_detail>Brass tweezers and gears</option_3_detail>"
    )
    q2 = (
        "<status>ask</status><dimension>voice_and_delivery</dimension>"
        "<lead>Love it.</lead>"
        "<question>How fast do they speak when excited?</question>"
        "<option_1_label>Rapid-Fire</option_1_label><option_1_detail>Tumbles through ideas</option_1_detail>"
        "<option_2_label>Measured</option_2_label><option_2_detail>Leans in and savors words</option_2_detail>"
        "<option_3_label>Hushed</option_3_label><option_3_detail>Conspiratorial whispers</option_3_detail>"
    )
    app, state = _make_app(
        tmp_path, monkeypatch, vision_enabled=True, question_replies=[q1, q2, "<status>ready</status>"]
    )
    with TestClient(app) as client:
        # Start with ONLY a portrait image (no idea text) -> allowed and uses vision!
        r_start = client.post(
            "/api/workshop/guided/start",
            json={"portrait_b64": _tiny_png_data_url(), "max_questions": 4},
        )
        assert r_start.status_code == 200
        d1 = r_start.json()
        assert d1["used_portrait"] is True
        assert d1["step"] == 1
        assert len(d1["question"]["options"]) == 3
        sid = d1["session_id"]

        # Verify Turn 0 message has image block
        first_call = state["messages_bodies"][0]
        assert isinstance(first_call["messages"][0]["content"], list)
        assert any(b.get("type") == "image" for b in first_call["messages"][0]["content"])

        # Answer Q1 with custom write-in -> Turn 0 still keeps pinned image for KV/ViT cache!
        r_ans1 = client.post(
            f"/api/workshop/guided/{sid}/answer",
            json={"answer": "People dressed as toilet paper."},
        )
        assert r_ans1.status_code == 200
        d2 = r_ans1.json()
        assert d2["done"] is False
        assert d2["step"] == 2
        second_call = state["messages_bodies"][1]
        assert len(second_call["messages"]) == 3
        assert any(b.get("type") == "image" for b in second_call["messages"][0]["content"])

        # Go back to Q1 without an LLM call, verify previous_answer returned
        r_back = client.post(f"/api/workshop/guided/{sid}/back")
        assert r_back.status_code == 200
        db = r_back.json()
        assert db["at_seed"] is False
        assert db["step"] == 1
        assert db["previous_answer"] == "People dressed as toilet paper."

        # Answer Q1 again with option 1, then Q2 triggers <status>ready</status>
        r_reans = client.post(
            f"/api/workshop/guided/{sid}/answer",
            json={"answer": "Pocket Constellations: Tiny glowing star jars", "option_index": 1},
        )
        assert r_reans.status_code == 200
        assert r_reans.json()["done"] is True

    # Non-vision model omits image blocks gracefully without crashing
    app_nv, state_nv = _make_app(tmp_path / "nv", monkeypatch, vision_enabled=False)
    with TestClient(app_nv) as client_nv:
        r_nv = client_nv.post(
            "/api/workshop/guided/start",
            json={"idea": "Friendly lighthouse keeper", "portrait_b64": _tiny_png_data_url()},
        )
        assert r_nv.status_code == 200
        assert r_nv.json()["used_portrait"] is False
        nv_msg0 = state_nv["messages_bodies"][0]["messages"][0]["content"]
        assert isinstance(nv_msg0, str)


def test_guided_skip_zero_nulls_and_full_character_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # LLM omits almost all tags; backend + Mirror Pass fallback must still populate EVERY field.
    sparse_reply = "<name>Barnaby Finch</name><system_prompt>You are Barnaby Finch, a cheerful botanist.</system_prompt>"
    app, _state = _make_app(
        tmp_path, monkeypatch, vision_enabled=True, synthesize_reply=sparse_reply
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        # Put a voice clip blob in the store first so we can verify voice clip propagation too
        wav_sha = repo._blobs.put_bytes(b"RIFFdemo", kind="audio_isolated", mime_type="audio/wav", ext="wav")

        # Skip straight from Step 0 (no guided/start call)
        r_syn = client.post(
            "/api/workshop/guided/synthesize",
            json={
                "skipped_early": True,
                "idea": "An eccentric greenhouse botanist who talks to ferns",
                "portrait_b64": _tiny_png_data_url(),
                "voice_ref_sha256": wav_sha,
                "voice_transcript": "Now look at this maidenhair fern, isn't she thriving?",
                "use_voice_clip": True,
            },
        )
        assert r_syn.status_code == 200
        body = r_syn.json()
        sid = body["session_id"]
        draft = body["draft"]

        # Zero-null / zero-stale completeness checks
        assert draft["name"] == "Barnaby Finch"
        assert draft["tagline"]
        assert draft["badge"] and draft["badge"] != "CUSTOM · LIVE"
        assert draft["greeting"]
        assert draft["system_prompt"].startswith("You are")
        assert draft["appearance_summary"]  # populated via Mirror Pass fallback
        assert isinstance(draft["show_own_portrait"], bool)
        assert isinstance(draft["dumb_mode"], bool)
        assert draft["voice_source"] == "clone"
        assert draft["voice"] in ("ryan", "serena", "vivian", "aiden")
        assert draft["voice_design_description"]
        assert draft["tts_instruct"] == ""
        assert draft["speech_speed"] == 1.0
        assert draft["speech_pitch_semitones"] == 0.0
        assert draft["voice_fx_preset"] == "none"
        assert draft["tts_prosody"] == {}
        assert "guided" in draft["tags"]
        assert len(draft["starter_hooks"]) == 3
        assert draft["summary"]

        # Create character and verify DB + GET + PATCH round-trip
        r_create = client.post(
            "/api/characters",
            json={
                "name": draft["name"],
                "tagline": draft["tagline"],
                "badge": draft["badge"],
                "greeting": draft["greeting"],
                "system_prompt": draft["system_prompt"],
                "appearance_summary": draft["appearance_summary"],
                "show_own_portrait": draft["show_own_portrait"],
                "dumb_mode": draft["dumb_mode"],
                "voice_mode": "custom_voice",
                "voice_id": draft["voice"],
                "tts_instruct": draft["tts_instruct"],
                "voice_design_description": draft["voice_design_description"],
                "speech_speed": draft["speech_speed"],
                "speech_pitch_semitones": draft["speech_pitch_semitones"],
                "voice_fx_preset": draft["voice_fx_preset"],
                "tags": draft["tags"],
                "starter_hooks": draft["starter_hooks"],
                "primary_portrait_sha256": body["media"]["portrait_sha256"],
                "voice_ref_sha256": wav_sha,
                "voice_ref_text": body["media"]["voice_transcript"],
                "guided_session_id": sid,
            },
        )
        assert r_create.status_code == 200
        created = r_create.json()
        av = created["active_version"]
        assert av["voice_design_description"] == draft["voice_design_description"]
        assert av["appearance_summary"] == draft["appearance_summary"]
        assert av["starter_hooks"] == draft["starter_hooks"]
        assert "guided" in created["tags"]

        sess = app.state.services.repo.get_guided_session(sid)
        assert sess is not None
        assert sess["status"] == "completed"
        assert sess["target_character_id"] == created["id"]

        # Patch voice_design_description and starter_hooks
        r_patch = client.patch(
            f"/api/characters/{created['id']}",
            json={
                "row_version": created["row_version"],
                "voice_design_description": "Gentle seasoned botanist with a dry chuckle.",
                "starter_hooks": ["Ask about the fern"],
            },
        )
        assert r_patch.status_code == 200
        patched_av = r_patch.json()["active_version"]
        assert patched_av["voice_design_description"] == "Gentle seasoned botanist with a dry chuckle."
        assert patched_av["starter_hooks"] == ["Ask about the fern"]


def test_guided_system_presets_honor_heylook_custom_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_q = "CUSTOM GUIDED QUESTION SYSTEM PROMPT"
    custom_s = "CUSTOM GUIDED SYNTHESIZE SYSTEM PROMPT"
    app, state = _make_app(
        tmp_path,
        monkeypatch,
        initial_presets=[
            {
                "id": "p_gq",
                "name": f"{APP_PRESET_PREFIX}Character Guided Question",
                "system_prompt": custom_q,
                "params": {"temperature": 0.42, "max_tokens": 600},
            },
            {
                "id": "p_gs",
                "name": f"{APP_PRESET_PREFIX}Character Guided Synthesize",
                "system_prompt": custom_s,
                "params": {"temperature": 0.35, "max_tokens": 1500},
            },
        ],
    )
    with TestClient(app) as client:
        sys_res = client.get("/api/heylook/system-presets").json()
        by_key = {p["key"]: p for p in sys_res["presets"]}
        assert by_key["character_guided_question"]["source"] == "heylook_custom"
        assert by_key["character_guided_synthesize"]["source"] == "heylook_custom"

        r_start = client.post("/api/workshop/guided/start", json={"idea": "Retro arcade coach"})
        assert r_start.status_code == 200
        q_call = state["messages_bodies"][-1]
        assert q_call["system"] == custom_q
        assert q_call["temperature"] == pytest.approx(0.42)
        assert q_call["max_tokens"] == 600

        r_syn = client.post(
            "/api/workshop/guided/synthesize",
            json={"session_id": r_start.json()["session_id"], "skipped_early": True},
        )
        assert r_syn.status_code == 200
        s_call = state["messages_bodies"][-1]
        assert s_call["system"] == custom_s
        assert s_call["temperature"] == pytest.approx(0.35)
        assert s_call["max_tokens"] == 1500


def test_malformed_llm_outputs_degrade_cleanly_to_3_options_and_full_draft() -> None:
    malformed_q = (
        "Sure! Here are some ideas:\n"
        "1. **Spooky Historian**: Tells eerie local legends\n"
        "2. Coziest Baker: Always offering warm cinnamon rolls\n"
    )
    q = parse_guided_question(malformed_q, step=1, max_steps=4, idea="Night shift museum guard")
    assert q["ready"] is False
    assert len(q["options"]) == 3
    assert q["options"][0]["label"] == "Spooky Historian"
    assert q["options"][1]["label"] == "Coziest Baker"
    assert q["prompt"]

    syn = parse_guided_synthesis(
        "Here is your character! They are super friendly.",
        idea="A friendly deep-sea submarine chef",
        name_hint="",
        qa_history=[{"question": "Vibe?", "answer": "Cozy chaos"}],
        available_speakers=["ryan", "serena"],
        voice_clone_available=False,
        voice_design_available=True,
    )
    for key in (
        "name",
        "tagline",
        "badge",
        "greeting",
        "system_prompt",
        "appearance_summary",
        "voice",
        "voice_design_description",
        "tts_instruct",
        "summary",
    ):
        assert isinstance(syn[key], str) and syn[key].strip(), f"Missing {key}"
    assert syn["badge"] != "CUSTOM · LIVE"
    assert syn["voice"] in ("ryan", "serena")
    assert len(syn["starter_hooks"]) == 3
    assert "guided" in syn["tags"]


def test_guided_creator_works_end_to_end_in_mock_mode_and_enforces_builtin_rbac(
    tmp_path: Path,
) -> None:
    # Non-admin member in trusted_proxy mode cannot target a built-in character
    trusted_cfg = AppConfig(
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="sec",
            admin_group="admins",
        )
    ).with_mock_mode()
    trusted_cfg.orchestrator.auto_tune_runtime = False
    trusted_app = create_orchestrator_app(
        trusted_cfg, in_process_renderer=True, data_dir=tmp_path / "trusted_data"
    )
    with TestClient(trusted_app) as trusted_client:
        r_denied = trusted_client.post(
            "/api/workshop/guided/start",
            headers={
                "X-Proxy-Secret": "sec",
                "Remote-User": "kid",
                "Remote-Name": "Kid",
                "Remote-Groups": "family",
            },
            json={"idea": "Rebuild Dirk", "target_character_id": "dirk"},
        )
        assert r_denied.status_code == 403

    cfg = AppConfig().with_mock_mode()
    cfg.orchestrator.auto_tune_runtime = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "mock_data")
    with TestClient(app) as client:
        # Full mock flow: start -> answer Q1 -> answer Q2 (ready) -> synthesize
        r1 = client.post("/api/workshop/guided/start", json={"idea": "Starship navigator"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["done"] is False
        assert len(d1["question"]["options"]) == 3
        sid = d1["session_id"]

        r2 = client.post(
            f"/api/workshop/guided/{sid}/answer",
            json={"answer": "Co-Conspirator", "option_index": 1},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["done"] is False
        assert d2["step"] == 2

        r3 = client.post(
            f"/api/workshop/guided/{sid}/answer",
            json={"answer": "Crisp & Playful", "option_index": 1},
        )
        assert r3.status_code == 200
        assert r3.json()["done"] is True

        r4 = client.post("/api/workshop/guided/synthesize", json={"session_id": sid})
        assert r4.status_code == 200
        draft = r4.json()["draft"]
        assert draft["name"] == "Captain Ember"
        assert draft["badge"] == "NAVIGATOR · LIVE"
        assert draft["voice"] in ("ryan", "default")
        assert draft["voice_fx_preset"] == "none"
        assert draft["tts_prosody"] == {"warm": 0.3, "energetic": 0.3}
        assert draft["llm_temperature"] == pytest.approx(0.95)
        assert draft["dynamic_emotion_instruct"] is True
        assert len(draft["starter_hooks"]) == 3

        # Persist created character and verify WS set_config immediately applies all Live Illusion Controls
        # and switching back to `dirk` resets prosody/temperature cleanly.
        r_create = client.post(
            "/api/characters",
            json={
                "name": draft["name"],
                "tagline": draft["tagline"],
                "badge": draft["badge"],
                "greeting": draft["greeting"],
                "system_prompt": draft["system_prompt"],
                "appearance_summary": draft["appearance_summary"],
                "show_own_portrait": draft["show_own_portrait"],
                "dumb_mode": draft["dumb_mode"],
                "voice_mode": "custom_voice",
                "voice_id": draft["voice"],
                "tts_instruct": draft["tts_instruct"],
                "voice_design_description": draft["voice_design_description"],
                "speech_speed": draft["speech_speed"],
                "speech_pitch_semitones": draft["speech_pitch_semitones"],
                "voice_fx_preset": draft["voice_fx_preset"],
                "tts_prosody": draft["tts_prosody"],
                "llm_temperature": draft["llm_temperature"],
                "dynamic_emotion_instruct": draft["dynamic_emotion_instruct"],
                "tags": draft["tags"],
                "starter_hooks": draft["starter_hooks"],
                "guided_session_id": sid,
            },
        )
        assert r_create.status_code == 200
        created = r_create.json()
        av = created["active_version"]
        assert av["tts_prosody"] == {"warm": 0.3, "energetic": 0.3}
        assert av["llm_temperature"] == pytest.approx(0.95)
        assert av["dynamic_emotion_instruct"] is True

        sess_row = app.state.services.repo.get_guided_session(sid)
        assert sess_row is not None
        assert sess_row["model_id"] == "mock-mlx-qwen3-vl-8b"
        assert sess_row["target_character_id"] == created["id"]

        def _recv_until(ws, target_type: str) -> dict[str, Any]:
            for _ in range(40):
                msg = ws.receive_json()
                if msg.get("type") == target_type:
                    return msg
            raise AssertionError(f"Did not receive {target_type!r}")

        with client.websocket_connect("/ws/session") as ws:
            ready = _recv_until(ws, "session_ready")
            assert ready["persona"]["id"] == "dirk"
            assert ready["tts_prosody"] == {}

            ws.send_json({"type": "set_config", "character_id": created["id"]})
            upd = _recv_until(ws, "config_updated")
            assert upd["persona"]["id"] == created["id"]
            assert upd["persona"]["name"] == "Captain Ember"
            assert upd["tts_instruct"] == draft["tts_instruct"]
            assert upd["tts_prosody"] == {"warm": 0.3, "energetic": 0.3}
            assert upd["temperature"] == pytest.approx(0.95)
            assert upd["dynamic_emotion_instruct"] is True

            # Switching back to dirk must clear the guided character's prosody/temperature
            ws.send_json({"type": "set_config", "character_id": "dirk"})
            upd_dirk = _recv_until(ws, "config_updated")
            assert upd_dirk["persona"]["id"] == "dirk"
            assert upd_dirk["tts_prosody"] == {}
            assert upd_dirk["temperature"] is None


def test_guided_synthesis_infers_prosody_when_omitted_on_advertised_axes() -> None:
    # When both <tts_instruct> and <tts_prosody> are omitted on a built-in speaker, infer prosody.
    syn = parse_guided_synthesis(
        "<name>Sheldon</name><system_prompt>You are Sheldon, a nervous green turtle in a bear suit.</system_prompt>",
        idea="A nervous jittery playful turtle pretending to be a bear",
        available_speakers=["ryan", "aiden"],
        prosody_axes=["warm", "energetic", "urgent", "amused", "whisper", "tender", "sigh", "stern"],
        prosody_bounds=(-2.0, 2.0, 8),
    )
    assert syn["tts_prosody"]
    assert set(syn["tts_prosody"]).issubset({"warm", "energetic", "urgent", "amused", "whisper", "tender", "sigh", "stern"})
    assert 0.3 <= syn["llm_temperature"] <= 1.3
    assert isinstance(syn["dynamic_emotion_instruct"], bool)

    # Option A: providing <tts_instruct> without <tts_prosody> must not auto-infer stacked prosody.
    syn_with_instruct = parse_guided_synthesis(
        "<name>Sheldon</name><system_prompt>You are Sheldon, a nervous green turtle in a bear suit.</system_prompt>"
        "<tts_instruct>Eager, jittery, and playful.</tts_instruct>",
        idea="A nervous turtle pretending to be a bear",
        available_speakers=["ryan", "aiden"],
        prosody_axes=["warm", "energetic", "urgent", "amused", "whisper", "tender", "sigh", "stern"],
        prosody_bounds=(-2.0, 2.0, 8),
    )
    assert syn_with_instruct["tts_prosody"] == {}
    assert syn_with_instruct["tts_instruct"] == "Eager, jittery, and playful."


def test_guided_derive_badge_skips_synthetic_guided_tag() -> None:
    from talking_head.orchestrator.guided_creator import _derive_badge

    assert _derive_badge("Captain Ember", "sky pirate", ["guided", "pirate"]) == "PIRATE · LIVE"
    assert _derive_badge("Captain Ember", "", ["guided"]) == "CAPTAIN · LIVE"


def test_guided_synthesis_neutralizes_delivery_overrides_for_cloned_voices() -> None:
    raw = (
        "<name>Captain Clueless</name>"
        "<system_prompt>You are Captain Clueless, an overconfident guide.</system_prompt>"
        "<voice_source>clone</voice_source>"
        "<voice>eric</voice>"
        "<voice_design_description>Playful mid-range male voice.</voice_design_description>"
        "<tts_instruct>Deliver lines with rapid theatrical energy.</tts_instruct>"
        "<speech_speed>1.15</speech_speed>"
        "<speech_pitch_semitones>2.0</speech_pitch_semitones>"
        "<voice_fx_preset>warm</voice_fx_preset>"
        "<tts_prosody>amused=0.5, energetic=0.4</tts_prosody>"
    )
    clone_draft = parse_guided_synthesis(
        raw,
        idea="Confident bumbling guide",
        available_speakers=["eric", "ryan"],
        voice_clone_available=True,
        has_voice_clip=True,
        use_voice_clip=True,
        prosody_axes=["warm", "amused", "energetic"],
    )
    assert clone_draft["voice_source"] == "clone"
    assert clone_draft["speech_speed"] == 1.0
    assert clone_draft["speech_pitch_semitones"] == 0.0
    assert clone_draft["voice_fx_preset"] == "none"
    assert clone_draft["tts_instruct"] == ""
    assert clone_draft["tts_prosody"] == {}
    assert clone_draft["voice_design_description"] == "Playful mid-range male voice."

    builtin_draft = parse_guided_synthesis(
        raw,
        idea="Confident bumbling guide",
        available_speakers=["eric", "ryan"],
        voice_clone_available=True,
        has_voice_clip=False,
        use_voice_clip=False,
        prosody_axes=["warm", "amused", "energetic"],
    )
    assert builtin_draft["voice_source"] == "builtin"
    assert builtin_draft["speech_speed"] == 1.15
    assert builtin_draft["speech_pitch_semitones"] == 2.0
    assert builtin_draft["voice_fx_preset"] == "warm"
    assert builtin_draft["tts_instruct"] == "Deliver lines with rapid theatrical energy."
    assert builtin_draft["tts_prosody"] == {"amused": 0.5, "energetic": 0.4}


def test_guided_rebuild_patch_completes_session_so_cleanup_reclaims_scratch_blobs(
    tmp_path: Path,
) -> None:
    """PATCH /api/characters/{id} with guided_session_id marks the rebuild session completed."""
    from talking_head.db.cleanup import plan_cleanup

    cfg = AppConfig().with_mock_mode()
    data_dir = tmp_path / "guided_rebuild_cleanup"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    with TestClient(app) as client:
        services = app.state.services
        repo = services.repo
        blobs = services.blobs
        db = repo._db

        created = client.post(
            "/api/characters",
            json={"name": "Rebuild Target", "system_prompt": "Initial prompt."},
        )
        assert created.status_code == 200, created.text
        char = created.json()

        scratch_sha = blobs.put_bytes(b"unused-rebuild-preview", kind="portrait", mime_type="image/png", ext="png")
        gs = repo.create_guided_session(
            seed_idea="Rebuild Target v2",
            target_character_id=char["id"],
            portrait_sha256=scratch_sha,
        )
        repo.update_guided_session(gs["id"], status="synthesized")

        # Age the session and blob past the cleanup grace window: while still "synthesized",
        # cleanup must NOT prune either one.
        old_iso = "2020-01-01T00:00:00+00:00"
        with db.write_tx() as conn:
            conn.execute("UPDATE guided_sessions SET created_at = ?, updated_at = ?", (old_iso, old_iso))
            conn.execute("UPDATE media_blobs SET created_at = ?", (old_iso,))
        with db.read_conn() as conn:
            before = plan_cleanup(conn, blobs.blobs_dir)
        assert gs["id"] not in before.studio_sessions
        assert scratch_sha not in {b[0] for b in before.blobs}

        # Saving the Guided Rebuild via PATCH marks the guided_session completed.
        patched = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": char["row_version"],
                "system_prompt": "Rebuilt prompt.",
                "guided_session_id": gs["id"],
            },
        )
        assert patched.status_code == 200, patched.text
        updated_gs = repo.get_guided_session(gs["id"])
        assert updated_gs is not None
        assert updated_gs["status"] == "completed"
        assert updated_gs["target_character_id"] == char["id"]

        # Once aged, cleanup now reclaims both the completed session and its unreferenced blob.
        with db.write_tx() as conn:
            conn.execute("UPDATE guided_sessions SET updated_at = ?", (old_iso,))
        with db.read_conn() as conn:
            after = plan_cleanup(conn, blobs.blobs_dir)
        assert gs["id"] in after.studio_sessions
        assert scratch_sha in {b[0] for b in after.blobs}
