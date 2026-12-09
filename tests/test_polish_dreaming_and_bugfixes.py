"""Tests for Memory Dreaming, profile isolation polish, and audited bug fixes."""

from __future__ import annotations

import asyncio
import base64
from collections import Counter
import json
import sqlite3
from pathlib import Path
from typing import Any, AsyncIterator

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    LLMStreamEvent,
    select_best_stt_model,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient
from talking_head.config import (
    AppConfig,
    AuthConfig,
    HeylookConfig,
    OrchestratorConfig,
    RendererConfig,
    StorageConfig,
    STTConfig,
    TTSConfig,
    VADConfig,
)
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.dreamer import parse_dream_memories
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vad import TurnEndpointDetector, calibrate_noise_floor
from talking_head.renderer.flashhead_backend import FlashHeadLiteBackend
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.renderer.server import create_renderer_app


def _find_closure_obj(app: Any, path: str, predicate: Any) -> Any:
    ep = next(r.endpoint for r in app.routes if getattr(r, "path", None) == path)
    for cell in ep.__closure__ or ():
        if predicate(cell.cell_contents):
            return cell.cell_contents
    raise AssertionError(f"Could not find closure dependency on {path}")


def test_parse_dream_memories_variants_dedup_and_bounds() -> None:
    assert parse_dream_memories("<none/>") == []
    assert parse_dream_memories("  <NONE /> ") == []

    raw = "\n".join(
        [
            '<memory category="preference">Loves chamomile tea in the evening.</memory>',
            '<memory category="PREFERENCE">Loves chamomile tea in the evening.</memory>',
            '<memory category="unknown_tag">Plays cello every Sunday morning</memory>',
            '<memory category="event">a</memory>',
            f'<memory category="fact">{"x" * 250}</memory>',
            '<memory category="inside_joke">Calls the cat Captain Whiskers</memory>',
        ]
    )
    parsed = parse_dream_memories(raw)
    assert parsed == [
        ("preference", "Loves chamomile tea in the evening."),
        ("fact", "Plays cello every Sunday morning"),
        ("inside_joke", "Calls the cat Captain Whiskers"),
    ]

    bullets = parse_dream_memories(
        "- [relationship] Has a younger sister named Maya\n- [event] Starting marathon training"
    )
    assert bullets == [
        ("relationship", "Has a younger sister named Maya"),
        ("event", "Starting marathon training"),
    ]


def test_dream_endpoint_watermark_busy_deferred_and_trusted_proxy_isolation(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="dream-sec",
            admin_group="admins",
        ),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=data_dir)
    llm_obj = _find_closure_obj(
        app, "/api/models", lambda x: hasattr(x, "stream_turn") and hasattr(x, "list_models")
    )
    repo_obj = _find_closure_obj(app, "/api/characters", lambda x: isinstance(x, Repository))

    mode = {"behavior": "extract"}
    calls: list[dict[str, Any]] = []

    async def scripted_stream_turn(**kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        calls.append(kwargs)
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id") or "dream-r")
        if mode["behavior"] == "503":
            raise RuntimeError("heylook /v1/messages busy (503 model_overloaded): gate full")
        if mode["behavior"] == "extract":
            yield LLMStreamEvent(
                kind="text",
                text=(
                    '<memory category="preference">Prefers pour-over Ethiopian coffee</memory>\n'
                    '<memory category="fact">Works on robotics in Austin</memory>'
                ),
            )
        else:
            yield LLMStreamEvent(kind="text", text="Okay, got it!")
        yield LLMStreamEvent(kind="done")

    llm_obj.stream_turn = scripted_stream_turn

    alice_hdrs = {
        "X-Proxy-Secret": "dream-sec",
        "Remote-User": "alice",
        "Remote-Groups": "family",
    }
    bob_hdrs = {
        "X-Proxy-Secret": "dream-sec",
        "Remote-User": "bob",
        "Remote-Groups": "family",
    }

    with TestClient(app) as client:
        # Run two text turns as alice so completed turns exist under alice's profile
        mode["behavior"] = "chat"
        with client.websocket_connect("/ws/session", headers=alice_hdrs) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            ws.send_json({"type": "set_config", "character_id": "teacher"})
            while True:
                if ws.receive_json()["type"] == "config_updated":
                    break
            ws.send_json({"type": "text_turn", "text": "I love pour-over Ethiopian coffee and I do robotics in Austin."})
            while True:
                if ws.receive_json()["type"] == "turn_complete":
                    break

        # Simulate transient 503 busy gate -> dream fails without advancing watermark cursor
        mode["behavior"] = "503"
        deferred = client.post(
            "/api/characters/teacher/dream", headers=alice_hdrs, json={"profile_id": "alice"}
        )
        assert deferred.status_code == 200
        def_body = deferred.json()
        assert def_body["deferred"] is True
        assert def_body["added"] == []
        assert def_body["job"]["status"] == "failed"
        assert repo_obj.get_last_dream_cursor("teacher", alice_hdrs["Remote-User"]) is None

        # Pre-seed an existing memory with different punctuation to check case/punct dedup
        client.post(
            "/api/characters/teacher/memories",
            headers=alice_hdrs,
            json={"fact_text": "Prefers pour over Ethiopian coffee!", "category": "preference"},
        )

        # Now dream succeeds on retry, extracts ONLY the non-duplicate memory, and advances cursor
        mode["behavior"] = "extract"
        ok = client.post("/api/characters/teacher/dream", headers=alice_hdrs, json={})
        assert ok.status_code == 200
        ok_body = ok.json()
        assert len(ok_body["added"]) == 1
        assert ok_body["added"][0]["fact_text"] == "Works on robotics in Austin"
        assert ok_body["skipped_duplicates"] == 1
        assert ok_body["job"]["status"] == "succeeded"
        assert ok_body["job"]["cursor_turn_id"]
        assert calls[-1]["thinking_enabled"] is False
        assert calls[-1]["reasoning_effort"] is None

        # Running dream again without new turns skips cleanly
        again = client.post("/api/characters/teacher/dream", headers=alice_hdrs, json={})
        assert again.status_code == 200
        assert again.json()["skipped"] is True
        assert again.json()["reason"] == "no_new_turns"

        # Profile isolation: bob cannot see alice's dream jobs or memories or memory_count
        bob_jobs = client.get("/api/characters/teacher/dream-jobs", headers=bob_hdrs).json()
        assert bob_jobs["jobs"] == []
        bob_char = client.get("/api/characters/teacher", headers=bob_hdrs).json()
        assert bob_char["memory_count"] == 0
        alice_char = client.get("/api/characters/teacher", headers=alice_hdrs).json()
        assert alice_char["memory_count"] == 2

        # Busy session check -> 409 Conflict
        active_sessions = _find_closure_obj(
            app, "/api/webrtc/offer", lambda x: isinstance(x, dict) and all(isinstance(k, str) for k in x.keys())
        )

        class _FakeBusyMgr:
            is_busy = True

        active_sessions["busy-sess"] = {"manager": _FakeBusyMgr()}
        try:
            busy_resp = client.post(
                "/api/characters/teacher/dream", headers=alice_hdrs, json={}
            )
            assert busy_resp.status_code == 409
        finally:
            active_sessions.pop("busy-sess", None)


def test_audition_strips_instruct_for_base_model_and_ignores_global_tts_instruct(
    tmp_path: Path,
) -> None:
    seen_speech_bodies: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Chat-Model",
                            "capabilities": ["chat"],
                            "limits": {"max_tokens": 4096},
                        },
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                            "capabilities": ["audio", "tts"],
                            "engine": {
                                "audio": {
                                    "tts_model_type": "base",
                                    "supports_streaming_pcm": True,
                                    "supports_instruct": False,
                                    "supports_ref_audio": True,
                                    "sample_rate": 24000,
                                    "voices": ["locked_host"],
                                }
                            },
                        },
                    ]
                },
            )
        if request.url.path == "/v1/audio/speech":
            seen_speech_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                headers={"x-audio-sample-rate": "24000"},
                content=b"\x01\x00" * 4000,
            )
        return httpx.Response(404)

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_tune_runtime=False),
        heylook=HeylookConfig(
            backend="heylook_messages",
            base_url="http://heylook.test",
            model="Chat-Model",
            preload_on_start=False,
        ),
        stt=STTConfig(backend="mock"),
        tts=TTSConfig(
            backend="heylook_audio",
            base_url="http://heylook.test",
            model="Qwen3-TTS-12Hz-1.7B-Base-bf16",
            instruct="Global fallback instruct that must NOT leak",
        ),
        renderer=RendererConfig(backend="mock"),
    )
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    hl = _find_closure_obj(app, "/api/models", lambda x: isinstance(x, HeylookMessagesClient))
    clients = _find_closure_obj(
        app,
        "/api/characters/{character_id}/audition",
        lambda x: isinstance(x, dict) and "tts" in x,
    )
    tts_client = clients["tts"]
    assert isinstance(tts_client, HTTPTTSClient)
    hl._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )
    tts_client._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )

    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Locked Speaker",
                "system_prompt": "Short replies.",
                "voice_mode": "cloned_voice",
                "voice_id": "locked_host",
                "tts_instruct": "Warm cheerful voice",
            },
        ).json()
        resp = client.post(
            f"/api/characters/{created['id']}/audition",
            json={"text": "Testing audition on Base model."},
        )
        assert resp.status_code == 200
        assert len(seen_speech_bodies) == 1
        assert "instruct" not in seen_speech_bodies[0]


@pytest.mark.asyncio
async def test_http_tts_abort_active_scopes_by_prefix() -> None:
    deleted_paths: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            deleted_paths.append(request.url.path)
            return httpx.Response(200, json={"cancelled": True})
        return httpx.Response(404)

    tts = HTTPTTSClient(TTSConfig(backend="heylook_audio", base_url="http://heylook.test"))
    await tts._client.aclose()
    tts._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )
    tts._inflight_request_ids.update(
        {"th-turnA-tts-c0", "th-turnA-tts-c1", "th-turnB-tts-c0"}
    )
    try:
        cancelled = await tts.abort_active(prefix="th-turnA-tts-")
        assert set(cancelled) == {"th-turnA-tts-c0", "th-turnA-tts-c1"}
        assert "/v1/requests/th-turnB-tts-c0" not in deleted_paths
    finally:
        await tts.aclose()


def test_repository_fts5_scoping_and_bundle_export_profile(tmp_path: Path) -> None:
    db = Database(tmp_path / "repo.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()
    alice = repo.create_profile(display_name="Alice")
    bob = repo.create_profile(display_name="Bob")

    repo.add_memory("teacher", fact_text="Likes astronomy documentaries", profile_id=alice["id"])
    repo.add_memory("teacher", fact_text="Likes jazz piano", profile_id=bob["id"])

    assert repo.get_character("teacher", profile_id=alice["id"])["memory_count"] == 1  # type: ignore[index]
    assert repo.get_character("teacher", profile_id=bob["id"])["memory_count"] == 1  # type: ignore[index]

    assert len(repo.search_memories("astro", profile_id=alice["id"])) == 1
    assert repo.search_memories("astro", profile_id=bob["id"]) == []
    # Punctuation-only queries must not trigger FTS5 syntax errors
    assert repo.search_memories('":*(OR)---!') == []
    assert repo.search_turns('":*(OR)---!') == []

    export_dir = repo.export_character_bundle("teacher", tmp_path / "exp", profile_id=alice["id"])
    mem_md = (export_dir / "memory.md").read_text(encoding="utf-8")
    assert "astronomy" in mem_md
    assert "jazz" not in mem_md
    db.close()


@pytest.mark.asyncio
async def test_flashhead_configure_restores_default_pose_without_polluting_map() -> None:
    backend = FlashHeadLiteBackend(RendererConfig(backend="flashhead_lite"))

    class _DummyPipeline:
        def __init__(self) -> None:
            self.ref_img_latent_dict = {"default_pose": "lat0", "custom_pose": "lat1"}
            self.active = "default_pose"

        def reset_person_name(self, name: str) -> None:
            self.active = name

    pipe = _DummyPipeline()
    backend._pipeline = pipe
    backend._base_initialized = True
    backend._default_pose_key = "default_pose"
    backend._pose_bank_order = ["default_pose", "custom_pose"]
    backend._persona_pose_keys = {"custom_char": "custom_pose"}

    await backend.configure(persona_id="custom_char", portrait_b64=None)
    assert pipe.active == "custom_pose"

    # Switching back to built-in persona without portrait restores default_pose
    await backend.configure(persona_id="teacher", portrait_b64=None)
    assert pipe.active == "default_pose"
    assert "teacher" not in backend._persona_pose_keys


@pytest.mark.asyncio
async def test_turn_manager_forces_no_thinking_on_proactive_turns() -> None:
    seen_calls: list[dict[str, Any]] = []

    class _CapLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            seen_calls.append(kwargs)
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id") or "p1")
            yield LLMStreamEvent(kind="text", text="[PASS]")

        async def abort_request(self, request_id: str) -> bool:
            return True

    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    mgr = TurnManager(
        llm=_CapLLM(),
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=emit,
        thinking_enabled=True,
        reasoning_effort="high",
        vision_enabled=True,
        vision_mode="proactive",
    )
    mgr.update_webcam_frame("ZmFrZQ==")
    await renderer.connect(mgr.on_renderer_frame)
    try:
        tid = await mgr.start_proactive_vision_turn(reason="scene_change:0.200")
        assert tid is not None
        await mgr.wait_active_turn()
        assert len(seen_calls) == 1
        assert seen_calls[0]["thinking_enabled"] is False
        assert seen_calls[0]["reasoning_effort"] is None
    finally:
        await renderer.aclose()


def test_select_best_stt_model_prefers_parakeet_over_nemotron() -> None:
    infos = [
        HeylookModelInfo(id="nemotron-3.5-asr-streaming-0.6b-bf16", capabilities={"audio", "stt"}),
        HeylookModelInfo(id="parakeet-tdt-0.6b-v3", capabilities={"audio", "stt"}),
    ]
    best = select_best_stt_model(infos, resident=["nemotron-3.5-asr-streaming-0.6b-bf16"])
    assert best is not None
    assert best.id == "parakeet-tdt-0.6b-v3"


def test_vad_ignores_odd_byte_boundary_chunk() -> None:
    det = TurnEndpointDetector(VADConfig(backend="energy"))
    assert det.push_pcm16(b"\x01") == []
    evs = det.push_pcm16(b"\x00\x01\x02")
    assert len(evs) == 1
    assert evs[0].kind == "rms"


def test_renderer_ws_serializes_configure_with_audio_chunks() -> None:
    app = create_renderer_app(RendererConfig(backend="mock", target_fps=15))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws:
            _idle0 = json.loads(ws.receive_text())
            pcm = (np.ones(2400, dtype="<i2") * 3000).tobytes()
            b64 = base64.b64encode(pcm).decode("ascii")
            ws.send_text(
                json.dumps(
                    {
                        "type": "audio_chunk",
                        "turn_id": "t_before",
                        "chunk_index": 0,
                        "sample_rate": 24000,
                        "pcm16_b64": b64,
                        "is_final": True,
                    }
                )
            )
            ws.send_text(
                json.dumps({"type": "configure", "persona_id": "teacher", "show_inpaint_box": True})
            )
            ws.send_text(
                json.dumps(
                    {
                        "type": "audio_chunk",
                        "turn_id": "t_after",
                        "chunk_index": 0,
                        "sample_rate": 24000,
                        "pcm16_b64": b64,
                        "is_final": True,
                    }
                )
            )
            seen_before = []
            seen_after = []
            saw_inpaint_idle = False
            while len(seen_after) == 0 or not seen_after[-1]["is_turn_final"]:
                msg = json.loads(ws.receive_text())
                if msg["type"] != "frame":
                    continue
                if msg["is_idle"] and msg.get("inpaint_bbox") is not None:
                    saw_inpaint_idle = True
                elif msg["turn_id"] == "t_before":
                    seen_before.append(msg)
                elif msg["turn_id"] == "t_after":
                    seen_after.append(msg)

            assert seen_before and seen_before[-1]["is_turn_final"] is True
            assert saw_inpaint_idle is True
            assert all(f.get("inpaint_bbox") is not None for f in seen_after)


def test_no_duplicate_fastapi_routes(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )
    keys = [
        (getattr(r, "path", None), tuple(sorted(getattr(r, "methods", ()) or ())))
        for r in app.routes
    ]
    dups = {k: v for k, v in Counter(keys).items() if v > 1}
    assert dups == {}


def test_shared_vad_sessions_loaded_once_and_per_session_silero_isolated(
    tmp_path: Path, monkeypatch
) -> None:
    import talking_head.orchestrator.app as app_mod

    load_calls = 0

    class _FakeSileroSession:
        def get_inputs(self) -> list[Any]:
            return []

        def run(self, _out: Any, feed: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            return np.array([[0.1]], dtype=np.float32), feed["state"]

    class _FakeSmartTurn:
        def predict_complete_prob(self, _audio: np.ndarray) -> float:
            return 0.9

    fake_silero_sess = _FakeSileroSession()
    fake_smart_turn = _FakeSmartTurn()

    def fake_load_shared(_cfg: VADConfig) -> tuple[Any, Any]:
        nonlocal load_calls
        load_calls += 1
        return fake_silero_sess, fake_smart_turn

    monkeypatch.setattr(app_mod, "load_shared_vad_sessions", fake_load_shared)

    # Hold the objects, not their id()s: once the first session closes its wrapper can be
    # collected and CPython may hand the same address to the second one.
    created_sileros: list[Any] = []
    created_smart_turns: list[Any] = []
    orig_det = app_mod.TurnEndpointDetector

    def tracking_detector(*args: Any, **kwargs: Any) -> Any:
        det = orig_det(*args, **kwargs)
        created_sileros.append(det._silero)
        created_smart_turns.append(det._smart_turn)
        return det

    monkeypatch.setattr(app_mod, "TurnEndpointDetector", tracking_detector)

    cfg = AppConfig(
        vad=VADConfig(
            backend="silero_smart_turn",
            silero_onnx_path="dummy_silero.onnx",
            smart_turn_onnx_path="dummy_st.onnx",
        )
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws1:
            assert ws1.receive_json()["type"] == "session_ready"
        with client.websocket_connect("/ws/session") as ws2:
            assert ws2.receive_json()["type"] == "session_ready"

    assert load_calls == 1
    assert len(created_sileros) == 2
    assert created_sileros[0] is not created_sileros[1]
    assert created_smart_turns == [fake_smart_turn, fake_smart_turn]


def test_calibrate_noise_floor_computes_silero_barge_in_threshold() -> None:
    quiet_pcm = (np.ones(16000, dtype=np.float32) * 0.003 * 32767.0).astype("<i2").tobytes()
    noisy_pcm = (np.ones(16000, dtype=np.float32) * 0.04 * 32767.0).astype("<i2").tobytes()

    q_cal = calibrate_noise_floor(quiet_pcm, sample_rate=16000)
    n_cal = calibrate_noise_floor(noisy_pcm, sample_rate=16000)

    assert "silero_barge_in_threshold" in q_cal
    assert "silero_barge_in_threshold" in n_cal
    assert n_cal["silero_barge_in_threshold"] > q_cal["silero_barge_in_threshold"]


def test_persona_switch_preserves_configured_default_tts_voice(tmp_path: Path) -> None:
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(default_persona="dirk", auto_dream_on_close=False),
        tts=TTSConfig(backend="mock", voice="ryan"),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Default Voice Tester",
                "system_prompt": "You test the fallback voice.",
                "voice_id": "default",
            },
        )
        assert created.status_code == 200
        created_body = created.json()
        default_char_id = created_body["id"]
        default_char_slug = created_body["slug"]

        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["tts_voice"] == "ryan"

            # Stock teacher now carries her distinct curated voice ("vivian").
            ws.send_json({"type": "set_config", "character_id": "teacher"})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "config_updated":
                    assert msg["persona"]["id"] == "teacher"
                    assert msg["tts_voice"] == "vivian"
                    break

            # Characters whose saved voice is "default" must preserve the configured TTS voice.
            ws.send_json({"type": "set_config", "character_id": default_char_id})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "config_updated":
                    assert msg["persona"]["id"] == default_char_slug
                    assert msg["tts_voice"] == "ryan"
                    break


def test_store_vision_snapshots_persists_webcam_snap_blob(tmp_path: Path) -> None:
    img = np.full((64, 64, 3), 140, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    jpeg_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    for enabled, expected_blob in ((True, True), (False, False)):
        sub_dir = tmp_path / f"snap_{enabled}"
        cfg = AppConfig(
            orchestrator=OrchestratorConfig(auto_dream_on_close=False),
            storage=StorageConfig(data_dir=str(sub_dir), store_vision_snapshots=enabled),
        ).with_mock_mode()
        app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=sub_dir)
        with TestClient(app) as client:
            with client.websocket_connect("/ws/session") as ws:
                assert ws.receive_json()["type"] == "session_ready"
                ws.send_json({"type": "set_config", "vision_enabled": True, "vision_mode": "show_and_tell"})
                ws.send_json({"type": "webcam_frame", "jpeg_b64": jpeg_b64})
                ws.send_json({"type": "text_turn", "text": "What do you see?"})
                while True:
                    if ws.receive_json()["type"] == "turn_complete":
                        break

        with sqlite3.connect(str(sub_dir / "talking_head.db")) as conn:
            trow = conn.execute("SELECT vision_blob_sha256 FROM turns LIMIT 1").fetchone()
            assert trow is not None
            if expected_blob:
                assert trow[0]
                brow = conn.execute(
                    "SELECT kind, mime_type FROM media_blobs WHERE sha256 = ?", (trow[0],)
                ).fetchone()
                assert brow == ("webcam_snap", "image/jpeg")
            else:
                assert trow[0] is None


def test_dream_unparseable_reply_does_not_advance_cursor(tmp_path: Path) -> None:
    from talking_head.clients.heylook import MockHeylookClient
    from talking_head.orchestrator.dreamer import MemoryDreamer
    from talking_head.protocol import TurnMetrics

    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    prof = repo.ensure_default_profile()
    repo.seed_defaults()
    char = repo.get_character("teacher")
    assert char is not None
    repo.create_session(session_id="sess-unparse", profile_id=prof["id"], character_id=char["id"])
    repo.record_turn(
        turn_id="turn-u1",
        session_id="sess-unparse",
        seq_num=1,
        character_version_id=char["active_version_id"],
        trigger_kind="text",
        user_text="My cat is named Miso.",
        assistant_text="Cute name!",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id="turn-u1", started_at_ms=0.0),
    )

    replies = [
        "Sorry, I am thinking about something else cleanly.",
        '<memory category="fact">Caller has a cat named Miso.</memory>',
    ]

    class _SeqDreamLLM(MockHeylookClient):
        async def stream_turn(self, **kwargs: Any):  # type: ignore[override]
            reply = replies.pop(0)
            yield LLMStreamEvent(kind="text", text=reply)
            yield LLMStreamEvent(kind="done", stop_reason="end_turn")

    dreamer = MemoryDreamer(
        repo=repo,
        llm=_SeqDreamLLM(),
        model_getter=lambda: "mock",
        is_busy_fn=lambda: False,
    )

    first = asyncio.run(dreamer.dream(char["id"], profile_id=prof["id"]))
    assert first["added"] == []
    assert first["job"]["status"] == "failed"
    assert first["job"]["error_text"] == "unparseable_dream_reply"
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) is None

    second = asyncio.run(dreamer.dream(char["id"], profile_id=prof["id"]))
    assert second["job"]["status"] == "succeeded"
    assert len(second["added"]) == 1
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) == "turn-u1"
    db.close()


def test_dream_unparseable_retries_cap_and_advance_cursor(tmp_path: Path) -> None:
    from talking_head.clients.heylook import LLMStreamEvent, MockHeylookClient
    from talking_head.orchestrator.dreamer import MemoryDreamer
    from talking_head.protocol import TurnMetrics

    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    prof = repo.ensure_default_profile()
    repo.seed_defaults()
    char = repo.get_character("teacher")
    assert char is not None
    repo.create_session(session_id="sess-cap", profile_id=prof["id"], character_id=char["id"])
    repo.record_turn(
        turn_id="turn-c1",
        session_id="sess-cap",
        seq_num=1,
        character_version_id=char["active_version_id"],
        trigger_kind="text",
        user_text="Turn one",
        assistant_text="Reply one",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id="turn-c1", started_at_ms=0.0),
    )

    # First 3 attempts fail to parse (including an over-long >240-char memory tag)
    too_long = "<memory category=\"fact\">" + ("x" * 260) + "</memory>"
    replies = [
        "No tags here.",
        too_long,
        "Still malformed output.",
        '<memory category="fact">Caller collects fountain pens.</memory>',
    ]

    class _SeqLLM(MockHeylookClient):
        async def stream_turn(self, **kwargs: Any):  # type: ignore[override]
            reply = replies.pop(0)
            yield LLMStreamEvent(kind="text", text=reply)
            yield LLMStreamEvent(kind="done", stop_reason="end_turn")

    dreamer = MemoryDreamer(
        repo=repo,
        llm=_SeqLLM(),
        model_getter=lambda: "mock",
        is_busy_fn=lambda: False,
        max_unparseable_retries=3,
    )

    r1 = asyncio.run(dreamer.dream(char["id"], profile_id=prof["id"]))
    assert r1["job"]["error_text"] == "unparseable_dream_reply"
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) is None

    r2 = asyncio.run(dreamer.dream(char["id"], profile_id=prof["id"]))
    assert r2["job"]["error_text"] == "unparseable_dream_reply"
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) is None

    r3 = asyncio.run(dreamer.dream(char["id"], profile_id=prof["id"]))
    assert r3.get("skipped_unparseable") is True
    assert r3["job"]["error_text"] == "unparseable_dream_reply_skipped"
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) == "turn-c1"

    # Newer turn is now reached cleanly instead of being stuck on turn-c1 forever
    repo.record_turn(
        turn_id="turn-c2",
        session_id="sess-cap",
        seq_num=2,
        character_version_id=char["active_version_id"],
        trigger_kind="text",
        user_text="I collect fountain pens.",
        assistant_text="Nice!",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id="turn-c2", started_at_ms=10.0),
    )
    r4 = asyncio.run(dreamer.dream(char["id"], profile_id=prof["id"]))
    assert r4["job"]["status"] == "succeeded"
    assert len(r4["added"]) == 1
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) == "turn-c2"
    db.close()


def test_dream_rechecks_busy_after_before_dream_sync(tmp_path: Path) -> None:
    from talking_head.clients.heylook import LLMStreamEvent, MockHeylookClient
    from talking_head.orchestrator.dreamer import MemoryDreamer
    from talking_head.protocol import TurnMetrics

    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    prof = repo.ensure_default_profile()
    repo.seed_defaults()
    char = repo.get_character("teacher")
    assert char is not None
    repo.create_session(session_id="sess-busy-sync", profile_id=prof["id"], character_id=char["id"])
    repo.record_turn(
        turn_id="turn-bs1",
        session_id="sess-busy-sync",
        seq_num=1,
        character_version_id=char["active_version_id"],
        trigger_kind="text",
        user_text="Hi",
        assistant_text="Hello!",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id="turn-bs1", started_at_ms=0.0),
    )

    state = {"busy": False, "llm_called": False}

    class _WatchLLM(MockHeylookClient):
        async def stream_turn(self, **kwargs: Any):  # type: ignore[override]
            state["llm_called"] = True
            yield LLMStreamEvent(kind="text", text="<none/>")
            yield LLMStreamEvent(kind="done", stop_reason="end_turn")

    async def _sync_and_start_live_turn() -> None:
        # Simulate a live voice turn starting while system preset sync awaits
        state["busy"] = True

    dreamer = MemoryDreamer(
        repo=repo,
        llm=_WatchLLM(),
        model_getter=lambda: "mock",
        is_busy_fn=lambda: state["busy"],
        before_dream_sync=_sync_and_start_live_turn,
    )

    res = asyncio.run(dreamer.dream(char["id"], profile_id=prof["id"], skip_if_busy=True))
    assert res["skipped"] is True
    assert res["reason"] == "live_turn_active"
    assert state["llm_called"] is False
    assert repo.list_dream_jobs(char["id"], prof["id"]) == []
    db.close()
