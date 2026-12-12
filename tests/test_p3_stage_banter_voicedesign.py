"""Tests for Wave 2 Track P3 (CPU half) + P4/heylook tightenings."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import HeylookMessagesClient, LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient
from talking_head.config import AppConfig, AuthConfig, HeylookConfig, OrchestratorConfig, RendererConfig, STTConfig, TTSConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


class _RecordingAbortLLM:
    """Fake streaming LLM that tracks abort_request calls during [PASS] testing."""

    def __init__(self, deltas: list[str]) -> None:
        self._deltas = deltas
        self.aborted_ids: list[str] = []

    async def stream_turn(self, **kwargs) -> AsyncIterator[LLMStreamEvent]:
        req_id = kwargs.get("request_id") or "req-pass"
        yield LLMStreamEvent(kind="request_id", request_id=req_id)
        for d in self._deltas:
            yield LLMStreamEvent(kind="text", text=d)

    async def abort_request(self, request_id: str) -> None:
        self.aborted_ids.append(request_id)


@pytest.mark.asyncio
async def test_heylook_cold_reload_sets_warm_vision_and_pass_calls_abort(monkeypatch) -> None:
    # 1. Verify stream_turn cold-reload passes warm_vision=True on vision-capable model
    captured_loads: list[tuple[str, bool, bool]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen4-VL-Test",
                            "capabilities": ["chat", "vision"],
                            "limits": {"max_tokens": 4096},
                        }
                    ]
                },
            )
        if request.url.path == "/v1/messages":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='event: message_stop\ndata: {"type":"message_stop"}\n\n',
            )
        return httpx.Response(404)

    cfg = HeylookConfig(
        backend="heylook_messages",
        base_url="http://heylook.test",
        model="Qwen4-VL-Test",
        preload_on_start=True,
    )
    client = HeylookMessagesClient(cfg)
    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )

    async def fake_ensure(model: str | None = None, *, warm: bool = True, warm_vision: bool = False):
        captured_loads.append((str(model), warm, warm_vision))
        return (str(model), True, 12.0)

    monkeypatch.setattr(client, "ensure_model_loaded", fake_ensure)

    async for _ in client.stream_turn(
        system_prompt="hi",
        messages=[{"role": "user", "content": "look"}],
        image_b64="ZmFrZWpwZWc=",
        request_id="th-warm-1",
    ):
        pass
    await client.aclose()
    assert captured_loads == [("Qwen4-VL-Test", True, True)]

    # 2. Verify TurnManager explicitly invokes llm.abort_request on early [PASS] break
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    llm = _RecordingAbortLLM(["[PA", "SS]", " extra trailing commentary"])
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    manager = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=emit,
        vision_enabled=True,
        vision_mode="proactive",
    )
    manager.update_webcam_frame("ZmFrZWpwZWc=")
    await renderer.connect(manager.on_renderer_frame)
    try:
        tid = await manager.start_proactive_vision_turn(reason="scene_change:0.250")
        assert tid is not None
        await manager.wait_active_turn()
        assert llm.aborted_ids == [f"th-{tid}-llm"]
        assert any(e["type"] == "vision_passed" for e in events)
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_http_tts_synthesize_wav_omits_ref_audio_by_default(tmp_path: Path) -> None:
    seen_payloads: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=b"RIFF\x24\x00\x00\x00WAVEfmt ")

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    cfg = TTSConfig(
        backend="heylook_audio",
        base_url="http://heylook.test",
        model="Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
        ref_audio_path=str(ref_wav),
        ref_text="should stay omitted",
    )
    tts = HTTPTTSClient(cfg)
    await tts._client.aclose()
    tts._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        wav = await tts.synthesize_wav(
            "Hello from voice design.",
            voice="default",
            model="Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
            instruct="Warm brisk narrator",
            include_ref_audio=False,
        )
        assert wav.startswith(b"RIFF")
        assert len(seen_payloads) == 1
        body = seen_payloads[0]
        assert body["response_format"] == "wav"
        assert body["stream"] is False
        assert body["voice"] == "default"
        assert body["instruct"] == "Warm brisk narrator"
        assert body["language"] == "english"
        assert "ref_audio" not in body
        assert "ref_text" not in body

        await tts.synthesize_wav(
            "Konnichiwa.",
            voice="ono_anna",
            model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            language="japanese",
        )
        assert seen_payloads[1]["language"] == "japanese"

        await tts.synthesize_wav(
            "Auto detect.",
            voice="ryan",
            model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            language="  ",
        )
        assert "language" not in seen_payloads[2]
    finally:
        await tts.aclose()


def test_voice_design_preview_lock_and_rbac(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Storyteller Nova",
                "system_prompt": "Keep answers concise.",
                "greeting": "Gather round for a story!",
            },
        )
        assert created.status_code == 200
        char = created.json()

        # Blank instruct -> 400
        bad = client.post(
            f"/api/characters/{char['id']}/voice-design",
            json={"instruct": "   ", "lock_to_base": False},
        )
        assert bad.status_code == 400

        # Preview WAV only -> audio/wav without mutating character
        preview = client.post(
            f"/api/characters/{char['id']}/voice-design",
            json={"instruct": "Crisp upbeat radio host", "lock_to_base": False},
        )
        assert preview.status_code == 200
        assert preview.headers["content-type"].startswith("audio/wav")
        assert preview.content.startswith(b"RIFF")

        # Lock to Base -> stores audio blob + switches character to cloned_voice
        locked = client.post(
            f"/api/characters/{char['id']}/voice-design",
            json={
                "instruct": "Crisp upbeat radio host",
                "sample_text": "Gather round for a story!",
                "lock_to_base": True,
                "row_version": char["row_version"],
            },
        )
        assert locked.status_code == 200
        body = locked.json()
        assert body["wav_url"].startswith("/api/blobs/")
        v = body["active_version"]
        assert v["voice_mode"] == "cloned_voice"
        assert v["voice_ref_sha256"]
        assert v["voice_id"].startswith(f"{char['slug']}_vd_")
        assert client.get(body["wav_url"]).status_code == 200

    # Non-admin member cannot lock VoiceDesign onto built-in character
    rbac_cfg = AppConfig(
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="secret-p3",
            admin_group="admins",
        )
    ).with_mock_mode()
    app_rbac = create_orchestrator_app(
        rbac_cfg, in_process_renderer=True, data_dir=tmp_path / "rbac"
    )
    with TestClient(app_rbac) as c_rbac:
        denied = c_rbac.post(
            "/api/characters/teacher/voice-design",
            headers={"X-Proxy-Secret": "secret-p3", "Remote-User": "kid", "Remote-Groups": "family"},
            json={"instruct": "Pirate accent", "lock_to_base": True, "row_version": 1},
        )
        assert denied.status_code == 403


def test_ws_banter_soundboard_and_fts5_telemetry(tmp_path: Path) -> None:
    from talking_head.config import StorageConfig

    data_dir = tmp_path / "data"
    app = create_orchestrator_app(
        AppConfig(storage=StorageConfig(save_conversations=True)).with_mock_mode(),
        in_process_renderer=True,
        data_dir=data_dir,
    )
    with TestClient(app) as client:
        chars = client.get("/api/characters").json()["characters"]
        assert len(chars) >= 2

        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            host_slug = ready["persona"]["id"]
            partner = next(c for c in chars if c["slug"] != host_slug)

            # Soundboard event broadcast
            ws.send_json({"type": "soundboard_sfx", "sfx": "rimshot", "react": False})
            ev = ws.receive_json()
            while ev["type"] != "soundboard_played":
                ev = ws.receive_json()
            assert ev["sfx"] == "rimshot"

            # 2-round banter between Host A and Partner B
            ws.send_json(
                {
                    "type": "banter_turn",
                    "partner_character_id": partner["id"],
                    "topic": "space pancakes",
                    "rounds": 2,
                }
            )
            seen_events: list[dict[str, Any]] = []
            while True:
                msg = ws.receive_json()
                seen_events.append(msg)
                if msg["type"] == "banter_complete":
                    break

            speakers = [e for e in seen_events if e["type"] == "banter_speaker"]
            assert [s["role"] for s in speakers] == ["partner", "host"]
            turn_starts = [e for e in seen_events if e["type"] == "turn_start"]
            assert len(turn_starts) == 2
            assert all(t["trigger_kind"] == "banter" for t in turn_starts)
            assert seen_events[-1]["restored_persona"] == host_slug

        # Verify SQLite turns persisted with trigger_kind='banter' and FTS5 telemetry filters
        with sqlite3.connect(str(data_dir / "talking_head.db")) as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM turns WHERE trigger_kind = 'banter'"
            ).fetchone()[0]
        assert cnt == 2

        tel_banter = client.get("/api/telemetry/turns?trigger_kind=banter&q=pan").json()
        assert tel_banter["summary"]["banter_count"] >= 2
        assert tel_banter["summary"]["count"] >= 2
        assert all(r["trigger_kind"] == "banter" for r in tel_banter["turns"])

        # Punctuation / FTS5 operators in q must not raise SQLite syntax errors
        tel_weird = client.get("/api/telemetry/turns", params={"q": '":*(OR)---!'}).json()
        assert "turns" in tel_weird and "summary" in tel_weird


def test_voice_design_lazily_discovers_models_when_meta_cache_empty(tmp_path: Path) -> None:
    import json

    requests_log: list[tuple[str, str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            requests_log.append(("GET", "/v1/models", None))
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
                            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                            "capabilities": ["audio", "tts"],
                            "engine": {
                                "audio": {
                                    "tts_model_type": "custom_voice",
                                    "supports_streaming_pcm": True,
                                    "supports_instruct": True,
                                    "sample_rate": 24000,
                                    "voices": ["ryan"],
                                }
                            },
                        },
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
                            "capabilities": ["audio", "tts"],
                            "engine": {
                                "audio": {
                                    "tts_model_type": "voice_design",
                                    "supports_streaming_pcm": True,
                                    "supports_instruct": True,
                                    "sample_rate": 24000,
                                    "voices": [],
                                }
                            },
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
                                    "voices": [],
                                }
                            },
                        },
                    ]
                },
            )
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content.decode("utf-8"))
            requests_log.append(("POST", "/v1/audio/speech", body["model"]))
            return httpx.Response(200, content=b"RIFF\x24\x00\x00\x00WAVEfmt ")
        if request.url.path == "/v1/audio/voices":
            requests_log.append(("POST", "/v1/audio/voices", request.content[:200]))
            assert b"Qwen3-TTS-12Hz-1.7B-Base-bf16" in request.content
            return httpx.Response(200, json={"status": "ok"})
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
            model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        ),
        renderer=RendererConfig(backend="mock"),
    )
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    models_ep = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/models")
    hl_client = next(
        cell.cell_contents
        for cell in (models_ep.__closure__ or ())
        if isinstance(cell.cell_contents, HeylookMessagesClient)
    )
    vd_ep = next(
        r.endpoint
        for r in app.routes
        if getattr(r, "path", None) == "/api/characters/{character_id}/voice-design"
    )
    clients_dict = next(
        cell.cell_contents
        for cell in (vd_ep.__closure__ or ())
        if isinstance(cell.cell_contents, dict) and "tts" in cell.cell_contents
    )
    tts_client = clients_dict["tts"]
    assert isinstance(tts_client, HTTPTTSClient)

    hl_client._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )
    tts_client._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )
    assert hl_client._model_meta == {}

    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={"name": "Lazy Cache Check", "system_prompt": "Short replies."},
        ).json()
        resp = client.post(
            f"/api/characters/{created['id']}/voice-design",
            json={
                "instruct": "Warm crisp narrator",
                "sample_text": "Testing lazy discovery.",
                "lock_to_base": True,
                "row_version": created["row_version"],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["design_model"] == "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"
        assert body["registered_model"] == "Qwen3-TTS-12Hz-1.7B-Base-bf16"
        assert any(r[:2] == ("GET", "/v1/models") for r in requests_log)
        assert ("POST", "/v1/audio/speech", "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16") in requests_log


def test_short_voice_design_padding_initial_session_sync_and_banter_cancel(tmp_path: Path) -> None:
    import base64

    import cv2
    import numpy as np

    data_dir = tmp_path / "data"
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=data_dir,
    )
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    portrait_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Brief Host",
                "greeting": "Hey!",
                "system_prompt": "Short replies.",
                "portrait_b64": portrait_b64,
            },
        ).json()
        locked = client.post(
            f"/api/characters/{created['id']}/voice-design",
            json={
                "instruct": "Warm radio narrator",
                "sample_text": "Hey!",
                "lock_to_base": True,
                "row_version": created["row_version"],
                "voice_name": "brief_custom_v",
            },
        )
        assert locked.status_code == 200
        v = locked.json()["active_version"]
        assert len(v["voice_ref_text"]) >= 48
        assert v["voice_id"] == "brief_custom_v"

    # Re-open app with default_persona = custom slug; verify initial session syncs cloned voice
    cfg2 = AppConfig().with_mock_mode()
    cfg2.orchestrator.default_persona = created["slug"]
    app2 = create_orchestrator_app(cfg2, in_process_renderer=True, data_dir=data_dir)
    with TestClient(app2) as client2:
        with client2.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["persona"]["id"] == created["slug"]
            assert ready["tts_voice"] == "brief_custom_v"

            # Trigger banter then switch character mid-banter; final config must remain 'teacher'
            ws.send_json(
                {
                    "type": "banter_turn",
                    "partner_character_id": "teacher",
                    "topic": "rainbows",
                    "rounds": 2,
                }
            )
            ev = ws.receive_json()
            while ev["type"] != "banter_speaker":
                ev = ws.receive_json()

            ws.send_json({"type": "set_config", "character_id": "teacher"})
            config_events: list[str] = []
            saw_complete = False
            while True:
                msg = ws.receive_json()
                if msg["type"] == "banter_complete":
                    saw_complete = True
                elif msg["type"] == "config_updated":
                    config_events.append(msg["persona"]["id"])
                    if msg["persona"]["id"] == "teacher" and saw_complete:
                        break
            assert config_events[-1] == "teacher"


def test_voice_design_preview_expands_short_greeting_and_locks_preview_wav(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )
    vd_ep = next(
        r.endpoint
        for r in app.routes
        if getattr(r, "path", None) == "/api/characters/{character_id}/voice-design"
    )
    clients = next(
        cell.cell_contents
        for cell in (vd_ep.__closure__ or ())
        if isinstance(cell.cell_contents, dict) and "tts" in cell.cell_contents
    )
    seen_texts: list[str] = []
    orig_synth = clients["tts"].synthesize_wav

    async def _recording_synth(text: str, **kwargs: Any) -> bytes:
        seen_texts.append(text)
        return await orig_synth(text, **kwargs)

    clients["tts"].synthesize_wav = _recording_synth

    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Captain Quill",
                "greeting": "Ahoy!",
                "system_prompt": "Warm pirate navigator.",
            },
        ).json()

        # Short greeting + expand_short_sample=True expands during preview
        preview = client.post(
            f"/api/characters/{created['id']}/voice-design",
            json={
                "instruct": "Warm gravelly pirate storyteller",
                "sample_text": "Ahoy!",
                "expand_short_sample": True,
                "lock_to_base": False,
            },
        )
        assert preview.status_code == 200
        sample_id = preview.headers.get("X-Voice-Sample-Id", "")
        assert sample_id
        assert len(seen_texts) == 1
        assert len(seen_texts[0]) >= 120
        assert seen_texts[0].startswith("Ahoy!")

        # Saving with sample_id locks that exact preview WAV and expanded transcript without re-synthesizing
        locked = client.post(
            f"/api/characters/{created['id']}/voice-design",
            json={
                "instruct": "Warm gravelly pirate storyteller",
                "sample_text": "Ahoy!",
                "expand_short_sample": True,
                "lock_to_base": True,
                "row_version": created["row_version"],
                "sample_id": sample_id,
            },
        )
        assert locked.status_code == 200
        assert len(seen_texts) == 1
        body = locked.json()
        assert body["kept_previewed_sample"] is True
        v = body["active_version"]
        assert v["voice_ref_text"] == seen_texts[0]
        assert client.get(f"/api/blobs/{v['voice_ref_sha256']}").content == preview.content
