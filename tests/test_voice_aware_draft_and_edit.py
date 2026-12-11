from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    LLMStreamEvent,
    MockHeylookClient,
    build_http_async_client,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import HTTPSTTClient, MockSTTClient, STTResult, create_stt_client
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient, TTSAudioChunk, create_tts_client
from talking_head.config import AppConfig, HeylookConfig, STTConfig, TTSConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator import app as app_mod
from talking_head.orchestrator.app import UVICORN_TIMEOUT_KEEP_ALIVE, create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import APP_PRESET_PREFIX
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend


def _sse_reply(text: str) -> bytes:
    frames = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant"}}),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 24}},
        ),
        ("message_stop", {"type": "message_stop", "performance": {"generation_tps": 60.0}}),
    ]
    return b"".join(f"event: {ev}\ndata: {json.dumps(payload)}\n\n".encode("utf-8") for ev, payload in frames)


def _find_repo(app: Any) -> Repository:
    for route in app.routes:
        if getattr(route, "path", None) == "/api/characters":
            for cell in route.endpoint.__closure__ or ():
                if isinstance(cell.cell_contents, Repository):
                    return cell.cell_contents
    raise AssertionError("Repository closure not found")


def _make_mock_heylook(
    *,
    speakers: list[str],
    replies: list[str] | None = None,
    initial_presets: list[dict[str, Any]] | None = None,
) -> tuple[httpx.MockTransport, dict[str, Any]]:
    state: dict[str, Any] = {
        "speakers": list(speakers),
        "replies": list(replies or []),
        "presets": {p["id"]: dict(p) for p in (initial_presets or [])},
        "messages_bodies": [],
        "seq": 0,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"server_version": "2.0.343"})
        if path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen4-test",
                            "provider": "mlx",
                            "capabilities": ["chat"],
                        },
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "tts_instruct"],
                            "engine": {
                                "audio": {
                                    "tts_model_type": "custom_voice",
                                    "voices": list(state["speakers"]),
                                    "sample_rate": 24000,
                                }
                            },
                        },
                    ],
                    "models": [],
                },
            )
        if path == "/v1/presets":
            if request.method == "GET":
                return httpx.Response(200, json={"presets": list(state["presets"].values()), "total": len(state["presets"])})
            if request.method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                state["seq"] += 1
                pid = f"sys_{state['seq']}"
                created = {"id": pid, "name": body["name"], "system_prompt": body.get("system_prompt", ""), "params": {}}
                state["presets"][pid] = created
                return httpx.Response(201, json=created)
        if path == "/v1/messages" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            state["messages_bodies"].append(body)
            reply = state["replies"].pop(0) if state["replies"] else "<summary>Noop</summary>"
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-request-id": "req_mock_1"},
                content=_sse_reply(reply),
            )
        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}"}})

    return httpx.MockTransport(_handler), state


def test_stock_default_voices_and_non_destructive_db_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()

    expected = {
        "dirk": "ryan",
        "teacher": "vivian",
        "interviewer": "aiden",
        "babushka": "serena",
        "skeptic": "aiden",
    }
    for slug, voice in expected.items():
        ch = repo.get_character(slug)
        assert ch is not None
        assert ch["active_version"]["voice_id"] == voice

    # Simulate pre-existing DB rows left on generic "default", custom speaker, cloned voice, and user-edited prompt
    blobs_sha = blobs.put_bytes(b"RIFF\x00\x00\x00\x00WAVE", kind="audio_isolated", mime_type="audio/wav", ext="wav")
    with db.write_tx() as conn:
        for slug in ("dirk", "teacher"):
            conn.execute(
                "UPDATE character_versions SET voice_id = 'default' WHERE character_id = ?",
                (slug,),
            )
    repo.patch_character(
        "interviewer",
        row_version=repo.get_character("interviewer")["row_version"],
        updates={"voice_id": "eric"},
        change_note="User chose eric",
    )
    repo.patch_character(
        "babushka",
        row_version=repo.get_character("babushka")["row_version"],
        updates={
            "voice_mode": "cloned_voice",
            "voice_id": "olga_vd_123",
            "voice_ref_sha256": blobs_sha,
            "tts_instruct": "Elderly Slavic grandma",
        },
        change_note="Voice designed",
    )
    repo.patch_character(
        "skeptic",
        row_version=repo.get_character("skeptic")["row_version"],
        updates={"system_prompt": "Custom Sam prompt.", "voice_id": "default"},
        change_note="Edited Sam prompt",
    )

    repo.seed_defaults()
    assert repo.get_character("dirk")["active_version"]["voice_id"] == "ryan"
    assert repo.get_character("teacher")["active_version"]["voice_id"] == "vivian"
    assert repo.get_character("interviewer")["active_version"]["voice_id"] == "eric"
    assert repo.get_character("babushka")["active_version"]["voice_mode"] == "cloned_voice"
    assert repo.get_character("babushka")["active_version"]["voice_id"] == "olga_vd_123"
    skeptic_ver = repo.get_character("skeptic")["active_version"]
    assert skeptic_ver["voice_id"] == "aiden"
    assert skeptic_ver["system_prompt"] == "Custom Sam prompt."

    # Teacher must still follow subsequent shipped instruction updates
    monkeypatch.setitem(
        DEFAULT_PERSONAS,
        "teacher",
        DEFAULT_PERSONAS["teacher"].model_copy(update={"system_prompt": "Ms. Sterling v2."}),
    )
    repo.seed_defaults()
    assert repo.get_character("teacher")["active_version"]["system_prompt"] == "Ms. Sterling v2."
    assert repo.get_character("teacher")["active_version"]["voice_id"] == "vivian"
    db.close()


def test_call_time_sync_persona_voice_falls_back_when_speaker_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, _ = _make_mock_heylook(speakers=["alloy", "nova"])

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig(
        heylook=HeylookConfig(backend="heylook_messages", base_url="http://heylook.test", model="Qwen4-test", preload_on_start=False),
        tts=TTSConfig(backend="heylook_audio", model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", voice="alloy"),
    ).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.tts.backend = "heylook_audio"
    cfg.tts.model = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    cfg.tts.voice = "alloy"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False
    cfg.orchestrator.default_persona = "teacher"

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "fb_data")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = None
            for _ in range(10):
                ev = ws.receive_json()
                if "tts_voice" in ev:
                    ready = ev
                    break
            assert ready is not None
            # Teacher's saved "vivian" isn't in ["alloy", "nova"] -> falls back to config.tts.voice ("alloy").
            # The live persona carries the voice that plays, as after any switch, so clearing a
            # manual voice override falls back to a speaker the TTS model actually offers.
            assert ready["persona"]["voice"] == "alloy"
            assert ready["tts_voice"] == "alloy"


def test_voice_aware_draft_includes_speaker_catalog_and_validates_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_draft_preset = {
        "id": "sys_custom_draft",
        "name": f"{APP_PRESET_PREFIX}Character Draft",
        "system_prompt": "Write warm, punchy talking-head sheets using only the requested XML tags.",
        "params": {},
    }
    transport, state = _make_mock_heylook(
        speakers=["ryan", "aiden", "vivian", "serena"],
        replies=[
            (
                "<name>Chef Elena</name>"
                "<tagline>Cheerful pasta chef</tagline>"
                "<badge>ELENA · LIVE</badge>"
                "<greeting>Pull up a stool, what are we cooking today?</greeting>"
                "<tts_instruct>Warm bright lively female voice with gentle warmth.</tts_instruct>"
                "<system_prompt>You are Chef Elena.</system_prompt>"
                "<voice>SERENA</voice>"
                "<speech_speed>1.8</speech_speed>"
                "<speech_pitch_semitones>-9.5</speech_pitch_semitones>"
                "<voice_fx_preset>WARM</voice_fx_preset>"
            ),
            (
                "<name>Bad Bot</name>"
                "<system_prompt>You are Bad Bot.</system_prompt>"
                "<voice>hallucinated_speaker</voice>"
                "<speech_speed>inf</speech_speed>"
                "<speech_pitch_semitones>nan</speech_pitch_semitones>"
                "<voice_fx_preset>alien</voice_fx_preset>"
            ),
        ],
        initial_presets=[custom_draft_preset],
    )

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig(
        heylook=HeylookConfig(backend="heylook_messages", base_url="http://heylook.test", model="Qwen4-test", preload_on_start=False),
        tts=TTSConfig(backend="heylook_audio", model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"),
    ).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.tts.backend = "heylook_audio"
    cfg.tts.model = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = True

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "draft_data")
    with TestClient(app) as client:
        r1 = client.post("/api/workshop/draft", json={"idea": "Friendly female Italian pasta chef"})
        assert r1.status_code == 200
        d1 = r1.json()["draft"]
        assert d1["voice"] == "serena"
        assert d1["speech_speed"] == pytest.approx(1.35)
        assert d1["speech_pitch_semitones"] == pytest.approx(-6.0)
        assert d1["voice_fx_preset"] == "warm"

        # User prompt must carry live speaker catalog even with customized system preset
        req_body = state["messages_bodies"][-1]
        assert req_body["system"] == custom_draft_preset["system_prompt"]
        user_msg = req_body["messages"][0]["content"]
        assert "<available_speakers>" in user_msg
        assert "serena (female" in user_msg

        # Second call: hallucinated speaker + non-finite numbers + invalid fx are dropped
        r2 = client.post("/api/workshop/draft", json={"idea": "Glitch"})
        assert r2.status_code == 200
        d2 = r2.json()["draft"]
        assert "voice" not in d2
        assert "speech_speed" not in d2
        assert "speech_pitch_semitones" not in d2
        assert "voice_fx_preset" not in d2


def test_edit_mode_uses_character_edit_preset_and_returns_minimal_deltas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, state = _make_mock_heylook(
        speakers=["ryan", "aiden", "vivian", "serena"],
        replies=[
            (
                "<voice>vivian</voice>"
                "<speech_speed>0.90</speech_speed>"
                "<greeting>Well hello there, pull up a chair.</greeting>"
                "<summary>Switched to Vivian, slowed pace to 0.90x, and warmed greeting.</summary>"
            )
        ],
    )

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig(
        heylook=HeylookConfig(backend="heylook_messages", base_url="http://heylook.test", model="Qwen4-test", preload_on_start=False),
        tts=TTSConfig(backend="heylook_audio", model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"),
    ).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.tts.backend = "heylook_audio"
    cfg.tts.model = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = True

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "edit_data")
    with TestClient(app) as client:
        resp = client.post(
            "/api/workshop/draft",
            json={
                "mode": "edit",
                "idea": "Switch to Vivian, speak slightly slower, warm up the greeting",
                "current_character": {
                    "name": "Chef Pat",
                    "tagline": "Neighborhood cook",
                    "badge": "PAT · LIVE",
                    "greeting": "Hey.",
                    "system_prompt": "You are Chef Pat.",
                    "voice_source": "builtin",
                    "voice_id": "ryan",
                    "speech_speed": 1.0,
                    "speech_pitch_semitones": 0.0,
                    "voice_fx_preset": "none",
                    "dumb_mode": False,
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "edit"
        assert body["draft"] == {
            "greeting": "Well hello there, pull up a chair.",
            "voice": "vivian",
            "speech_speed": 0.9,
        }
        assert "system_prompt" not in body["draft"]
        assert "Switched to Vivian" in body["summary"]
        req_body = state["messages_bodies"][-1]
        assert "surgical editor" in req_body["system"].lower()
        assert "<current_character>" in req_body["messages"][0]["content"]
        assert "You are Chef Pat." in req_body["messages"][0]["content"]


@pytest.mark.asyncio
async def test_post_llm_barge_in_skips_llm_abort_and_bare_connect_timeout_names_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tts_started = asyncio.Event()
    tts_release = asyncio.Event()

    class _BlockingTTS(MockTTSClient):
        async def synthesize_stream(self, text: str, **kwargs: Any) -> AsyncIterator[TTSAudioChunk]:
            tts_started.set()
            await tts_release.wait()
            yield TTSAudioChunk(pcm16=b"\x00\x00" * 400, sample_rate=24000, text=text)

    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    llm = MockHeylookClient(token_delay_s=0.001)
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    manager = TurnManager(
        llm=llm,
        stt=MockSTTClient(canned_text="Hello"),
        tts=_BlockingTTS(),
        renderer=renderer,
        emit=emit,
        thinking_enabled=False,
        vision_enabled=False,
        chunking_enabled=False,
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        await manager.start_text_turn("Hi")
        await asyncio.wait_for(tts_started.wait(), timeout=2.0)
        # LLM already yielded done before TTS paused; barge-in must NOT abort the finished LLM req
        await manager.abort_active_turn(reason="vad_barge_in")
        await manager.wait_active_turn()
        assert llm.aborted_ids == []
    finally:
        tts_release.set()
        await renderer.aclose()

    # Bare ConnectTimeout("") in STT raises -> error event & notes carry "ConnectTimeout", not ""
    class _BareTimeoutSTT(MockSTTClient):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None) -> STTResult:
            raise httpx.ConnectTimeout("")

    err_events: list[dict[str, Any]] = []

    async def emit_err(ev: dict[str, Any]) -> None:
        err_events.append(ev)

    r2 = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    m2 = TurnManager(
        llm=MockHeylookClient(),
        stt=_BareTimeoutSTT(),
        tts=MockTTSClient(),
        renderer=r2,
        emit=emit_err,
        thinking_enabled=False,
        vision_enabled=False,
    )
    await r2.connect(m2.on_renderer_frame)
    try:
        fake_pcm = np.zeros(8000, dtype="<i2").tobytes()
        await m2.start_audio_turn(fake_pcm, sample_rate=16000)
        metrics = await m2.wait_active_turn()
        assert metrics is not None
        assert metrics.notes["error"] == "ConnectTimeout"
        err_ev = next(e for e in err_events if e["type"] == "error")
        assert err_ev["message"] == "ConnectTimeout"
    finally:
        await r2.aclose()

    # HTTPSTTClient.abort_request formats bare ConnectTimeout("") as "ConnectTimeout"
    def _fail_delete(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("")

    stt_http = HTTPSTTClient(STTConfig(backend="heylook_audio", base_url="http://heylook.test"))
    stt_http._client = httpx.AsyncClient(base_url="http://heylook.test", transport=httpx.MockTransport(_fail_delete))
    with caplog.at_level(logging.WARNING):
        ok = await stt_http.abort_request("th-123-stt")
    assert ok is False
    assert "err=ConnectTimeout" in caplog.text
    await stt_http.aclose()


@pytest.mark.asyncio
async def test_mid_llm_barge_in_sends_delete_before_task_cancel_and_suppresses_499_error() -> None:
    llm_started = asyncio.Event()
    server_cancelled = asyncio.Event()
    order: list[str] = []

    class _AbortAwareLLM:
        def __init__(self) -> None:
            self.aborted_ids: list[str] = []

        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            req_id = kwargs.get("request_id") or "th-mid-llm"
            yield LLMStreamEvent(kind="request_id", request_id=req_id)
            llm_started.set()
            try:
                await server_cancelled.wait()
                raise RuntimeError("heylook 499 cancelled")
            finally:
                order.append("stream_finally")

        async def abort_request(self, request_id: str) -> bool:
            order.append("llm_abort")
            self.aborted_ids.append(request_id)
            server_cancelled.set()
            return True

        async def end_reasoning(self, request_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    llm = _AbortAwareLLM()
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    manager = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=emit,
        thinking_enabled=False,
        vision_enabled=False,
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        turn_id = await manager.start_text_turn("Tell me a story")
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)
        await manager.abort_active_turn(reason="vad_barge_in")
        await manager.wait_active_turn()
        assert llm.aborted_ids == [f"th-{turn_id}-llm"]
        assert order.index("llm_abort") < order.index("stream_finally")
        assert [e for e in events if e.get("type") == "error"] == []
        aborted = [e for e in events if e.get("type") == "turn_aborted"]
        assert len(aborted) == 1
        assert aborted[0]["turn_id"] == turn_id
        assert aborted[0]["heylook_request_id"] == f"th-{turn_id}-llm"
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_heylook_shared_http_client_pool_and_keepalive_expiry() -> None:
    llm = HeylookMessagesClient(
        HeylookConfig(backend="heylook_messages", base_url="http://heylook.test", api_key="secret")
    )
    stt_standalone = HTTPSTTClient(
        STTConfig(backend="heylook_audio", base_url="http://heylook.test", api_key="secret")
    )
    tts_standalone = HTTPTTSClient(
        TTSConfig(backend="heylook_audio", base_url="http://heylook.test", api_key="secret")
    )
    try:
        for client_obj in (llm, stt_standalone, tts_standalone):
            assert client_obj._client._transport._pool._keepalive_expiry == 60.0
            assert client_obj._client._transport._pool._http2 is True

        assert (
            llm.shared_client_for("http://heylook.test/", {"x-api-key": "secret"})
            is llm._client
        )
        assert (
            llm.shared_client_for("http://other.test", {"x-api-key": "secret"})
            is None
        )
        assert (
            llm.shared_client_for("http://heylook.test", {"x-api-key": "wrong"})
            is None
        )

        shared = llm.shared_client_for("http://heylook.test/", {"x-api-key": "secret"})
        stt_shared = create_stt_client(
            STTConfig(backend="heylook_audio", base_url="http://heylook.test", api_key="secret"),
            http_client=shared,
        )
        tts_shared = create_tts_client(
            TTSConfig(backend="heylook_audio", base_url="http://heylook.test", api_key="secret"),
            http_client=shared,
        )
        assert stt_shared._client is llm._client
        assert tts_shared._client is llm._client

        await stt_shared.aclose()
        await tts_shared.aclose()
        assert llm._client.is_closed is False
    finally:
        await stt_standalone.aclose()
        await tts_standalone.aclose()
        await llm.aclose()
    assert llm._client.is_closed is True

    # HTTPSTTClient.transcribe() must raise ConnectTimeout immediately after 1 attempt (no hidden retry)
    attempts = 0

    def _always_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectTimeout("")

    stt_fail = HTTPSTTClient(STTConfig(backend="heylook_audio", base_url="http://heylook.test"))
    stt_fail._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(_always_timeout),
    )
    pcm = np.zeros(1600, dtype="<i2").tobytes()
    try:
        with pytest.raises(httpx.ConnectTimeout):
            await stt_fail.transcribe(pcm, sample_rate=16000, request_id="th-fail-once-stt")
        assert attempts == 1
    finally:
        await stt_fail.aclose()


def test_uvicorn_timeout_keep_alive_exceeds_caddy_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert UVICORN_TIMEOUT_KEEP_ALIVE > 120
    cfg_path = tmp_path / "mock.toml"
    cfg_path.write_text(
        f'[storage]\ndata_dir = "{(tmp_path / "data").as_posix()}"\n',
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(app: Any, **kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(app_mod.uvicorn, "run", _fake_uvicorn_run)
    app_mod.main(["--mock", "--config", str(cfg_path)])
    assert captured["timeout_keep_alive"] == UVICORN_TIMEOUT_KEEP_ALIVE
    assert captured["timeout_keep_alive"] == 130


@pytest.mark.asyncio
async def test_http2_mid_stream_cancel_reuses_connection_without_client_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_key in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(env_key, raising=False)
    import ipaddress
    import ssl
    from datetime import datetime, timedelta, timezone

    import h2.config
    import h2.connection
    import h2.events
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "server.crt"
    key_path = tmp_path / "server.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(str(cert_path), str(key_path))
    server_ctx.set_alpn_protocols(["h2"])
    client_ctx = ssl.create_default_context(cafile=str(cert_path))

    accepted_connections = 0
    negotiated_alpn: list[str | None] = []
    seen_stream_ids: list[int] = []
    writers: list[asyncio.StreamWriter] = []

    sse_partial = (
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_h2","role":"assistant"}}\n\n'
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello "}}\n\n'
    )

    async def _handle_client(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        nonlocal accepted_connections
        accepted_connections += 1
        ssl_obj = writer.get_extra_info("ssl_object")
        negotiated_alpn.append(ssl_obj.selected_alpn_protocol() if ssl_obj is not None else None)
        writers.append(writer)
        conn = h2.connection.H2Connection(
            config=h2.config.H2Configuration(client_side=False, header_encoding="utf-8")
        )
        conn.initiate_connection()
        writer.write(conn.data_to_send())
        await writer.drain()

        stream_paths: dict[int, str] = {}
        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                for ev in conn.receive_data(data):
                    if isinstance(ev, h2.events.RequestReceived):
                        hdrs = dict(ev.headers)
                        path = str(hdrs.get(":path", ""))
                        seen_stream_ids.append(ev.stream_id)
                        stream_paths[ev.stream_id] = path
                        if path == "/v1/messages":
                            # Send partial SSE and keep the stream open so client cancels mid-stream.
                            conn.send_headers(
                                ev.stream_id,
                                [(":status", "200"), ("content-type", "text/event-stream")],
                                end_stream=False,
                            )
                            conn.send_data(ev.stream_id, sse_partial, end_stream=False)
                    elif isinstance(ev, h2.events.DataReceived):
                        if ev.flow_controlled_length > 0:
                            conn.acknowledge_received_data(
                                ev.flow_controlled_length, ev.stream_id
                            )
                    elif isinstance(ev, h2.events.StreamEnded):
                        if stream_paths.get(ev.stream_id) == "/v1/audio/transcriptions":
                            body = json.dumps({"text": "reused over h2"}).encode("utf-8")
                            conn.send_headers(
                                ev.stream_id,
                                [(":status", "200"), ("content-type", "application/json")],
                                end_stream=False,
                            )
                            conn.send_data(ev.stream_id, body, end_stream=True)
                out = conn.data_to_send()
                if out:
                    writer.write(out)
                    await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_server(_handle_client, host="127.0.0.1", port=0, ssl=server_ctx)
    port = server.sockets[0].getsockname()[1]
    base_url = f"https://127.0.0.1:{port}"
    shared_client = build_http_async_client(
        base_url=base_url,
        headers={"x-api-key": "secret"},
        timeout=httpx.Timeout(5.0),
        verify=client_ctx,
    )
    llm = HeylookMessagesClient(
        HeylookConfig(
            backend="heylook_messages",
            base_url=base_url,
            api_key="secret",
            model="test-model",
            preload_on_start=False,
        )
    )
    await llm._client.aclose()
    llm._client = shared_client
    llm._model_meta["test-model"] = HeylookModelInfo(id="test-model", capabilities=["chat"])
    stt = HTTPSTTClient(
        STTConfig(backend="heylook_audio", base_url=base_url, api_key="secret"),
        http_client=shared_client,
    )

    try:
        stream = llm.stream_turn(
            system_prompt="hi",
            messages=[{"role": "user", "content": "yo"}],
            model="test-model",
            request_id="th-h2-cancel",
        )
        first_text: str | None = None
        async for ev in stream:
            if ev.kind == "text":
                first_text = ev.text
                break
        assert first_text == "Hello "
        # Mid-stream cancel closes the HTTP/2 response stream without closing the TCP+TLS socket.
        await stream.aclose()

        res = await stt.transcribe(
            np.zeros(1600, dtype="<i2").tobytes(),
            sample_rate=16000,
            request_id="th-h2-next",
        )
        assert res.text == "reused over h2"
        assert negotiated_alpn == ["h2"]
        assert accepted_connections == 1
        assert len(seen_stream_ids) == 2
        assert seen_stream_ids[0] != seen_stream_ids[1]
    finally:
        await stt.aclose()
        await llm.aclose()
        for w in writers:
            try:
                w.close()
            except Exception:
                pass
        server.close()
        await server.wait_closed()


def test_parse_cocreator_tags_extended_studio_fields() -> None:
    from talking_head.ingest import parse_cocreator_tags

    raw = (
        "<name>Captain Ember</name>"
        "<appearance_summary>Wears brass goggles.</appearance_summary>"
        "<show_own_portrait>false</show_own_portrait>"
        "<voice_design_description>Brisk theatrical soprano</voice_design_description>"
        "<tts_prosody>warm=0.4, energetic=+0.5</tts_prosody>"
        "<llm_steering>playful:0.6</llm_steering>"
        "<llm_temperature>0.95</llm_temperature>"
        "<dynamic_emotion_instruct>true</dynamic_emotion_instruct>"
        "<tags>skyship, captain</tags>"
        "<starter_hooks>Where to next? | Check the compass!</starter_hooks>"
    )
    parsed = parse_cocreator_tags(raw)
    assert parsed["name"] == "Captain Ember"
    assert parsed["appearance_summary"] == "Wears brass goggles."
    assert parsed["show_own_portrait"] == "false"
    assert parsed["voice_design_description"] == "Brisk theatrical soprano"
    assert parsed["tts_prosody"] == "warm=0.4, energetic=+0.5"
    assert parsed["llm_steering"] == "playful:0.6"
    assert parsed["llm_temperature"] == "0.95"
    assert parsed["dynamic_emotion_instruct"] == "true"
    assert parsed["tags"] == "skyship, captain"
    assert parsed["starter_hooks"] == "Where to next? | Check the compass!"
