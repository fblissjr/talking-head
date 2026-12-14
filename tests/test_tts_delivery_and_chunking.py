"""Tests for Pass 2a TTS delivery, chunking unification, VoiceDesign normalization, and Track 1 hygiene."""

from __future__ import annotations

import asyncio
import io
import json
import wave
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient

from talking_head.chunking import SpeechChunker
from talking_head.clients.heylook import (
    HeylookHTTPStatusError,
    HeylookMessagesClient,
    HeylookModelInfo,
    LLMStreamEvent,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient
from talking_head.config import AppConfig, HeylookConfig, TTSConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.db.cleanup import delete_remote_voices, plan_cleanup
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.app_presets import resolve_xml_default_max_tokens
from talking_head.orchestrator.guided_creator import parse_guided_synthesis
from talking_head.orchestrator.tts_delivery import (
    CLONE_SUBTALKER_TEMPERATURE,
    DECOUPLED_SAMPLING_KEYS,
    resolve_tts_delivery,
)
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import (
    DUMB_CLONE_VOICE_PROSODY,
    DUMB_VOICE_PROSODY,
    DUMB_VOICE_SUBTALKER_TEMPERATURE,
    DUMB_VOICE_TEMPERATURE,
    DUMB_VOICE_TOP_K,
)
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.tuner import _probe_turn


def _make_wav_bytes(*, sample_rate: int = 24000, duration_s: float = 0.5) -> bytes:
    import numpy as np

    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / sample_rate
    pcm = (np.sin(2.0 * np.pi * 220.0 * t) * 10000.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _DeltaLLM:
    def __init__(self, deltas: list[str]) -> None:
        self.deltas = deltas
        self.aborted: list[str] = []

    async def list_models(self) -> list[str]:
        return ["delta-llm"]

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
        for d in self.deltas:
            yield LLMStreamEvent(kind="text", text=d)
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> bool:
        self.aborted.append(request_id)
        return True


class _SpyTTS(MockTTSClient):
    def __init__(self) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.calls: list[dict[str, Any]] = []

    async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
        self.calls.append({"text": text, **kwargs})
        async for ch in super().synthesize_stream(text, **kwargs):
            yield ch


# ---------------------------------------------------------------------------
# 1. resolve_tts_delivery matrix (Option A, subtalker_temperature, gating, receipt)
# ---------------------------------------------------------------------------


def test_resolve_tts_delivery_option_a_and_dumb_ai_matrix() -> None:
    axes = ("warm", "whisper", "energetic", "urgent", "amused", "tender", "sigh", "stern")

    # Neutral turn with no standing prosody keeps persona_tts_instruct.
    plain = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="ryan",
        is_clone=False,
        supports_instruct=True,
        supports_prosody=True,
        prosody_axes=axes,
        persona_tts_instruct="Warm storyteller.",
        mood="neutral",
        dynamic_emotion_enabled=True,
    )
    assert plain.instruct == "Warm storyteller."
    assert plain.prosody == {}
    assert plain.receipt["instruct_suppressed_by_prosody"] is False

    # User standing prosody suppresses instruct under Option A (avoids 44% damping).
    standing = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="ryan",
        is_clone=False,
        supports_instruct=True,
        supports_prosody=True,
        prosody_axes=axes,
        persona_tts_instruct="Warm storyteller.",
        standing_prosody={"warm": 0.4},
        mood="neutral",
        dynamic_emotion_enabled=False,
    )
    assert standing.prosody == {"warm": 0.4}
    assert standing.instruct == ""
    assert standing.receipt["instruct_suppressed_by_prosody"] is True

    # Active non-neutral mood tag suppresses instruct even with empty standing prosody.
    mood_turn = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="ryan",
        is_clone=False,
        supports_instruct=True,
        supports_prosody=True,
        prosody_axes=axes,
        persona_tts_instruct="Warm storyteller.",
        mood="excited",
        dynamic_emotion_enabled=True,
    )
    assert mood_turn.prosody
    assert mood_turn.instruct == ""
    assert mood_turn.receipt["instruct_suppressed_by_prosody"] is True

    # Empty persona_tts_instruct reports instruct_suppressed_by_prosody=False (nothing was suppressed).
    empty_inst_turn = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="clone_a",
        is_clone=True,
        supports_instruct=True,
        supports_prosody=True,
        prosody_axes=axes,
        persona_tts_instruct="   ",
        mood="excited",
        dynamic_emotion_enabled=True,
    )
    assert empty_inst_turn.prosody
    assert empty_inst_turn.instruct == ""
    assert empty_inst_turn.receipt["instruct_suppressed_by_prosody"] is False

    # Dumb AI neutral turn keeps accent/style instruct while applying light amused prosody.
    dumb_builtin = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="ryan",
        is_clone=False,
        supports_instruct=True,
        supports_prosody=True,
        prosody_axes=axes,
        decoupled_sampling_ok=True,
        persona_tts_instruct="Dry British wit.",
        mood="neutral",
        dynamic_emotion_enabled=True,
        dumb_mode=True,
    )
    assert dumb_builtin.prosody == dict(DUMB_VOICE_PROSODY)
    assert dumb_builtin.instruct == "Dry British wit."
    assert dumb_builtin.receipt["instruct_suppressed_by_prosody"] is False
    assert dumb_builtin.sampling["temperature"] == DUMB_VOICE_TEMPERATURE
    assert dumb_builtin.sampling["top_k"] == DUMB_VOICE_TOP_K
    assert dumb_builtin.sampling["subtalker_temperature"] == DUMB_VOICE_SUBTALKER_TEMPERATURE

    dumb_clone = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="mia_clone",
        is_clone=True,
        supports_instruct=True,
        supports_prosody=True,
        prosody_axes=axes,
        decoupled_sampling_ok=True,
        config_tts_subtalker_temperature=0.85,
        persona_tts_instruct="Crisp cadence.",
        dumb_mode=True,
    )
    assert dumb_clone.prosody == dict(DUMB_CLONE_VOICE_PROSODY)
    assert dumb_clone.instruct == "Crisp cadence."
    # Dumb AI sits above global config [tts] subtalker_temperature.
    assert dumb_clone.sampling["subtalker_temperature"] == CLONE_SUBTALKER_TEMPERATURE
    assert dumb_clone.receipt["clone_subtalker_applied"] is True


def test_resolve_tts_delivery_subtalker_precedence_and_version_gating() -> None:
    # CustomVoice clone gets automatic 0.30 when config & persona leave it unset.
    auto_clone = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="mia",
        is_clone=True,
        supports_instruct=True,
        decoupled_sampling_ok=True,
    )
    assert auto_clone.sampling["subtalker_temperature"] == CLONE_SUBTALKER_TEMPERATURE
    assert auto_clone.receipt["clone_subtalker_applied"] is True

    # Global config [tts] subtalker_temperature suppresses auto-0.30 on non-dumb turns.
    cfg_wins = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="mia",
        is_clone=True,
        supports_instruct=True,
        decoupled_sampling_ok=True,
        config_tts_subtalker_temperature=0.72,
    )
    assert "subtalker_temperature" not in cfg_wins.sampling
    assert cfg_wins.receipt["clone_subtalker_applied"] is False

    # Precedence: request_overrides > persona_tts_overrides > auto 0.30.
    persona_wins = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="mia",
        is_clone=True,
        supports_instruct=True,
        decoupled_sampling_ok=True,
        persona_tts_overrides={"subtalker_temperature": 0.45, "top_k": 40},
        request_overrides={"subtalker_temperature": 0.15},
    )
    assert persona_wins.sampling["subtalker_temperature"] == 0.15
    assert persona_wins.sampling["top_k"] == 40
    assert persona_wins.receipt["clone_subtalker_applied"] is False

    # Base ICL (supports_instruct=False) and built-in fallback (is_clone=False) never inject 0.30.
    base_icl = resolve_tts_delivery(
        tts_model="base-icl",
        voice="mia",
        is_clone=True,
        supports_instruct=False,
        decoupled_sampling_ok=True,
    )
    assert "subtalker_temperature" not in base_icl.sampling
    assert base_icl.receipt["clone_subtalker_applied"] is False

    builtin_fb = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="ryan",
        is_clone=False,
        supports_instruct=True,
        decoupled_sampling_ok=True,
    )
    assert "subtalker_temperature" not in builtin_fb.sampling

    # Mock / unknown version (decoupled_sampling_ok=False, strip_decoupled_overrides=False)
    # preserves explicit persona overrides, while verified old server strips them.
    unverified_keep = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="mia",
        is_clone=True,
        supports_instruct=True,
        decoupled_sampling_ok=False,
        strip_decoupled_overrides=False,
        persona_tts_overrides={"temperature": 0.8, "top_k": 24, "subtalker_temperature": 0.0},
    )
    assert unverified_keep.sampling == {
        "temperature": 0.8,
        "top_k": 24,
        "subtalker_temperature": 0.0,
    }

    old_server_strip = resolve_tts_delivery(
        tts_model="custom-tts",
        voice="mia",
        is_clone=True,
        supports_instruct=True,
        decoupled_sampling_ok=False,
        strip_decoupled_overrides=True,
        persona_tts_overrides={k: 0.5 for k in DECOUPLED_SAMPLING_KEYS} | {"temperature": 0.8},
    )
    assert old_server_strip.sampling == {"temperature": 0.8}


# ---------------------------------------------------------------------------
# 2. SpeechChunker chunk-1 clause vs chunk-2+ sentence coherence & max_chars
# ---------------------------------------------------------------------------


def test_speech_chunker_chunk1_clause_and_chunk2_sentence_only() -> None:
    chunker = SpeechChunker(first_chunk_min_chars=24, min_chars=40, max_chars=160)

    # First chunk may split eagerly at comma once >= first_chunk_min_chars for low TTFA.
    c1 = chunker.push("Well hello my friend, how have things been going ")
    assert c1 == ["Well hello my friend,"]

    # Chunks 2+ hold across commas until a full sentence boundary arrives.
    assert chunker.push("since yesterday morning, when we talked, ") == []
    c2 = chunker.push("about that weird project? And another thing")
    assert c2 == ["how have things been going since yesterday morning, when we talked, about that weird project?"]
    assert chunker.flush() == "And another thing"


def test_speech_chunker_max_chars_prefers_clause_before_space() -> None:
    chunker = SpeechChunker(first_chunk_min_chars=24, min_chars=40, max_chars=55)
    # Prime chunk 1 first.
    assert chunker.push("First little greeting.") == ["First little greeting."]

    # A punctuation-free run past max_chars with a comma inside prefers the comma split.
    chunks = chunker.push(
        "this second sentence keeps going for a while, and then continues on without ending"
    )
    assert chunks == ["this second sentence keeps going for a while,"]
    assert chunker.flush() == "and then continues on without ending"


# ---------------------------------------------------------------------------
# 3. TurnManager Chunking OFF cap, runaway stage-direction guard, silent turn
# ---------------------------------------------------------------------------


def test_turn_manager_chunking_off_enforces_max_spoken_chars_and_runaway_guards() -> None:
    async def _run() -> None:
        renderer = InProcessRendererClient(MockAvatarBackend())
        events: list[dict[str, Any]] = []

        async def emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        # Case A: Chunking OFF with long multi-sentence reply cuts at max_spoken_chars and emits ONE TTS call.
        long_reply = [
            "First short sentence here. ",
            "Second sentence keeps the conversation moving nicely! ",
            "Third sentence definitely pushes us past the configured cap easily. ",
            "Fourth sentence should never be spoken at all.",
        ]
        tts_long = _SpyTTS()
        llm_long = _DeltaLLM(long_reply)
        mgr = TurnManager(
            llm=llm_long,
            stt=MockSTTClient(),
            tts=tts_long,
            renderer=renderer,
            persona=DEFAULT_PERSONAS["dirk"],
            emit=emit,
            chunking_enabled=False,
            max_spoken_chars=90,
        )
        try:
            await mgr.start_text_turn("Tell me a story")
            await mgr.wait_active_turn()
            assert len(tts_long.calls) == 1
            spoken = tts_long.calls[0]["text"]
            assert "First short sentence here." in spoken
            assert "Second sentence keeps the conversation moving nicely!" in spoken
            assert "Fourth sentence" not in spoken
            assert any(ev["type"] == "reply_truncated" for ev in events)
            turn_done = next(ev for ev in events if ev["type"] == "turn_complete")
            assert turn_done["reply"] == spoken
            assert "tts_delivery" in (turn_done["metrics"]["notes"] or {})

            # Case B: Silent "*laughs*" stage-direction reply completes cleanly without TTS failure.
            tts_silent = _SpyTTS()
            mgr_silent = TurnManager(
                llm=_DeltaLLM(["*laughs softly*"]),
                stt=MockSTTClient(),
                tts=tts_silent,
                renderer=renderer,
                persona=DEFAULT_PERSONAS["dirk"],
                emit=emit,
                chunking_enabled=False,
                max_spoken_chars=120,
            )
            await mgr_silent.start_text_turn("Funny!")
            await mgr_silent.wait_active_turn()
            assert tts_silent.calls == []
            assert mgr_silent.history[-1]["content"] == "*laughs softly*"

            # Case C: Runaway stream of pure stage directions (1600+ chars) trips runaway abort.
            tts_runaway = _SpyTTS()
            llm_runaway = _DeltaLLM(["(sighs) " * 250])
            mgr_runaway = TurnManager(
                llm=llm_runaway,
                stt=MockSTTClient(),
                tts=tts_runaway,
                renderer=renderer,
                persona=DEFAULT_PERSONAS["dirk"],
                emit=emit,
                chunking_enabled=False,
                max_spoken_chars=200,
            )
            await mgr_runaway.start_text_turn("What now?")
            await mgr_runaway.wait_active_turn()
            assert tts_runaway.calls == []
            assert llm_runaway.aborted
        finally:
            await renderer.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. VoiceDesign preview sampling isolation, normalize-once, reset, acoustics
# ---------------------------------------------------------------------------


def test_voice_design_preview_omits_config_sampling_normalizes_once_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig().with_mock_mode()
    cfg.tts.temperature = 0.7
    cfg.tts.top_k = 30
    cfg.tts.subtalker_temperature = 0.75

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "vd_data")
    services = app.state.services
    llm = services.llm
    llm.supports_model_catalog = True  # type: ignore[misc]
    llm.supports_voice_registry = True  # type: ignore[misc]
    llm._model_meta["custom-tts"] = HeylookModelInfo.from_api_dict(
        {
            "id": "custom-tts",
            "capabilities": ["audio", "tts", "voice_cloning", "tts_instruct", "tts_prosody"],
            "engine": {
                "audio": {
                    "tts_model_type": "custom_voice",
                    "builtin_voices": ["ryan", "serena"],
                    "voices": ["ryan", "serena"],
                    "supports_voice_design": False,
                    "supports_prosody": True,
                    "prosody_axes": ["warm", "amused"],
                }
            },
        }
    )
    llm._model_meta["vd-tts"] = HeylookModelInfo.from_api_dict(
        {
            "id": "vd-tts",
            "capabilities": ["audio", "tts", "voice_design", "tts_instruct"],
            "engine": {
                "audio": {
                    "tts_model_type": "voice_design",
                    "supports_voice_design": True,
                    "supports_cloning": False,
                }
            },
        }
    )

    async def _list_infos(*_a: Any, **_kw: Any) -> list[HeylookModelInfo]:
        return list(llm._model_meta.values())

    monkeypatch.setattr(llm, "list_model_info", _list_infos)
    monkeypatch.setattr(llm, "cached_model_infos", lambda: list(llm._model_meta.values()))
    monkeypatch.setattr(llm, "get_cached_model_info", lambda mid: llm._model_meta.get(mid))

    synth_wav_calls: list[dict[str, Any]] = []
    reg_calls: list[dict[str, Any]] = []
    norm_calls: list[int] = []

    raw_wav = _make_wav_bytes(duration_s=0.4)

    async def _fake_synth_wav(text: str, **kwargs: Any) -> bytes:
        synth_wav_calls.append({"text": text, **kwargs})
        return raw_wav

    async def _fake_register_voice(
        model_id: str, name: str, wav_bytes: bytes, **kwargs: Any
    ) -> dict[str, Any]:
        reg_calls.append({"model_id": model_id, "name": name, "wav_bytes": wav_bytes, **kwargs})
        return {
            "status": "ok",
            "name": name,
            "acoustics": {
                "rms_db": -36.5,
                "peak_db": -0.1,
                "voiced_ratio": 0.25,
                "pause_ratio": 0.72,
            },
        }

    from talking_head.orchestrator.routes import voices as voices_route_mod

    orig_norm = voices_route_mod.normalize_voice_wav_bytes_with_stats

    def _counting_norm(data: bytes) -> tuple[bytes, dict[str, Any]]:
        norm_calls.append(len(data))
        return orig_norm(data)

    monkeypatch.setattr(services.clients["tts"], "synthesize_wav", _fake_synth_wav)
    monkeypatch.setattr(llm, "register_voice", _fake_register_voice, raising=False)
    monkeypatch.setattr(voices_route_mod, "normalize_voice_wav_bytes_with_stats", _counting_norm)

    # Also verify HTTPTTSClient.synthesize_wav with inherit_config_sampling=False drops [tts] clamps.
    captured_payload: dict[str, Any] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/speech":
            captured_payload.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=raw_wav)
        return httpx.Response(404)

    http_tts = HTTPTTSClient(
        TTSConfig(
            backend="heylook_audio",
            model="vd-tts",
            temperature=0.7,
            top_k=30,
            subtalker_temperature=0.75,
        ),
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(_handler), base_url="http://127.0.0.1:8080"
        ),
    )
    asyncio.run(
        http_tts.synthesize_wav(
            "Preview voice sample text.",
            voice="default",
            model="vd-tts",
            instruct="Crisp alto voice.",
            inherit_config_sampling=False,
        )
    )
    asyncio.run(http_tts.aclose())
    for clamped in ("temperature", "top_k", "subtalker_temperature"):
        assert clamped not in captured_payload

    with TestClient(app) as client:
        cur = client.get("/api/characters/dirk").json()
        # Dirty delivery overrides before locking VoiceDesign.
        patched = client.patch(
            "/api/characters/dirk",
            json={
                "row_version": cur["row_version"],
                "speech_speed": 1.15,
                "speech_pitch_semitones": 2.0,
                "voice_fx_preset": "warm",
                "tts_instruct": "Old instruct",
                "tts_prosody": {"warm": 0.5},
            },
        ).json()

        r_prev = client.post(
            "/api/characters/dirk/voice-design",
            json={
                "instruct": "Warm friendly alto",
                "sample_text": "Hi there!",
                "lock_to_base": False,
                "expand_short_sample": True,
            },
        )
        assert r_prev.status_code == 200
        sample_id = r_prev.headers["x-voice-sample-id"]
        assert synth_wav_calls[0]["inherit_config_sampling"] is False
        assert len(norm_calls) == 1

        r_lock = client.post(
            "/api/characters/dirk/voice-design",
            json={
                "instruct": "Warm friendly alto",
                "sample_id": sample_id,
                "lock_to_base": True,
                "row_version": patched["row_version"],
                "reset_delivery_overrides": True,
            },
        )
        assert r_lock.status_code == 200
        locked = r_lock.json()
        assert locked["kept_previewed_sample"] is True
        # Lock reuses exact normalized preview without re-synthesizing or double-normalizing.
        assert len(synth_wav_calls) == 1
        assert len(norm_calls) == 1
        assert reg_calls[0]["wav_bytes"] == r_prev.content

        ver = locked["active_version"]
        assert ver["speech_speed"] == 1.0
        assert ver["speech_pitch_semitones"] == 0.0
        assert ver["voice_fx_preset"] == "none"
        assert ver["tts_instruct"] == ""
        assert (ver.get("tts_prosody") or {}) == {}
        assert (ver.get("engine_overrides") or {}).get("tts_prosody") is None
        assert "acoustics notice" in (locked.get("voice_notice") or "").lower()
        assert "clipped peak" in (locked.get("voice_notice") or "").lower()


# ---------------------------------------------------------------------------
# 5. tuner.py get_cached_model_info fix
# ---------------------------------------------------------------------------


def test_tuner_probe_turn_uses_get_cached_model_info() -> None:
    calls: list[dict[str, Any]] = []

    class _ProbeClient:
        _cfg = type("Cfg", (), {"thinking_budget_tokens": None})()

        def get_cached_model_info(self, model: str) -> HeylookModelInfo | None:
            if model == "qwen-think":
                return HeylookModelInfo(
                    id="qwen-think",
                    sampler_defaults={"thinking_budget_tokens": 512},
                )
            return None

        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            calls.append(kwargs)
            yield LLMStreamEvent(kind="text", text="ok")
            yield LLMStreamEvent(kind="done")

    probe = asyncio.run(
        _probe_turn(
            _ProbeClient(),  # type: ignore[arg-type]
            model="qwen-think",
            messages=[{"role": "user", "content": "hi"}],
            thinking_enabled=True,
        )
    )
    assert probe.reply == "ok"
    assert calls[0]["max_tokens"] >= 512 + 48


# ---------------------------------------------------------------------------
# 6. Track 1 voice hygiene: case-insensitive repo/sync, global collision, owner_app, 404 delete
# ---------------------------------------------------------------------------


def test_track1_voice_hygiene_repo_collision_sync_and_cleanup(tmp_path: Path) -> None:
    db = Database(tmp_path / "hygiene.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()

    blob_a = blobs.put_bytes(_make_wav_bytes(), kind="audio_isolated", mime_type="audio/wav", ext="wav")
    blob_b = blobs.put_bytes(_make_wav_bytes(duration_s=0.6), kind="audio_isolated", mime_type="audio/wav", ext="wav")

    # Upserting same voice with different casing replaces instead of duplicating rows.
    repo.upsert_registered_voice("custom-tts", "Mia_Clone", source_blob_sha256=blob_a, origin="upload")
    repo.upsert_registered_voice("custom-tts", "mia_clone", source_blob_sha256=blob_b, origin="upload")
    rows = repo.list_registered_voices(tts_model="custom-tts")
    assert len(rows) == 1
    assert rows[0]["voice_name"] == "mia_clone"

    assert repo.is_known_clone_name("MIA_CLONE") is True
    assert repo.delete_registered_voice("custom-tts", "MIA_CLONE") is True
    assert repo.list_registered_voices(tts_model="custom-tts") == []

    # register_voice sends owner_app="talking-head"
    captured_form: list[str] = []

    def _reg_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/voices":
            captured_form.append(request.content.decode("utf-8", errors="replace"))
            return httpx.Response(200, json={"name": "mia", "status": "ok"})
        return httpx.Response(404)

    async def _check_owner_app() -> None:
        client = HeylookMessagesClient(HeylookConfig(base_url="http://127.0.0.1:8080"))
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_reg_handler), base_url="http://127.0.0.1:8080"
        )
        await client.register_voice("custom-tts", "mia", _make_wav_bytes())
        await client.aclose()

    asyncio.run(_check_owner_app())
    assert captured_form and "talking-head" in captured_form[0]

    # Built-in collision check scans ALL cached TTS models + case-insensitive sync skips re-upload.
    cfg = AppConfig().with_mock_mode()
    cfg.tts.backend = "heylook_audio"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "sync_data")
    svc = app.state.services
    llm = svc.llm
    llm.supports_model_catalog = True  # type: ignore[misc]
    llm.supports_voice_registry = True  # type: ignore[misc]
    llm._model_meta["tts-other"] = HeylookModelInfo.from_api_dict(
        {
            "id": "tts-other",
            "capabilities": ["audio", "tts"],
            "engine": {"audio": {"builtin_voices": ["Serena"], "voices": ["Serena"]}},
        }
    )
    llm._model_meta["tts-clone"] = HeylookModelInfo.from_api_dict(
        {
            "id": "tts-clone",
            "capabilities": ["audio", "tts", "voice_cloning"],
            "engine": {"audio": {"registered_voices": ["Mia_Voice"]}},
        }
    )
    svc.llm.cached_model_infos = lambda: list(llm._model_meta.values())  # type: ignore[method-assign]
    svc.llm.get_cached_model_info = lambda mid: llm._model_meta.get(mid)  # type: ignore[method-assign]
    async def _sync_list_infos(*_a: Any, **_kw: Any) -> list[HeylookModelInfo]:
        return list(llm._model_meta.values())
    svc.llm.list_model_info = _sync_list_infos  # type: ignore[method-assign]
    collided = svc.voices._avoid_builtin_voice_collision("tts-clone", "serena", blob_a)
    assert collided == f"serena_{blob_a[:6]}"

    class _DummyPersona:
        voice_mode = "cloned_voice"
        voice = "mia_voice"
        voice_ref_sha256 = blob_a
        voice_ref_text = "hi"

    reg_called = False

    async def _no_reg(*_a: Any, **_kw: Any) -> dict[str, Any]:
        nonlocal reg_called
        reg_called = True
        return {}

    llm.register_voice = _no_reg  # type: ignore[method-assign]
    _, synced_name = asyncio.run(svc.voices._sync_persona_voice(_DummyPersona()))
    assert synced_name == "Mia_Voice"
    assert reg_called is False

    # delete_remote_voices deduplicates per-(model, voice_lower) pair and ignores 404.
    del_calls: list[tuple[str, str]] = []

    class _FakeDeleteLLM:
        supports_voice_registry = True

        async def delete_voice(self, model_id: str, voice_name: str) -> None:
            del_calls.append((model_id, voice_name))
            if voice_name == "GoneVoice":
                raise HeylookHTTPStatusError("/v1/audio/voices", 404, "not found")

    removed = asyncio.run(
        delete_remote_voices(
            _FakeDeleteLLM(),
            [("m1", "Alpha"), ("m2", "alpha"), ("m1", "alpha"), ("m1", "GoneVoice")],
        )
    )
    assert del_calls == [("m1", "Alpha"), ("m2", "alpha"), ("m1", "GoneVoice")]
    assert removed == 2

    # plan_cleanup uses LOWER(cv.voice_id) = LOWER(rv.voice_name)
    orphan_sha = blobs.put_bytes(_make_wav_bytes(), kind="audio_isolated", mime_type="audio/wav", ext="wav")
    repo.upsert_registered_voice("custom-tts", "Dirk_Custom", source_blob_sha256=orphan_sha, origin="upload")
    with db.write_tx() as conn:
        conn.execute("UPDATE media_blobs SET created_at = '2000-01-01T00:00:00Z' WHERE sha256 = ?", (orphan_sha,))
        plan = plan_cleanup(conn, tmp_path / "blobs")
    assert ("custom-tts", "Dirk_Custom") in plan.remote_voices


def test_pass2a_polish_regressions(tmp_path: Path) -> None:
    # 1. HTTPTTSClient excludes decoupled sampling keys from global [tts] config when pre-2.0.425 strip is active.
    sent_payloads: list[dict[str, Any]] = []

    def _speech_handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=b"\x00\x00" * 160)

    async def _run_http_strip() -> None:
        cfg = TTSConfig(
            backend="heylook_audio",
            base_url="http://127.0.0.1:8080",
            temperature=0.8,
            subtalker_temperature=0.35,
            top_k=40,
            repetition_penalty=1.1,
        )
        client = HTTPTTSClient(cfg)
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_speech_handler), base_url="http://127.0.0.1:8080"
        )
        try:
            async for _ in client.synthesize_stream(
                "Hello there",
                voice="ryan",
                model="custom-tts",
                exclude_sampling_keys=DECOUPLED_SAMPLING_KEYS,
            ):
                pass
        finally:
            await client.aclose()

    asyncio.run(_run_http_strip())
    assert sent_payloads[0]["temperature"] == 0.8
    for k in DECOUPLED_SAMPLING_KEYS:
        assert k not in sent_payloads[0]

    # 2. resolve_xml_default_max_tokens does not clamp uncapped thinking (budget == 0)
    class _StubLLM:
        def get_cached_model_info(self, _mid: str) -> Any:
            return None

    assert (
        resolve_xml_default_max_tokens(
            _StubLLM(),
            "qwen4",
            config_max_tokens=None,
            min_tokens=512,
            preset_params={"enable_thinking": True, "thinking_budget_tokens": 0},
        )
        is None
    )
    assert (
        resolve_xml_default_max_tokens(
            _StubLLM(),
            "qwen4",
            config_max_tokens=None,
            min_tokens=512,
            preset_params={"enable_thinking": True},
            default_thinking_budget=0,
        )
        is None
    )
    assert (
        resolve_xml_default_max_tokens(
            _StubLLM(),
            "qwen4",
            config_max_tokens=None,
            min_tokens=512,
            preset_params={"enable_thinking": True, "thinking_budget_tokens": 256},
        )
        == 512
    )

    # 3. SpeechChunker Step-3 max_chars respects min_clause floor (skips "Oh," stub)
    ch = SpeechChunker(first_chunk_min_chars=24, min_chars=40, max_chars=80)
    ch._emitted_any = True
    out = ch.push("Oh, " + ("word " * 20))
    assert out and len(out[0]) >= 20

    # 4. Runaway backstop triggers on repeated [bracket] cues stripped to empty clean_delta
    class _BracketFloodLLM:
        def __init__(self) -> None:
            self.yielded = 0
            self.aborted_ids: set[str] = set()

        async def list_models(self) -> list[str]:
            return ["m"]

        async def stream_turn(self, **kw: Any) -> AsyncIterator[LLMStreamEvent]:
            req_id = str(kw.get("request_id") or "flood-1")
            yield LLMStreamEvent(kind="request_id", request_id=req_id)
            for _ in range(300):
                if req_id in self.aborted_ids:
                    yield LLMStreamEvent(kind="done")
                    return
                self.yielded += 1
                yield LLMStreamEvent(kind="text", text="[laughs] ")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            self.aborted_ids.add(req_id)
            return True

    async def _run_bracket_flood() -> None:
        llm_flood = _BracketFloodLLM()
        renderer = InProcessRendererClient(MockAvatarBackend())
        mgr = TurnManager(
            llm=llm_flood,
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=renderer,
            persona=DEFAULT_PERSONAS["dirk"],
            emit=lambda _ev: asyncio.sleep(0),
            max_spoken_chars=100,
        )
        try:
            await mgr.start_text_turn("Tell a joke")
            await mgr.wait_active_turn()
            assert len(llm_flood.aborted_ids) == 1
            assert llm_flood.yielded < 300
        finally:
            await renderer.aclose()

    asyncio.run(_run_bracket_flood())

    # 5. /audition with voice_mode="cloned_voice" on a custom_voice persona does not apply clone subtalker_temperature
    cfg = AppConfig().with_mock_mode()
    cfg.tts.backend = "heylook_audio"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "aud_clone")
    spy_tts = _SpyTTS()
    app.state.services.clients["tts"] = spy_tts
    app.state.services.llm.server_version = "2.0.431"  # type: ignore[misc]
    with TestClient(app) as client:
        res = client.post(
            "/api/characters/dirk/audition",
            json={"text": "Hello!", "voice_mode": "cloned_voice"},
        )
        assert res.status_code == 200
        assert "subtalker_temperature" not in spy_tts.calls[-1]

    # 6. parse_guided_synthesis Option-A: builtin with <tts_prosody> and no <tts_instruct> does not backfill instruct
    syn = parse_guided_synthesis(
        "<name>Milo</name><system_prompt>You are Milo.</system_prompt>"
        "<tts_prosody>warm=0.4, amused=0.3</tts_prosody>",
        idea="Friendly barista",
        available_speakers=["ryan", "aiden"],
        prosody_axes=["warm", "amused", "energetic"],
    )
    assert syn["tts_prosody"] == {"warm": 0.4, "amused": 0.3}
    assert syn["tts_instruct"] == ""

