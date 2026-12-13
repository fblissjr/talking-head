"""Tests for decoupled TTS sampling/seed controls and post-cut voice clip normalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import MockHeylookClient
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient, TTS_OVERRIDE_KEYS
from talking_head.config import AppConfig, TTSConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.ingest import normalize_voice_clip_pcm16, pick_clean_voice_clip
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend


def test_tts_config_sampling_defaults_and_bounds() -> None:
    cfg = TTSConfig()
    assert cfg.temperature is None
    assert cfg.top_k is None
    assert cfg.top_p is None
    assert cfg.subtalker_temperature is None
    assert cfg.subtalker_top_k is None
    assert cfg.subtalker_top_p is None
    assert cfg.repetition_penalty is None
    assert cfg.seed is None

    # Valid greedy subtalker + deterministic seed
    tuned = TTSConfig(
        temperature=0.7,
        top_k=30,
        top_p=0.9,
        subtalker_temperature=0.0,
        subtalker_top_k=0,
        subtalker_top_p=0.9,
        repetition_penalty=1.05,
        seed=42,
    )
    assert tuned.subtalker_temperature == 0.0
    assert tuned.seed == 42

    with pytest.raises(ValueError):
        TTSConfig(subtalker_temperature=-0.1)
    with pytest.raises(ValueError):
        TTSConfig(seed=-1)
    with pytest.raises(ValueError):
        TTSConfig(top_k=4096)


@pytest.mark.asyncio
async def test_http_tts_client_omits_unset_sampling_and_applies_precedence() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        pcm = (np.zeros(480, dtype="<i2")).tobytes()
        return httpx.Response(200, content=pcm, headers={"x-audio-sample-rate": "24000"})

    # 1. Default TTSConfig -> unset sampling fields stay omitted (compatible with older heylook)
    client_default = HTTPTTSClient(
        TTSConfig(backend="heylook_audio"),
        http_client=httpx.AsyncClient(
            base_url="http://heylook.test",
            transport=httpx.MockTransport(handler),
        ),
    )
    chunks = [c async for c in client_default.synthesize_stream("Hello there.")]
    assert chunks
    p0 = seen_payloads[-1]
    for field in (
        "temperature",
        "top_k",
        "top_p",
        "subtalker_temperature",
        "subtalker_top_k",
        "subtalker_top_p",
        "repetition_penalty",
        "seed",
    ):
        assert field not in p0

    # 2. Configured [tts] defaults flow into both stream and wav, and explicit kwargs override them
    client_tuned = HTTPTTSClient(
        TTSConfig(
            backend="heylook_audio",
            temperature=0.7,
            top_k=30,
            top_p=0.9,
            subtalker_temperature=0.25,
            subtalker_top_k=20,
            subtalker_top_p=0.85,
            repetition_penalty=1.05,
        ),
        http_client=httpx.AsyncClient(
            base_url="http://heylook.test",
            transport=httpx.MockTransport(handler),
        ),
    )
    _ = [c async for c in client_tuned.synthesize_stream("Turn one.")]
    p1 = seen_payloads[-1]
    assert p1["temperature"] == 0.7
    assert p1["top_k"] == 30
    assert p1["top_p"] == 0.9
    assert p1["subtalker_temperature"] == 0.25
    assert p1["subtalker_top_k"] == 20
    assert p1["subtalker_top_p"] == 0.85
    assert p1["repetition_penalty"] == 1.05
    assert "seed" not in p1

    # Explicit greedy subtalker_temperature=0.0 and seed=77 override [tts] defaults
    wav = await client_tuned.synthesize_wav(
        "Audition take.",
        subtalker_temperature=0.0,
        top_k=15,
        seed=77,
    )
    assert wav.startswith(b"RIFF")
    p2 = seen_payloads[-1]
    assert p2["temperature"] == 0.7
    assert p2["top_k"] == 15
    assert p2["subtalker_temperature"] == 0.0
    assert p2["seed"] == 77

    # 3. openai_compat never attaches heylook-only fields
    client_compat = HTTPTTSClient(
        TTSConfig(backend="openai_compat", temperature=0.7, subtalker_temperature=0.2, seed=42),
        http_client=httpx.AsyncClient(
            base_url="http://compat.test",
            transport=httpx.MockTransport(handler),
        ),
    )
    _ = [c async for c in client_compat.synthesize_stream("Compat test.")]
    p3 = seen_payloads[-1]
    assert "subtalker_temperature" not in p3
    assert "seed" not in p3
    assert "top_k" not in p3


def test_repository_to_persona_preserves_all_tts_override_keys(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    char = repo.create_character(
        name="Tuned",
        system_prompt="You are tuned.",
        engine_overrides={
            "qwen3_tts": {
                "language": "english",
                "temperature": 0.72,
                "top_k": 28,
                "top_p": 0.9,
                "subtalker_temperature": 0.0,
                "subtalker_top_k": 0,
                "subtalker_top_p": 0.85,
                "repetition_penalty": 1.08,
                "streaming_interval": 0.16,
                "seed": 1234,
                "ignored_unknown_key": "nope",
            }
        },
    )
    persona = repo.to_persona(char["id"])
    assert persona is not None
    for k in TTS_OVERRIDE_KEYS:
        assert k in persona.tts_overrides
    assert persona.tts_overrides["top_k"] == 28
    assert persona.tts_overrides["subtalker_temperature"] == 0.0
    assert persona.tts_overrides["subtalker_top_k"] == 0
    assert persona.tts_overrides["subtalker_top_p"] == 0.85
    assert persona.tts_overrides["seed"] == 1234
    assert "ignored_unknown_key" not in persona.tts_overrides


@pytest.mark.asyncio
async def test_turn_manager_forwards_extended_tts_overrides() -> None:
    async def emit(_ev: dict[str, Any]) -> None:
        return None

    persona = DEFAULT_PERSONAS["teacher"].model_copy(
        update={
            "tts_overrides": {
                "temperature": 0.7,
                "top_k": 32,
                "subtalker_temperature": 0.0,
                "subtalker_top_k": 16,
                "subtalker_top_p": 0.88,
                "seed": 99,
            }
        }
    )
    tts = MockTTSClient(sample_rate=24000, chunk_ms=160)
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    mgr = TurnManager(
        llm=MockHeylookClient(token_delay_s=0.002),
        stt=MockSTTClient(),
        tts=tts,
        renderer=renderer,
        emit=emit,
        persona=persona,
    )
    await renderer.connect(mgr.on_renderer_frame)
    await mgr.start_text_turn("Hi!")
    await mgr.wait_active_turn()

    assert tts.last_call["temperature"] == 0.7
    assert tts.last_call["top_k"] == 32
    assert tts.last_call["subtalker_temperature"] == 0.0
    assert tts.last_call["subtalker_top_k"] == 16
    assert tts.last_call["subtalker_top_p"] == 0.88
    assert tts.last_call["seed"] == 99


def test_audition_and_voice_design_routes_forward_seed_and_sampling_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import talking_head.orchestrator.app as app_mod

    tts_mock = MockTTSClient(sample_rate=24000, chunk_ms=160)
    monkeypatch.setattr(app_mod, "create_tts_client", lambda *_a, **_kw: tts_mock)

    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )
    with TestClient(app) as client:
        # Grab a built-in character id
        chars = client.get("/api/characters").json()["characters"]
        cid = chars[0]["id"]

        # Audition with explicit per-request seed + greedy subtalker override
        resp = client.post(
            f"/api/characters/{cid}/audition",
            json={
                "text": "Testing deterministic audition.",
                "temperature": 0.65,
                "top_k": 24,
                "subtalker_temperature": 0.0,
                "seed": 4242,
            },
        )
        assert resp.status_code == 200
        assert tts_mock.last_call["temperature"] == 0.65
        assert tts_mock.last_call["top_k"] == 24
        assert tts_mock.last_call["subtalker_temperature"] == 0.0
        assert tts_mock.last_call["seed"] == 4242

        # VoiceDesign preview with explicit seed
        vd = client.post(
            f"/api/characters/{cid}/voice-design",
            json={
                "instruct": "Warm calm narrator with crisp diction.",
                "sample_text": "Hello from the voice design lab.",
                "seed": 1337,
            },
        )
        assert vd.status_code == 200
        assert tts_mock.last_wav_call["seed"] == 1337


def test_post_cut_voice_clip_normalization_handles_off_window_loud_transient() -> None:
    sr = 24000
    # 20 s recording: quiet speech in [1.0..9.5 s] (amp ~0.04, RMS ~0.028)
    # and a loud full-scale clap/transient at t=15.0 s outside the chosen window.
    total = np.zeros(int(20.0 * sr), dtype=np.float32)
    t_speech = np.arange(int(8.5 * sr), dtype=np.float32) / sr
    total[int(1.0 * sr) : int(9.5 * sr)] = 0.04 * np.sin(2.0 * np.pi * 210.0 * t_speech)
    # Full-scale 20 ms clap far outside the speech segment
    total[int(15.0 * sr) : int(15.02 * sr)] = 0.99

    raw_pcm = np.clip(np.round(total * 32767.0), -32768.0, 32767.0).astype("<i2").tobytes()
    clip, meta = pick_clean_voice_clip(raw_pcm, sample_rate=sr)

    arr = np.frombuffer(clip, dtype="<i2").astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    # Quiet speech slice is normalized cleanly toward -18 dBFS (~0.125) without clipping
    assert 0.09 <= rms <= 0.14
    assert peak <= 0.90
    assert abs(meta["rms"] - rms) < 0.01

    # Pure near-silence must not be amplified into loud hiss
    silent = np.full(int(2.0 * sr), 2, dtype="<i2").tobytes()
    norm_silent = normalize_voice_clip_pcm16(silent, sample_rate=sr)
    assert norm_silent == silent
