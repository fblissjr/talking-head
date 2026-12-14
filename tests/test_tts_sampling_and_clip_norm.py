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

        # Save a per-character override, then verify omitted fields keep it while explicit
        # JSON null clears it for an unsaved Workshop "Clear + Test voice" preview.
        row_ver = chars[0]["row_version"]
        p_resp = client.patch(
            f"/api/characters/{cid}",
            json={
                "row_version": row_ver,
                "tts_overrides": {"subtalker_temperature": 0.25, "seed": 77},
            },
        )
        assert p_resp.status_code == 200
        r_keep = client.post(f"/api/characters/{cid}/audition", json={"text": "Keep saved."})
        assert r_keep.status_code == 200
        assert tts_mock.last_call["subtalker_temperature"] == 0.25
        assert tts_mock.last_call["seed"] == 77

        r_clear = client.post(
            f"/api/characters/{cid}/audition",
            json={"text": "Preview cleared.", "subtalker_temperature": None, "seed": None},
        )
        assert r_clear.status_code == 200
        assert tts_mock.last_call["subtalker_temperature"] is None
        assert tts_mock.last_call["seed"] is None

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


def test_character_create_patch_tts_overrides_and_voice_upload_normalization(tmp_path: Path) -> None:
    import base64
    import io
    import wave

    from talking_head.audio_utils import pcm16_to_wav_bytes

    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )
    with TestClient(app) as client:
        # 1. Create with valid tts_overrides + instruct
        created = client.post(
            "/api/characters",
            json={
                "name": "VoiceLab",
                "system_prompt": "You are VoiceLab.",
                "tts_instruct": "Warm calm narrator",
                "tts_overrides": {
                    "temperature": 0.7,
                    "top_k": 30,
                    "subtalker_temperature": 0.25,
                    "seed": 42,
                },
            },
        )
        assert created.status_code == 200
        ch = created.json()
        cid = ch["id"]
        qtts = (ch["active_version"].get("engine_overrides") or {}).get("qwen3_tts") or {}
        assert qtts["instruct"] == "Warm calm narrator"
        assert qtts["temperature"] == 0.7
        assert qtts["top_k"] == 30
        assert qtts["subtalker_temperature"] == 0.25
        assert qtts["seed"] == 42

        # 2. Invalid tts_overrides value -> 422
        bad = client.patch(
            f"/api/characters/{cid}",
            json={
                "row_version": ch["row_version"],
                "tts_overrides": {"subtalker_temperature": -0.5},
            },
        )
        assert bad.status_code == 422

        # 3. Patch: update subtalker_temperature to greedy 0.0 and clear seed
        patched = client.patch(
            f"/api/characters/{cid}",
            json={
                "row_version": ch["row_version"],
                "tts_overrides": {"subtalker_temperature": 0.0, "seed": None},
            },
        )
        assert patched.status_code == 200
        ch2 = patched.json()
        qtts2 = (ch2["active_version"].get("engine_overrides") or {}).get("qwen3_tts") or {}
        assert qtts2["instruct"] == "Warm calm narrator"
        assert qtts2["top_k"] == 30
        assert qtts2["subtalker_temperature"] == 0.0
        assert "seed" not in qtts2

        # 4. Clear all tts_overrides with {} while preserving instruct
        cleared = client.patch(
            f"/api/characters/{cid}",
            json={"row_version": ch2["row_version"], "tts_overrides": {}},
        )
        assert cleared.status_code == 200
        ch3 = cleared.json()
        qtts3 = (ch3["active_version"].get("engine_overrides") or {}).get("qwen3_tts") or {}
        assert qtts3["instruct"] == "Warm calm narrator"
        assert "top_k" not in qtts3
        assert "subtalker_temperature" not in qtts3

        # 5. Direct quiet stereo WAV upload on /voice -> folded to mono and normalized to ~-18 dBFS
        sr = 24000
        t = np.arange(int(3.0 * sr), dtype=np.float32) / sr
        mono = 0.03 * np.sin(2.0 * np.pi * 220.0 * t)
        stereo = np.stack([mono, mono], axis=1)
        stereo_pcm = np.clip(np.round(stereo * 32767.0), -32768.0, 32767.0).astype("<i2").tobytes()
        stereo_wav = pcm16_to_wav_bytes(stereo_pcm, sample_rate=sr, channels=2)
        up = client.post(
            f"/api/characters/{cid}/voice",
            json={
                "row_version": ch3["row_version"],
                "wav_b64": base64.b64encode(stereo_wav).decode("ascii"),
                "ref_text": "Direct recording sample.",
                "register_on_heylook": False,
            },
        )
        assert up.status_code == 200
        sha = up.json()["active_version"]["voice_ref_sha256"]
        assert sha
        # Read saved WAV from blob store and verify mono + normalized RMS
        saved_paths = list((tmp_path / "data" / "blobs").rglob(f"{sha}*.wav"))
        assert saved_paths
        with wave.open(io.BytesIO(saved_paths[0].read_bytes()), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == sr
            arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr)))
        assert 0.09 <= rms <= 0.14


def test_ingest_transparent_png_alpha_face_sharpness_and_receipt_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image
    import talking_head.ingest as ingest_mod

    # 1. Transparent PNG with bright-green garbage RGB under alpha=0 must composite onto neutral gray
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    rgba[:, :, :3] = (0, 255, 0)  # hidden bright green where alpha == 0
    rgba[32:96, 32:96, :] = (200, 120, 80, 255)  # opaque center patch
    png_path = tmp_path / "avatar_alpha.png"
    Image.fromarray(rgba, mode="RGBA").save(png_path)
    bgr = ingest_mod._load_image_bgr(png_path)
    assert bgr is not None
    # Corner pixel (alpha=0) is neutral gray (128, 128, 128), NOT black or hidden green
    assert tuple(int(c) for c in bgr[4, 4]) == (128, 128, 128)
    # Center opaque pixel preserves RGB=(200, 120, 80) -> BGR=(80, 120, 200)
    assert tuple(int(c) for c in bgr[64, 64]) == (80, 120, 200)

    # 2. _score_frame measures sharpness inside the detected face_box rather than sharp background
    face_box = (80, 80, 80, 80)
    monkeypatch.setattr(ingest_mod, "detect_primary_face", lambda _bgr: face_box)
    # Frame A: sharp checkerboard inside face_box, flat smooth background
    frame_sharp_face = np.full((240, 240, 3), 128, dtype=np.uint8)
    yy, xx = np.indices((80, 80))
    checker = (((xx // 4) + (yy // 4)) % 2 * 180 + 40).astype(np.uint8)
    frame_sharp_face[80:160, 80:160, :] = checker[:, :, None]

    # Frame B: blurry flat face_box, ultra-sharp checkerboard background
    frame_sharp_bg = np.full((240, 240, 3), 128, dtype=np.uint8)
    yy2, xx2 = np.indices((240, 240))
    bg_checker = (((xx2 // 2) + (yy2 // 2)) % 2 * 200 + 25).astype(np.uint8)
    frame_sharp_bg[:, :, :] = bg_checker[:, :, None]
    frame_sharp_bg[80:160, 80:160, :] = 128

    score_a, _, sharp_a = ingest_mod._score_frame(frame_sharp_face)
    score_b, _, sharp_b = ingest_mod._score_frame(frame_sharp_bg)
    assert sharp_a > sharp_b * 10.0
    assert score_a > score_b

    # 3. pick_clean_voice_clip populates receipt metadata (source_duration_s, gain_db, normalized)
    sr = 24000
    t = np.arange(int(12.0 * sr), dtype=np.float32) / sr
    quiet_pcm = np.clip(np.round(0.025 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0), -32768, 32767).astype("<i2").tobytes()
    _clip_q, meta_q = pick_clean_voice_clip(quiet_pcm, sample_rate=sr, max_s=8.0, target_s=8.0)
    assert meta_q["source_duration_s"] == pytest.approx(12.0, abs=0.05)
    assert meta_q["normalized"] is True
    assert meta_q["gain_db"] > 12.0

    # Already-leveled clip stays passthrough (gain_db == 0.0, normalized == False)
    leveled_pcm = np.clip(np.round(0.175 * np.sin(2.0 * np.pi * 220.0 * t[: int(5.0 * sr)]) * 32767.0), -32768, 32767).astype("<i2").tobytes()
    _clip_l, meta_l = pick_clean_voice_clip(leveled_pcm, sample_rate=sr)
    assert meta_l["source_duration_s"] == pytest.approx(5.0, abs=0.05)
    assert meta_l["normalized"] is False
    assert meta_l["gain_db"] == 0.0


def test_ingest_media_skips_redundant_demux_for_pure_audio_and_pure_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import talking_head.orchestrator.routes.workshop as workshop_route
    from PIL import Image
    from talking_head.audio_utils import pcm16_to_wav_bytes

    portrait_calls = 0
    audio_calls = 0
    orig_portrait = workshop_route.extract_portrait_candidates
    orig_audio = workshop_route.extract_audio_pcm16_with_stats

    def _spy_portrait(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal portrait_calls
        portrait_calls += 1
        return orig_portrait(*args, **kwargs)

    def _spy_audio(*args: Any, **kwargs: Any) -> tuple[bytes, float]:
        nonlocal audio_calls
        audio_calls += 1
        return orig_audio(*args, **kwargs)

    monkeypatch.setattr(workshop_route, "extract_portrait_candidates", _spy_portrait)
    monkeypatch.setattr(workshop_route, "extract_audio_pcm16_with_stats", _spy_audio)

    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "data",
    )
    with TestClient(app) as client:
        # Pure image upload -> must NOT invoke extract_audio_pcm16_with_stats
        img_buf = io.BytesIO()
        Image.new("RGB", (256, 256), (110, 130, 150)).save(img_buf, format="PNG")
        r_img = client.post(
            "/api/ingest/media",
            params={"filename": "photo.png", "transcribe": "false"},
            content=img_buf.getvalue(),
        )
        assert r_img.status_code == 200
        assert portrait_calls == 1
        assert audio_calls == 0

        # Quiet pure WAV upload (amp=0.025 -> RMS ~0.0177, needs ~+17 dB total boost across
        # stage-1 float32 pre-gain + stage-2 post-cut normalization) -> reports full end-to-end gain_db
        sr = 24000
        t = np.arange(int(3.0 * sr), dtype=np.float32) / sr
        wav = pcm16_to_wav_bytes(
            np.clip(np.round(0.025 * np.sin(2.0 * np.pi * 220.0 * t) * 32767.0), -32768, 32767).astype("<i2").tobytes(),
            sample_rate=sr,
        )
        r_aud = client.post(
            "/api/ingest/media",
            params={"filename": "voice.wav", "transcribe": "false"},
            content=wav,
        )
        assert r_aud.status_code == 200
        assert portrait_calls == 1
        assert audio_calls == 1
        vc = r_aud.json()["voice_clip"]
        assert vc["source_duration_s"] == pytest.approx(3.0, abs=0.05)
        assert vc["normalized"] is True
        assert 15.0 <= vc["gain_db"] <= 20.1

        # Saving that ingested clip onto a character exposes persisted voice_ref_meta on reopen
        created = client.post(
            "/api/characters",
            json={"name": "Receipt Tester", "system_prompt": "Be concise."},
        ).json()
        reg = client.post(
            f"/api/characters/{created['id']}/voice",
            json={
                "row_version": created["row_version"],
                "voice_ref_sha256": vc["voice_ref_sha256"],
                "ref_text": "Hello test.",
                "register_on_heylook": False,
            },
        )
        assert reg.status_code == 200
        reopened = client.get(f"/api/characters/{created['id']}").json()
        ref_meta = reopened["active_version"].get("voice_ref_meta") or {}
        assert ref_meta["duration_s"] == pytest.approx(vc["duration_s"], abs=0.05)
        assert ref_meta["gain_db"] == pytest.approx(vc["gain_db"], abs=0.1)
        assert ref_meta["normalized"] is True

