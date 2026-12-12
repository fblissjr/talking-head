"""Regression tests for post-review security, reliability, and compatibility hardening."""

from __future__ import annotations

import asyncio
import base64
import fractions
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.clients.heylook import (
    HeylookModelInfo,
    LLMStreamEvent,
    select_best_stt_model,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, AuthConfig, OrchestratorConfig, RendererConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.dreamer import MemoryDreamer
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import CHARACTER_DRAFT_MIN_TOKENS
from talking_head.protocol import TurnMetrics
from talking_head.renderer.flashhead_backend import FlashHeadLiteBackend
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.transport import webrtc as webrtc_mod


def _make_trusted_app(tmp_path: Path):
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="rev-sec",
            admin_group="admins",
        ),
    ).with_mock_mode()
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def _hdrs(user: str, groups: str = "members", email: str = "") -> dict[str, str]:
    return {
        "X-Proxy-Secret": "rev-sec",
        "Remote-User": user,
        "Remote-Name": user.title(),
        "Remote-Groups": groups,
        "Remote-Email": email or f"{user}@example.com",
    }


def test_create_and_patch_character_scope_cloned_voice_id_in_trusted_proxy(tmp_path: Path) -> None:
    app = _make_trusted_app(tmp_path)
    with TestClient(app) as client:
        alice_hdrs = _hdrs("alice", "members")
        bob_hdrs = _hdrs("bob", "members")

        # Non-admin creates character directly with cloned_voice -> voice_id must be scoped
        r = client.post(
            "/api/characters",
            headers=alice_hdrs,
            json={
                "name": "Voice Bot",
                "system_prompt": "Be concise.",
                "voice_mode": "cloned_voice",
                "voice_id": "shared_voice",
            },
        )
        assert r.status_code == 200, r.text
        alice_char = r.json()
        alice_voice = alice_char["active_version"]["voice_id"]
        assert alice_voice.startswith(f"voice-bot_{alice_char['id'][:6]}_")
        assert alice_voice.endswith("shared_voice")

        # Partial PATCH updating only voice_id on an existing cloned_voice character still scopes it
        r2 = client.patch(
            f"/api/characters/{alice_char['id']}",
            headers=alice_hdrs,
            json={"row_version": alice_char["row_version"], "voice_id": "renamed_voice"},
        )
        assert r2.status_code == 200, r2.text
        updated = r2.json()
        assert updated["active_version"]["voice_id"].startswith(
            f"voice-bot_{alice_char['id'][:6]}_"
        )
        assert updated["active_version"]["voice_id"].endswith("renamed_voice")

        # Collision with another character's exact scoped voice_id fails 409 without creating an orphan
        admin_hdrs = _hdrs("boss", "admins")
        before_count = len(client.get("/api/characters", headers=admin_hdrs).json()["characters"])
        r3 = client.post(
            "/api/characters",
            headers=admin_hdrs,
            json={
                "name": "Voice Thief",
                "system_prompt": "Hi.",
                "voice_mode": "cloned_voice",
                "voice_id": updated["active_version"]["voice_id"],
            },
        )
        assert r3.status_code == 409
        after_count = len(client.get("/api/characters", headers=admin_hdrs).json()["characters"])
        assert after_count == before_count

        # Non-admin list_profiles hides other users' email/external_sub while preserving caller + admin view
        client.get("/api/me", headers=bob_hdrs)
        alice_profs = client.get("/api/profiles", headers=alice_hdrs).json()["profiles"]
        by_name = {p["display_name"]: p for p in alice_profs}
        assert "email" in by_name["Alice"]
        assert "email" not in by_name["Bob"]
        assert "external_sub" not in by_name["Bob"]

        admin_profs = client.get("/api/profiles", headers=admin_hdrs).json()["profiles"]
        admin_by_name = {p["display_name"]: p for p in admin_profs}
        assert "email" in admin_by_name["Bob"]
        assert "external_sub" in admin_by_name["Bob"]


def test_blob_hash_validation_content_disposition_and_ws_pcm_guard(tmp_path: Path) -> None:
    app = _make_trusted_app(tmp_path)
    blobs: BlobStore | None = None
    for r in app.routes:
        if getattr(r, "path", None) == "/api/blobs/{sha256}":
            for cell in r.endpoint.__closure__ or ():
                if isinstance(cell.cell_contents, BlobStore):
                    blobs = cell.cell_contents
                    break
    with TestClient(app) as client:
        assert blobs is not None
        sha_bin = blobs.put_bytes(b"\x01\x02\x03\x04", kind="audio_raw", mime_type="application/octet-stream", ext="bin")
        hdrs = _hdrs("alice", "admins")
        bad = client.get("/api/blobs/not-a-sha256", headers=hdrs)
        assert bad.status_code == 400

        ok = client.get(f"/api/blobs/{sha_bin}", headers=hdrs)
        assert ok.status_code == 200
        assert f'attachment; filename="{sha_bin}"' in ok.headers.get("content-disposition", "")

        with client.websocket_connect("/ws/session", headers=hdrs) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            # Malformed base64 on WS PCM handlers should emit error without dropping WS
            for mtype in ("audio_pcm", "calibrate_room"):
                ws.send_json({"type": mtype, "pcm16_b64": "!!!not-valid-b64!!!"})
                err = None
                for _ in range(40):
                    ev = ws.receive_json()
                    if ev.get("type") == "error":
                        err = ev
                        break
                assert err is not None, f"Did not receive error for {mtype}"
                assert mtype in err["message"]

            # Socket remains alive and responsive after malformed frames
            ws.send_json({"type": "text_turn", "text": "Still connected?"})
            seen_complete = False
            for _ in range(250):
                ev = ws.receive_json()
                if ev.get("type") == "turn_complete":
                    seen_complete = True
                    break
            assert seen_complete


@pytest.mark.asyncio
async def test_flashhead_gpu_lock_serializes_concurrent_calls_and_warmup_resets_default_key(
    tmp_path: Path,
) -> None:
    backend = FlashHeadLiteBackend(RendererConfig(backend="flashhead_lite"))
    backend._repo_dir = tmp_path
    backend._base_initialized = True
    backend._motion_frames_num = 0

    active = 0
    max_active = 0
    state_lock = threading.Lock()
    reset_calls: list[Any] = []

    class _FakeTensor:
        pass

    class _FakeVAE:
        def encode(self, _frames: Any) -> Any:
            return np.zeros((1, 4), dtype=np.float32)

    class _FakePipeline:
        target_h = 64
        target_w = 64
        device = "cpu"
        param_dtype = "float32"
        frame_num = 1
        vae = _FakeVAE()
        cond_image_dict: dict[str, Any] = {}
        cond_image_tensor_dict: dict[str, Any] = {}
        ref_img_latent_dict: dict[str, Any] = {"init_k": "lat"}

        def reset_person_name(self, name: Any = None) -> None:
            reset_calls.append(name)

    backend._pipeline = _FakePipeline()
    backend._default_pose_key = "init_k"

    def _slow_emb(_pipe: Any, _audio: Any, _s: int, _e: int) -> Any:
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.03)
        with state_lock:
            active -= 1
        return np.zeros((1, 4), dtype=np.float32)

    backend._fn_get_audio_embedding = _slow_emb
    backend._fn_run_pipeline = lambda _pipe, _emb: np.zeros((2, 64, 64, 3), dtype=np.uint8)
    backend._fn_get_base_data = lambda *_a, **_kw: None

    # Concurrent _infer_chunk_sync and _switch_pose_key_sync must never overlap on CUDA
    await asyncio.gather(
        asyncio.to_thread(backend._infer_chunk_sync, np.zeros(1600, dtype=np.float32), 2),
        asyncio.to_thread(backend._infer_chunk_sync, np.zeros(1600, dtype=np.float32), 2),
        asyncio.to_thread(backend._switch_pose_key_sync, "init_k"),
    )
    assert max_active == 1
    assert reset_calls == ["init_k"]


@pytest.mark.asyncio
async def test_dreamer_abort_active_preempts_before_turn_start(tmp_path: Path) -> None:
    db = Database(tmp_path / "dream_abort.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    prof = repo.ensure_default_profile()
    char = repo.create_character(name="Dirk", system_prompt="Be funny.", slug="dirk")
    repo.create_session(
        session_id="s-dream-preempt",
        profile_id=prof["id"],
        character_id=char["id"],
        character_version_id=char["active_version_id"],
    )
    repo.record_turn(
        turn_id="t-dream-preempt",
        session_id="s-dream-preempt",
        seq_num=1,
        character_version_id=char["active_version_id"],
        trigger_kind="text",
        user_text="I adopted a golden retriever named Sunny.",
        assistant_text="Adorable!",
        thinking_text="",
        status="completed",
        abort_reason=None,
        metrics=TurnMetrics(turn_id="t-dream-preempt", started_at_ms=0.0),
    )

    aborted_ids: list[str] = []
    dream_started = asyncio.Event()
    release_dream = asyncio.Event()

    class _SlowDreamLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            rid = str(kwargs.get("request_id") or "")
            if rid.startswith("th-dream-"):
                dream_started.set()
                try:
                    await asyncio.wait_for(release_dream.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
                yield LLMStreamEvent(kind="text", text="<none/>")
                yield LLMStreamEvent(kind="done", stop_reason="end_turn")
            else:
                yield LLMStreamEvent(kind="text", text="Hello there!")
                yield LLMStreamEvent(kind="done", stop_reason="end_turn")

        async def abort_request(self, request_id: str) -> None:
            aborted_ids.append(request_id)
            release_dream.set()

    llm = _SlowDreamLLM()
    dreamer = MemoryDreamer(
        repo=repo,
        llm=llm,
        model_getter=lambda: "mock-llm",
        is_busy_fn=lambda: False,
    )
    renderer = InProcessRendererClient(MockAvatarBackend())
    await renderer.connect(lambda _ev: asyncio.sleep(0))
    events: list[dict[str, Any]] = []

    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    tm = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=_emit,
        on_before_turn_start=dreamer.abort_active,
    )

    dream_task = asyncio.create_task(dreamer.dream(char["id"], profile_id=prof["id"]))
    await asyncio.wait_for(dream_started.wait(), timeout=2.0)

    await tm.start_text_turn("Hi Dirk!")
    await tm.wait_active_turn()
    dream_res = await dream_task

    assert len(aborted_ids) == 1
    assert aborted_ids[0].startswith("th-dream-")
    assert any(ev.get("type") == "turn_complete" for ev in events)
    assert dream_res.get("aborted") is True
    assert dream_res.get("deferred") is True
    assert dream_res["job"]["status"] == "failed"
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) is None

    # Next idle dream retries the previously aborted turns and advances the cursor
    retry_res = await dreamer.dream(char["id"], profile_id=prof["id"])
    assert retry_res.get("turns_scanned", 0) >= 1
    assert repo.get_last_dream_cursor(char["id"], prof["id"]) is not None

    await renderer.aclose()
    db.close()


def test_webrtc_nvenc_reformats_non_yuv420p_and_probe_is_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    webrtc_mod._NVENC_PROBED = None
    webrtc_mod._NVENC_PATCHED = False

    class _FakeCodec:
        width = 64
        height = 64
        bit_rate = 500_000
        pix_fmt = "yuv420p"
        framerate = None
        time_base = None
        max_b_frames = 0
        options: dict[str, str] = {}

        def open(self) -> None:
            pass

        def encode(self, frame: Any) -> list[bytes]:
            assert frame.format.name == "yuv420p"
            return [b"\x00\x00\x00\x01\x65ok"]

    monkeypatch.setattr(av, "codecs_available", {"h264_nvenc", "libx264"}, raising=False)
    monkeypatch.setattr(av.CodecContext, "create", staticmethod(lambda *_a, **_kw: _FakeCodec()))
    assert webrtc_mod.probe_nvenc_h264() is True

    import aiortc.codecs.h264 as h264_mod

    enc_mode = webrtc_mod.install_nvenc_h264_encoder()
    assert enc_mode == "h264_nvenc"

    enc = h264_mod.H264Encoder()
    rgb_frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")
    rgb_frame.pts = 10
    rgb_frame.time_base = fractions.Fraction(1, 25)
    pkts = list(enc._encode_frame(rgb_frame, True))
    assert not getattr(enc, "_nvenc_disabled", False)
    assert len(pkts) >= 1

    # Restore module state for downstream tests
    webrtc_mod._NVENC_PROBED = None
    webrtc_mod._NVENC_PATCHED = False


def test_select_best_stt_model_prefers_ane_parakeet_regardless_of_order() -> None:
    mlx_parakeet = HeylookModelInfo.from_api_dict(
        {
            "id": "parakeet-tdt-0.6b-v3",
            "capabilities": ["stt"],
            "engine": {"runtime": "mlx", "audio": {"compute": "gpu"}},
        }
    )
    ane_parakeet = HeylookModelInfo.from_api_dict(
        {
            "id": "parakeet-tdt-0.6b-v3_float16_static",
            "capabilities": ["stt"],
            "engine": {"runtime": {"value": "coreai-ane"}, "audio": {"compute": "ane"}},
        }
    )
    nemotron = HeylookModelInfo.from_api_dict(
        {
            "id": "nemotron-3.5-asr-streaming-0.6b-bf16",
            "capabilities": ["stt"],
        }
    )

    assert select_best_stt_model([mlx_parakeet, ane_parakeet, nemotron]).id == ane_parakeet.id  # type: ignore[union-attr]
    assert select_best_stt_model([ane_parakeet, mlx_parakeet, nemotron]).id == ane_parakeet.id  # type: ignore[union-attr]
    assert (
        select_best_stt_model(
            [mlx_parakeet, ane_parakeet, nemotron],
            resident=["parakeet-tdt-0.6b-v3"],
        ).id  # type: ignore[union-attr]
        == ane_parakeet.id
    )


def test_select_best_stt_model_prefers_ane_cohere_with_ane_parakeet_fallback() -> None:
    mlx_cohere = HeylookModelInfo.from_api_dict(
        {
            "id": "CohereLabs_cohere-transcribe-2.0-nano",
            "capabilities": ["stt"],
            "engine": {"runtime": "mlx", "audio": {"compute": "gpu"}},
        }
    )
    mlx_parakeet = HeylookModelInfo.from_api_dict(
        {
            "id": "parakeet-tdt-0.6b-v3",
            "capabilities": ["stt"],
            "engine": {"runtime": "mlx", "audio": {"compute": "gpu"}},
        }
    )
    ane_parakeet = HeylookModelInfo.from_api_dict(
        {
            "id": "parakeet-tdt-0.6b-v3_float16_static",
            "capabilities": ["stt"],
            "engine": {"runtime": {"value": "coreai-ane"}, "audio": {"compute": "ane"}},
        }
    )
    ane_cohere = HeylookModelInfo.from_api_dict(
        {
            "id": "cohere-transcribe-2.0-nano_q8_ane",
            "capabilities": ["stt"],
            "engine": {
                "runtime": {"value": "coreai-ane"},
                "audio": {"compute": "ane", "architecture": "coreai_cohere_asr_v2"},
            },
        }
    )
    nemotron = HeylookModelInfo.from_api_dict(
        {
            "id": "nemotron-3.5-asr-streaming-0.6b-bf16",
            "capabilities": ["stt"],
        }
    )

    assert select_best_stt_model([mlx_cohere, mlx_parakeet, ane_parakeet, ane_cohere, nemotron]).id == ane_cohere.id  # type: ignore[union-attr]
    assert select_best_stt_model([ane_cohere, ane_parakeet, mlx_cohere, mlx_parakeet, nemotron]).id == ane_cohere.id  # type: ignore[union-attr]
    assert (
        select_best_stt_model(
            [ane_parakeet, ane_cohere, mlx_cohere, mlx_parakeet, nemotron],
            resident=[ane_parakeet.id],
        ).id  # type: ignore[union-attr]
        == ane_cohere.id
    )
    # Without ANE Cohere, ANE Parakeet still beats MLX Cohere (even when resident) and MLX Parakeet
    assert (
        select_best_stt_model(
            [mlx_cohere, mlx_parakeet, ane_parakeet, nemotron],
            resident=[mlx_cohere.id],
        ).id  # type: ignore[union-attr]
        == ane_parakeet.id
    )


def test_audio_env_speakers_preserves_explicit_vad_toml_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    toml_path = tmp_path / "talking-head.toml"
    toml_path.write_text(
        "\n".join(
            [
                "[vad]",
                "silence_ms = 910",
                "barge_in_grace_ms = 420",
            ]
        ),
        encoding="utf-8",
    )
    from talking_head.config import load_config
    from talking_head.orchestrator import call_session as call_session_mod

    cfg = load_config(toml_path, load_tuned=False).with_mock_mode()
    seen_vad_cfgs: list[Any] = []
    orig_vad_cls = call_session_mod.TurnEndpointDetector

    def _capture_vad(vad_cfg: Any, **kwargs: Any) -> Any:
        seen_vad_cfgs.append(vad_cfg)
        return orig_vad_cls(vad_cfg, **kwargs)

    monkeypatch.setattr(call_session_mod, "TurnEndpointDetector", _capture_vad)
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert len(seen_vad_cfgs) == 1
            vad_cfg = seen_vad_cfgs[0]
            assert vad_cfg.silence_ms == 910
            assert vad_cfg.barge_in_grace_ms == 420

            # Sending "speakers" restores/preserves explicit TOML [vad] keys rather than wiping them
            ws.send_json({"type": "set_config", "audio_env": "speakers"})
            for _ in range(20):
                ev = ws.receive_json()
                if ev.get("type") == "config_updated":
                    break
            assert vad_cfg.silence_ms == 910
            assert vad_cfg.barge_in_grace_ms == 420

            # Switching to another preset ("headphones") applies preset values
            ws.send_json({"type": "set_config", "audio_env": "headphones"})
            for _ in range(20):
                ev = ws.receive_json()
                if ev.get("type") == "config_updated":
                    break
            assert vad_cfg.silence_ms == 600
            assert vad_cfg.barge_in_grace_ms == 50

            # Switching back to "speakers" restores explicit TOML [vad] keys again
            ws.send_json({"type": "set_config", "audio_env": "speakers"})
            for _ in range(20):
                ev = ws.receive_json()
                if ev.get("type") == "config_updated":
                    break
            assert vad_cfg.silence_ms == 910
            assert vad_cfg.barge_in_grace_ms == 420


def test_workshop_audition_uses_tts_config_voice_fallback_and_unsaved_custom_overrides(
    tmp_path: Path,
) -> None:
    from talking_head.clients.tts import TTSAudioChunk
    from talking_head.config import TTSConfig

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
        tts=TTSConfig(backend="mock", voice="ryan", sample_rate=24000),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    clients_dict: dict[str, Any] | None = None
    for r in app.routes:
        if getattr(r, "path", None) == "/api/characters/{character_id}/audition":
            for cell in r.endpoint.__closure__ or ():
                if isinstance(cell.cell_contents, dict) and "tts" in cell.cell_contents:
                    clients_dict = cell.cell_contents
                    break
    assert clients_dict is not None

    tts_calls: list[dict[str, Any]] = []

    async def _fake_synth_stream(text: str, **kwargs: Any) -> AsyncIterator[TTSAudioChunk]:
        tts_calls.append({"text": text, **kwargs})
        yield TTSAudioChunk(pcm16=b"\x00\x00" * 400, sample_rate=24000, text=text)

    clients_dict["tts"].synthesize_stream = _fake_synth_stream  # type: ignore[method-assign]

    with TestClient(app) as client:
        # Built-in Dirk has voice_id="default" -> should audition in config.tts.voice ("ryan")
        r1 = client.post("/api/characters/dirk/audition", json={"text": "Hello!"})
        assert r1.status_code == 200
        assert tts_calls[-1]["voice"] == "ryan"

        # Unsaved custom_voice overrides should take effect immediately without saving
        r2 = client.post(
            "/api/characters/dirk/audition",
            json={
                "text": "Preview line",
                "voice_mode": "custom_voice",
                "voice_id": "serena",
                "tts_instruct": "Crisp upbeat tone",
            },
        )
        assert r2.status_code == 200
        assert tts_calls[-1]["voice"] == "serena"
        assert tts_calls[-1]["instruct"] == "Crisp upbeat tone"

        # Cloned-voice character ignores arbitrary unsaved voice_id override unless switching to custom_voice
        created = client.post(
            "/api/characters",
            json={
                "name": "Clone Host",
                "system_prompt": "Hi.",
                "voice_mode": "cloned_voice",
                "voice_id": "saved_clone_v1",
            },
        ).json()
        r3 = client.post(
            f"/api/characters/{created['id']}/audition",
            json={"text": "Clone test", "voice_id": "spoofed_voice"},
        )
        assert r3.status_code == 200
        assert tts_calls[-1]["voice"] == "saved_clone_v1"

        # Switching cloned_voice character to custom_voice with cleared Voice ID ("")
        # resolves to "default" -> config.tts.voice ("ryan"), not the old clone voice ID.
        r4 = client.post(
            f"/api/characters/{created['id']}/audition",
            json={"text": "Cleared box", "voice_mode": "custom_voice", "voice_id": ""},
        )
        assert r4.status_code == 200
        assert tts_calls[-1]["voice"] == "ryan"


def test_ingest_media_uses_config_tts_sample_rate(tmp_path: Path) -> None:
    from talking_head.audio_utils import pcm16_to_wav_bytes
    from talking_head.clients.stt import STTResult
    from talking_head.config import TTSConfig

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
        tts=TTSConfig(backend="mock", sample_rate=16000),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    clients_dict: dict[str, Any] | None = None
    blobs: BlobStore | None = None
    for r in app.routes:
        if getattr(r, "path", None) == "/api/ingest/media":
            for cell in r.endpoint.__closure__ or ():
                if isinstance(cell.cell_contents, dict) and "stt" in cell.cell_contents:
                    clients_dict = cell.cell_contents
                elif isinstance(cell.cell_contents, BlobStore):
                    blobs = cell.cell_contents
    assert clients_dict is not None and blobs is not None

    stt_srs: list[int] = []

    async def _fake_stt(pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None) -> STTResult:
        stt_srs.append(sample_rate)
        return STTResult(text="clean test clip", latency_ms=5.0, backend="mock", model="mock")

    clients_dict["stt"].transcribe = _fake_stt  # type: ignore[method-assign]

    # 2 seconds of audible sine wave at 16 kHz so VAD picks a clean voice clip
    t = np.linspace(0, 2.0, 32000, endpoint=False)
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype("<i2").tobytes()
    wav = pcm16_to_wav_bytes(pcm, sample_rate=16000)

    with TestClient(app) as client:
        resp = client.post(
            "/api/ingest/media",
            params={"filename": "sample.wav", "transcribe": "true"},
            content=wav,
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert stt_srs == [16000]
        voice_sha = body["voice_clip"]["voice_ref_sha256"]
        meta = blobs.get_metadata(voice_sha)
        assert meta is not None and meta["sample_rate"] == 16000


def test_workshop_draft_uses_heylook_config_and_voice_design_clamps_by_model_policy(
    tmp_path: Path,
) -> None:
    from talking_head.audio_utils import pcm16_to_wav_bytes
    from talking_head.config import HeylookConfig, STTConfig, TTSConfig

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_tune_runtime=False, auto_dream_on_close=False),
        heylook=HeylookConfig(
            backend="heylook_messages",
            model="Qwen4-test",
            temperature=0.73,
            max_tokens=200,
            preload_on_start=False,
        ),
        stt=STTConfig(backend="mock"),
        tts=TTSConfig(backend="heylook_audio", model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"),
    )
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    llm_obj: Any = None
    clients_dict: dict[str, Any] | None = None
    for r in app.routes:
        if getattr(r, "path", None) == "/api/characters/{character_id}/voice-design":
            for cell in r.endpoint.__closure__ or ():
                if hasattr(cell.cell_contents, "stream_turn") and hasattr(cell.cell_contents, "_model_meta"):
                    llm_obj = cell.cell_contents
                elif isinstance(cell.cell_contents, dict) and "tts" in cell.cell_contents:
                    clients_dict = cell.cell_contents
    assert llm_obj is not None and clients_dict is not None

    llm_obj._model_meta["Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"] = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
            "capabilities": ["tts", "tts_instruct"],
            "engine": {
                "audio": {
                    "tts_model_type": "voice_design",
                    "supports_instruct": True,
                    "limits": {"max_instruct_chars": 40},
                }
            },
        }
    )

    draft_calls: list[dict[str, Any]] = []

    async def _fake_draft_stream(**kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        draft_calls.append(kwargs)
        yield LLMStreamEvent(
            kind="text",
            text="<name>Test</name><tagline>Tag</tagline><badge>T</badge><greeting>Hi</greeting><tts_instruct>Calm</tts_instruct><system_prompt>Hello.</system_prompt>",
        )
        yield LLMStreamEvent(kind="done", stop_reason="end_turn")

    vd_calls: list[dict[str, Any]] = []

    async def _fake_synth_wav(text: str, **kwargs: Any) -> bytes:
        vd_calls.append({"text": text, **kwargs})
        return pcm16_to_wav_bytes(b"\x00\x00" * 400, sample_rate=24000)

    llm_obj.stream_turn = _fake_draft_stream
    clients_dict["tts"].synthesize_wav = _fake_synth_wav  # type: ignore[method-assign]

    with TestClient(app) as client:
        r_draft = client.post("/api/workshop/draft", json={"idea": "Calm lighthouse keeper"})
        assert r_draft.status_code == 200
        assert draft_calls[-1]["temperature"] == pytest.approx(0.73)
        assert draft_calls[-1]["max_tokens"] == CHARACTER_DRAFT_MIN_TOKENS

        r_vd = client.post(
            "/api/characters/dirk/voice-design",
            json={"instruct": "X" * 90, "lock_to_base": False},
        )
        assert r_vd.status_code == 200
        assert len(vd_calls[-1]["instruct"]) == 40
        assert vd_calls[-1]["model"] == "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"


def test_ws_session_records_resolved_cloned_voice_tts_model_in_db(tmp_path: Path) -> None:
    from talking_head.config import HeylookConfig, STTConfig, StorageConfig, TTSConfig

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(
            default_persona="clone-star",
            auto_tune_runtime=False,
            auto_dream_on_close=False,
        ),
        storage=StorageConfig(save_conversations=True),
        heylook=HeylookConfig(backend="heylook_messages", model="Qwen4-test", preload_on_start=False),
        stt=STTConfig(backend="mock"),
        tts=TTSConfig(backend="mock", model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", voice="ryan"),
    )
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    llm_obj: Any = None
    db_obj: Database | None = None
    for r in app.routes:
        if getattr(r, "path", None) == "/api/characters":
            for cell in r.endpoint.__closure__ or ():
                if isinstance(cell.cell_contents, Repository):
                    db_obj = cell.cell_contents._db
        elif getattr(r, "path", None) == "/api/models":
            for cell in r.endpoint.__closure__ or ():
                if hasattr(cell.cell_contents, "_model_meta"):
                    llm_obj = cell.cell_contents
    assert llm_obj is not None and db_obj is not None

    llm_obj._model_meta["Qwen3-TTS-12Hz-1.7B-Base-bf16"] = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "capabilities": ["tts"],
            "engine": {"audio": {"tts_model_type": "base"}},
        }
    )

    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Clone Star",
                "slug": "clone-star",
                "system_prompt": "Be friendly.",
                "voice_mode": "cloned_voice",
                "voice_id": "clone_star_v1",
            },
        )
        assert created.status_code == 200

        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            sid = ready["session_id"]

        with db_obj.read_conn() as conn:
            row = conn.execute("SELECT active_tts_model FROM sessions WHERE id = ?", (sid,)).fetchone()
        assert row is not None
        assert row["active_tts_model"] == "Qwen3-TTS-12Hz-1.7B-Base-bf16"


@pytest.mark.asyncio
async def test_http_stt_client_abort_request_sends_delete_only_for_heylook_audio() -> None:
    import httpx
    from talking_head.clients.stt import HTTPSTTClient
    from talking_head.config import STTConfig

    seen: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"cancelled": True})

    transport = httpx.MockTransport(_handler)

    c_hl = HTTPSTTClient(STTConfig(backend="heylook_audio", base_url="http://mock.local"))
    await c_hl._client.aclose()
    c_hl._client = httpx.AsyncClient(base_url="http://mock.local", transport=transport)
    assert await c_hl.abort_request("th-abc-stt") is True
    assert seen == [("DELETE", "/v1/requests/th-abc-stt")]
    await c_hl.aclose()

    seen.clear()
    c_oa = HTTPSTTClient(STTConfig(backend="openai_compat", base_url="http://mock.local"))
    await c_oa._client.aclose()
    c_oa._client = httpx.AsyncClient(base_url="http://mock.local", transport=transport)
    assert await c_oa.abort_request("th-abc-stt") is False
    assert seen == []
    await c_oa.aclose()


@pytest.mark.asyncio
async def test_turn_manager_barge_in_aborts_inflight_stt_request() -> None:
    from talking_head.clients.heylook import MockHeylookClient
    from talking_head.clients.stt import STTResult

    stt_started = asyncio.Event()
    stt_499 = asyncio.Event()
    stt_aborted: list[str] = []

    class _SlowSTT:
        async def transcribe(
            self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
        ) -> STTResult:
            stt_started.set()
            await stt_499.wait()
            raise RuntimeError("STT failed (499): cancelled on server")

        async def abort_request(self, request_id: str) -> bool:
            stt_aborted.append(request_id)
            stt_499.set()
            await asyncio.sleep(0)
            return True

        async def aclose(self) -> None:
            return None

    renderer = InProcessRendererClient(MockAvatarBackend())
    await renderer.connect(lambda _ev: asyncio.sleep(0))
    events: list[dict[str, Any]] = []

    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    tm = TurnManager(
        llm=MockHeylookClient(),
        stt=_SlowSTT(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=_emit,
    )

    turn_id = await tm.start_audio_turn(b"\x00\x00" * 1600, sample_rate=16000)
    await asyncio.wait_for(stt_started.wait(), timeout=2.0)
    await tm.abort_active_turn(reason="vad_barge_in")
    await renderer.aclose()

    assert stt_aborted == [f"th-{turn_id}-stt"]
    assert tm._active_stt_req_id is None
    assert not any(ev.get("type") == "error" for ev in events)
    aborted_ev = next(ev for ev in events if ev.get("type") == "turn_aborted")
    assert aborted_ev["heylook_stt_req_id"] == f"th-{turn_id}-stt"


def test_silero_vad_enforces_rms_barge_in_gate_and_delays_soft_duck() -> None:
    from talking_head.config import VADConfig
    from talking_head.orchestrator.vad import SileroVADOnnx, TurnEndpointDetector

    class _AlwaysSpeechSilero:
        def run(self, _outputs, inputs):
            state = inputs["state"]
            return np.array([[0.96]], dtype=np.float32), state

    cfg = VADConfig(
        backend="energy",
        rms_threshold=0.022,
        barge_in_rms_multiplier=2.4,  # 0.0528 RMS gate during playback
        barge_in_min_speech_ms=280,
        silero_threshold=0.5,
        silero_barge_in_threshold=0.85,
        silence_ms=100,
        min_speech_ms=100,
    )
    vad = TurnEndpointDetector(
        cfg,
        sample_rate=16000,
        silero_runner=SileroVADOnnx(_AlwaysSpeechSilero()),
    )

    faint_echo_40ms = (np.ones(640, dtype="<i2") * 500).tobytes()  # RMS ~0.015 < 0.0528
    loud_40ms = (np.ones(640, dtype="<i2") * 4000).tobytes()  # RMS ~0.122 >= 0.0528
    silence_80ms = np.zeros(1280, dtype="<i2").tobytes()
    ghost_40ms = (np.ones(640, dtype="<i2") * 33).tobytes()  # RMS ~0.001 < 0.0055 idle floor
    normal_40ms = (np.ones(640, dtype="<i2") * 2600).tobytes()  # RMS ~0.079

    # 400 ms of amplitude-invariant Silero hits at faint AEC residual echo RMS -> ignored
    for _ in range(10):
        evs = vad.push_pcm16(faint_echo_40ms, speaking_playback=True)
        assert not any(e.kind in ("soft_duck", "speech_start") for e in evs)
        assert vad.is_speaking is False

    # Short 40 ms loud click during playback -> does NOT prematurely soft_duck or barge in
    evs_click = vad.push_pcm16(loud_40ms, speaking_playback=True)
    assert not any(e.kind in ("soft_duck", "speech_start") for e in evs_click)
    vad.push_pcm16(silence_80ms, speaking_playback=True)

    # Sustained 320 ms loud speech -> soft_duck after >= 80 ms, then speech_start at 280 ms
    saw_duck = False
    saw_start = False
    for idx in range(8):
        evs = vad.push_pcm16(loud_40ms, speaking_playback=True)
        if idx == 0:
            assert not any(e.kind == "soft_duck" for e in evs)
        if any(e.kind == "soft_duck" for e in evs):
            saw_duck = True
        if any(e.kind == "speech_start" for e in evs):
            saw_start = True
            assert saw_duck is True
    assert saw_duck is True
    assert saw_start is True
    assert vad.is_speaking is True

    # Idle: faint echo ghost is blocked, normal speech triggers immediately
    vad.reset()
    evs_ghost = vad.push_pcm16(ghost_40ms, speaking_playback=False)
    assert not any(e.kind == "speech_start" for e in evs_ghost)
    evs_norm = vad.push_pcm16(normal_40ms, speaking_playback=False)
    assert any(e.kind == "speech_start" for e in evs_norm)


def test_ptt_audio_env_drops_unheld_mic_frames(tmp_path: Path) -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    loud_200ms = base64.b64encode((np.ones(3200, dtype="<i2") * 5000).tobytes()).decode("ascii")

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            ws.send_json({"type": "set_config", "audio_env": "ptt"})
            for _ in range(30):
                if ws.receive_json().get("type") == "config_updated":
                    break

            # Continuous WebRTC/WS mic frames while PTT is NOT held must never trigger VAD or turn_start
            for _ in range(5):
                ws.send_json({"type": "audio_pcm", "pcm16_b64": loud_200ms})
            ws.send_json({"type": "reset_history"})
            while True:
                ev = ws.receive_json()
                assert ev.get("type") not in ("vad_speech_start", "vad_utterance_ready", "turn_start")
                if ev.get("type") == "history_cleared":
                    break

            # Holding PTT buffers and submits the turn cleanly on ptt_end
            ws.send_json({"type": "ptt_start"})
            ws.send_json({"type": "audio_pcm", "pcm16_b64": loud_200ms})
            ws.send_json({"type": "ptt_end"})

            seen_types: list[str] = []
            for _ in range(2500):
                ev = ws.receive_json()
                t = str(ev.get("type") or "")
                seen_types.append(t)
                if t == "turn_complete":
                    break
            assert "turn_start" in seen_types
            assert "turn_complete" in seen_types


def test_media_sync_bridge_abort_without_turn_id_blocks_trailing_frames() -> None:
    from talking_head.protocol import RenderedFrameEvent

    bridge = webrtc_mod.MediaSyncBridge(target_fps=25, default_size=(32, 32))
    pcm40 = base64.b64encode((np.ones(960, dtype="<i2") * 8000).tobytes()).decode("ascii")
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t-tail",
            chunk_index=0,
            frame_index=0,
            pts_ms=0.0,
            duration_ms=40.0,
            jpeg_b64="",
            pcm16_b64=pcm40,
            sample_rate=24000,
            render_ms=1.0,
            fps=25.0,
            is_idle=False,
        )
    )
    assert bridge.queued_audio_packets > 0

    bridge.abort(None)
    assert bridge.queued_audio_packets == 0

    # Trailing chunk for the aborted turn arriving after turn_complete must remain blocked
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t-tail",
            chunk_index=1,
            frame_index=1,
            pts_ms=40.0,
            duration_ms=40.0,
            jpeg_b64="",
            pcm16_b64=pcm40,
            sample_rate=24000,
            render_ms=1.0,
            fps=25.0,
            is_idle=False,
        )
    )
    assert bridge.queued_audio_packets == 0


def test_default_personas_friendly_named_no_therapist_and_dirk_default(tmp_path: Path) -> None:
    from talking_head.config import OrchestratorConfig
    from talking_head.protocol import DEFAULT_PERSONAS

    assert OrchestratorConfig().default_persona == "dirk"
    assert "therapist" not in DEFAULT_PERSONAS
    assert "interviewer" in DEFAULT_PERSONAS
    assert DEFAULT_PERSONAS["interviewer"].name == "Brad Miller"
    for slug, persona in DEFAULT_PERSONAS.items():
        assert "(AI " not in persona.name, slug
        assert persona.name != "Deadpan Engineer", slug

    db = Database(tmp_path / "talking_head.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    try:
        repo.seed_defaults()
        # Simulate a legacy database that still has an active built-in therapist character,
        # plus one user-edited character whose active version must NOT be overwritten.
        with db.write_tx() as conn:
            conn.execute(
                "INSERT INTO characters(id, slug, display_name, active_version_id, is_builtin, tags_json, memory_enabled, row_version, created_at, updated_at) "
                "VALUES ('therapist', 'therapist', 'Dr. Vance (AI Therapist)', 'ver-therapist-1', 1, '[\"builtin\"]', 1, 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO character_inputs(id, character_id, input_kind, raw_idea_text, created_at) "
                "VALUES ('in-therapist-builtin', 'therapist', 'builtin', 'legacy', '2026-01-01T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO character_versions(id, character_id, version_num, source_input_id, change_note, name, tagline, badge, system_prompt, voice_mode, voice_id, engine_overrides_json, created_at) "
                "VALUES ('ver-therapist-1', 'therapist', 1, 'in-therapist-builtin', 'Seeded built-in persona', 'Dr. Vance (AI Therapist)', 'legacy', 'THERAPIST', 'You are Dr. Vance.', 'custom_voice', 'default', '{}', '2026-01-01T00:00:00Z')"
            )
        dirk = repo.get_character("dirk")
        assert dirk is not None
        repo.patch_character(
            dirk["id"],
            row_version=dirk["row_version"],
            updates={"system_prompt": "Custom Dirk kept untouched"},
        )

        repo.seed_defaults()

        active = {c["slug"]: c for c in repo.list_characters()}
        assert "therapist" not in active
        assert "interviewer" in active
        assert active["interviewer"]["display_name"] == "Brad Miller"
        assert active["dirk"]["active_version"]["system_prompt"] == "Custom Dirk kept untouched"
        assert active["skeptic"]["display_name"] == "Sam Patel"
    finally:
        db.close()


def test_dumb_mode_modifies_prompt_and_llm_runtime_knobs(tmp_path: Path) -> None:
    from talking_head.prompts import DUMB_AI_MODE_RULES, VOICE_CALL_RULES, build_system_prompt

    normal_prompt = build_system_prompt("You are Ms. Sterling.")
    dumb_prompt = build_system_prompt("You are Ms. Sterling.", dumb_mode=True)
    assert DUMB_AI_MODE_RULES not in normal_prompt
    assert DUMB_AI_MODE_RULES in dumb_prompt
    assert dumb_prompt.index(DUMB_AI_MODE_RULES) < dumb_prompt.index(VOICE_CALL_RULES)

    async def _run_mgr() -> None:
        calls: list[dict[str, Any]] = []

        class _SpyLLM:
            async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
                calls.append(kwargs)
                yield LLMStreamEvent(kind="text", text="Seven comes after Tuesday!")
                yield LLMStreamEvent(kind="usage", usage={})

            async def abort_request(self, _req_id: str) -> None:
                return None

            async def aclose(self) -> None:
                return None

        renderer = InProcessRendererClient(MockAvatarBackend())
        await renderer.connect(lambda _ev: asyncio.sleep(0))
        mgr = TurnManager(
            llm=_SpyLLM(),  # type: ignore[arg-type]
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=renderer,
            emit=lambda _ev: asyncio.sleep(0),
            thinking_enabled=True,
            reasoning_effort="medium",
            layer_contrast=0.65,
            temperature=0.7,
            dumb_mode=True,
        )
        await mgr.start_text_turn("What comes after Tuesday?")
        await mgr.wait_active_turn()
        await renderer.aclose()

        assert len(calls) == 1
        assert DUMB_AI_MODE_RULES in calls[0]["system_prompt"]
        assert calls[0]["thinking_enabled"] is False
        assert calls[0]["reasoning_effort"] is None
        assert calls[0]["layer_contrast"] is None
        assert calls[0]["temperature"] >= 1.05

    asyncio.run(_run_mgr())

    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        interviewer = client.get("/api/characters/interviewer").json()
        patched = client.patch(
            f"/api/characters/{interviewer['id']}",
            json={"row_version": interviewer["row_version"], "dumb_mode": True},
        )
        assert patched.status_code == 200
        assert patched.json()["active_version"]["extras"]["dumb_mode"] is True

        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["persona"]["id"] == "dirk"
            assert ready["dumb_mode"] is False

            # Switching to a character saved with dumb_mode=True enables it automatically
            ws.send_json({"type": "set_config", "character_id": "interviewer"})
            for _ in range(30):
                ev = ws.receive_json()
                if ev.get("type") == "config_updated":
                    assert ev["persona"]["id"] == "interviewer"
                    assert ev["dumb_mode"] is True
                    break

            # Live session toggle turns Dumb AI ON and carries across character switches
            ws.send_json({"type": "set_config", "dumb_mode": True})
            for _ in range(30):
                ev = ws.receive_json()
                if ev.get("type") == "config_updated":
                    assert ev["dumb_mode"] is True
                    break

            ws.send_json({"type": "set_config", "character_id": "teacher"})
            for _ in range(30):
                ev = ws.receive_json()
                if ev.get("type") == "config_updated":
                    assert ev["persona"]["id"] == "teacher"
                    assert ev["dumb_mode"] is True
                    break


def test_ptt_trigger_kind_and_cancel_calibrate_room(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "ptt_cal_data",
    )
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"

            ws.send_json({"type": "start_calibrate_room", "duration_ms": 1500})
            ws.send_json({"type": "cancel_calibrate_room"})

            pcm_b64 = base64.b64encode(b"\x01\x00" * 3200).decode("ascii")
            ws.send_json({"type": "ptt_start"})
            ws.send_json({"type": "audio_pcm", "pcm16_b64": pcm_b64})
            ws.send_json({"type": "ptt_end"})
            seen_types: list[str] = []
            turn_start = None
            for _ in range(400):
                ev = ws.receive_json()
                etype = str(ev.get("type"))
                if etype == "frame":
                    continue
                seen_types.append(etype)
                if etype == "turn_start":
                    turn_start = ev
                if etype == "turn_complete":
                    break
            assert turn_start is not None
            assert turn_start.get("trigger_kind") == "ptt"
            assert "turn_complete" in seen_types


def test_patch_llm_temperature_null_clears_and_post_characters_validation(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "char_val_data",
    )
    with TestClient(app) as client:
        bad_blob = client.post(
            "/api/characters",
            json={"name": "Bad", "primary_portrait_sha256": "deadbeef" * 8, "system_prompt": "Hi."},
        )
        assert bad_blob.status_code == 400

        reserved = client.post(
            "/api/characters",
            json={
                "name": "Reserved",
                "heylook_preset_name": "Talking Head System: Character Draft",
                "system_prompt": "Hi.",
            },
        )
        assert reserved.status_code == 400

        created = client.post(
            "/api/characters",
            json={
                "name": "Temp Toggle",
                "system_prompt": "You are Temp Toggle.",
                "llm_temperature": 0.45,
            },
        )
        assert created.status_code == 200
        body = created.json()
        assert body["active_version"]["engine_overrides"]["llm"]["temperature"] == pytest.approx(0.45)

        cleared = client.patch(
            f"/api/characters/{body['id']}",
            json={
                "row_version": body["row_version"],
                "llm_temperature": None,
            },
        )
        assert cleared.status_code == 200
        c_body = cleared.json()
        assert "llm" not in (c_body["active_version"].get("engine_overrides") or {})
