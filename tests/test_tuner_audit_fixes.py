"""Regression tests for tuner & config overlay audit fixes."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head import tuner
from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    select_best_tts_model,
)
from talking_head.clients.tts import probe_tts_stream
from talking_head.config import AppConfig, HeylookConfig, load_config
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.call_registry import CallRegistry


def test_empty_model_string_in_user_toml_does_not_block_tuned_overlay_or_autorank(
    tmp_path: Path,
) -> None:
    user_toml = tmp_path / "talking-head.toml"
    tuned_toml = tmp_path / "talking-head.tuned.toml"
    user_toml.write_text(
        '[heylook]\nbase_url = "https://example.local"\nmodel = ""\n'
        '[stt]\nmodel = ""\n'
        '[tts]\nmodel = ""\n',
        encoding="utf-8",
    )
    tuned_toml.write_text(
        '[heylook]\nmodel = "Qwen4-35B-A3B-MLX-8bit-e4bit"\n'
        '[stt]\nmodel = "cohere-transcribe-2.0-nano_q8_ane"\n'
        '[tts]\nmodel = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"\n',
        encoding="utf-8",
    )

    cfg = load_config(user_toml)
    assert cfg.is_explicit("heylook", "model") is False
    assert cfg.is_explicit("stt", "model") is False
    assert cfg.is_explicit("tts", "model") is False
    assert cfg.heylook.model == "Qwen4-35B-A3B-MLX-8bit-e4bit"
    assert cfg.stt.model == "cohere-transcribe-2.0-nano_q8_ane"
    assert cfg.tts.model == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"


def test_layer1_replaces_builtin_default_stt_and_tts_models_even_when_listed_on_server() -> None:
    cfg = AppConfig()
    # Both legacy Pydantic defaults exist alongside better models on the server.
    prof = tuner.RuntimeProfile(
        audio_on_heylook=True,
        audio_stt_models=[
            "mlx-community/parakeet-tdt-0.6b-v3",
            "cohere-transcribe-2.0-nano_q8_ane",
        ],
        audio_tts_models=[
            "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        ],
        recommended_stt_model="cohere-transcribe-2.0-nano_q8_ane",
        recommended_tts_model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
    )
    applied = tuner.apply_runtime_profile(cfg, prof)
    assert cfg.stt.model == "cohere-transcribe-2.0-nano_q8_ane"
    assert cfg.tts.model == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    assert applied["stt.model"] == "cohere-transcribe-2.0-nano_q8_ane"
    assert applied["tts.model"] == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"


def test_default_image_plan_includes_16_9_and_probe_uses_exact_aspect_dims() -> None:
    assert (1280, 720) in tuner.DEFAULT_IMAGE_PLAN_SIZES
    plan = {
        "images": [
            {"size": [640, 480], "recommended": [576, 448], "recommended_tokens": 252},
            {"size": [1280, 720], "recommended": [672, 384], "recommended_tokens": 252},
        ]
    }
    edge, tok = tuner.choose_vision_edge_from_plan(plan, max_tokens_budget=260)
    assert edge == 672 and tok == 252

    w, h = tuner._choose_probe_image_dims(plan, max_tokens_budget=260)
    assert (w, h) == (672, 384)
    b64 = tuner._make_probe_jpeg_b64(w, variant=0, height=h)
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert im.size == (672, 384)


@pytest.mark.asyncio
async def test_probe_conversation_retains_images_in_history_and_expands_thinking_ceiling() -> None:
    seen_payloads: list[dict[str, Any]] = []

    class _FakeLLM:
        def __init__(self) -> None:
            self._cfg = HeylookConfig(thinking_budget_tokens=256)

        async def stream_turn(self, **kwargs: Any):
            seen_payloads.append(
                {
                    "messages": [dict(m) for m in kwargs["messages"]],
                    "image_b64": kwargs.get("image_b64"),
                    "max_tokens": kwargs.get("max_tokens"),
                    "thinking_enabled": kwargs.get("thinking_enabled"),
                }
            )
            from talking_head.clients.heylook import LLMStreamEvent

            yield LLMStreamEvent(kind="text", text="Got it.")
            yield LLMStreamEvent(kind="performance", performance={"generation_tps": 55.0})

    llm = _FakeLLM()
    await tuner._probe_conversation(
        llm,  # type: ignore[arg-type]
        model="m1",
        thinking_enabled=False,
        images=("IMG_0", "IMG_1", None),
        max_retained_media_turns=2,
    )
    assert len(seen_payloads) == 3
    # Turn 1: [user0(IMG_0)]
    assert seen_payloads[0]["messages"][0].get("image_b64") == "IMG_0"
    assert seen_payloads[0]["image_b64"] is None
    # Turn 2: [user0(IMG_0), asst0, user1(IMG_1)] — BOTH images retained in history!
    assert seen_payloads[1]["messages"][0].get("image_b64") == "IMG_0"
    assert seen_payloads[1]["messages"][2].get("image_b64") == "IMG_1"
    # Turn 3 (text-only follow-up): [user0(IMG_0), asst0, user1(IMG_1), asst1, user2]
    assert seen_payloads[2]["messages"][0].get("image_b64") == "IMG_0"
    assert seen_payloads[2]["messages"][2].get("image_b64") == "IMG_1"
    assert "image_b64" not in seen_payloads[2]["messages"][4]

    # Thinking probe expands max_tokens beyond 64 so reasoning_effort-only models don't starve.
    seen_payloads.clear()
    await tuner._probe_conversation(
        llm,  # type: ignore[arg-type]
        model="m1",
        thinking_enabled=True,
        images=(None, None),
    )
    assert all(p["max_tokens"] >= 320 for p in seen_payloads)


@pytest.mark.asyncio
async def test_probe_tts_stream_reuses_pooled_client_and_cancels_early_break() -> None:
    seen_requests: list[tuple[str, str, str | None]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((request.method, request.url.path, request.headers.get("x-request-id")))
        if request.method == "DELETE":
            return httpx.Response(200, json={"cancelled": True})
        return httpx.Response(
            200,
            headers={"x-audio-sample-rate": "24000", "x-audio-voice-cache": "prefix_hit"},
            content=b"\x01\x00" * 64,
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://heylook.test", transport=transport) as hc:
        res = await probe_tts_stream(
            base_url="http://heylook.test",
            model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            voice="ryan",
            read_full_stream=False,
            client=hc,
        )
    assert res["ok"] is True
    assert res["voice_cache"] == "prefix_hit"
    assert len(seen_requests) == 2
    assert seen_requests[0][0] == "POST" and seen_requests[0][1] == "/v1/audio/speech"
    req_id = seen_requests[0][2]
    assert req_id and req_id.startswith("th-tts-probe-")
    assert seen_requests[1][0] == "DELETE" and seen_requests[1][1] == f"/v1/requests/{req_id}"


def test_select_best_tts_model_prefers_prosody_and_model_info_honors_config_tts_model(
    tmp_path: Path,
) -> None:
    no_prosody = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-NoProsody-CustomVoice",
            "provider": "mlx",
            "capabilities": ["tts", "tts_streaming", "tts_instruct"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "custom_voice",
                    "builtin_voices": ["ryan"],
                    "supports_instruct": True,
                    "supports_prosody": False,
                }
            },
        }
    )
    with_prosody = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-WithProsody-CustomVoice",
            "provider": "mlx",
            "capabilities": ["tts", "tts_streaming", "tts_instruct", "tts_prosody"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "custom_voice",
                    "builtin_voices": ["ryan"],
                    "supports_instruct": True,
                    "supports_prosody": True,
                    "prosody_axes": ["warm", "whisper"],
                }
            },
        }
    )
    best = select_best_tts_model([no_prosody, with_prosody])
    assert best is not None and best.id == "Qwen3-TTS-WithProsody-CustomVoice"

    # `_match_tts_model_from_cache` honors `config.tts.model` even when it is second in cache.
    cfg = AppConfig().with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.tts.model = "Qwen3-TTS-WithProsody-CustomVoice"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    llm = app.state.services.llm
    assert isinstance(llm, HeylookMessagesClient)
    llm._model_meta = {
        no_prosody.id: no_prosody,
        with_prosody.id: with_prosody,
    }
    assert app.state.services.model_info._match_tts_model_from_cache("custom_voice") == with_prosody.id


@pytest.mark.asyncio
async def test_heylook_client_resolve_model_tracks_discarded_config_model() -> None:
    cfg = HeylookConfig(base_url="http://heylook.test", model="old-tuned-model")
    client = HeylookMessagesClient(cfg)
    try:
        assert client._cached_model == "old-tuned-model"
        # Simulate `discard_tuned_overlay` clearing `cfg.model`.
        cfg.model = ""
        new_info = HeylookModelInfo(id="fresh-model", capabilities={"chat", "vision"})

        async def _fake_list() -> list[HeylookModelInfo]:
            client._model_meta = {new_info.id: new_info}
            return [new_info]

        async def _fake_resident() -> list[str]:
            return [new_info.id]

        client.list_model_info = _fake_list  # type: ignore[method-assign]
        client.get_resident_models = _fake_resident  # type: ignore[method-assign]
        mid, info = await client._resolve_model(None)
        assert mid == "fresh-model" and info is new_info
    finally:
        await client.aclose()


def test_post_api_tune_refuses_non_dry_run_overwrite_when_model_explicitly_pinned(
    tmp_path: Path,
) -> None:
    user_toml = tmp_path / "talking-head.toml"
    user_toml.write_text(
        '[heylook]\nbackend = "mock"\nmodel = "pinned-model"\n',
        encoding="utf-8",
    )
    cfg = load_config(user_toml, mock=True)
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        resp = client.post("/api/tune", json={"model": "other-model", "dry_run": False})
        assert resp.status_code == 409
        assert "pinned" in resp.json()["detail"]
        # dry_run=True is allowed for ad-hoc alternate-model probes.
        dry = client.post("/api/tune", json={"model": "other-model", "dry_run": True})
        assert dry.status_code == 200


def test_apply_tuned_knobs_clamps_chunk_max_and_rewarms_on_reasoning_effort() -> None:
    reg = CallRegistry()
    rewarms: list[int] = []

    class _Mgr:
        is_busy = False
        first_chunk_min_chars = 24
        chunk_min_chars = 40
        chunk_max_chars = 30
        reasoning_effort = "low"

        def schedule_system_prewarm(self) -> None:
            rewarms.append(1)

    class _Sess:
        manager = _Mgr()

    reg.register("s1", _Sess())
    cfg = AppConfig().with_mock_mode()
    cfg.orchestrator.first_chunk_min_chars = 36
    cfg.heylook.reasoning_effort = "none"
    before = {
        "first_chunk_min_chars": 24,
        "chunk_min_chars": 40,
        "chunk_max_chars": 30,
        "reasoning_effort": "low",
    }
    asyncio.run(
        reg.apply_tuned_knobs(
            {
                "first_chunk_min_chars": "orchestrator",
                "chunk_min_chars": "orchestrator",
                "chunk_max_chars": "orchestrator",
                "reasoning_effort": "heylook",
            },
            before,
            cfg,
        )
    )
    assert _Sess.manager.first_chunk_min_chars == 36
    assert _Sess.manager.chunk_max_chars >= 40
    assert _Sess.manager.reasoning_effort == "none"
    assert len(rewarms) == 1


@pytest.mark.asyncio
async def test_doctor_check_tune_profile_does_not_false_warn_on_cold_model_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from talking_head import doctor

    cfg = AppConfig()
    cfg.tune_meta = {
        "schema": tuner.TUNE_SCHEMA,
        "tuned_at": "2026-12-12T20:31:37+00:00",
        "fingerprint": "warm-fp-1234",
        "server_version": "2.0.417",
        "selected_model": "Qwen4-35B",
        "stt_model": "cohere",
        "tts_model": "qwen3-tts",
        "audio_on_heylook": True,
        "gpu_name": "RTX 4090",
    }
    cfg.set_tuned_fields({"orchestrator": {"vision_max_edge"}})

    cold_prof = tuner.RuntimeProfile(
        server_version="2.0.417",
        selected_model="Qwen4-35B",
        chat_models=["Qwen4-35B"],
        resident_models=["other-model"],
        audio_on_heylook=True,
        audio_stt_models=["cohere"],
        audio_tts_models=["qwen3-tts"],
        gpu=tuner.GPUInfo(name="RTX 4090"),
        fingerprint="cold-fp-5678",
        drift_reasons=["model capabilities, drafter, or reasoning depth metadata changed"],
    )

    async def _fake_resolve(_cfg: AppConfig) -> tuner.RuntimeProfile:
        return cold_prof

    monkeypatch.setattr(doctor, "resolve_runtime_profile", _fake_resolve)
    res = await doctor.check_tune_profile(cfg)
    assert res.status == "OK" and "cold" in res.detail

    # Once resident, a genuine fingerprint change still warns.
    cold_prof.resident_models = ["Qwen4-35B"]
    res_warm = await doctor.check_tune_profile(cfg)
    assert res_warm.status == "WARN" and "drifted" in res_warm.detail
