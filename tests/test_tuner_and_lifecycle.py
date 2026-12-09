import asyncio
import base64
import json
from pathlib import Path

import httpx
import pytest

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    MockHeylookClient,
    build_heylook_headers,
    build_messages_payload,
    resolve_heylook_api_key,
    select_best_voice_model,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient, build_ref_audio_payload
from talking_head.config import AppConfig, HeylookConfig, TTSConfig, load_config, tomllib
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.tuner import (
    EmpiricalMetrics,
    GPUInfo,
    RuntimeProfile,
    TuneReport,
    apply_runtime_profile,
    choose_vision_edge_from_plan,
    compute_capability_fingerprint,
    derive_load_timeout_seconds,
    derive_stream_timeout_seconds,
    detect_capability_drift,
    render_tuned_toml,
    tune_chunker_from_tps,
)


def test_model_info_parsing_and_reasoning_effort_adaptation() -> None:
    qwen4_row = {
        "id": "Qwen4-35B-A3B-MLX-8bit",
        "provider": "mlx",
        "capabilities": ["chat", "vision", "thinking", "thinking_budget", "reasoning_effort"],
        "thinking_default": True,
        "engine": {
            "decoding": {"mode": {"value": "autoregressive"}, "runner": {"value": "b1_runner"}},
            "speculative": {
                "drafter": {"value": "Qwen4-35B-A3B-MLX-8bit-mtp"},
                "in_force": {"value": True},
            },
            "cache": {"reuse_mode": {"value": "cow_prefix_recurrent"}},
            "thinking": {
                "depth": {
                    "values": ["xhigh", "high", "low"],
                    "default": "high",
                    "changes_prefix": True,
                    "off": [],
                }
            },
        },
    }
    info = HeylookModelInfo.from_api_dict(qwen4_row)
    assert info.decoding_mode == "autoregressive"
    assert info.speculative_drafter == "Qwen4-35B-A3B-MLX-8bit-mtp"
    assert info.cache_reuse == "cow_prefix_recurrent"
    assert info.supports_reasoning_effort is True
    assert info.thinking_depth_changes_prefix is True
    # Auto-picks lowest non-off voice tier ("low"), ignores invalid "ultra"
    assert info.pick_voice_reasoning_effort(None, thinking_enabled=True) == "low"
    assert info.pick_voice_reasoning_effort("ultra", thinking_enabled=True) == "low"
    assert info.pick_voice_reasoning_effort("high", thinking_enabled=True) == "high"
    assert info.pick_voice_reasoning_effort(None, thinking_enabled=False) is None
    # Regression: never emit reasoning_effort="low" alongside thinking_enabled=False (heylook conflicts)
    assert info.pick_voice_reasoning_effort("low", thinking_enabled=False) is None

    # Depth-only model with no boolean `thinking` switch (e.g. Inkling-2-Mini)
    depth_only = HeylookModelInfo.from_api_dict(
        {
            "id": "Inkling-2-Mini",
            "provider": "mlx",
            "capabilities": ["chat", "reasoning_effort", "vision"],
            "engine": {
                "thinking": {
                    "depth": {
                        "values": ["none", "minimal", "low", "high"],
                        "default": "high",
                        "off": ["none"],
                    }
                }
            },
        }
    )
    assert depth_only.pick_voice_reasoning_effort(None, thinking_enabled=False) == "none"
    assert depth_only.pick_voice_reasoning_effort(None, thinking_enabled=True) == "minimal"


def test_select_best_voice_model_ranks_fast_vision_moe_with_drafter() -> None:
    infos = [
        HeylookModelInfo(id="embeddinggemma-2", capabilities={"embedding"}, provider="mlx"),
        HeylookModelInfo(
            id="google_diffusiongemma-26B-A4B-it-mlx",
            capabilities={"chat", "vision", "thinking"},
            provider="mlx",
        ),
        HeylookModelInfo(
            id="Qwen3-VL-235B-A22B-Instruct-4bit-mlx",
            capabilities={"chat", "vision"},
            provider="mlx",
        ),
        HeylookModelInfo(
            id="Qwen3.5-0.8B-MLX-8bit",
            capabilities={"chat", "vision", "thinking"},
            provider="mlx",
        ),
        HeylookModelInfo(
            id="gemma-4-31B-it-8bit",
            capabilities={"chat", "vision", "thinking"},
            provider="mlx",
            speculative_drafter="gemma-4-31B-it-mtp",
        ),
        HeylookModelInfo(
            id="Qwen4-35B-A3B-MLX-8bit",
            capabilities={"chat", "vision", "thinking", "reasoning_effort"},
            provider="mlx",
            speculative_drafter="Qwen4-35B-A3B-MLX-8bit-mtp",
        ),
    ]
    best = select_best_voice_model(infos)
    assert best is not None
    assert best.id == "Qwen4-35B-A3B-MLX-8bit"


def test_build_messages_payload_thinking_budget_headroom_and_effort() -> None:
    # Thinking enabled with tight max_tokens=180 + budget=128 expands so spoken reply isn't starved
    p_on = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit",
        system_prompt="Be concise.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=True,
        thinking_budget_tokens=128,
        max_tokens=180,
        reasoning_effort="low",
    )
    assert p_on["max_tokens"] == 308
    assert p_on["reasoning_effort"] == "low"

    # Thinking disabled keeps max_tokens=180 unchanged
    p_off = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit",
        system_prompt="Be concise.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=128,
        max_tokens=180,
    )
    assert p_off["max_tokens"] == 180
    assert "reasoning_effort" not in p_off


def test_layered_config_precedence_and_runtime_override_protection(tmp_path: Path) -> None:
    user_toml = tmp_path / "talking-head.toml"
    tuned_toml = tmp_path / "talking-head.tuned.toml"

    tuned_toml.write_text(
        """
[tune_meta]
fingerprint = "deadbeef12345678"
server_version = "2.0.304"
selected_model = "Qwen4-35B-A3B-MLX-8bit"

[orchestrator]
first_chunk_min_chars = 32
vision_max_edge = 512

[heylook]
model = "Qwen4-35B-A3B-MLX-8bit"
timeout_seconds = 22.0
load_timeout_seconds = 115.0
reasoning_effort = "low"
""",
        encoding="utf-8",
    )
    user_toml.write_text(
        """
[orchestrator]
vision_max_edge = 384

[heylook]
base_url = "https://example.local"
timeout_seconds = 45.0
""",
        encoding="utf-8",
    )

    cfg = load_config(user_toml)
    # Explicit user keys win over tuned overlay
    assert cfg.orchestrator.vision_max_edge == 384
    assert cfg.heylook.timeout_seconds == 45.0
    assert cfg.is_explicit("orchestrator", "vision_max_edge") is True
    assert cfg.is_explicit("heylook", "timeout_seconds") is True

    # Non-explicit keys inherit from talking-head.tuned.toml
    assert cfg.orchestrator.first_chunk_min_chars == 32
    assert cfg.heylook.model == "Qwen4-35B-A3B-MLX-8bit"
    assert cfg.heylook.load_timeout_seconds == 115.0
    assert cfg.heylook.reasoning_effort == "low"
    assert cfg.is_explicit("heylook", "model") is False
    assert cfg.tune_meta["fingerprint"] == "deadbeef12345678"

    # Layer 1 runtime profile must never overwrite explicit user fields, but auto-wires native audio
    prof = RuntimeProfile(
        selected_model="gemma-4-26B-A4B-it-8bit",
        recommended_vision_max_edge=640,
        vision_tokens_est=240,
        audio_on_heylook=True,
        audio_stt_models=["mlx-community/parakeet-tdt-0.6b-v3"],
        audio_tts_models=["mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"],
    )
    applied = apply_runtime_profile(cfg, prof)
    assert cfg.orchestrator.vision_max_edge == 384  # preserved explicit override
    assert cfg.stt.backend == "heylook_audio"
    assert cfg.stt.base_url == "https://example.local"
    assert cfg.tts.backend == "heylook_audio"
    assert "stt.backend" in applied and "tts.backend" in applied


def test_tuner_pure_derivations_drift_and_toml_rendering() -> None:
    plan = {
        "images": [
            {"size": [384, 384], "tokens": 146, "target": [384, 384]},
            {"size": [512, 512], "tokens": 258, "target": [512, 512]},
            {"size": [640, 480], "tokens": 302, "target": [640, 480]},
        ]
    }
    assert choose_vision_edge_from_plan(plan, max_tokens_budget=260) == (512, 258)
    assert choose_vision_edge_from_plan(plan, max_tokens_budget=200) == (384, 146)

    # Derivation and its monotonicity are covered in tests/test_tuner_empirical.py.
    assert tune_chunker_from_tps(53.0) == {"first_chunk_min_chars": 32}
    assert tune_chunker_from_tps(12.0) == {"first_chunk_min_chars": 12}
    assert tune_chunker_from_tps(53.0, tts_ttfa_ms=600.0) == {"first_chunk_min_chars": 12}
    assert tune_chunker_from_tps(None) == {}

    assert derive_load_timeout_seconds(measured_cold_load_ms=34000.0) == 100.0
    assert derive_load_timeout_seconds(resident_memory_mb=61440.0) == 121.0
    assert derive_stream_timeout_seconds(warm_ttft_ms=250.0, vision_ttft_ms=1600.0) == 20.0

    live = RuntimeProfile(
        server_version="2.0.310",
        selected_model="Qwen4-35B-A3B-MLX-8bit",
        audio_on_heylook=True,
        gpu=GPUInfo(available=True, name="NVIDIA RTX 4090", sm_major=8, sm_minor=9),
    )
    live.fingerprint = compute_capability_fingerprint(live)
    saved_meta = {
        "fingerprint": "0000000000000000",
        "server_version": "2.0.304",
        "selected_model": "Qwen4-35B-A3B-MLX-8bit",
        "audio_on_heylook": False,
        "gpu_name": "NVIDIA RTX 4090",
    }
    drift = detect_capability_drift(saved_meta, live)
    assert any("upgraded" in r for r in drift)
    assert any("/v1/audio/*" in r for r in drift)

    report = TuneReport(
        tuned_at="2026-12-06T12:00:00+00:00",
        profile=live,
        metrics=EmpiricalMetrics(warm_ttft_ms=230.0, warm_generation_tps=53.0),
        tuned_sections={
            "tune_meta": {"fingerprint": live.fingerprint, "server_version": "2.0.310"},
            "orchestrator": {"first_chunk_min_chars": 32, "vision_max_edge": 512},
            "heylook": {"model": "Qwen4-35B-A3B-MLX-8bit", "timeout_seconds": 20.0},
        },
    )
    rendered = render_tuned_toml(report)
    assert "api_key" not in rendered
    parsed = tomllib.loads(rendered)
    assert parsed["heylook"]["model"] == "Qwen4-35B-A3B-MLX-8bit"
    assert parsed["orchestrator"]["vision_max_edge"] == 512


def test_tts_ref_audio_inline_base64_for_heylook_audio(tmp_path: Path) -> None:
    clip = tmp_path / "voice_ref.wav"
    clip.write_bytes(b"RIFFfakewav")

    heylook_obj = build_ref_audio_payload(str(clip), backend="heylook_audio")
    assert isinstance(heylook_obj, dict)
    assert heylook_obj["type"] == "base64"
    assert heylook_obj["media_type"] in ("audio/wav", "audio/x-wav")
    assert base64.b64decode(heylook_obj["data"]) == b"RIFFfakewav"

    url_obj = build_ref_audio_payload("https://example.local/ref.wav", backend="heylook_audio")
    assert url_obj == {"type": "url", "url": "https://example.local/ref.wav"}

    compat_val = build_ref_audio_payload(str(clip), backend="openai_compat")
    assert compat_val == str(clip)


@pytest.mark.asyncio
async def test_tts_abort_active_sends_delete_request_id() -> None:
    deleted_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            deleted_paths.append(request.url.path)
            return httpx.Response(200, json={"cancelled": 1})
        return httpx.Response(404)

    tts = HTTPTTSClient(TTSConfig(backend="heylook_audio", base_url="http://heylook.test"))
    await tts.aclose()
    tts._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )
    tts._inflight_request_ids.add("th-tts-abc123")
    try:
        cancelled = await tts.abort_active()
        assert cancelled == ["th-tts-abc123"]
        assert deleted_paths == ["/v1/requests/th-tts-abc123"]
    finally:
        await tts.aclose()


@pytest.mark.asyncio
async def test_turn_manager_reasoning_end_guardrail_and_tts_barge_in() -> None:
    events: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    llm = MockHeylookClient(token_delay_s=0.03)
    stt = MockSTTClient()
    tts = MockTTSClient()
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))

    manager = TurnManager(
        llm=llm,
        stt=stt,
        tts=tts,
        renderer=renderer,
        emit=emit,
        thinking_enabled=True,
        thinking_max_wait_seconds=0.04,
    )
    await renderer.connect(manager.on_renderer_frame)

    try:
        await manager.start_text_turn("Explain gravity briefly.")
        metrics = await manager.wait_active_turn()
        assert metrics is not None
        assert len(llm.reasoning_ended_ids) == 1
        assert any(e["type"] == "llm_reasoning_ended" and e["ok"] is True for e in events)
        assert any(e["type"] == "llm_text" for e in events)
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_heylook_client_load_plan_end_reasoning_and_503_retry() -> None:
    calls: list[tuple[str, str]] = []
    msg_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal msg_attempts
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen4-35B",
                            "provider": "mlx",
                            "capabilities": ["chat", "vision", "thinking"],
                        }
                    ]
                },
            )
        if request.url.path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": {}})
        if request.url.path == "/v1/models/Qwen4-35B/load":
            return httpx.Response(200, json={"status": "loaded"})
        if request.url.path == "/v1/models/Qwen4-35B/image-plan":
            return httpx.Response(
                200,
                json={"images": [{"size": [512, 512], "tokens": 258, "target": [512, 512]}]},
            )
        if request.url.path == "/v1/requests/req-1/reasoning-end":
            return httpx.Response(200, json={"signalled": 1})
        if request.url.path == "/v1/messages":
            msg_attempts += 1
            if msg_attempts == 1:
                return httpx.Response(
                    503,
                    headers={"Retry-After": "0.01"},
                    json={"error": {"code": "model_overloaded", "message": "busy"}},
                )
            sse = (
                f"data: {json.dumps({'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': 'Hi!'}})}\n\n"
                f"data: {json.dumps({'type': 'message_stop', 'performance': {'generation_tps': 55.0}})}\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    cfg = HeylookConfig(base_url="http://heylook.test", model="Qwen4-35B", preload_on_start=True)
    client = HeylookMessagesClient(cfg)
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        mid, loaded_now, _ = await client.ensure_model_loaded("Qwen4-35B", warm=True)
        assert mid == "Qwen4-35B" and loaded_now is True
        plan = await client.plan_image_sizes("Qwen4-35B", [(512, 512)])
        assert plan is not None and plan["images"][0]["tokens"] == 258
        assert await client.end_reasoning("req-1") is True

        # Avoid real 1s sleep floor in 503 backoff test by checking fail-fast auth_misconfigured
        out_text = []
        async for ev in client.stream_turn(
            system_prompt="Brief.",
            messages=[{"role": "user", "content": "Hello"}],
        ):
            if ev.kind == "text":
                out_text.append(ev.text)
        assert "".join(out_text) == "Hi!"
        assert msg_attempts == 2
    finally:
        await client.aclose()


def test_parse_nvidia_smi_gpu_line() -> None:
    from talking_head.tuner import _parse_nvidia_smi_gpu_line

    info = _parse_nvidia_smi_gpu_line("NVIDIA GeForce RTX 4090, 8.9, 24564, 23345")
    assert info is not None
    assert info.available is True
    assert info.name == "NVIDIA GeForce RTX 4090"
    assert info.sm_tag == "sm89"
    assert info.supports_native_fp8 is True
    assert info.total_vram_mb == 24564.0
    assert info.free_vram_mb == 23345.0
    assert _parse_nvidia_smi_gpu_line("invalid") is None


def test_resolve_heylook_api_key_reads_only_from_config(tmp_path: Path, monkeypatch) -> None:
    key_file = tmp_path / "test_key"
    key_file.write_text("file-token-value\n", encoding="utf-8")
    env_file = tmp_path / "env_key"
    env_file.write_text("env-file-token\n", encoding="utf-8")

    # Environment variables must not be consulted when config fields are empty.
    monkeypatch.setenv("HEYLOOK_API_KEY", "env-token")
    monkeypatch.setenv("HEYLOOK_API_KEY_FILE", str(env_file))
    assert resolve_heylook_api_key() is None

    # Inline explicit key takes precedence over api_key_file.
    assert resolve_heylook_api_key("inline-token", str(key_file)) == "inline-token"
    assert resolve_heylook_api_key("", str(key_file)) == "file-token-value"

    # Supports tilde expansion in explicit_key_file.
    monkeypatch.setenv("HOME", str(tmp_path))
    assert resolve_heylook_api_key("", str(Path("~") / "test_key")) == "file-token-value"

    # build_heylook_headers honors explicit_key_file and falls back for heylook_audio only.
    assert build_heylook_headers(explicit_key_file=str(key_file)) == {
        "x-api-key": "file-token-value"
    }
    assert build_heylook_headers(
        backend="heylook_audio", fallback_api_key_file=str(key_file)
    ) == {"x-api-key": "file-token-value"}
    assert (
        build_heylook_headers(
            backend="openai_compat", fallback_api_key_file=str(key_file)
        )
        == {}
    )

    client = HeylookMessagesClient(HeylookConfig(api_key_file=str(key_file)))
    assert client._client.headers.get("x-api-key") == "file-token-value"
    asyncio.run(client.aclose())


@pytest.mark.asyncio
async def test_resolve_runtime_profile_audio_detection_is_accurate() -> None:
    from talking_head.tuner import resolve_runtime_profile

    for has_audio in (False, True):
        endpoints = {"messages": {"endpoint": "/v1/messages"}}
        if has_audio:
            endpoints["audio_speech"] = {"endpoint": "/v1/audio/speech"}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/capabilities":
                return httpx.Response(200, json={"server_version": "2.0.304", "endpoints": endpoints})
            if request.url.path == "/v1/system/metrics":
                return httpx.Response(200, json={"system": {"ram_total_gb": 192.0}, "models": {}})
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "Qwen4-35B", "provider": "mlx", "capabilities": ["chat"]}]},
                )
            return httpx.Response(404)

        cfg = AppConfig(heylook=HeylookConfig(base_url="http://heylook.test"))
        client = HeylookMessagesClient(cfg.heylook)
        await client.aclose()
        client._client = httpx.AsyncClient(
            base_url="http://heylook.test",
            transport=httpx.MockTransport(handler),
        )
        try:
            prof = await resolve_runtime_profile(cfg, llm=client)
            assert prof.audio_on_heylook is has_audio
        finally:
            await client.aclose()


def test_select_best_tts_model_prefers_custom_voice_and_deterministic_voices() -> None:
    from talking_head.clients.heylook import select_best_tts_model

    base_no_voices = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "provider": "mlx",
            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "base",
                    "sample_rate": 24000,
                    "supports_streaming_pcm": True,
                    "supports_ref_audio": True,
                    "voices": [],
                }
            },
        }
    )
    custom_voice = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "provider": "mlx",
            "capabilities": ["tts", "tts_streaming"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "custom_voice",
                    "sample_rate": 24000,
                    "supports_streaming_pcm": True,
                    "supports_ref_audio": False,
                    "voices": ["aiden", "ryan", "serena", "vivian"],
                }
            },
        }
    )
    # Without ref_audio cloning, CustomVoice beats unconditioned Base
    picked = select_best_tts_model([base_no_voices, custom_voice])
    assert picked is not None and picked.id == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    assert picked.audio_sample_rate == 24000
    assert "serena" in picked.audio_voices

    # With ref_audio cloning requested, Base (supports_ref_audio=True) wins on legacy servers
    cloner = select_best_tts_model([base_no_voices, custom_voice], prefer_voice_cloning=True)
    assert cloner is not None and cloner.id == "Qwen3-TTS-12Hz-1.7B-Base-bf16"

    # On heylook v2.0.351+, dual-capable CustomVoice (voice_cloning + tts_instruct) beats Base even if Base is resident
    dual_custom = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "provider": "mlx",
            "capabilities": ["tts", "tts_streaming", "voice_cloning", "tts_instruct"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "custom_voice",
                    "sample_rate": 24000,
                    "supports_streaming_pcm": True,
                    "supports_ref_audio": True,
                    "supports_instruct": True,
                    "voices": ["aiden", "ryan", "serena", "my_clone"],
                    "builtin_voices": ["aiden", "ryan", "serena"],
                    "registered_voices": ["my_clone"],
                }
            },
        }
    )
    assert dual_custom.supports_voice_cloning is True
    assert dual_custom.supports_tts_instruct is True
    assert dual_custom.audio_builtin_voices == ["aiden", "ryan", "serena"]
    assert dual_custom.audio_registered_voices == ["my_clone"]
    dual_pick = select_best_tts_model(
        [base_no_voices, dual_custom],
        resident=[base_no_voices.id],
        prefer_voice_cloning=True,
    )
    assert dual_pick is not None and dual_pick.id == dual_custom.id

    # 0.6B CustomVoice with voice_cloning=True but tts_instruct=False does NOT outrank Base
    small_custom_no_instruct = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16",
            "provider": "mlx",
            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "custom_voice",
                    "supports_streaming_pcm": True,
                    "supports_ref_audio": True,
                    "supports_instruct": False,
                    "builtin_voices": ["ryan"],
                    "registered_voices": [],
                }
            },
        }
    )
    no_instruct_pick = select_best_tts_model(
        [base_no_voices, small_custom_no_instruct],
        prefer_voice_cloning=True,
    )
    assert no_instruct_pick is not None and no_instruct_pick.id == base_no_voices.id


def test_heylook_audio_inherits_heylook_base_url_when_unset(tmp_path: Path) -> None:
    user_toml = tmp_path / "talking-head.toml"
    user_toml.write_text(
        """
[heylook]
base_url = "https://heylook.example.test"

[stt]
backend = "heylook_audio"

[tts]
backend = "heylook_audio"
""",
        encoding="utf-8",
    )
    cfg = load_config(user_toml)
    assert cfg.stt.base_url == "https://heylook.example.test"
    assert cfg.tts.base_url == "https://heylook.example.test"

    # Even with backend='heylook_audio' explicitly set, runtime profile fills unpinned model IDs
    prof = RuntimeProfile(
        audio_on_heylook=True,
        audio_stt_models=["parakeet-tdt-0.6b-v3"],
        audio_tts_models=["Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"],
        recommended_stt_model="parakeet-tdt-0.6b-v3",
        recommended_tts_model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        recommended_tts_sample_rate=24000,
    )
    applied = apply_runtime_profile(cfg, prof)
    assert cfg.stt.model == "parakeet-tdt-0.6b-v3"
    assert cfg.tts.model == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    assert applied["stt.model"] == "parakeet-tdt-0.6b-v3"
    assert applied["tts.model"] == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"


@pytest.mark.asyncio
async def test_v20312_audio_discovery_and_tuned_overlay_includes_base_url() -> None:
    from talking_head.tuner import resolve_runtime_profile

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/capabilities":
            return httpx.Response(
                200,
                json={
                    "server_version": "2.0.312",
                    "endpoints": {
                        "messages": {"endpoint": "/v1/messages"},
                        "audio_transcriptions": {"endpoint": "/v1/audio/transcriptions"},
                        "audio_speech": {
                            "endpoint": "/v1/audio/speech",
                            "supports_streaming_pcm": True,
                        },
                    },
                },
            )
        if request.url.path == "/v1/system/metrics":
            return httpx.Response(200, json={"system": {"ram_total_gb": 192.0}, "models": {}})
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "Qwen4-35B-A3B-MLX-8bit", "provider": "mlx", "capabilities": ["chat", "vision"]},
                        {
                            "id": "parakeet-tdt-0.6b-v3",
                            "provider": "mlx",
                            "capabilities": ["stt"],
                            "engine": {"audio": {"kind": "stt", "sample_rate": 16000}},
                        },
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "base",
                                    "sample_rate": 24000,
                                    "supports_streaming_pcm": True,
                                    "supports_ref_audio": True,
                                    "voices": [],
                                }
                            },
                        },
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "custom_voice",
                                    "sample_rate": 24000,
                                    "supports_streaming_pcm": True,
                                    "supports_ref_audio": False,
                                    "voices": ["serena", "ryan"],
                                }
                            },
                        },
                    ]
                },
            )
        return httpx.Response(404)

    cfg = AppConfig(heylook=HeylookConfig(base_url="https://heylook.example.test"))
    client = HeylookMessagesClient(cfg.heylook)
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="https://heylook.example.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        prof = await resolve_runtime_profile(cfg, llm=client)
        assert prof.audio_on_heylook is True
        assert prof.recommended_stt_model == "parakeet-tdt-0.6b-v3"
        assert prof.recommended_tts_model == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
        assert prof.recommended_tts_sample_rate == 24000
        assert prof.recommended_tts_voices == ["serena", "ryan"]
        assert prof.selected_model == "Qwen4-35B-A3B-MLX-8bit"
        apply_runtime_profile(cfg, prof)
        assert cfg.stt.backend == "heylook_audio"
        assert cfg.stt.base_url == "https://heylook.example.test"
        assert cfg.stt.model == "parakeet-tdt-0.6b-v3"
        assert cfg.tts.backend == "heylook_audio"
        assert cfg.tts.base_url == "https://heylook.example.test"
        assert cfg.tts.model == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
        assert cfg.tts.sample_rate == 24000
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_heylook_stream_turn_explicit_none_omits_config_samplers() -> None:
    sent_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen4-35B",
                            "provider": "mlx",
                            "capabilities": ["chat", "thinking", "layer_contrast"],
                        }
                    ]
                },
            )
        if request.url.path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": {"Qwen4-35B": {}}})
        if request.url.path == "/v1/messages":
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            sse = (
                f"data: {json.dumps({'type': 'content_block_delta', 'delta': {'type': 'text_delta', 'text': 'Ok.'}})}\n\n"
                f"data: {json.dumps({'type': 'message_stop'})}\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    cfg = HeylookConfig(
        base_url="http://heylook.test",
        model="Qwen4-35B",
        temperature=0.90,
        top_p=0.92,
        layer_contrast=0.65,
        preload_on_start=False,
    )
    client = HeylookMessagesClient(cfg)
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        # Omitted args fall back to HeylookConfig
        async for _ in client.stream_turn(
            system_prompt="Brief.",
            messages=[{"role": "user", "content": "Hi"}],
        ):
            pass
        assert sent_bodies[0]["temperature"] == 0.90
        assert sent_bodies[0]["top_p"] == 0.92
        assert sent_bodies[0]["layer_contrast"] == 0.65

        # Explicit None omits fields from /v1/messages so heylook's cascade applies
        async for _ in client.stream_turn(
            system_prompt="Brief.",
            messages=[{"role": "user", "content": "Hi"}],
            temperature=None,
            top_p=None,
            layer_contrast=None,
        ):
            pass
        assert "temperature" not in sent_bodies[1]
        assert "top_p" not in sent_bodies[1]
        assert "layer_contrast" not in sent_bodies[1]
    finally:
        await client.aclose()


def test_orchestrator_models_and_ws_live_set_config() -> None:
    from fastapi.testclient import TestClient

    from talking_head.orchestrator.app import create_orchestrator_app

    cfg = AppConfig().with_mock_mode()
    cfg.orchestrator.default_persona = "dirk"
    cfg.orchestrator.prefer_webrtc = False
    cfg.heylook.temperature = 0.90
    cfg.heylook.top_p = 0.92
    cfg.heylook.top_k = 40
    cfg.heylook.min_p = 0.05
    cfg.heylook.presence_penalty = 0.55
    cfg.heylook.layer_contrast = 0.65
    cfg.heylook.max_tokens = 512
    cfg.tts.voice = "ryan"

    app = create_orchestrator_app(cfg, in_process_renderer=True)
    with TestClient(app) as client:
        resp = client.get("/api/models")
        assert resp.status_code == 200
        mdata = resp.json()
        assert "models" in mdata
        assert "tts_models" in mdata
        assert "stt_models" in mdata
        assert mdata["active_tts_voice"] == "ryan"

        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            from talking_head.protocol import DEFAULT_PERSONAS

            assert ready["persona"]["id"] == "dirk"
            assert ready["tts_voice"] == "ryan"
            assert ready["tts_instruct"] == DEFAULT_PERSONAS["dirk"].tts_instruct
            assert ready["temperature"] == 0.90
            assert ready["layer_contrast"] == 0.65
            assert ready["max_tokens"] == 512

            # Live update across LLM samplers, thinking, TTS voice/model/instruct, and chunker
            ws.send_json(
                {
                    "type": "set_config",
                    "temperature": 0.75,
                    "top_p": 0.9,
                    "top_k": 32,
                    "min_p": 0.04,
                    "presence_penalty": 0.35,
                    "layer_contrast": 0.5,
                    "max_tokens": 640,
                    "thinking_budget_tokens": 96,
                    "thinking_max_wait_seconds": 2.5,
                    "tts_voice": "uncle_fu",
                    "tts_model": "custom-tts-v1",
                    "tts_instruct": "Speak with clipped, weary precision.",
                    "first_chunk_min_chars": 28,
                    "chunk_min_chars": 44,
                    "chunk_max_chars": 150,
                    "vision_max_edge": 640,
                }
            )
            upd = ws.receive_json()
            while upd["type"] != "config_updated":
                upd = ws.receive_json()
            assert upd["temperature"] == 0.75
            assert upd["top_p"] == 0.9
            assert upd["top_k"] == 32
            assert upd["min_p"] == 0.04
            assert upd["presence_penalty"] == 0.35
            assert upd["layer_contrast"] == 0.5
            assert upd["max_tokens"] == 640
            assert upd["thinking_budget_tokens"] == 96
            assert upd["thinking_max_wait_seconds"] == 2.5
            assert upd["tts_voice"] == "uncle_fu"
            assert upd["tts_model"] == "custom-tts-v1"
            assert upd["tts_instruct"] == "Speak with clipped, weary precision."
            assert upd["first_chunk_min_chars"] == 28
            assert upd["chunk_min_chars"] == 44
            assert upd["chunk_max_chars"] == 150
            assert upd["vision_max_edge"] == 640

            # Switching persona switches tts_instruct to the new persona's cue
            ws.send_json({"type": "set_config", "persona_id": "teacher"})
            upd_p = ws.receive_json()
            while upd_p["type"] != "config_updated":
                upd_p = ws.receive_json()
            assert upd_p["persona"]["id"] == "teacher"
            assert upd_p["tts_instruct"] == DEFAULT_PERSONAS["teacher"].tts_instruct

            # Clear optional samplers -> heylook defaults
            ws.send_json({"type": "set_config", "reset_samplers": "heylook_defaults"})
            upd2 = ws.receive_json()
            while upd2["type"] != "config_updated":
                upd2 = ws.receive_json()
            assert upd2["temperature"] is None
            assert upd2["top_p"] is None
            assert upd2["top_k"] is None
            assert upd2["min_p"] is None
            assert upd2["presence_penalty"] is None
            assert upd2["layer_contrast"] is None

            # Restore server talking-head.toml defaults
            ws.send_json({"type": "set_config", "reset_samplers": "config"})
            upd3 = ws.receive_json()
            while upd3["type"] != "config_updated":
                upd3 = ws.receive_json()
            assert upd3["temperature"] == 0.90
            assert upd3["layer_contrast"] == 0.65
            assert upd3["max_tokens"] == 512


@pytest.mark.asyncio
async def test_tts_instruct_wire_contract_and_model_discovery() -> None:
    custom = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "capabilities": ["tts", "tts_streaming", "tts_instruct"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "custom_voice",
                    "supports_instruct": True,
                    "limits": {"max_instruct_chars": 512},
                    "voices": ["aiden", "ryan"],
                }
            },
        }
    )
    base = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "tts_model_type": "base",
                    "supports_instruct": False,
                    "limits": {"max_instruct_chars": 512},
                    "voices": [],
                }
            },
        }
    )
    assert custom.supports_tts_instruct is True
    assert custom.tts_max_instruct_chars == 512
    assert base.supports_tts_instruct is False

    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=b"\x00\x00" * 64, headers={"x-audio-sample-rate": "24000"})

    tts = HTTPTTSClient(
        TTSConfig(
            backend="heylook_audio",
            base_url="http://heylook.test",
            model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            voice="ryan",
            instruct="Fallback config tone.",
        )
    )
    await tts.aclose()
    tts._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        # Explicit non-blank instruct and default english language are attached
        async for _ in tts.synthesize_stream(
            "Standard office attire.",
            voice="ryan",
            instruct="Speak in a dry, deadpan bureaucratic tone.",
        ):
            pass
        assert sent_payloads[0]["instruct"] == "Speak in a dry, deadpan bureaucratic tone."
        assert sent_payloads[0]["language"] == "english"

        # Explicit blank/whitespace instruct & language omit those fields cleanly (never sends blank -> 422)
        async for _ in tts.synthesize_stream(
            "Standard office attire.", voice="ryan", instruct="   ", language=""
        ):
            pass
        assert "instruct" not in sent_payloads[1]
        assert "language" not in sent_payloads[1]

        # Explicit language override wins over TTSConfig.language
        async for _ in tts.synthesize_stream(
            "Ohayo.", voice="ono_anna", language="japanese"
        ):
            pass
        assert sent_payloads[2]["language"] == "japanese"
    finally:
        await tts.aclose()

    # OpenAI-compat backends never receive heylook-only `language` / `instruct` keys
    compat_payloads: list[dict] = []

    def compat_handler(request: httpx.Request) -> httpx.Response:
        compat_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=b"\x00\x00" * 64, headers={"x-audio-sample-rate": "24000"})

    compat_tts = HTTPTTSClient(
        TTSConfig(backend="openai_compat", base_url="http://compat.test", voice="ryan")
    )
    await compat_tts.aclose()
    compat_tts._client = httpx.AsyncClient(
        base_url="http://compat.test",
        transport=httpx.MockTransport(compat_handler),
    )
    try:
        async for _ in compat_tts.synthesize_stream("Hi there.", voice="ryan"):
            pass
        assert "language" not in compat_payloads[0]
        assert "instruct" not in compat_payloads[0]
    finally:
        await compat_tts.aclose()


def test_ws_tts_model_switch_custom_voice_to_base_resets_voice_to_default() -> None:
    from fastapi.testclient import TestClient

    from talking_head.orchestrator.app import create_orchestrator_app

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "Qwen4-35B", "provider": "mlx", "capabilities": ["chat"]},
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "tts_instruct"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "custom_voice",
                                    "supports_instruct": True,
                                    "voices": ["aiden", "ryan"],
                                }
                            },
                        },
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "base",
                                    "supports_instruct": False,
                                    "voices": [],
                                }
                            },
                        },
                    ]
                },
            )
        if request.url.path == "/v1/system/metrics":
            return httpx.Response(
                200,
                json={
                    "models": {
                        "Qwen4-35B": {},
                        "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16": {},
                        "Qwen3-TTS-12Hz-1.7B-Base-bf16": {},
                    }
                },
            )
        return httpx.Response(404)

    cfg = AppConfig()
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.prefer_webrtc = False
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.heylook.model = "Qwen4-35B"
    cfg.heylook.preload_on_start = False
    cfg.stt.backend = "mock"
    cfg.tts.backend = "heylook_audio"
    cfg.tts.base_url = "http://heylook.test"
    cfg.tts.model = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
    cfg.tts.voice = "ryan"
    cfg.renderer.backend = "mock"

    app = create_orchestrator_app(cfg, in_process_renderer=True)
    # Swap underlying httpx client inside create_orchestrator_app's llm closure via route closure
    # (cleanly via monkeypatching HeylookMessagesClient.__init__ would also work; direct client swap below)
    with TestClient(app) as client:
        # Locate the HeylookMessagesClient on the /api/models endpoint closure
        models_ep = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/models")
        hl_client = next(
            cell.cell_contents
            for cell in (models_ep.__closure__ or ())
            if isinstance(cell.cell_contents, HeylookMessagesClient)
        )
        hl_client._client = httpx.AsyncClient(
            base_url="http://heylook.test",
            transport=httpx.MockTransport(handler),
        )

        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["tts_voice"] == "ryan"

            # Switching from CustomVoice -> Base (voices=[]) must reset voice="ryan" -> "default"
            ws.send_json({"type": "set_config", "tts_model": "Qwen3-TTS-12Hz-1.7B-Base-bf16"})
            ev = ws.receive_json()
            while ev["type"] != "config_updated":
                ev = ws.receive_json()
            assert ev["tts_model"] == "Qwen3-TTS-12Hz-1.7B-Base-bf16"
            assert ev["tts_voice"] == "default"
