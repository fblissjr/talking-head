"""Tests for stack diagnostics (`talking-head-check`), renderer helpers, and config tolerance."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from talking_head.audio_utils import resample_pcm16_to_16k_float32
from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.config import AppConfig, HeylookConfig, RendererConfig, load_config
from talking_head.doctor import check_heylook, check_vision, ws_url_to_http_health
from talking_head.ingest import YUNET_FILENAME, find_yunet_model
from talking_head.renderer.flashhead_backend import _pushd


def test_resample_pcm16_24k_to_16k() -> None:
    # 0.2s sine wave at 24 kHz = 4800 samples -> should become 3200 samples at 16 kHz
    t = np.arange(4800, dtype=np.float32) / 24000.0
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype("<i2").tobytes()
    out = resample_pcm16_to_16k_float32(pcm, sample_rate=24000)
    assert out.dtype == np.float32
    assert len(out) == 3200
    assert 0.4 < float(np.max(np.abs(out))) < 0.6


def test_bandlimited_resample_rejects_above_nyquist_aliasing_and_keeps_chunk_edges_clean() -> None:
    # 11 kHz sine at 24 kHz is above the 8 kHz Nyquist limit of 16 kHz.
    # Unfiltered linear interpolation folds it to 5 kHz at ~0.50 RMS; polyphase resampling rejects it.
    t = np.arange(24000, dtype=np.float32) / 24000.0
    hi_pcm = (np.sin(2.0 * np.pi * 11000.0 * t) * 20000.0).astype("<i2").tobytes()
    out_hi = resample_pcm16_to_16k_float32(hi_pcm, sample_rate=24000)
    assert len(out_hi) == 16000
    alias_rms = float(np.sqrt(np.mean(out_hi * out_hi)))
    assert alias_rms < 0.01

    # Short 40 ms constant DC chunk (960 @ 24k -> 640 @ 16k) must have no edge dip/ringing.
    dc_pcm = (np.ones(960, dtype="<i2") * 12000).tobytes()
    out_dc = resample_pcm16_to_16k_float32(dc_pcm, sample_rate=24000)
    assert len(out_dc) == 640
    assert float(np.max(out_dc) - np.min(out_dc)) < 0.005


def test_pushd_restores_cwd(tmp_path: Path) -> None:
    orig = Path.cwd()
    with _pushd(tmp_path):
        assert Path.cwd().resolve() == tmp_path.resolve()
    assert Path.cwd() == orig


def test_retired_musetalk_config_gives_clear_error_and_ignores_old_keys(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Old toml requesting backend = "musetalk" fails cleanly with an actionable message.
    bad_toml = tmp_path / "musetalk.toml"
    bad_toml.write_text('[renderer]\nbackend = "musetalk"\nmusetalk_batch_size = 8\n', encoding="utf-8")
    with pytest.raises(ValueError, match="retired"):
        load_config(bad_toml, load_tuned=False)

    # Direct RendererConfig validation also rejects musetalk with the same clear message.
    with pytest.raises(ValueError, match="retired"):
        RendererConfig.model_validate({"backend": "musetalk"})

    # Old musetalk_* keys left alongside flashhead_lite / mock are ignored cleanly with a warning.
    legacy_toml = tmp_path / "legacy_keys.toml"
    legacy_toml.write_text(
        '[renderer]\nbackend = "mock"\nmusetalk_batch_size = 16\nmusetalk_repo_dir = "vendor/old"\n',
        encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        cfg = load_config(legacy_toml, load_tuned=False)
    assert cfg.renderer.backend == "mock"
    assert not hasattr(cfg.renderer, "musetalk_batch_size")
    assert any("retired MuseTalk" in rec.message for rec in caplog.records)


def test_find_yunet_model_prefers_env_and_local_models_yunet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yunet_dir = tmp_path / "models" / "yunet"
    yunet_dir.mkdir(parents=True)
    yunet_file = yunet_dir / YUNET_FILENAME
    yunet_file.write_bytes(b"fake-onnx")

    monkeypatch.delenv("TALKING_HEAD_YUNET_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)
    assert find_yunet_model() == yunet_file

    custom = tmp_path / "custom_yunet.onnx"
    custom.write_bytes(b"custom-onnx")
    monkeypatch.setenv("TALKING_HEAD_YUNET_MODEL", str(custom))
    assert find_yunet_model() == custom


def test_ws_url_to_http_health() -> None:
    assert ws_url_to_http_health("ws://192.168.1.50:8766/ws/render") == "http://192.168.1.50:8766/health"
    assert ws_url_to_http_health("wss://gpu.local:9000/ws/render") == "https://gpu.local:9000/health"


@pytest.mark.asyncio
async def test_doctor_reports_mock_mode_cleanly() -> None:
    cfg = AppConfig().with_mock_mode()
    res = await check_heylook(cfg)
    assert res.status == "MOCK"
    vres = await check_vision(cfg)
    assert vres.status == "MOCK"


@pytest.mark.asyncio
async def test_doctor_check_vision_reports_local_cuda_and_missing_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talking_head import doctor
    from talking_head.tuner import GPUInfo

    monkeypatch.setattr(
        doctor,
        "probe_local_gpu",
        lambda: GPUInfo(
            available=True,
            name="NVIDIA RTX 4090",
            sm_major=8,
            sm_minor=9,
            total_vram_mb=24564.0,
            free_vram_mb=18100.0,
        ),
    )

    # Local checkpoint directory present -> OK with CUDA VRAM readout
    ckpt = tmp_path / "embeddinggemma-2"
    ckpt.mkdir()
    cfg_ok = AppConfig().with_mock_mode()
    cfg_ok.vision.classifier_backend = "local_cuda"
    cfg_ok.vision.embedding_model_path = str(ckpt)
    res_ok = await check_vision(cfg_ok)
    assert res_ok.status == "OK"
    assert "NVIDIA RTX 4090" in res_ok.detail
    assert "18100 MiB free OK" in res_ok.detail

    # Missing local checkpoint and mock heylook (no ANE) -> WARN (graceful pixel_diff fallback)
    cfg_warn = AppConfig().with_mock_mode()
    cfg_warn.vision.classifier_backend = "local_cuda"
    cfg_warn.vision.embedding_model_path = str(tmp_path / "does-not-exist")
    res_warn = await check_vision(cfg_warn)
    assert res_warn.status == "WARN"
    assert "missing" in res_warn.detail


@pytest.mark.asyncio
async def test_heylook_list_models_filters_out_embedding_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        assert request.headers.get("x-api-key") == "secret-key"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "qwen3-embed", "capabilities": ["embedding"]},
                    {"id": "qwen3-vl-30b", "capabilities": ["chat", "vision", "thinking"]},
                ]
            },
        )

    client = HeylookMessagesClient(HeylookConfig(base_url="http://heylook.test", api_key="secret-key"))
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        headers={"x-api-key": "secret-key"},
        transport=httpx.MockTransport(handler),
    )
    try:
        models = await client.list_models()
        assert models == ["qwen3-vl-30b"]
        meta = client._model_meta["qwen3-vl-30b"]
        assert meta.supports_chat is True
        assert meta.supports_vision is True
        assert meta.supports_thinking is True
        assert meta.supports_thinking_budget is False
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_check_heylook_non_mock_ok_401_and_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from talking_head import doctor as doc_mod

    state: dict[str, Any] = {
        "caps_status": 200,
        "models": [
            {
                "id": "Qwen4-35B",
                "provider": "mlx",
                "capabilities": ["chat", "vision"],
                "engine": {
                    "speculative": {"drafter": "Qwen4-35B-mtp"},
                    "settings": {"metal_keep_alive": 120},
                },
            }
        ],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/capabilities":
            if state["caps_status"] == 401:
                return httpx.Response(401, json={"error": {"code": "auth_required"}})
            return httpx.Response(200, json={"server_version": "2.0.417"})
        if request.url.path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": {"Qwen4-35B": {}}})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": state["models"]})
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        doc_mod.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_async_client(
            base_url=kw.get("base_url", "http://heylook.test"),
            headers=kw.get("headers"),
            transport=httpx.MockTransport(_handler),
        ),
    )

    class _PatchedHeylook(HeylookMessagesClient):
        def __init__(self, cfg: HeylookConfig) -> None:
            super().__init__(cfg)
            self._client = orig_async_client(
                base_url=cfg.base_url,
                transport=httpx.MockTransport(_handler),
            )

    monkeypatch.setattr(doc_mod, "HeylookMessagesClient", _PatchedHeylook)

    cfg = AppConfig()
    cfg.heylook.base_url = "http://heylook.test"
    cfg.heylook.model = "Qwen4-35B"

    # 1. Healthy OK with version, drafter, keep_alive, and resident models
    ok = await doc_mod.check_heylook(cfg)
    assert ok.status == "OK"
    assert "v2.0.417" in ok.detail
    assert "spec=Qwen4-35B-mtp" in ok.detail
    assert "keep_alive=120s" in ok.detail

    # 2. Missing configured model -> FAIL listing available models
    cfg_missing = AppConfig()
    cfg_missing.heylook.base_url = "http://heylook.test"
    cfg_missing.heylook.model = "nonexistent-model"
    miss = await doc_mod.check_heylook(cfg_missing)
    assert miss.status == "FAIL"
    assert "not in chat models" in miss.detail

    # 3. 401 auth_required -> FAIL with actionable hint
    state["caps_status"] = 401
    unauth = await doc_mod.check_heylook(cfg)
    assert unauth.status == "FAIL"
    assert "401 auth_required" in unauth.detail


@pytest.mark.asyncio
async def test_check_audio_endpoint_fallback_401_and_probe_tts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from talking_head import doctor as doc_mod

    state: dict[str, Any] = {"health": 404, "models": 200}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(state["health"])
        if request.url.path == "/v1/models":
            return httpx.Response(state["models"], json={"data": []})
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        doc_mod.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_async_client(
            base_url=kw.get("base_url", "http://audio.test"),
            headers=kw.get("headers"),
            transport=httpx.MockTransport(_handler),
        ),
    )

    # /health 404 falls back to /v1/models 200 -> OK
    res = await doc_mod.check_audio_endpoint(
        "STT",
        backend="heylook_audio",
        base_url="http://audio.test",
        model="cohere-ane",
        api_key="",
    )
    assert res.status == "OK"

    # 401 on /health -> FAIL immediately
    state["health"] = 401
    res_401 = await doc_mod.check_audio_endpoint(
        "STT",
        backend="heylook_audio",
        base_url="http://audio.test",
        model="cohere-ane",
        api_key="",
    )
    assert res_401.status == "FAIL"
    assert "401 auth_required" in res_401.detail

    # probe_tts=True: raw PCM16 -> OK, RIFF WAV header -> WARN, error -> FAIL
    state["health"] = 200
    probe_reply: dict[str, Any] = {
        "ok": True,
        "ttfa_ms": 142.0,
        "total_bytes": 19200,
        "sample_rate_header": "24000",
        "is_wav": False,
        "voice_cache": "prefix_hit",
    }

    async def _fake_probe(**_kw: Any) -> dict[str, Any]:
        return dict(probe_reply)

    monkeypatch.setattr(doc_mod, "probe_tts_stream", _fake_probe)
    ok_pcm = await doc_mod.check_audio_endpoint(
        "TTS",
        backend="heylook_audio",
        base_url="http://audio.test",
        model="qwen3-tts",
        api_key="",
        probe_tts=True,
    )
    assert ok_pcm.status == "OK"
    assert "raw PCM16" in ok_pcm.detail
    assert "voice_cache=prefix_hit" in ok_pcm.detail

    probe_reply["is_wav"] = True
    warn_wav = await doc_mod.check_audio_endpoint(
        "TTS",
        backend="heylook_audio",
        base_url="http://audio.test",
        model="qwen3-tts",
        api_key="",
        probe_tts=True,
    )
    assert warn_wav.status == "WARN"
    assert "RIFF/WAV" in warn_wav.detail

    probe_reply = {"ok": False, "status_code": 503, "error": "overloaded"}
    fail_tts = await doc_mod.check_audio_endpoint(
        "TTS",
        backend="heylook_audio",
        base_url="http://audio.test",
        model="qwen3-tts",
        api_key="",
        probe_tts=True,
    )
    assert fail_tts.status == "FAIL"
    assert "503" in fail_tts.detail


@pytest.mark.asyncio
async def test_check_renderer_ok_vram_pose_bank_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from talking_head import doctor as doc_mod

    mode = {"status": 200}

    def _handler(_request: httpx.Request) -> httpx.Response:
        if mode["status"] == 500:
            return httpx.Response(500)
        return httpx.Response(
            200,
            json={
                "backend": "flashhead_lite",
                "target_fps": 25,
                "vram_mb": 4074.0,
                "pose_bank": {"size": 2, "capacity": 24},
            },
        )

    orig_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        doc_mod.httpx,
        "AsyncClient",
        lambda *a, **kw: orig_async_client(transport=httpx.MockTransport(_handler)),
    )

    cfg = AppConfig()
    ok = await doc_mod.check_renderer(cfg)
    assert ok.status == "OK"
    assert "flashhead_lite" in ok.detail
    assert "4074 MiB VRAM" in ok.detail
    assert "poses=2/24" in ok.detail

    mode["status"] = 500
    fail = await doc_mod.check_renderer(cfg)
    assert fail.status == "FAIL"
    assert "HTTP 500" in fail.detail


@pytest.mark.asyncio
async def test_run_checks_discards_stale_overlay_on_working_copy_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_checks must probe using a fresh working copy while leaving cfg intact for check_tune_profile."""
    from talking_head import doctor as doc_mod
    from talking_head.tuner import RuntimeProfile

    cfg = AppConfig()
    cfg.heylook.backend = "heylook_messages"
    cfg.orchestrator.auto_tune_runtime = True
    cfg.tune_meta = {"schema": 1, "selected_model": "old-model", "tuned_at": "2026-01-01"}
    cfg.tts.model = "old-tts"
    cfg.set_tuned_fields({"tts": {"model"}})

    seen_tts_models: list[str] = []
    seen_tune_meta_in_profile_check: list[dict[str, Any]] = []

    async def _fake_resolve(_c: AppConfig) -> RuntimeProfile:
        return RuntimeProfile(
            selected_model="new-llm",
            recommended_stt_model="new-stt",
            recommended_tts_model="new-tts",
            audio_stt_models=["new-stt"],
            audio_tts_models=["new-tts"],
            audio_on_heylook=True,
        )

    monkeypatch.setattr(doc_mod, "resolve_runtime_profile", _fake_resolve)
    monkeypatch.setattr(doc_mod, "overlay_stale_reasons", lambda c, _p: ["schema 1 < 2"] if c.tune_meta else [])

    async def _fake_check_heylook(_c: AppConfig) -> doc_mod.CheckResult:
        return doc_mod.CheckResult("LLM (heylook)", "OK", "ok")

    async def _fake_check_audio(name: str, **kw: Any) -> doc_mod.CheckResult:
        if name == "TTS":
            seen_tts_models.append(kw["model"])
        return doc_mod.CheckResult(name, "OK", kw["model"])

    async def _fake_check_vision(_c: AppConfig) -> doc_mod.CheckResult:
        return doc_mod.CheckResult("Vision / Tier-1", "OK", "ok")

    async def _fake_check_renderer(_c: AppConfig) -> doc_mod.CheckResult:
        return doc_mod.CheckResult("Renderer (4090)", "OK", "ok")

    async def _fake_check_tune(orig_cfg: AppConfig) -> doc_mod.CheckResult:
        seen_tune_meta_in_profile_check.append(dict(orig_cfg.tune_meta))
        return doc_mod.CheckResult("Tune profile", "WARN", "overlay stale")

    monkeypatch.setattr(doc_mod, "check_heylook", _fake_check_heylook)
    monkeypatch.setattr(doc_mod, "check_audio_endpoint", _fake_check_audio)
    monkeypatch.setattr(doc_mod, "check_vision", _fake_check_vision)
    monkeypatch.setattr(doc_mod, "check_renderer", _fake_check_renderer)
    monkeypatch.setattr(doc_mod, "check_tune_profile", _fake_check_tune)

    results = await doc_mod.run_checks(cfg, probe_tts=True)
    assert len(results) == 6
    assert seen_tts_models == ["new-tts"]
    # Original cfg must still hold stale tune_meta so check_tune_profile reports drift accurately.
    assert seen_tune_meta_in_profile_check == [
        {"schema": 1, "selected_model": "old-model", "tuned_at": "2026-01-01"}
    ]
    assert cfg.tts.model == "old-tts"
