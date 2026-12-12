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
