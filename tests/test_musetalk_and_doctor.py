import httpx
import numpy as np
import pytest

from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.config import AppConfig, HeylookConfig
from talking_head.doctor import check_heylook, check_vision, ws_url_to_http_health
from talking_head.renderer.musetalk_backend import (
    TurnAudioWindow,
    _pushd,
    _unpack_musetalk_models,
    blend_face_roi_bgr,
    draw_inpaint_box_bgr,
    resample_pcm16_to_16k_float32,
)
from talking_head.renderer.prep_avatar import (
    build_cycle_frames,
    sample_video_indices,
    smooth_bboxes,
    yunet_face_to_musetalk_bbox,
)


def test_resample_pcm16_24k_to_16k() -> None:
    # 0.2s sine wave at 24 kHz = 4800 samples -> should become 3200 samples at 16 kHz
    t = np.arange(4800, dtype=np.float32) / 24000.0
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype("<i2").tobytes()
    out = resample_pcm16_to_16k_float32(pcm, sample_rate=24000)
    assert out.dtype == np.float32
    assert len(out) == 3200
    assert 0.4 < float(np.max(np.abs(out))) < 0.6


def test_turn_audio_window_sliding_context_and_flush() -> None:
    win = TurnAudioWindow(fps=25, src_sample_rate=24000, context_frames_left=2)
    # 25 FPS @ 24 kHz = 960 samples/frame (1920 bytes/frame).
    # Push 2.5 frames (2400 samples = 4800 bytes).
    pcm_a = (np.ones(2400, dtype="<i2") * 3000).tobytes()
    win.push(pcm_a, 24000)

    n1, audio1, slices1, left1 = win.pop_ready(flush=False)
    assert n1 == 2
    assert left1 == 0
    assert len(audio1) == 2 * 640
    assert len(slices1) == 2
    assert all(len(s) == 1920 for s in slices1)

    # Push another 1.0 frame (total remaining = 1.5 frames -> 1 ready, 0.5 buffered)
    pcm_b = (np.ones(960, dtype="<i2") * 4000).tobytes()
    win.push(pcm_b, 24000)
    n2, audio2, slices2, left2 = win.pop_ready(flush=False)
    assert n2 == 1
    assert left2 == 2  # 2-frame left context carried from chunk 1
    assert len(audio2) == (2 + 1) * 640
    assert len(slices2) == 1

    # Flush remaining 0.5 frame -> pads to 1 full frame with silence
    n3, audio3, slices3, left3 = win.pop_ready(flush=True)
    assert n3 == 1
    assert left3 == 2
    assert len(audio3) == (2 + 1) * 640
    assert len(slices3) == 1
    assert len(slices3[0]) == 1920


def test_draw_inpaint_box_bgr_preserves_shape() -> None:
    img = np.zeros((720, 405, 3), dtype=np.uint8)
    out = draw_inpaint_box_bgr(img, (100, 200, 300, 420))
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert int(out.sum()) > 0


def test_blend_face_roi_bgr_matches_pil_paste() -> None:
    from PIL import Image

    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, size=(320, 240, 3), dtype=np.uint8)
    face_box = (60, 80, 160, 190)
    crop_box = (40, 60, 180, 210)
    face = rng.integers(0, 255, size=(110, 100, 3), dtype=np.uint8)
    mask = np.zeros((150, 140), dtype=np.uint8)
    mask[40:120, 30:110] = 200
    mask[60:100, 50:90] = 255

    got = blend_face_roi_bgr(frame, face, face_box, mask, crop_box)

    # PIL reference matching upstream musetalk.utils.blending.get_image_blending
    body_pil = Image.fromarray(frame[:, :, ::-1])
    face_pil = Image.fromarray(face[:, :, ::-1])
    face_large = body_pil.crop(crop_box)
    face_large.paste(face_pil, (face_box[0] - crop_box[0], face_box[1] - crop_box[1]))
    body_pil.paste(face_large, crop_box[:2], Image.fromarray(mask).convert("L"))
    ref = np.asarray(body_pil)[:, :, ::-1]

    assert got.shape == ref.shape
    assert np.max(np.abs(got.astype(np.int16) - ref.astype(np.int16))) <= 1


def test_musetalk_unpack_and_pushd_restores_cwd(tmp_path) -> None:
    from pathlib import Path

    assert _unpack_musetalk_models(("vae", "unet", "pe")) == ("vae", "unet", "pe")
    assert _unpack_musetalk_models(("audio", "vae", "unet", "pe")) == ("vae", "unet", "pe")
    orig = Path.cwd()
    with _pushd(tmp_path):
        assert Path.cwd().resolve() == tmp_path.resolve()
    assert Path.cwd() == orig


def test_prep_avatar_resampling_and_ping_pong_cycle() -> None:
    # 1 second at 30 FPS resampled to 25 FPS -> 25 frames spanning [0..29]
    idxs = sample_video_indices(30, src_fps=30.0, target_fps=25)
    assert len(idxs) == 25
    assert idxs[0] == 0
    assert idxs[-1] <= 29

    # Ping-pong of [0, 1, 2, 3] -> [0, 1, 2, 3, 2, 1] (no duplicated turnaround frames)
    assert build_cycle_frames([0, 1, 2, 3], ping_pong=True) == [0, 1, 2, 3, 2, 1]
    assert build_cycle_frames([0, 1, 2, 3], ping_pong=False) == [0, 1, 2, 3]


def test_yunet_bbox_expansion_and_temporal_smoothing() -> None:
    # Tight YuNet face box [x=200, y=150, w=200, h=250] in a 1080x1920 frame
    row = [200.0, 150.0, 200.0, 250.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.99]
    x1, y1, x2, y2 = yunet_face_to_musetalk_bbox(row, img_w=1080, img_h=1920, bbox_shift=10)
    assert x1 < 200 and x2 > 400
    assert y1 < 150 and y2 > 400 + 40  # extra chin/jaw margin + bbox_shift
    assert 0 <= x1 < x2 <= 1080
    assert 0 <= y1 < y2 <= 1920

    # Temporal smoothing damps sudden 1-frame detector spike
    noisy = [(100, 100, 300, 350), (140, 100, 340, 350), (100, 100, 300, 350)]
    sm = smooth_bboxes(noisy, alpha=0.35)
    assert sm[0] == (100, 100, 300, 350)
    assert 105 < sm[1][0] < 125  # damped significantly vs raw 140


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
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talking_head import doctor
    from talking_head.tuner import GPUInfo

    monkeypatch.setattr(
        doctor,
        "probe_local_gpu",
        lambda: GPUInfo(available=True, name="NVIDIA RTX 4090", sm_major=8, sm_minor=9, total_vram_mb=24564.0, free_vram_mb=18100.0),
    )

    # Local checkpoint directory present -> OK with CUDA VRAM readout
    ckpt = tmp_path / "embeddinggemma-2"
    ckpt.mkdir()
    cfg_ok = AppConfig().with_mock_mode()
    cfg_ok.vision.classifier_backend = "auto"
    cfg_ok.vision.embedding_model_path = str(ckpt)
    res_ok = await check_vision(cfg_ok)
    assert res_ok.status == "OK"
    assert "NVIDIA RTX 4090" in res_ok.detail
    assert "18100 MiB free OK" in res_ok.detail

    # Missing local checkpoint and mock heylook (no ANE) -> WARN (graceful pixel_diff fallback)
    cfg_warn = AppConfig().with_mock_mode()
    cfg_warn.vision.classifier_backend = "auto"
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
