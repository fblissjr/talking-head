"""Workshop ingest: voice clips are cut to detected speech, and phone videos come out upright."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head import ingest
from talking_head.config import AppConfig

SR = 24000
SILERO = Path(__file__).resolve().parents[1] / "models" / "vad" / "silero_vad.onnx"


def _signal(total_s: float, speech: list[tuple[float, float]]) -> bytes:
    """Quiet noise everywhere, a loud voiced tone where `speech` says someone talks."""
    rng = np.random.default_rng(0)
    n = int(total_s * SR)
    x = rng.normal(0.0, 0.004, n).astype(np.float32)
    t = np.arange(n) / SR
    for s, e in speech:
        i0, i1 = int(s * SR), int(e * SR)
        x[i0:i1] += 0.3 * np.sin(2 * np.pi * 180.0 * t[i0:i1]) * (0.6 + 0.4 * np.sin(2 * np.pi * 4.0 * t[i0:i1]))
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2").tobytes()


@pytest.fixture
def fake_speech(monkeypatch: Any):
    """Stand in for Silero: the test says where the speech is."""

    def install(runs: list[tuple[float, float]] | None) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []

        def fake(pcm16: bytes, *, sample_rate: int, silero_path: str | None):
            calls.append({"silero_path": silero_path})
            return None if not silero_path else runs

        monkeypatch.setattr(ingest, "find_speech_runs", fake)
        return calls

    return install


def test_short_upload_is_trimmed_to_its_speech(fake_speech: Any) -> None:
    fake_speech([(4.0, 8.4)])
    clip, meta = ingest.pick_clean_voice_clip(_signal(9.0, [(4.0, 8.4)]), sample_rate=SR, silero_path="x")
    assert meta["speech_check"] == "silero"
    # Starts and ends a short pad around the speech, not at the start of the upload.
    assert meta["start_s"] == pytest.approx(4.0 - ingest._SPEECH_PAD_S, abs=0.02)
    assert meta["start_s"] + meta["duration_s"] == pytest.approx(8.4 + ingest._SPEECH_PAD_S, abs=0.02)
    assert len(clip) == pytest.approx(meta["duration_s"] * SR * 2, abs=4)


def test_no_speech_means_no_clip(fake_speech: Any) -> None:
    fake_speech([])
    clip, meta = ingest.pick_clean_voice_clip(_signal(12.0, []), sample_rate=SR, silero_path="x")
    assert clip == b""
    assert meta["no_speech"] is True


def test_a_moment_of_speech_is_not_enough_for_a_voice(fake_speech: Any) -> None:
    fake_speech([(3.0, 3.6)])
    clip, meta = ingest.pick_clean_voice_clip(_signal(8.0, [(3.0, 3.6)]), sample_rate=SR, silero_path="x")
    assert clip == b""
    assert meta["no_speech"] is True


def test_long_upload_picks_the_fuller_stretch_and_ends_in_a_pause(fake_speech: Any) -> None:
    runs = [(2.0, 5.0), (5.6, 9.0), (15.0, 17.0)]
    fake_speech(runs)
    _, meta = ingest.pick_clean_voice_clip(_signal(25.0, runs), sample_rate=SR, silero_path="x")
    start, end = meta["start_s"], meta["start_s"] + meta["duration_s"]
    assert start == pytest.approx(2.0 - ingest._SPEECH_PAD_S, abs=0.02)
    assert end == pytest.approx(9.0 + ingest._SPEECH_PAD_S, abs=0.02)
    assert meta["speech_s"] == pytest.approx(6.4, abs=0.01)


def test_a_long_pause_splits_the_clip(fake_speech: Any) -> None:
    runs = [(1.0, 3.0), (6.0, 9.5)]  # 3 s apart: longer than a clip may span
    fake_speech(runs)
    _, meta = ingest.pick_clean_voice_clip(_signal(12.0, runs), sample_rate=SR, silero_path="x")
    assert meta["start_s"] == pytest.approx(6.0 - ingest._SPEECH_PAD_S, abs=0.02)


def test_unbroken_talking_longer_than_a_clip_is_cut_at_a_quiet_point(fake_speech: Any) -> None:
    fake_speech([(1.0, 20.0)])
    pcm = _signal(22.0, [(1.0, 20.0)])
    clip, meta = ingest.pick_clean_voice_clip(pcm, sample_rate=SR, silero_path="x")
    assert 6.0 <= meta["duration_s"] <= 10.0
    # Starts near the speech, give or take the valley search either side of it.
    assert abs(meta["start_s"] - (1.0 - ingest._SPEECH_PAD_S)) <= 0.65
    # Speech is counted in the clip actually returned, after the cut.
    speech_in_clip = min(20.0, meta["start_s"] + meta["duration_s"]) - max(1.0, meta["start_s"])
    assert meta["speech_s"] == pytest.approx(speech_in_clip, abs=0.02)
    # The last 50 ms are quieter than the clip as a whole: the cut falls between "words".
    seg = np.frombuffer(clip, "<i2").astype(np.float32)
    tail = seg[-int(0.05 * SR) :]
    assert np.sqrt(np.mean(tail**2)) < 0.8 * np.sqrt(np.mean(seg**2))


def test_without_silero_the_old_loudness_picker_runs(fake_speech: Any) -> None:
    calls = fake_speech([(4.0, 8.4)])
    clip, meta = ingest.pick_clean_voice_clip(_signal(9.0, [(4.0, 8.4)]), sample_rate=SR)
    assert calls == [{"silero_path": None}]
    assert meta["speech_check"] == "off"
    # The old picker returns a short upload whole.
    assert meta["start_s"] == 0.0 and meta["duration_s"] == pytest.approx(9.0, abs=0.01)
    assert clip


@pytest.mark.skipif(not SILERO.is_file(), reason="Silero VAD model not installed")
def test_real_silero_hears_no_speech_in_a_steady_tone() -> None:
    t = np.arange(int(10 * SR)) / SR
    tone = np.clip(np.round(np.sin(2 * np.pi * 440.0 * t) * 8000.0), -32768, 32767).astype("<i2").tobytes()
    clip, meta = ingest.pick_clean_voice_clip(tone, sample_rate=SR, silero_path=str(SILERO))
    assert meta["speech_check"] == "silero"
    assert clip == b"" and meta["no_speech"] is True


def test_ingest_route_passes_the_configured_silero_model(tmp_path: Path, monkeypatch: Any) -> None:
    from talking_head.audio_utils import pcm16_to_wav_bytes
    from talking_head.orchestrator import app as app_module
    from talking_head.orchestrator.routes import workshop

    seen: list[str | None] = []

    def recording_picker(
        pcm16: bytes, *, sample_rate: int, silero_path: str | None = None, **_kwargs: Any
    ):
        seen.append(silero_path)
        return b"", {"duration_s": 0.0, "rms": 0.0, "speech_ratio": 0.0, "no_speech": True}

    monkeypatch.setattr(workshop, "pick_clean_voice_clip", recording_picker)
    cfg = AppConfig().with_mock_mode()
    cfg.vad.silero_onnx_path = "models/vad/silero_vad.onnx"
    app = app_module.create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    wav = pcm16_to_wav_bytes(b"\x00\x01" * SR, sample_rate=SR)
    with TestClient(app) as client:
        res = client.post("/api/ingest/media?filename=clip.wav&transcribe=false", content=wav)
    assert res.status_code == 200
    assert seen == ["models/vad/silero_vad.onnx"]


def test_ingest_route_says_no_speech_instead_of_failing(tmp_path: Path, monkeypatch: Any) -> None:
    """Audio with nobody talking is an answer about the file, not a 400 'could not extract'."""
    import io
    import wave

    from talking_head.orchestrator import app as app_module
    from talking_head.orchestrator.routes import workshop

    def no_speech_picker(
        pcm16: bytes, *, sample_rate: int, silero_path: str | None = None, **_kwargs: Any
    ):
        # Like the real picker: "no speech" is only said about sound that is there.
        return b"", {"duration_s": 0.0, "rms": 0.0, "speech_ratio": 0.0, "no_speech": len(pcm16) >= 200}

    monkeypatch.setattr(workshop, "pick_clean_voice_clip", no_speech_picker)
    app = app_module.create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(_signal(6.0, []))
    ok, jpg = cv2.imencode(".jpg", np.full((240, 320, 3), 120, np.uint8))
    assert ok
    with TestClient(app) as client:
        audio_only = client.post("/api/ingest/media?filename=hum.wav&transcribe=false", content=buf.getvalue())
        picture = client.post("/api/ingest/media?filename=still.jpg", content=jpg.tobytes())
    assert audio_only.status_code == 200
    assert audio_only.json()["voice_clip"] is None
    assert audio_only.json()["no_speech"] is True
    assert audio_only.json()["portraits"] == []
    # A photo has no sound at all, which is not the same as sound with no speech.
    assert picture.status_code == 200 and picture.json()["no_speech"] is False


@pytest.mark.parametrize(
    ("rotation", "expected_corner"),
    [(0, (0, 0)), (-90, (0, 1)), (90, (1, 0)), (180, (1, 1)), (270, (0, 1))],
)
def test_display_rotation_turns_the_frame(rotation: float, expected_corner: tuple[int, int]) -> None:
    # A frame 40 high and 60 wide with a bright block in its top-left corner.
    frame = np.zeros((40, 60, 3), np.uint8)
    frame[:10, :10] = 255
    out = ingest.apply_display_rotation(frame, rotation)
    h, w = out.shape[:2]
    if rotation in (90, -90, 270):
        assert (h, w) == (60, 40)
    else:
        assert (h, w) == (40, 60)
    row, col = expected_corner
    corner = out[row * (h - 10) : row * (h - 10) + 10, col * (w - 10) : col * (w - 10) + 10]
    assert corner.mean() > 200


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_phone_video_with_a_rotation_tag_comes_out_upright(tmp_path: Path) -> None:
    # The picture as it should be seen: portrait, bright block at the top.
    upright = np.zeros((320, 240, 3), np.uint8)
    upright[:40, :, :] = 255
    still = tmp_path / "upright.png"
    cv2.imwrite(str(still), upright)
    # As a phone stores it: the sensor's sideways pixels, plus a tag to turn them back.
    sideways = tmp_path / "sideways.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-t", "1", "-i", str(still),
         "-vf", "transpose=2,format=yuv420p", "-r", "10", str(sideways)],
        check=True,
    )
    tagged = tmp_path / "phone.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-display_rotation", "-90", "-i", str(sideways),
         "-c", "copy", str(tagged)],
        check=True,
    )
    cands = ingest.extract_portrait_candidates(tagged, framing="full_frame", max_candidates=1)
    assert cands
    frame = cv2.imdecode(np.frombuffer(cands[0]["full_jpeg"], np.uint8), cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    assert h > w  # portrait again
    assert frame[: h // 10].mean() > 200  # the bright block is back at the top
    assert frame[h // 2 :].mean() < 40


def test_dedicated_audio_upload_uses_wider_clip_window_and_keeps_12s_memo(
    tmp_path: Path, fake_speech: Any, monkeypatch: Any
) -> None:
    """Dedicated audio uploads keep up to 15 s (target 12 s) instead of cutting a 12.5 s memo at 7 s."""
    import io
    import wave

    from talking_head.orchestrator import app as app_module
    from talking_head.orchestrator.routes import workshop

    # Two stretches separated by a 0.8 s pause (total speech span ~12.2 s):
    # - With default 10 s cap, the second stretch is dropped (~7.1 s clip, under 8 s).
    # - With dedicated audio 15 s / 12 s bounds, both stretches stay together (~12.2 s).
    runs = [(0.5, 7.1), (7.9, 12.3)]
    fake_speech(runs)
    pcm = _signal(12.6, runs)

    _, video_meta = ingest.pick_clean_voice_clip(pcm, sample_rate=SR, silero_path="x")
    assert video_meta["duration_s"] <= 10.0

    _, audio_meta = ingest.pick_clean_voice_clip(
        pcm,
        sample_rate=SR,
        min_s=ingest.AUDIO_UPLOAD_CLIP_MIN_S,
        max_s=ingest.AUDIO_UPLOAD_CLIP_MAX_S,
        target_s=ingest.AUDIO_UPLOAD_CLIP_TARGET_S,
        silero_path="x",
    )
    assert 11.5 <= audio_meta["duration_s"] <= 15.0

    # Verify /api/ingest/media passes the wider bounds for audio_raw uploads (and not for non-audio).
    recorded_calls: list[dict[str, Any]] = []

    def spy_picker(pcm16: bytes, **kwargs: Any):
        recorded_calls.append(dict(kwargs))
        return ingest.pick_clean_voice_clip(pcm16, **kwargs)

    monkeypatch.setattr(workshop, "pick_clean_voice_clip", spy_picker)
    cfg = AppConfig().with_mock_mode()
    cfg.vad.silero_onnx_path = "x"
    app = app_module.create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm)
    with TestClient(app) as client:
        res = client.post("/api/ingest/media?filename=memo.wav&transcribe=false", content=buf.getvalue())
    assert res.status_code == 200, res.text
    assert recorded_calls[-1]["max_s"] == ingest.AUDIO_UPLOAD_CLIP_MAX_S
    assert recorded_calls[-1]["target_s"] == ingest.AUDIO_UPLOAD_CLIP_TARGET_S
    assert res.json()["voice_clip"]["duration_s"] > 10.0
