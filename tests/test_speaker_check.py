"""Second-voice check for Workshop voice clips (talking_head.speaker_check and its use in ingest)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from talking_head import ingest, speaker_check
from talking_head.config import AppConfig

SR = 24000
MODEL = Path(__file__).resolve().parents[1] / "models" / "Wespeaker_wespeaker-voxceleb-resnet34-LM"


def test_fbank_matches_torchaudio_reference_values() -> None:
    # torchaudio.compliance.kaldi.fbank(x * 32768, num_mel_bins=80, frame_length=25, frame_shift=10,
    # dither=0, window_type="hamming", sample_frequency=16000) on this signal, computed with
    # torchaudio (the app's venv has none): frames 0, 40, 97 at bins 0, 10, 30, 55, 79.
    t = np.arange(16000) / 16000.0
    x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 1300 * t * (1 + t)) + 0.05 * np.sin(2 * np.pi * 5100 * t)
    f = speaker_check.fbank(x * 32768.0)
    assert f.shape == (98, 80)
    expected = {
        0: [15.5194, 15.807, 16.225, 12.2325, 14.0076],
        40: [15.4227, 15.7458, 14.1068, 14.7196, 14.6743],
        97: [14.938, 15.6706, 14.3234, 17.2161, 14.0887],
    }
    for frame, values in expected.items():
        got = [float(f[frame, b]) for b in (0, 10, 30, 55, 79)]
        assert got == pytest.approx(values, abs=2e-3)


def _signal(total_s: float, speech: list[tuple[float, float]]) -> bytes:
    rng = np.random.default_rng(0)
    n = int(total_s * SR)
    x = rng.normal(0.0, 0.004, n).astype(np.float32)
    t = np.arange(n) / SR
    for s, e in speech:
        i0, i1 = int(s * SR), int(e * SR)
        x[i0:i1] += 0.3 * np.sin(2 * np.pi * 180.0 * t[i0:i1]) * (0.6 + 0.4 * np.sin(2 * np.pi * 4.0 * t[i0:i1]))
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2").tobytes()


@pytest.fixture
def two_people(monkeypatch: Any):
    """Speech where the test says, and a stand-in embedder: voice B between `b_from` and `b_to`."""

    def install(runs: list[tuple[float, float]], b_from: float, b_to: float) -> None:
        monkeypatch.setattr(ingest, "find_speech_runs", lambda pcm16, *, sample_rate, silero_path: runs)
        monkeypatch.setattr(speaker_check, "_session", lambda path: object() if path else None)
        rng = np.random.default_rng(1)
        voice_a, voice_b = np.eye(256)[0], np.eye(256)[1]

        def fake_embed(session: Any, wave16k: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
            rows = []
            for s, e in spans:
                in_b = max(0.0, min(e, b_to) - max(s, b_from)) / (e - s)
                v = (voice_b if in_b > 0.5 else voice_a) + 0.4 * rng.normal(0, 1, 256) / 16
                rows.append(v / np.linalg.norm(v))
            return np.stack(rows)

        monkeypatch.setattr(speaker_check, "embed_windows", fake_embed)

    return install


def test_a_second_voice_in_the_same_clip_is_left_out(two_people: Any) -> None:
    runs = [(0.5, 6.0), (6.8, 9.5)]  # 9.2 s together: one clip would hold both
    two_people(runs, 6.8, 9.5)
    _, meta = ingest.pick_clean_voice_clip(
        _signal(10.0, runs), sample_rate=SR, silero_path="x", speaker_model_path="m"
    )
    assert meta["voice_check"] == "two_voices"
    assert meta["start_s"] + meta["duration_s"] <= 6.8  # ends before B starts
    assert meta["other_voice_s"] == pytest.approx(2.7, abs=0.01)


def test_a_voice_change_without_a_pause_is_cut_on_the_safe_side(two_people: Any) -> None:
    runs = [(0.5, 9.5)]  # one unbroken run: A, then B from 6.5 s
    two_people(runs, 6.5, 9.5)
    _, meta = ingest.pick_clean_voice_clip(
        _signal(10.0, runs), sample_rate=SR, silero_path="x", speaker_model_path="m"
    )
    assert meta["voice_check"] == "two_voices"
    assert meta["start_s"] + meta["duration_s"] <= 6.5 + 1e-6


def test_the_voice_with_more_speech_is_kept_not_the_louder(two_people: Any) -> None:
    runs = [(0.5, 3.0), (3.6, 9.5)]  # B: 2.5 s at the start; A: the 5.9 s after it
    two_people(runs, 0.5, 3.0)
    rng = np.random.default_rng(2)
    x = np.frombuffer(_signal(10.0, runs), "<i2").astype(np.float32)
    x[int(0.5 * SR) : int(3.0 * SR)] *= 2.5  # B is much louder
    x += rng.normal(0, 1, x.size)
    pcm = np.clip(x, -32768, 32767).astype("<i2").tobytes()
    _, meta = ingest.pick_clean_voice_clip(pcm, sample_rate=SR, silero_path="x", speaker_model_path="m")
    assert meta["voice_check"] == "two_voices"
    assert meta["start_s"] >= 3.0


def test_one_voice_picks_the_same_clip_as_without_the_check(two_people: Any) -> None:
    runs = [(0.5, 4.0), (4.6, 9.0)]
    two_people(runs, 99.0, 99.0)  # nobody else talks
    pcm = _signal(10.0, runs)
    _, with_check = ingest.pick_clean_voice_clip(pcm, sample_rate=SR, silero_path="x", speaker_model_path="m")
    _, without = ingest.pick_clean_voice_clip(pcm, sample_rate=SR, silero_path="x")
    assert with_check["voice_check"] == "one_voice"
    assert without["voice_check"] == "off"
    assert (with_check["start_s"], with_check["duration_s"]) == (without["start_s"], without["duration_s"])


def test_one_stray_window_is_not_a_second_voice(two_people: Any) -> None:
    runs = [(0.5, 9.5)]
    two_people(runs, 4.3, 5.3)  # B is the majority of one window only
    _, meta = ingest.pick_clean_voice_clip(
        _signal(10.0, runs), sample_rate=SR, silero_path="x", speaker_model_path="m"
    )
    assert meta["voice_check"] == "one_voice"


def test_speech_too_short_to_embed_is_not_counted_as_the_main_voice(two_people: Any) -> None:
    # A talks, a 0.6 s "yeah" nobody can place, A again (all of it would fit in one clip), then B.
    runs = [(0.5, 4.5), (5.0, 5.6), (6.0, 9.5), (10.5, 13.5)]
    two_people(runs, 10.5, 13.5)
    _, meta = ingest.pick_clean_voice_clip(
        _signal(14.0, runs), sample_rate=SR, silero_path="x", speaker_model_path="m"
    )
    assert meta["voice_check"] == "two_voices"
    start, end = meta["start_s"], meta["start_s"] + meta["duration_s"]
    assert end <= 5.0 or start >= 5.6


def test_no_model_means_no_check(monkeypatch: Any) -> None:
    runs = [(0.5, 9.0)]
    monkeypatch.setattr(ingest, "find_speech_runs", lambda pcm16, *, sample_rate, silero_path: runs)
    _, meta = ingest.pick_clean_voice_clip(
        _signal(10.0, runs), sample_rate=SR, silero_path="x", speaker_model_path="/nowhere/model"
    )
    assert meta["voice_check"] == "off"


@pytest.mark.parametrize("busy", [False, True])
def test_an_upload_during_a_reply_skips_the_check(tmp_path: Path, monkeypatch: Any, busy: bool) -> None:
    import io
    import wave

    from fastapi.testclient import TestClient

    from talking_head.orchestrator.app import create_orchestrator_app
    from talking_head.orchestrator.routes import workshop
    from talking_head.orchestrator.turn_manager import TurnManager

    asked: list[str | None] = []

    def picker(pcm16: bytes, *, sample_rate: int, silero_path: str | None = None, speaker_model_path: str | None = None):
        asked.append(speaker_model_path)
        return pcm16[: SR * 2], {"duration_s": 1.0, "rms": 0.1, "speech_ratio": 1.0, "voice_check": "one_voice"}

    monkeypatch.setattr(workshop, "pick_clean_voice_clip", picker)
    monkeypatch.setattr(TurnManager, "is_busy", property(lambda self: busy))
    cfg = AppConfig().with_mock_mode()
    cfg.vision.voice_speaker_model_path = "models/speaker"
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(_signal(3.0, [(0.5, 2.5)]))
    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ws.receive_json()  # the session is registered once it has spoken
        res = client.post("/api/ingest/media?filename=talk.wav&transcribe=false", content=buf.getvalue())
    assert res.status_code == 200
    assert asked == [None if busy else "models/speaker"]
    assert res.json()["voice_clip"]["voice_check"] == ("skipped_busy" if busy else "one_voice")


def test_mock_mode_loads_no_speaker_model() -> None:
    assert AppConfig().with_mock_mode().vision.voice_speaker_model_path == ""


@pytest.mark.skipif(not (MODEL / speaker_check.ONNX_NAME).is_file(), reason="Wespeaker model not installed")
def test_real_model_gives_unit_embeddings_of_the_declared_width() -> None:
    session = speaker_check._session(str(MODEL))
    assert session is not None
    t = np.arange(int(2.0 * speaker_check.SAMPLE_RATE)) / speaker_check.SAMPLE_RATE
    wave = (0.2 * np.sin(2 * np.pi * 150 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    emb = speaker_check.embed_windows(session, wave, [(0.0, 1.5), (0.5, 2.0), (0.2, 1.2)])
    assert emb.shape == (3, 256)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-6)
