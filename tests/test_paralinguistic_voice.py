"""Tests for Tier-1 Paralinguistic Voice Observer, STT acoustics parsing, and TurnManager wiring."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

import httpx
import pytest

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import HTTPSTTClient, MockSTTClient, STTResult
from talking_head.clients.tts import MockTTSClient
from talking_head.config import STTConfig
from talking_head.orchestrator.paralinguistic_voice import ParalinguisticVoiceObserver
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


@pytest.mark.asyncio
async def test_http_stt_client_parses_v20361_acoustics_and_tolerates_absence() -> None:
    responses = [
        {
            "text": "Keep this quiet.",
            "language": "en",
            "duration_s": 2.4,
            "performance": {"latency_ms": 92.0, "rtf": 0.04, "model": "cohere-ane"},
            "acoustics": {
                "rms_db": -23.5,
                "peak_db": -3.7,
                "voiced_s": 1.4,
                "voiced_ratio": 0.49,
                "pause_ratio": 0.15,
                "f0_median_hz": 350.0,
                "f0_iqr_st": 16.2,
                "hf_lf_db": -6.2,
                "words_per_sec": 2.3,
            },
        },
        {
            "text": "Older server response.",
            "language": "en",
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        return httpx.Response(200, json=responses.pop(0))

    hc = httpx.AsyncClient(base_url="http://heylook.test", transport=httpx.MockTransport(handler))
    client = HTTPSTTClient(
        STTConfig(backend="heylook_audio", base_url="http://heylook.test", model="cohere-ane"),
        http_client=hc,
    )
    try:
        r1 = await client.transcribe(b"\x00\x01" * 1600, sample_rate=16000)
        assert r1.text == "Keep this quiet."
        assert r1.duration_s == pytest.approx(2.4)
        assert r1.acoustics is not None
        assert r1.acoustics["voiced_ratio"] == pytest.approx(0.49)
        assert r1.acoustics["hf_lf_db"] == pytest.approx(-6.2)

        r2 = await client.transcribe(b"\x00\x01" * 1600, sample_rate=16000)
        assert r2.text == "Older server response."
        assert r2.duration_s is None
        assert r2.acoustics is None
    finally:
        await hc.aclose()


def test_paralinguistic_observer_agc_safe_whisper_and_relative_styles() -> None:
    obs = ParalinguisticVoiceObserver()

    # Empirical neutral baseline from live heylook v2.0.364
    neutral = {
        "rms_db": -23.27,
        "peak_db": -6.19,
        "voiced_s": 2.58,
        "voiced_ratio": 0.8746,
        "pause_ratio": 0.1349,
        "f0_median_hz": 164.28,
        "f0_iqr_st": 9.544,
        "hf_lf_db": -27.78,
        "words_per_sec": 3.36,
    }
    # Seeding: relative cues stay silent until the caller has 2 normal turns of baseline
    seed_obs = ParalinguisticVoiceObserver()
    seed_obs.observe(neutral, duration_s=3.44)
    assert seed_obs.observe(
        {**neutral, "f0_median_hz": 242.59, "hf_lf_db": -21.51}, duration_s=6.96
    ).cues == []

    o1 = obs.observe(neutral, duration_s=3.44)
    assert o1.cues == []
    assert o1.summary == ""
    assert obs.observe(neutral, duration_s=3.44).cues == []
    assert obs.turns_seen == 2
    assert obs.baseline_f0_hz == pytest.approx(164.3, abs=0.2)

    # AGC-leveled whisper (identical rms_db, drops voiced_ratio, surges hf_lf_db + formant f0 spike!)
    whisper = {
        "rms_db": -23.56,
        "peak_db": -3.66,
        "voiced_s": 2.73,
        "voiced_ratio": 0.4937,
        "pause_ratio": 0.1531,
        "f0_median_hz": 357.9,
        "f0_iqr_st": 16.768,
        "hf_lf_db": -6.15,
        "words_per_sec": 2.34,
    }
    o_wh = obs.observe(whisper, duration_s=6.56)
    assert o_wh.is_whisper is True
    assert o_wh.cues == ["hushed whisper"]
    assert o_wh.summary == "[Caller voice: hushed whisper]"
    # Whisper must NOT corrupt the caller's modal F0 baseline!
    assert obs.turns_seen == 2
    assert obs.baseline_f0_hz == pytest.approx(164.3, abs=0.2)

    # heylook v2.0.368 contract: whispers return f0 = null, and hf_lf_db may be null too
    null_f0_whisper = {
        "rms_db": -31.0,
        "peak_db": -14.0,
        "voiced_s": 0.6,
        "voiced_ratio": 0.22,
        "pause_ratio": 0.2,
        "f0_median_hz": None,
        "f0_iqr_st": None,
        "hf_lf_db": None,
        "words_per_sec": 2.1,
    }
    o_nf = obs.observe(null_f0_whisper, duration_s=2.7, text="keep it down okay")
    assert o_nf.is_whisper is True
    assert o_nf.cues == ["hushed whisper"]
    assert obs.turns_seen == 2

    # Semi-voiced breathy whisper (moderate voiced drop -0.22 + +6 dB HF tilt) also fires hushed whisper
    breathy_whisper = {
        "rms_db": -24.1,
        "peak_db": -6.0,
        "voiced_s": 2.4,
        "voiced_ratio": 0.65,
        "pause_ratio": 0.32,
        "f0_median_hz": 151.0,
        "f0_iqr_st": 5.0,
        "hf_lf_db": -21.6,
        "words_per_sec": 3.2,
    }
    o_bw = obs.observe(breathy_whisper, duration_s=5.0)
    assert o_bw.is_whisper is True
    assert o_bw.cues == ["hushed whisper"]
    assert obs.turns_seen == 2

    # Energetic / animated (+6.7 st above caller's own baseline + brighter spectral effort)
    energetic = {
        "rms_db": -24.25,
        "peak_db": -6.44,
        "voiced_s": 5.22,
        "voiced_ratio": 0.9206,
        "pause_ratio": 0.1818,
        "f0_median_hz": 242.59,
        "f0_iqr_st": 7.809,
        "hf_lf_db": -21.51,
        "words_per_sec": 2.46,
    }
    o_en = obs.observe(energetic, duration_s=6.96)
    assert "bright and animated" in o_en.cues
    assert o_en.deltas["f0_delta_st"] > 6.0

    # Reset back to neutral baseline to test urgent & sigh cleanly
    obs.reset()
    obs.observe(neutral, duration_s=3.44)
    obs.observe(neutral, duration_s=3.44)

    urgent = {
        "rms_db": -24.45,
        "peak_db": -2.32,
        "voiced_s": 3.1,
        "voiced_ratio": 0.8333,
        "pause_ratio": 0.1931,
        "f0_median_hz": 252.54,
        "f0_iqr_st": 5.57,
        "hf_lf_db": -19.33,
        "words_per_sec": 2.94,
    }
    o_urg = obs.observe(urgent, duration_s=4.64)
    assert "urgent and intense" in o_urg.cues

    obs.reset()
    obs.observe(neutral, duration_s=3.44)
    obs.observe(neutral, duration_s=3.44)
    sigh_soft = {
        "rms_db": -23.35,
        "peak_db": -6.47,
        "voiced_s": 4.75,
        "voiced_ratio": 0.8348,
        "pause_ratio": 0.4338,
        "f0_median_hz": 123.28,
        "f0_iqr_st": 2.65,
        "hf_lf_db": -30.24,
        "words_per_sec": 2.45,
    }
    o_sigh = obs.observe(sigh_soft, duration_s=10.08)
    assert "low-energy and hesitant" in o_sigh.cues


def test_paralinguistic_observer_is_speaker_pitch_invariant_and_ignores_tiny_bursts() -> None:
    obs = ParalinguisticVoiceObserver()
    # Short noise click -> ignored cleanly
    tiny = obs.observe({"rms_db": -12.0, "peak_db": -1.0, "voiced_s": 0.10, "voiced_ratio": 0.2, "pause_ratio": 0.8})
    assert tiny.cues == []
    assert obs.turns_seen == 0

    # Child speaker with natural 290 Hz baseline -> Turn 1 & Turn 2 steady stay neutral (no false excited!)
    child_normal = {
        "rms_db": -22.0,
        "peak_db": -5.0,
        "voiced_s": 2.1,
        "voiced_ratio": 0.86,
        "pause_ratio": 0.14,
        "f0_median_hz": 290.0,
        "f0_iqr_st": 6.0,
        "hf_lf_db": -24.0,
        "words_per_sec": 3.0,
    }
    assert obs.observe(child_normal, text="Hi how is your day going").cues == []
    assert obs.observe(child_normal, text="That sounds super fun to me").cues == []
    assert obs.turns_seen == 2

    # Short 1-word backchannel ("Yeah." at 0.35 s) must NOT emit cues or pollute baseline
    backchannel = {
        "rms_db": -28.0,
        "peak_db": -9.0,
        "voiced_s": 0.35,
        "voiced_ratio": 0.72,
        "pause_ratio": 0.45,
        "f0_median_hz": 120.0,
        "f0_iqr_st": 1.2,
        "hf_lf_db": -30.0,
        "words_per_sec": 4.2,
    }
    o_bc = obs.observe(backchannel, duration_s=0.42, text="Yeah.")
    assert o_bc.cues == []
    assert obs.turns_seen == 2
    assert obs.baseline_f0_hz == pytest.approx(290.0, abs=0.5)

    # Short 2-word whisper ("psst wait") still catches hushed whisper cleanly
    short_whisper = {
        "rms_db": -25.0,
        "peak_db": -6.0,
        "voiced_s": 0.38,
        "voiced_ratio": 0.48,
        "pause_ratio": 0.2,
        "f0_median_hz": 360.0,
        "f0_iqr_st": 12.0,
        "hf_lf_db": -7.0,
        "words_per_sec": 2.5,
    }
    o_sw = obs.observe(short_whisper, duration_s=0.7, text="psst wait")
    assert o_sw.is_whisper is True
    assert o_sw.cues == ["hushed whisper"]
    assert obs.turns_seen == 2

    # Truly unvoiced whisper (voiced_s ~0.08 over a 1.1 s utterance) must still be caught
    unvoiced_whisper = {
        "rms_db": -30.0,
        "peak_db": -12.0,
        "voiced_s": 0.08,
        "voiced_ratio": 0.07,
        "pause_ratio": 0.2,
        "f0_median_hz": None,
        "f0_iqr_st": None,
        "hf_lf_db": -3.0,
        "words_per_sec": 1.8,
    }
    o_uw = obs.observe(unvoiced_whisper, duration_s=1.1, text="Shhh, listen!")
    assert o_uw.is_whisper is True
    assert o_uw.cues == ["hushed whisper"]
    assert obs.turns_seen == 2

    # Empty transcript (cough / background noise) never emits cues or updates baseline
    o_noise = obs.observe(child_normal, duration_s=1.5, text="")
    assert o_noise.cues == []
    assert obs.turns_seen == 2

    # Quiet "yeah ok" padded to 1.2 s by browser VAD: only ~0.3 s of speech (2 words / 6.5 wps),
    # so it is too short for whisper analysis even though duration_s passes 0.45 s.
    padded_backchannel = {
        "rms_db": -34.0,
        "peak_db": -18.0,
        "voiced_s": 0.22,
        "voiced_ratio": 0.18,
        "pause_ratio": 0.6,
        "f0_median_hz": 210.0,
        "f0_iqr_st": 1.0,
        "hf_lf_db": -26.0,
        "words_per_sec": 6.5,
    }
    o_pad = obs.observe(padded_backchannel, duration_s=1.2, text="yeah ok")
    assert o_pad.cues == []
    assert o_pad.is_whisper is False
    assert obs.turns_seen == 2


@pytest.mark.asyncio
async def test_turn_manager_injects_caller_voice_cues_on_user_turn_not_system_prompt() -> None:
    calls: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    class _AcousticSTT(MockSTTClient):
        def __init__(self) -> None:
            super().__init__()
            self._items = [
                STTResult(
                    text="Hey there, how are you?",
                    latency_ms=80.0,
                    backend="heylook_audio",
                    model="cohere-ane",
                    duration_s=2.0,
                    acoustics={
                        "rms_db": -23.0,
                        "peak_db": -6.0,
                        "voiced_s": 1.6,
                        "voiced_ratio": 0.88,
                        "pause_ratio": 0.12,
                        "f0_median_hz": 165.0,
                        "f0_iqr_st": 7.0,
                        "hf_lf_db": -27.0,
                        "words_per_sec": 3.0,
                    },
                ),
                STTResult(
                    text="Psst, I have a secret.",
                    latency_ms=85.0,
                    backend="heylook_audio",
                    model="cohere-ane",
                    duration_s=3.2,
                    acoustics={
                        "rms_db": -23.5,
                        "peak_db": -4.0,
                        "voiced_s": 1.8,
                        "voiced_ratio": 0.48,
                        "pause_ratio": 0.16,
                        "f0_median_hz": 355.0,
                        "f0_iqr_st": 15.0,
                        "hf_lf_db": -6.0,
                        "words_per_sec": 2.3,
                    },
                ),
            ]

        async def transcribe(
            self, pcm16: bytes, sample_rate: int = 16000, request_id: str | None = None
        ) -> STTResult:
            return self._items.pop(0)

    class _SpyLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            calls.append(
                {
                    "system_prompt": kwargs["system_prompt"],
                    "messages": [dict(m) for m in kwargs["messages"]],
                }
            )
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(kind="text", text="Ooh tell me!")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    renderer = InProcessRendererClient(MockAvatarBackend())
    mgr = TurnManager(
        llm=_SpyLLM(),
        stt=_AcousticSTT(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda ev: asyncio.sleep(0, result=events.append(ev)),
        on_turn_finished=lambda rec: asyncio.sleep(0, result=finished.append(rec)),
    )
    await renderer.connect(mgr.on_renderer_frame)
    try:
        await mgr.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        m1 = await mgr.wait_active_turn()
        await mgr.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        m2 = await mgr.wait_active_turn()

        # System prompt stays 100% identical across turns (KV cache safe)
        assert calls[0]["system_prompt"] == calls[1]["system_prompt"]
        assert "[Caller voice:" not in calls[0]["system_prompt"]

        # Turn 1 neutral has clean user message; Turn 2 whisper injects [Caller voice: hushed whisper]
        assert calls[0]["messages"][-1]["content"] == "Hey there, how are you?"
        assert calls[1]["messages"][-1]["content"] == "[Caller voice: hushed whisper]\nPsst, I have a secret."
        # Persisted transcript stays clean spoken words
        assert finished[1]["user_text"] == "Psst, I have a secret."
        assert m1 is not None and "caller_acoustics" in m1.notes
        assert m2 is not None and m2.notes.get("caller_voice_cues") == ["hushed whisper"]

        stt_evs = [e for e in events if e["type"] == "stt_result"]
        assert stt_evs[1]["voice_cues"] == ["hushed whisper"]
        assert stt_evs[1]["voice_summary"] == "[Caller voice: hushed whisper]"
        assert stt_evs[1]["acoustics"]["voiced_ratio"] == pytest.approx(0.48)
    finally:
        await renderer.aclose()
