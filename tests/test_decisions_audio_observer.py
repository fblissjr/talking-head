"""Tests for Phase 2A live EmbeddingGemma 2 audio Decisions probes and STT overlap."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import pytest

from talking_head.clients.embeddings import FailoverEmbedder, l2_normalize_rows
from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient, STTResult
from talking_head.clients.tts import MockTTSClient
from talking_head.orchestrator.decisions_audio import (
    DEFAULT_AUDIO_PROBES,
    AudioCueObservation,
    DecisionsAudioObserver,
    load_audio_probe_catalog,
    merge_caller_voice_cues,
    pcm16_active_rms,
)
from talking_head.orchestrator.paralinguistic_voice import VoiceCueObservation
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


class _FakeAudioEmbedder:
    """Orthogonal-axis audio+text embedder for deterministic Phase 2A tests."""

    def __init__(
        self,
        *,
        backend_name: str = "heylook_ane",
        offset: int = 0,
        supports_audio: bool = True,
        audio_vec_axes: dict[int, float] | None = None,
        delay_s: float = 0.0,
        fail_audio: bool = False,
        degenerate: bool = False,
    ) -> None:
        self.backend_name = backend_name
        self.dimensions = 24
        self.prompt_name = "Retrieval-query"
        self._offset = offset
        self._supports_audio = supports_audio
        self.audio_vec_axes = audio_vec_axes or {0: 1.0}
        self.delay_s = delay_s
        self.fail_audio = fail_audio
        self.degenerate = degenerate
        self.text_calls = 0
        self.audio_calls = 0
        self.last_wav_bytes: bytes = b""
        self.aborted_ids: list[str] = []

    @property
    def supports_audio(self) -> bool:
        return self._supports_audio

    def _axis_vec(self, axes: dict[int, float]) -> np.ndarray:
        v = np.zeros(self.dimensions, dtype=np.float32)
        for idx, val in axes.items():
            v[self._offset + idx] = float(val)
        return l2_normalize_rows(v)

    def _encode_prompt(self, raw: str) -> np.ndarray:
        if self.degenerate:
            return self._axis_vec({0: 1.0})
        t = raw.lower()
        # Local subspace axes (relative to offset):
        # 0: neutral/negative, 1: laughing, 2: angry, 3: sad, 4: excited,
        # 5: sigh_yawn, 6: cough_sneeze, 7: applause, 8: music_background
        neg_markers = (
            "no laughter",
            "without laughing",
            "friendly, relaxed",
            "warm neutral",
            "matter-of-fact",
            "monotone calm",
            "low-energy speech",
            "happy, excited, laughing, or energetic",
            "without sighing",
            "bright energetic speech",
            "no coughing",
            "quiet calm speaking",
            "no clapping",
            "quiet calm speech",
            "no music",
            "without music",
        )
        if any(m in t for m in neg_markers):
            return self._axis_vec({0: 1.0})
        if "laughing" in t or "giggling" in t or "laughter" in t:
            return self._axis_vec({1: 1.0})
        if "angry" in t or "furious" in t or "frustrated" in t:
            return self._axis_vec({2: 1.0})
        if "sad" in t or "melancholic" in t or "downcast" in t:
            return self._axis_vec({3: 1.0})
        if "excited" in t or "thrilled" in t or "animated" in t:
            return self._axis_vec({4: 1.0})
        if "sigh" in t or "yawn" in t:
            return self._axis_vec({5: 1.0})
        if "cough" in t or "sneeze" in t or "clearing their throat" in t:
            return self._axis_vec({6: 1.0})
        if "clapping" in t or "applauding" in t or "applause" in t:
            return self._axis_vec({7: 1.0})
        if "singing" in t or "humming" in t or "music" in t or "melody" in t:
            return self._axis_vec({8: 1.0})
        return self._axis_vec({0: 1.0})

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None, task: str | None = None
    ) -> np.ndarray:
        _ = (prompt_name, task)
        self.text_calls += 1
        return np.stack([self._encode_prompt(t) for t in texts], axis=0)

    async def embed_texts_for_audio(
        self, texts: list[str], *, prompt_name: str | None = None, task: str | None = None
    ) -> np.ndarray:
        return await self.embed_texts(texts, prompt_name=prompt_name, task=task)

    async def embed_audio(
        self, wav_bytes: bytes, *, request_id: str | None = None
    ) -> np.ndarray:
        _ = request_id
        self.audio_calls += 1
        self.last_wav_bytes = wav_bytes
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.fail_audio:
            raise RuntimeError("simulated ANE audio failure")
        return self._axis_vec(self.audio_vec_axes)

    async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
        _ = (jpeg_b64, request_id)
        return self._axis_vec({0: 1.0})

    async def embed_frames(self, frames_b64: list[str], *, request_id: str | None = None) -> np.ndarray:
        _ = (frames_b64, request_id)
        return self._axis_vec({0: 1.0})

    async def abort_request(self, request_id: str) -> None:
        self.aborted_ids.append(request_id)

    async def aclose(self) -> None:
        return None


def _pcm_seconds(seconds: float, sr: int = 16000) -> bytes:
    return np.zeros(int(round(seconds * sr)), dtype=np.int16).tobytes()


def _pcm_tone(seconds: float, *, amplitude: float = 0.06, sr: int = 16000, freq_hz: float = 220.0) -> bytes:
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = np.clip(np.round(amplitude * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0), -32768.0, 32767.0)
    return wave.astype("<i2").tobytes()


def test_audio_probe_catalog_loading_and_override(tmp_path: Path) -> None:
    names = [p.name for p in DEFAULT_AUDIO_PROBES.probes]
    assert names == [
        "laughing",
        "angry_frustrated",
        "sad_downcast",
        "excited",
        "sigh_yawn",
        "cough_sneeze",
        "applause",
        "music_background",
    ]
    non_speech = {p.name: p.non_speech_cue for p in DEFAULT_AUDIO_PROBES.probes if p.non_speech_cue}
    assert non_speech == {
        "laughing": "[Caller laughed]",
        "sigh_yawn": "[Caller sighed]",
        "applause": "[Caller clapped]",
    }
    by_name = {p.name: p for p in DEFAULT_AUDIO_PROBES.probes}
    assert by_name["sigh_yawn"].threshold == pytest.approx(0.095)
    assert by_name["music_background"].low_priority is True
    assert by_name["music_background"].cooldown_s == pytest.approx(60.0)

    # Camera-only catalog omitting audio_probes inherits DEFAULT_AUDIO_PROBES
    cam_only = tmp_path / "cam.json"
    cam_only.write_text(json.dumps({"choices": [], "binaries": [], "scores": []}), encoding="utf-8")
    assert load_audio_probe_catalog(cam_only) == DEFAULT_AUDIO_PROBES

    # Explicit empty list disables audio probes
    disabled = tmp_path / "off.json"
    disabled.write_text(json.dumps({"audio_probes": []}), encoding="utf-8")
    assert load_audio_probe_catalog(disabled).probes == ()


@pytest.mark.asyncio
async def test_failover_embedder_keeps_audio_text_prototypes_on_audio_runtime() -> None:
    """When local CUDA disables audio tower, FailoverEmbedder embeds audio prototypes on ANE."""
    primary = _FakeAudioEmbedder(backend_name="local_cuda", offset=0, supports_audio=False)
    secondary = _FakeAudioEmbedder(
        backend_name="heylook_ane",
        offset=10,
        supports_audio=True,
        audio_vec_axes={1: 1.0},  # laughing strictly in secondary's [10..19] subspace
    )
    failover = FailoverEmbedder(primary, secondary)
    obs = DecisionsAudioObserver(failover)

    res = await obs.observe_pcm16(_pcm_seconds(1.5), sample_rate=16000)
    assert res.fired == ["laughing"]
    assert res.cues == ["laughing or chuckling"]
    assert res.backend == "heylook_ane:audio"
    # Primary was NEVER called for audio text prototypes (strict runtime space parity!)
    assert primary.text_calls == 0
    assert secondary.text_calls == 1
    assert secondary.audio_calls == 1


@pytest.mark.asyncio
async def test_audio_probe_suppression_length_guards_and_backoff() -> None:
    # 1) Laughing + excited both strong -> laughing suppresses excited
    emb = _FakeAudioEmbedder(audio_vec_axes={1: 0.9, 4: 0.6})
    obs = DecisionsAudioObserver(emb, retry_cooldown_s=10.0)
    r1 = await obs.observe_pcm16(_pcm_seconds(1.2), now=10.0)
    assert r1.fired == ["laughing"]
    assert r1.cues == ["laughing or chuckling"]

    # 2) Angry + excited both strong -> angry suppresses excited
    emb.audio_vec_axes = {2: 0.9, 4: 0.6}
    r2 = await obs.observe_pcm16(_pcm_seconds(1.2), now=11.0)
    assert r2.fired == ["angry_frustrated"]
    assert r2.cues == ["sounding frustrated or tense"]

    # 3) Excited alone fires cleanly
    emb.audio_vec_axes = {4: 1.0}
    r3 = await obs.observe_pcm16(_pcm_seconds(1.2), now=12.0)
    assert r3.fired == ["excited"]
    assert r3.cues == ["sounding excited and upbeat"]

    # 4) Clip shorter than MIN_AUDIO_PROBE_SECONDS skips without calling embed_audio
    calls_before = emb.audio_calls
    r_short = await obs.observe_pcm16(_pcm_seconds(0.25), now=13.0)
    assert r_short.skipped_reason == "too_short"
    assert emb.audio_calls == calls_before

    # 5) Clip longer than max_audio_s (15 s) is capped to trailing 15 s WAV
    await obs.observe_pcm16(_pcm_seconds(25.0), sample_rate=16000, now=14.0)
    # 15 s * 16000 samples * 2 bytes + 44 byte WAV header = 480044 bytes
    assert len(emb.last_wav_bytes) == 15 * 16000 * 2 + 44

    # 6) Transient failure enters backoff, then recovers cleanly after cooldown
    emb.fail_audio = True
    r_fail = await obs.observe_pcm16(_pcm_seconds(1.0), now=20.0)
    assert r_fail.skipped_reason == "error"
    calls_after_fail = emb.audio_calls
    r_back = await obs.observe_pcm16(_pcm_seconds(1.0), now=25.0)
    assert r_back.skipped_reason == "backoff"
    assert emb.audio_calls == calls_after_fail

    emb.fail_audio = False
    r_rec = await obs.observe_pcm16(_pcm_seconds(1.0), now=35.0)
    assert r_rec.fired == ["excited"]

    # 7) Degenerate mock produces zero false cues
    deg_obs = DecisionsAudioObserver(_FakeAudioEmbedder(degenerate=True))
    r_deg = await deg_obs.observe_pcm16(_pcm_seconds(1.0))
    assert r_deg.skipped_reason == "degenerate"
    assert r_deg.cues == []


def test_merge_caller_voice_cues_whisper_guard_and_dedup() -> None:
    # Whisper-first guard: never override or dilute whisper with audio probes
    whisper_v = VoiceCueObservation(
        cues=["hushed whisper"],
        summary="[Caller voice: hushed whisper]",
        is_whisper=True,
    )
    laugh_a = AudioCueObservation(cues=["laughing or chuckling"], fired=["laughing"])
    cues, summary = merge_caller_voice_cues(whisper_v, laugh_a)
    assert cues == ["hushed whisper"]
    assert summary == "[Caller voice: hushed whisper]"

    # Excited suppresses redundant "bright and animated" while preserving pace cue
    fast_v = VoiceCueObservation(
        cues=["bright and animated", "speaking quickly"],
        summary="[Caller voice: bright and animated, speaking quickly]",
        is_whisper=False,
    )
    exc_a = AudioCueObservation(cues=["sounding excited and upbeat"], fired=["excited"])
    cues2, summary2 = merge_caller_voice_cues(fast_v, exc_a)
    assert cues2 == ["sounding excited and upbeat", "speaking quickly"]
    assert summary2 == "[Caller voice: sounding excited and upbeat, speaking quickly]"

    # Downcast suppresses redundant "quiet and subdued" while preserving pause cue
    slow_v = VoiceCueObservation(
        cues=["quiet and subdued", "pausing thoughtfully"],
        summary="[Caller voice: quiet and subdued, pausing thoughtfully]",
        is_whisper=False,
    )
    sad_a = AudioCueObservation(cues=["sounding downcast or subdued"], fired=["sad_downcast"])
    cues3, summary3 = merge_caller_voice_cues(slow_v, sad_a)
    assert cues3 == ["sounding downcast or subdued", "pausing thoughtfully"]
    assert summary3 == "[Caller voice: sounding downcast or subdued, pausing thoughtfully]"


class _DelayedSTT:
    def __init__(
        self,
        text: str,
        *,
        delay_s: float = 0.0,
        acoustics: dict[str, float] | None = None,
    ) -> None:
        self.text = text
        self.delay_s = delay_s
        self.acoustics = acoustics

    async def transcribe(
        self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
    ) -> STTResult:
        _ = request_id
        t0 = time.perf_counter()
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        dur = (len(pcm16) / 2.0) / max(1, sample_rate)
        return STTResult(
            text=self.text,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend="mock_delayed",
            model="mock",
            duration_s=dur,
            acoustics=self.acoustics,
        )

    async def abort_request(self, request_id: str) -> None:
        return None

    async def aclose(self) -> None:
        return None


class _RecordingLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        self.calls.append(
            {
                "system_prompt": kwargs["system_prompt"],
                "messages": [dict(m) for m in kwargs["messages"]],
            }
        )
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
        yield LLMStreamEvent(kind="text", text="Haha that's great!")
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, req_id: str) -> bool:
        return True

    async def end_reasoning(self, req_id: str) -> bool:
        return True

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_turn_manager_overlaps_audio_probes_with_stt_and_keeps_system_prompt_clean() -> None:
    emb = _FakeAudioEmbedder(audio_vec_axes={1: 1.0}, delay_s=0.12)
    audio_obs = DecisionsAudioObserver(emb)
    stt = _DelayedSTT("Oh man that was hilarious!", delay_s=0.12)
    llm = _RecordingLLM()
    events: list[dict[str, Any]] = []
    stt_result_at: list[float] = []
    finished: list[dict[str, Any]] = []

    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)
        if ev.get("type") == "stt_result":
            stt_result_at.append(time.perf_counter())

    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=llm,
        stt=stt,
        tts=MockTTSClient(),
        renderer=renderer,
        emit=_emit,
        audio_observer=audio_obs,
        audio_probe_max_wait_s=0.3,
        on_turn_finished=lambda rec: asyncio.sleep(0, result=finished.append(rec)),
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        t0 = time.perf_counter()
        await manager.start_audio_turn(_pcm_seconds(1.5), sample_rate=16000)
        await manager.wait_active_turn()
        stage1_elapsed = stt_result_at[0] - t0

        # STT (120 ms) + audio probe (120 ms) overlapped -> far below serial 240 ms!
        assert stage1_elapsed < 0.20
        assert emb.audio_calls == 1

        # Cue appears on USER turn only, never in system_prompt (KV-cache safe)
        assert "[Caller voice:" not in llm.calls[0]["system_prompt"]
        assert "[Caller voice: laughing or chuckling]" in llm.calls[0]["messages"][-1]["content"]
        # Persisted user transcript stays clean
        assert finished[0]["user_text"] == "Oh man that was hilarious!"
        # Telemetry emitted on stt_result and recorded in TurnMetrics.notes
        stt_ev = next(e for e in events if e.get("type") == "stt_result")
        assert stt_ev["voice_cues"] == ["laughing or chuckling"]
        assert stt_ev["audio_probes"]["fired"] == ["laughing"]
        assert finished[0]["metrics"].notes["caller_audio_probes"]["fired"] == ["laughing"]

        # Turn 2 (neutral): system prompt remains byte-identical
        emb.audio_vec_axes = {0: 1.0}
        stt.text = "What time is it?"
        await manager.start_audio_turn(_pcm_seconds(1.5), sample_rate=16000)
        await manager.wait_active_turn()
        assert llm.calls[0]["system_prompt"] == llm.calls[1]["system_prompt"]
        assert "[Caller voice:" not in llm.calls[1]["messages"][-1]["content"]
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_turn_manager_audio_probe_timeout_whisper_guard_and_barge_in_abort() -> None:
    # 1) Slow audio probe hits timeout cap without stalling turn, and calls abort_request
    slow_emb = _FakeAudioEmbedder(audio_vec_axes={1: 1.0}, delay_s=1.5)
    audio_obs = DecisionsAudioObserver(slow_emb)
    llm = _RecordingLLM()
    stt_result_at: list[float] = []
    finished: list[dict[str, Any]] = []

    async def _emit(ev: dict[str, Any]) -> None:
        if ev.get("type") == "stt_result":
            stt_result_at.append(time.perf_counter())

    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=llm,
        stt=MockSTTClient(canned_text="Hello there!"),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=_emit,
        audio_observer=audio_obs,
        audio_probe_max_wait_s=0.06,
        on_turn_finished=lambda rec: asyncio.sleep(0, result=finished.append(rec)),
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        t0 = time.perf_counter()
        await manager.start_audio_turn(_pcm_seconds(1.5), sample_rate=16000)
        await manager.wait_active_turn()
        assert (stt_result_at[0] - t0) < 0.35
        assert len(slow_emb.aborted_ids) == 1
        assert finished[-1]["metrics"].notes["caller_audio_probes"]["skipped_reason"] == "timeout"

        # 2) Whisper STT acoustics -> audio probe is skipped and whisper cue stays pure
        fast_emb = _FakeAudioEmbedder(audio_vec_axes={1: 1.0}, delay_s=0.01)
        manager.audio_observer = DecisionsAudioObserver(fast_emb)
        manager._stt = _DelayedSTT(
            "Shhh keep your voice down",
            acoustics={
                "rms_db": -34.0,
                "peak_db": -16.0,
                "voiced_s": 0.2,
                "voiced_ratio": 0.25,
                "pause_ratio": 0.1,
                "f0_median_hz": 0.0,
                "hf_lf_db": -8.0,
                "words_per_sec": 3.0,
            },
        )
        await manager.start_audio_turn(_pcm_seconds(1.5), sample_rate=16000)
        await manager.wait_active_turn()
        assert "[Caller voice: hushed whisper]" in llm.calls[-1]["messages"][-1]["content"]
        assert "laughing" not in llm.calls[-1]["messages"][-1]["content"]

        # 3) Barge-in during STT aborts in-flight audio probe cleanly
        barge_emb = _FakeAudioEmbedder(audio_vec_axes={1: 1.0}, delay_s=1.0)
        manager.audio_observer = DecisionsAudioObserver(barge_emb)
        manager._stt = _DelayedSTT("Wait a second", delay_s=1.0)
        await manager.start_audio_turn(_pcm_seconds(1.5), sample_rate=16000)
        await asyncio.sleep(0.05)
        await manager.abort_active_turn(reason="barge_in")
        assert len(barge_emb.aborted_ids) == 1
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_audio_observer_http_409_cancellation_does_not_enter_backoff() -> None:
    from talking_head.clients.heylook import HeylookHTTPStatusError

    class _CancelOnceEmbedder(_FakeAudioEmbedder):
        def __init__(self) -> None:
            super().__init__(audio_vec_axes={1: 1.0})
            self.cancel_next = True

        async def embed_audio(self, wav_bytes: bytes, *, request_id: str | None = None) -> np.ndarray:
            if self.cancel_next:
                self.cancel_next = False
                raise HeylookHTTPStatusError("409 cancelled", status_code=409, path="/v1/embeddings")
            return await super().embed_audio(wav_bytes, request_id=request_id)

    emb = _CancelOnceEmbedder()
    obs = DecisionsAudioObserver(emb, retry_cooldown_s=30.0)
    r_cancel = await obs.observe_pcm16(_pcm_seconds(1.2), now=10.0)
    assert r_cancel.skipped_reason == "cancelled"
    # Very next turn 0.5 s later MUST NOT be in 30 s backoff
    r_next = await obs.observe_pcm16(_pcm_seconds(1.2), now=10.5)
    assert r_next.skipped_reason == ""
    assert r_next.fired == ["laughing"]


@pytest.mark.asyncio
async def test_non_speech_audio_probes_and_suppression() -> None:
    emb = _FakeAudioEmbedder(audio_vec_axes={5: 0.9, 4: 0.6})
    obs = DecisionsAudioObserver(emb)

    # 1) Sigh/yawn fires, sets non_speech_reaction, and suppresses excited
    r_sigh = await obs.observe_pcm16(_pcm_seconds(1.2), now=1.0)
    assert r_sigh.fired == ["sigh_yawn"]
    assert r_sigh.cues == ["sighing or yawning"]
    assert r_sigh.non_speech_reaction == "[Caller sighed]"
    assert r_sigh.snapshot["non_speech_reaction"] == "[Caller sighed]"
    assert len(r_sigh.margins) == 8

    # 2) Cough/sneeze fires with no non_speech_reaction and suppresses angry/excited
    emb.audio_vec_axes = {6: 0.9, 2: 0.5, 4: 0.5}
    r_cough = await obs.observe_pcm16(_pcm_seconds(1.2), now=2.0)
    assert r_cough.fired == ["cough_sneeze"]
    assert r_cough.cues == ["coughing or sneezing"]
    assert r_cough.non_speech_reaction == ""
    assert "non_speech_reaction" not in r_cough.snapshot

    # 3) Applause fires with "[Caller clapped]"
    emb.audio_vec_axes = {7: 1.0}
    r_clap = await obs.observe_pcm16(_pcm_seconds(1.2), now=3.0)
    assert r_clap.fired == ["applause"]
    assert r_clap.cues == ["clapping or applauding"]
    assert r_clap.non_speech_reaction == "[Caller clapped]"

    # 4) Music background fires as low-priority observe cue with 60 s cooldown
    emb.audio_vec_axes = {8: 1.0}
    r_music = await obs.observe_pcm16(_pcm_seconds(1.2), now=4.0)
    assert r_music.fired == ["music_background"]
    assert r_music.cues == ["with music or humming in the background"]
    assert r_music.low_priority_cues == ["with music or humming in the background"]
    assert r_music.probe_cooldowns_s == {"music_background": 60.0}
    assert r_music.non_speech_reaction == ""

    # 5) Music background yields to ParalinguisticVoiceObserver cues when max_cues=2 is full
    busy_v = VoiceCueObservation(
        cues=["bright and animated", "speaking quickly"],
        summary="[Caller voice: bright and animated, speaking quickly]",
        is_whisper=False,
    )
    merged_busy, _ = merge_caller_voice_cues(busy_v, r_music)
    assert merged_busy == ["bright and animated", "speaking quickly"]

    # When a slot is open, music background takes the trailing slot unless suppressed by cooldown
    one_v = VoiceCueObservation(
        cues=["speaking quickly"],
        summary="[Caller voice: speaking quickly]",
        is_whisper=False,
    )
    merged_room, _ = merge_caller_voice_cues(one_v, r_music)
    assert merged_room == ["speaking quickly", "with music or humming in the background"]
    merged_cool, _ = merge_caller_voice_cues(
        one_v, r_music, suppressed_probes=frozenset({"music_background"})
    )
    assert merged_cool == ["speaking quickly"]

    # 6) pcm16_active_rms rejects silence/quiet breath and preserves short loud bursts
    assert pcm16_active_rms(_pcm_seconds(1.0)) == 0.0
    assert pcm16_active_rms(_pcm_tone(1.0, amplitude=0.008)) < 0.015
    burst_clip = _pcm_seconds(0.4) + _pcm_tone(0.25, amplitude=0.06) + _pcm_seconds(0.6)
    assert pcm16_active_rms(burst_clip) > 0.035


@pytest.mark.asyncio
async def test_turn_manager_empty_stt_non_speech_reactions_and_observe_only_cues() -> None:
    emb = _FakeAudioEmbedder(audio_vec_axes={1: 1.0})
    audio_obs = DecisionsAudioObserver(emb)
    stt = _DelayedSTT("")
    llm = _RecordingLLM()
    events: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []

    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=llm,
        stt=stt,
        tts=MockTTSClient(),
        renderer=renderer,
        emit=_emit,
        audio_observer=audio_obs,
        audio_probe_max_wait_s=0.3,
        on_turn_finished=lambda rec: asyncio.sleep(0, result=finished.append(rec)),
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        # 0) Quiet/silent clip below RMS floor is suppressed (no unprompted turn on mic rustle)
        await manager.start_audio_turn(_pcm_seconds(1.2), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 0
        tc_quiet = [e for e in events if e.get("type") == "turn_complete"][-1]
        assert tc_quiet["heard_nothing"] is True
        assert tc_quiet["metrics"]["notes"]["non_speech_reaction_suppressed"] == "low_rms"

        # 1) Audible empty-STT laugh promotes to "[Caller laughed]" without duplicate [Caller voice:]
        events.clear()
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 1
        assert llm.calls[0]["messages"][-1]["content"] == "[Caller laughed]"
        assert finished[-1]["user_text"] == "[Caller laughed]"
        assert finished[-1]["metrics"].notes["non_speech_reaction"] == "[Caller laughed]"
        stt_ev1 = [e for e in events if e.get("type") == "stt_result"][-1]
        assert stt_ev1["text"] == "[Caller laughed]"
        assert stt_ev1["audio_probes"]["non_speech_reaction"] == "[Caller laughed]"
        assert len(stt_ev1["audio_probes"]["margins"]) == 8
        tc_ev1 = [e for e in events if e.get("type") == "turn_complete"][-1]
        assert not tc_ev1.get("heard_nothing")

        # 2) Immediate second empty-STT reaction within 12 s cooldown is suppressed
        events.clear()
        emb.audio_vec_axes = {5: 1.0}
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 1
        tc_cool = [e for e in events if e.get("type") == "turn_complete"][-1]
        assert tc_cool["heard_nothing"] is True
        assert tc_cool["metrics"]["notes"]["non_speech_reaction_suppressed"] == "cooldown"
        stt_cool = [e for e in events if e.get("type") == "stt_result"][-1]
        assert len(stt_cool["audio_probes"]["margins"]) == 8

        # 3) After resetting session cooldown, sigh and applause promote cleanly with identical system_prompt
        manager.clear_history()
        emb.audio_vec_axes = {5: 1.0}
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 2
        assert llm.calls[1]["messages"][-1]["content"] == "[Caller sighed]"
        assert llm.calls[1]["system_prompt"] == llm.calls[0]["system_prompt"]

        manager.clear_history()
        emb.audio_vec_axes = {7: 1.0}
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 3
        assert llm.calls[2]["messages"][-1]["content"] == "[Caller clapped]"

        # 4) Empty-STT cough (no non_speech_cue) does NOT invoke LLM, but STILL emits audio_probes
        #    margins for X-Ray calibration and returns heard_nothing=True
        events.clear()
        emb.audio_vec_axes = {6: 1.0}
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 3
        stt_cough = next(e for e in events if e.get("type") == "stt_result")
        assert stt_cough["text"] == ""
        assert stt_cough["audio_probes"]["fired"] == ["cough_sneeze"]
        assert len(stt_cough["audio_probes"]["margins"]) == 8
        tc_cough = next(e for e in events if e.get("type") == "turn_complete")
        assert tc_cough["heard_nothing"] is True
        assert tc_cough["metrics"]["notes"]["caller_audio_probes"]["fired"] == ["cough_sneeze"]

        # 5) Transcribed speech with cough_sneeze is NEVER dropped
        stt.text = "Excuse me, sorry about that."
        emb.audio_vec_axes = {6: 1.0}
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 4
        assert "[Caller voice: coughing or sneezing]" in llm.calls[3]["messages"][-1]["content"]
        assert "Excuse me, sorry about that." in llm.calls[3]["messages"][-1]["content"]
        assert llm.calls[3]["system_prompt"] == llm.calls[0]["system_prompt"]

        # 6) Empty-STT music_background (heard_nothing) must NOT burn the 60 s cooldown before
        #    a real spoken turn actually injects the cue into the LLM
        events.clear()
        stt.text = ""
        emb.audio_vec_axes = {8: 1.0}
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 4
        tc_music_empty = next(e for e in events if e.get("type") == "turn_complete")
        assert tc_music_empty["heard_nothing"] is True

        # Now real speech injects music_background once, then stays on 60 s per-session cooldown
        # while still reporting raw probe margins to X-Ray
        events.clear()
        stt.text = "What song is playing right now?"
        emb.audio_vec_axes = {8: 1.0}
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 5
        assert "[Caller voice: with music or humming in the background]" in llm.calls[4]["messages"][-1]["content"]

        events.clear()
        stt.text = "Tell me a quick joke."
        await manager.start_audio_turn(_pcm_tone(1.2, amplitude=0.06), sample_rate=16000)
        await manager.wait_active_turn()
        assert len(llm.calls) == 6
        assert "[Caller voice:" not in llm.calls[5]["messages"][-1]["content"]
        stt_music2 = next(e for e in events if e.get("type") == "stt_result")
        assert stt_music2["audio_probes"]["fired"] == ["music_background"]
    finally:
        await renderer.aclose()
