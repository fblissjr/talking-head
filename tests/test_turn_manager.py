import asyncio

import numpy as np
import pytest

from talking_head.clients.heylook import MockHeylookClient
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


@pytest.mark.asyncio
async def test_full_audio_turn_produces_metrics_and_synced_frames() -> None:
    events: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    llm = MockHeylookClient(token_delay_s=0.002)
    stt = MockSTTClient(canned_text="Did you make borscht?")
    tts = MockTTSClient(sample_rate=24000, chunk_ms=160)
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))

    manager = TurnManager(
        llm=llm,
        stt=stt,
        tts=tts,
        renderer=renderer,
        emit=emit,
        thinking_enabled=True,
        vision_enabled=True,
    )
    manager.update_webcam_frame("ZmFrZWpwZWc=")
    await renderer.connect(manager.on_renderer_frame)

    try:
        # 0.5s of fake 16 kHz PCM16 audio
        fake_pcm = (np.zeros(8000, dtype="<i2")).tobytes()
        turn_id = await manager.start_audio_turn(fake_pcm, sample_rate=16000)
        metrics = await manager.wait_active_turn()

        assert metrics is not None
        assert metrics.turn_id == turn_id
        assert metrics.aborted is False
        assert metrics.vision_attached is True
        assert metrics.stt_ms is not None and metrics.stt_ms > 0
        assert metrics.llm_ttft_ms is not None
        assert metrics.llm_thinking_tokens > 0
        assert metrics.tts_first_audio_ms is not None
        assert metrics.tts_chunks > 0
        assert metrics.renderer_first_frame_ms is not None
        assert metrics.e2e_first_frame_ms is not None

        types = [e["type"] for e in events]
        assert "turn_start" in types
        assert "stt_result" in types
        assert "llm_thinking" in types
        assert "llm_text" in types
        assert "tts_clause" in types
        assert "turn_complete" in types

        spoken_frames = [e for e in events if e["type"] == "frame" and not e["is_idle"]]
        assert len(spoken_frames) > 0
        assert spoken_frames[0]["jpeg_b64"]
        assert spoken_frames[0]["pcm16_b64"]
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_barge_in_abort_cancels_heylook_and_renderer() -> None:
    events: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    llm = MockHeylookClient(token_delay_s=0.04)
    stt = MockSTTClient()
    tts = MockTTSClient()
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))

    manager = TurnManager(
        llm=llm,
        stt=stt,
        tts=tts,
        renderer=renderer,
        emit=emit,
    )
    await renderer.connect(manager.on_renderer_frame)

    try:
        turn_id = await manager.start_text_turn("Tell me a long story about soup")
        await asyncio.sleep(0.08)
        await manager.abort_active_turn(reason="vad_barge_in")

        assert len(llm.aborted_ids) == 1
        aborts = [e for e in events if e["type"] == "turn_aborted"]
        assert len(aborts) == 1
        assert aborts[0]["turn_id"] == turn_id
        assert aborts[0]["reason"] == "vad_barge_in"
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_bad_saas_chunking_off_buffers_single_clause_and_tracks_cache() -> None:
    events: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    llm = MockHeylookClient(token_delay_s=0.001)
    stt = MockSTTClient()
    tts = MockTTSClient(sample_rate=24000, chunk_ms=160)
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))

    manager = TurnManager(
        llm=llm,
        stt=stt,
        tts=tts,
        renderer=renderer,
        emit=emit,
        chunking_enabled=False,
    )
    await renderer.connect(manager.on_renderer_frame)

    try:
        await manager.start_text_turn("Why is the sky blue?")
        m1 = await manager.wait_active_turn()
        assert m1 is not None
        assert m1.chunking_enabled is False
        t1_clauses = [e for e in events if e["type"] == "tts_clause" and e["turn_id"] == m1.turn_id]
        assert len(t1_clauses) == 1
        # Speaking state cleared by explicit turn-end flush
        assert len(renderer._speaking_turns) == 0

        await manager.start_text_turn("Tell me more")
        m2 = await manager.wait_active_turn()
        assert m2 is not None
        assert m2.llm_cache_outcome == "reused"
        assert m2.llm_cache_read_tokens == 96
    finally:
        await renderer.aclose()


def test_vad_pre_roll_preserves_audio_before_speech_start() -> None:
    from talking_head.config import VADConfig
    from talking_head.orchestrator.vad import TurnEndpointDetector

    cfg = VADConfig(rms_threshold=0.05, silence_ms=100, min_speech_ms=100, pre_roll_ms=100)
    vad = TurnEndpointDetector(cfg, sample_rate=16000)

    # 100ms quiet pre-roll with recognizable low-amplitude marker (value 100 -> rms ~0.003)
    quiet = (np.ones(1600, dtype="<i2") * 100).tobytes()
    loud = (np.ones(2000, dtype="<i2") * 10000).tobytes()  # 125ms speech
    silence = (np.zeros(2000, dtype="<i2")).tobytes()  # 125ms silence

    assert all(ev.kind == "rms" for ev in vad.push_pcm16(quiet))
    start_evs = vad.push_pcm16(loud)
    assert any(ev.kind == "speech_start" for ev in start_evs)
    end_evs = vad.push_pcm16(silence)
    ready = [ev for ev in end_evs if ev.kind == "utterance_ready"]
    assert len(ready) == 1
    # Utterance includes pre-roll + speech + trailing silence
    assert len(ready[0].pcm16) == len(quiet) + len(loud) + len(silence)
    first_sample = np.frombuffer(ready[0].pcm16[:2], dtype="<i2")[0]
    assert first_sample == 100


@pytest.mark.asyncio
async def test_turn_manager_forwards_samplers_tts_voice_and_tts_model() -> None:
    from talking_head.protocol import DEFAULT_PERSONAS

    events: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    llm = MockHeylookClient(token_delay_s=0.001)
    stt = MockSTTClient()
    tts = MockTTSClient(sample_rate=24000, chunk_ms=160)
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))

    manager = TurnManager(
        llm=llm,
        stt=stt,
        tts=tts,
        renderer=renderer,
        emit=emit,
        persona=DEFAULT_PERSONAS["dirk"],
        tts_model="Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        tts_voice="ryan",
        max_tokens=512,
        temperature=0.90,
        top_p=0.92,
        top_k=40,
        min_p=0.05,
        presence_penalty=0.55,
        layer_contrast=0.65,
    )
    await renderer.connect(manager.on_renderer_frame)

    try:
        await manager.start_text_turn("Why are you wearing that headscarf?")
        metrics = await manager.wait_active_turn()
        assert metrics is not None

        # Regression: Persona.voice="default" must NOT shadow session/config tts_voice="ryan"
        assert tts.last_call["voice"] == "ryan"
        assert tts.last_call["model"] == "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
        assert tts.last_call["instruct"] == DEFAULT_PERSONAS["dirk"].tts_instruct
        assert llm.last_call["max_tokens"] == 512
        assert llm.last_call["temperature"] == 0.90
        assert llm.last_call["top_p"] == 0.92
        assert llm.last_call["top_k"] == 40
        assert llm.last_call["min_p"] == 0.05
        assert llm.last_call["presence_penalty"] == 0.55
        assert llm.last_call["layer_contrast"] == 0.65

        # Capability-gated policy: Base / 0.6B checkpoints without tts_instruct receive ""
        manager._tts_instruct_policy = lambda _m: (False, 512)
        assert manager.effective_tts_instruct() == ""
        manager._tts_instruct_policy = lambda _m: (True, 20)
        assert len(manager.effective_tts_instruct()) == 20
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_ws_playback_clock_stays_speaking_after_fast_burst_render() -> None:
    from talking_head.protocol import RenderedFrameEvent

    events: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    manager = TurnManager(
        llm=MockHeylookClient(token_delay_s=0.001),
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=InProcessRendererClient(MockAvatarBackend(target_fps=25)),
        emit=emit,
    )
    # Simulate a 4090 fast burst delivering 50 frames (2.0s of audio) in <5ms
    for i in range(50):
        await manager.on_renderer_frame(
            RenderedFrameEvent(
                turn_id="t1",
                chunk_index=0,
                frame_index=i,
                pts_ms=i * 40.0,
                duration_ms=40.0,
                jpeg_b64="AA==",
                render_ms=8.0,
                fps=25.0,
                is_idle=False,
            )
        )
    # Even though TurnManager is not busy and all frames were emitted instantaneously,
    # real-time speaker playback still has ~2s left so echo guard must stay active.
    assert manager.is_speaking_playback(grace_ms=350) is True
    await manager.abort_active_turn(reason="manual", notify=False)
    assert manager.is_speaking_playback(grace_ms=350) is False
