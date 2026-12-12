"""Tests for P7 (WS-PTS barge-in ordering & stale-frame filter), B11 (client playback-end gate), and P12 (turn-level DSP)."""

from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncIterator

import pytest

from talking_head import audio_dsp
from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.protocol import DEFAULT_PERSONAS, RenderedFrameEvent
from talking_head.renderer.mock_backend import MockAvatarBackend


@pytest.mark.asyncio
async def test_p7_barge_in_emits_turn_aborted_before_slow_heylook_deletes_and_drops_stale_frames() -> None:
    llm_started = asyncio.Event()
    order: list[str] = []
    events: list[dict[str, Any]] = []

    class _SlowAbortLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            llm_started.set()
            try:
                await asyncio.sleep(5.0)
            finally:
                order.append("stream_finally")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            _ = req_id
            order.append("llm_abort_start")
            await asyncio.sleep(0.18)
            order.append("llm_abort_done")
            return True

        async def end_reasoning(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    async def _emit(ev: dict[str, Any]) -> None:
        events.append(ev)
        if ev.get("type") == "turn_aborted":
            order.append("turn_aborted")

    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    manager = TurnManager(
        llm=_SlowAbortLLM(),
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=_emit,
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        turn_id = await manager.start_text_turn("Tell me a long story")
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)

        t0 = time.perf_counter()
        abort_task = asyncio.create_task(manager.abort_active_turn(reason="vad_barge_in"))
        # turn_aborted must arrive well before the 180 ms slow heylook DELETE finishes!
        for _ in range(40):
            if "turn_aborted" in order:
                break
            await asyncio.sleep(0.005)
        aborted_elapsed = time.perf_counter() - t0
        assert "turn_aborted" in order
        assert aborted_elapsed < 0.12
        assert "llm_abort_done" not in order

        await abort_task
        # Ordering invariants: turn_aborted FIRST, llm_abort BEFORE stream_finally
        assert order.index("turn_aborted") < order.index("llm_abort_done")
        assert order.index("llm_abort_start") < order.index("stream_finally")

        # Late renderer frame for the aborted turn MUST be dropped (cannot restart browser audio)
        frames_before = sum(1 for e in events if e.get("type") == "frame")
        await manager.on_renderer_frame(
            RenderedFrameEvent(
                turn_id=turn_id,
                chunk_index=9,
                frame_index=0,
                pts_ms=500.0,
                duration_ms=40.0,
                jpeg_b64="late",
                render_ms=1.0,
                fps=25.0,
                backend="mock",
                is_idle=False,
            )
        )
        assert sum(1 for e in events if e.get("type") == "frame") == frames_before
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_b11_client_playback_end_snaps_ws_pts_playback_gate() -> None:
    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=None,  # type: ignore[arg-type]
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
    )
    # Simulate server over-estimating WS-PTS playback tail by +10 s on a completed turn
    manager._last_spoken_turn_id = "turn-42"
    manager._ws_playback_end_s = time.monotonic() + 10.0
    manager._last_spoken_frame_s = time.monotonic()
    assert manager.is_audio_playing(grace_ms=0) is True

    # Browser reports true playback end -> snaps _ws_playback_end_s to now immediately
    manager.record_client_timing("turn-42", "client_playback_end_ms", 1800.0)
    assert manager.is_audio_playing(grace_ms=0) is False
    # Echo-tail grace window still holds right after true playback end
    assert manager.is_audio_playing(grace_ms=500) is True


@pytest.mark.asyncio
async def test_p12_turn_level_audio_dsp_builds_one_graph_across_multiple_clauses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[int] = []
    real_cls = audio_dsp.AudioDSPProcessor

    class _CountingDSP(real_cls):
        def __init__(self, sample_rate: int, config: audio_dsp.AudioDSPConfig) -> None:
            created.append(sample_rate)
            super().__init__(sample_rate, config)

    monkeypatch.setattr("talking_head.orchestrator.turn_manager.AudioDSPProcessor", _CountingDSP)

    class _MultiClauseLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(
                kind="text",
                text=(
                    "First sentence is long enough to flush right away! "
                    "Second sentence is also long enough to queue cleanly. "
                    "Third sentence wraps up the reply."
                ),
            )
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            return True

        async def end_reasoning(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    persona = DEFAULT_PERSONAS["dirk"].model_copy(update={"speech_speed": 1.15}, deep=True)
    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=_MultiClauseLLM(),
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
        persona=persona,
        first_chunk_min_chars=20,
        chunk_min_chars=20,
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        await manager.start_text_turn("Give me three sentences")
        await manager.wait_active_turn()
        # Multiple clauses ran, yet only ONE AudioDSPProcessor was constructed for the whole turn!
        assert len(created) == 1
    finally:
        await renderer.aclose()
