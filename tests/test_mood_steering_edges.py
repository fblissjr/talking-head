"""Mood steering edges: a pass token behind a mood tag, and a long voice direction."""

from __future__ import annotations

from typing import Any, AsyncIterator

import pytest

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import MOOD_INSTRUCT_MAP, compose_tts_instruct
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend


class _DeltaLLM:
    def __init__(self, deltas: list[str]) -> None:
        self.deltas = deltas

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
        for delta in self.deltas:
            yield LLMStreamEvent(kind="text", text=delta)
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> bool:
        return True


class _SpyTTS(MockTTSClient):
    def __init__(self) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.calls: list[tuple[str, str]] = []

    async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
        self.calls.append((text, kwargs.get("instruct") or ""))
        async for chunk in super().synthesize_stream(text, **kwargs):
            yield chunk


async def _unprompted_turn(deltas: list[str]) -> tuple[TurnManager, _SpyTTS, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    tts = _SpyTTS()
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=25))
    mgr = TurnManager(
        llm=_DeltaLLM(deltas),
        stt=MockSTTClient(),
        tts=tts,
        renderer=renderer,
        emit=emit,
        persona=DEFAULT_PERSONAS["dirk"].model_copy(deep=True),
        dynamic_emotion_instruct=True,
        tts_instruct_policy=lambda _model: (True, 512),
        vision_enabled=True,
        vision_mode="proactive",
    )
    mgr.update_webcam_frame("ZmFrZQ==")
    await renderer.connect(mgr.on_renderer_frame)
    try:
        assert await mgr.start_proactive_vision_turn(reason="scene_change:0.200") is not None
        await mgr.wait_active_turn()
    finally:
        await renderer.aclose()
    return mgr, tts, events


@pytest.mark.parametrize(
    "deltas",
    [
        # The rules ask for a mood tag on every reply, so a model may tag its pass too.
        ["[neutral] [PASS]"],
        ["[neu", "tral]", " [PA", "SS]"],
        ["[amused]\n[pass]"],
        ["[neutral]"],  # a tag and nothing else: there is nothing to say
        ["[PASS]"],
    ],
)
async def test_unprompted_turn_passes_when_a_mood_tag_comes_first(deltas: list[str]) -> None:
    mgr, tts, events = await _unprompted_turn(deltas)
    assert any(ev["type"] == "vision_passed" for ev in events)
    assert tts.calls == []
    assert not any(ev["type"] in ("llm_text", "tts_clause", "turn_complete") for ev in events)
    assert not any(m["role"] == "assistant" for m in mgr.history)


async def test_unprompted_remark_split_into_small_pieces_is_still_acted() -> None:
    mgr, tts, events = await _unprompted_turn(["[cur", "ious]", " Oh,", " is that a telescope?"])
    assert [text for text, _ in tts.calls] == ["Oh, is that a telescope?"]
    assert MOOD_INSTRUCT_MAP["curious"] in tts.calls[0][1]
    assert "[" not in "".join(ev["delta"] for ev in events if ev["type"] == "llm_text")


def test_long_voice_direction_is_shortened_before_the_mood_is() -> None:
    acted = compose_tts_instruct("word " * 60, "whisper", max_chars=120)
    assert len(acted) <= 120
    assert acted.endswith(f"Deliver this line {MOOD_INSTRUCT_MAP['whisper']}.")
    assert acted.startswith("word word")
    # A short direction is left exactly as before.
    assert compose_tts_instruct("Speak warmly.", "whisper") == (
        f"Speak warmly. Deliver this line {MOOD_INSTRUCT_MAP['whisper']}."
    )
