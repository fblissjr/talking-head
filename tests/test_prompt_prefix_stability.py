"""The LLM's prompt prefix must stay byte-identical while a call's settings are unchanged.

heylook reuses its KV cache only for an exact prefix match, so a system prompt that drifts from
turn to turn (or differs between the call-start prewarm and the first turn) re-reads the whole
prompt on every turn. These tests pin that invariant before the call settings move into
`orchestrator/call_settings.py` (docs/FOUNDATION_PLAN.md, latency invariant 1).
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


class _SpyLLM:
    def __init__(self) -> None:
        self.warm_systems: list[str] = []
        self.turn_systems: list[str] = []

    async def warm_cache(self, **kwargs: Any) -> dict[str, Any]:
        self.warm_systems.append(kwargs["system_prompt"])
        return {"ok": True}

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        self.turn_systems.append(kwargs["system_prompt"])
        yield LLMStreamEvent(kind="text", text="Sure thing.")
        yield LLMStreamEvent(kind="usage", usage={})

    async def abort_request(self, _req_id: str) -> None:
        return None

    async def aclose(self) -> None:
        return None


async def _run_call(toggle_between_turns: dict[str, Any] | None = None) -> _SpyLLM:
    llm = _SpyLLM()
    renderer = InProcessRendererClient(MockAvatarBackend())
    await renderer.connect(lambda _ev: asyncio.sleep(0))
    mgr = TurnManager(
        llm=llm,  # type: ignore[arg-type]
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
        memories_provider=lambda: ["Likes tea.", "Has a dog called Pip."],
        speculative_warm_on_stt=True,
    )
    mgr.schedule_system_prewarm()
    assert mgr._prewarm_task is not None
    await mgr._prewarm_task
    for idx, text in enumerate(("Hello there.", "Tell me more.", "And then?")):
        if toggle_between_turns and idx == 2:
            for key, val in toggle_between_turns.items():
                setattr(mgr, key, val)
        await mgr.start_text_turn(text)
        await mgr.wait_active_turn()
    await renderer.aclose()
    return llm


def test_system_prompt_is_byte_identical_from_prewarm_through_every_turn() -> None:
    llm = asyncio.run(_run_call())
    assert len(llm.warm_systems) == 1
    assert len(llm.turn_systems) == 3
    assert llm.turn_systems[0] == llm.warm_systems[0], "the prewarm and the first turn diverged"
    assert len(set(llm.turn_systems)) == 1, "the system prompt drifted between turns"


def test_a_settings_change_does_change_the_prefix() -> None:
    # Control for the test above: a real settings change must show up, or the equality check
    # would pass on a spy that ignores the system prompt.
    llm = asyncio.run(_run_call({"dumb_mode": True}))
    assert llm.turn_systems[0] == llm.turn_systems[1]
    assert llm.turn_systems[2] != llm.turn_systems[1]
