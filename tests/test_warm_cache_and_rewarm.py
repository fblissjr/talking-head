"""Tests for P9 (`warm_cache` sets `_warmed_model`), P2 (warm/live thinking parity), and P1 (mid-call re-warm)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    LLMStreamEvent,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, HeylookConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


@pytest.mark.asyncio
async def test_p9_warm_cache_marks_model_warmed_skipping_redundant_turn1_status_check() -> None:
    """A 200 from POST /v1/cache/warm marks the model warmed so Turn 1 skips ensure_model_loaded."""
    requests_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, request.url.path))
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen4-35B",
                            "capabilities": ["chat", "thinking"],
                            "modalities": ["text"],
                        }
                    ]
                },
            )
        if request.url.path == "/v1/cache/warm":
            return httpx.Response(200, json={"warmed": True, "tokens": 64})
        if request.url.path == "/v1/messages":
            body = (
                'event: content_block_delta\n'
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi!"}}\n\n'
                'event: message_stop\n'
                'data: {"type":"message_stop"}\n\n'
            )
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        if request.url.path == "/v1/system/metrics":
            raise AssertionError("Turn 1 must not call /v1/system/metrics after warm_cache succeeded")
        return httpx.Response(404)

    cfg = HeylookConfig(
        backend="heylook_messages",
        base_url="http://heylook.test",
        model="Qwen4-35B",
        preload_on_start=True,
    )
    client = HeylookMessagesClient(cfg)
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        warmed = await client.warm_cache(
            system_prompt="Be concise.",
            messages=[],
            model="Qwen4-35B",
            open_final_user_turn=False,
        )
        assert warmed == {"warmed": True, "tokens": 64}
        assert client._warmed_model == "Qwen4-35B"

        chunks = []
        async for ev in client.stream_turn(
            system_prompt="Be concise.",
            messages=[{"role": "user", "content": "Hello"}],
            model="Qwen4-35B",
        ):
            if ev.kind == "text":
                chunks.append(ev.text)
        assert "".join(chunks) == "Hi!"
        assert ("GET", "/v1/system/metrics") not in requests_seen
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_p1_p2_warm_passes_effective_thinking_and_rewarms_mid_call_without_normal_turn_churn() -> None:
    warm_calls: list[dict[str, Any]] = []
    stream_calls: list[dict[str, Any]] = []

    class _SpyLLM:
        async def warm_cache(self, **kwargs: Any) -> dict[str, Any]:
            warm_calls.append(dict(kwargs))
            return {"warmed": True}

        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            stream_calls.append(dict(kwargs))
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(kind="text", text="Got it.")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            return True

        async def end_reasoning(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=_SpyLLM(),
        stt=MockSTTClient(canned_text="Hello Dirk"),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
        thinking_enabled=True,
        thinking_budget_tokens=256,
        reasoning_effort="medium",
        dumb_mode=True,  # dumb mode forces eff_thinking=False, eff_reasoning=None
        speculative_warm_on_stt=True,
    )
    pcm = np.zeros(16000, dtype=np.int16).tobytes()
    await renderer.connect(manager.on_renderer_frame)
    try:
        # 1) Prewarm before Turn 1 passes dumb-mode-adjusted thinking flags (P2 parity!)
        manager.schedule_system_prewarm()
        assert manager._prewarm_task is not None
        await manager._prewarm_task
        assert len(warm_calls) == 1
        assert warm_calls[0]["thinking_enabled"] is False
        assert warm_calls[0]["thinking_budget_tokens"] == 256
        assert warm_calls[0]["reasoning_effort"] is None
        assert warm_calls[0]["messages"] == []

        # 2) Turn 1 reuses prewarmed prefix (no redundant speculative warm)
        await manager.start_audio_turn(pcm, sample_rate=16000)
        await manager.wait_active_turn()
        assert len(warm_calls) == 1
        assert stream_calls[0]["thinking_enabled"] is False
        assert stream_calls[0]["reasoning_effort"] is None

        # 3) Turn 2 with unchanged prefix does NOT redundantly call warm_cache
        await manager.start_audio_turn(pcm, sample_rate=16000)
        await manager.wait_active_turn()
        assert len(warm_calls) == 1

        # 4) Mid-call toggle (dumb_mode=False -> thinking=True, effort="medium") with non-empty
        #    history DOES re-warm [new system + current history] in background (P1)!
        manager.dumb_mode = False
        manager.schedule_system_prewarm()
        assert manager._prewarm_task is not None
        await manager._prewarm_task
        assert len(warm_calls) == 2
        assert warm_calls[1]["thinking_enabled"] is True
        assert warm_calls[1]["reasoning_effort"] == "medium"
        assert len(warm_calls[1]["messages"]) == 4  # 2 prior turns replayed into warm!
        assert warm_calls[1]["open_final_user_turn"] is False
    finally:
        await renderer.aclose()


def test_p1_ws_set_config_rewarms_mid_call_on_camera_thinking_and_dumb_toggles(tmp_path: Path) -> None:
    cfg = AppConfig().with_mock_mode()
    cfg.vision.speculative_warm_on_stt = True
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()  # session_ready
            # Seed non-empty history via a real text turn
            ws.send_json({"type": "text_turn", "text": "Hi there"})
            for _ in range(300):
                if ws.receive_json().get("type") == "turn_complete":
                    break

            # Grab TurnManager and spy on schedule_system_prewarm
            mgr = None
            for route in app.routes:
                ep = getattr(route, "endpoint", None)
                for cell in getattr(ep, "__closure__", None) or ():
                    val = cell.cell_contents
                    if isinstance(val, dict) and val and all(
                        isinstance(v, dict) and "manager" in v for v in val.values()
                    ):
                        mgr = next(iter(val.values()))["manager"]
                        break
            assert mgr is not None
            assert len(mgr.history) >= 2
            scheduled: list[int] = []
            mgr.schedule_system_prewarm = lambda: scheduled.append(1)

            def _send_cfg(payload: dict[str, Any]) -> None:
                ws.send_json({"type": "set_config", **payload})
                for _ in range(20):
                    if ws.receive_json().get("type") == "config_updated":
                        break

            # Mid-call camera toggle changes system prompt -> triggers re-warm!
            _send_cfg({"vision_enabled": True, "vision_mode": "smart_kv"})
            assert len(scheduled) == 1

            # Mid-call thinking toggle -> triggers re-warm!
            _send_cfg({"thinking_enabled": True})
            assert len(scheduled) == 2

            # Mid-call dumb_mode toggle -> triggers re-warm!
            _send_cfg({"dumb_mode": True})
            assert len(scheduled) == 3

            # Voice-only change mid-call -> does NOT re-warm!
            _send_cfg({"tts_voice": "vivian"})
            assert len(scheduled) == 3
