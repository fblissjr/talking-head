"""Unit and integration tests for heylook v2.0.371+ decode-time LLM `engine.steering`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    MockHeylookClient,
    build_messages_payload,
    sanitize_steering_weights,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, HeylookConfig, RendererConfig, StorageConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


QWEN4_MODEL_API = {
    "id": "Qwen4-35B-A3B-MLX-8bit-e4bit",
    "provider": "mlx",
    "capabilities": ["chat", "vision", "layer_contrast", "steering"],
    "engine": {
        "steering": {
            "source": "sidecar",
            "pack": "steering_axes/model.safetensors",
            "axes": ["warm", "concise", "direct", "socratic", "skeptical", "playful"],
            "min_weight": -2.0,
            "max_weight": 2.0,
            "layers": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33],
            "apply_in_thinking": False,
        }
    },
}

GGUF_MODEL_API = {
    "id": "llama-3.3-70b-Q4_K_M.gguf",
    "provider": "llama_server",
    "capabilities": ["chat"],
    "engine": {},
}


def test_model_info_parses_engine_steering_and_gguf_omits() -> None:
    qwen = HeylookModelInfo.from_api_dict(QWEN4_MODEL_API)
    assert qwen.supports_steering is True
    assert qwen.steering_axes == [
        "warm",
        "concise",
        "direct",
        "socratic",
        "skeptical",
        "playful",
    ]
    assert qwen.steering_bounds == (-2.0, 2.0)
    assert qwen.steering_layers == list(range(20, 34))

    gguf = HeylookModelInfo.from_api_dict(GGUF_MODEL_API)
    assert gguf.supports_steering is False
    assert gguf.steering_axes == []
    assert gguf.steering_bounds == (-2.0, 2.0)
    assert gguf.steering_layers == []

    # Capability flag without axes must still report supports_steering=False
    empty_cap = HeylookModelInfo.from_api_dict(
        {"id": "broken-mlx", "capabilities": ["chat", "steering"], "engine": {"steering": {"axes": []}}}
    )
    assert empty_cap.supports_steering is False


def test_sanitize_steering_weights_strict_filtering_clamping_and_types() -> None:
    axes = ["warm", "concise", "direct", "socratic", "skeptical", "playful"]
    cleaned = sanitize_steering_weights(
        {
            "WARM": 0.75,
            "concise": 5.0,  # clamped to 2.0
            "direct": -3.5,  # clamped to -2.0
            "unknown_axis": 0.9,  # dropped
            "playful": True,  # bool rejected (isinstance(True, int)!)
            "skeptical": float("nan"),  # NaN rejected
            "socratic": 0.0004,  # near-zero dropped
            "   ": 1.0,  # blank key dropped
        },
        allowed_axes=axes,
        weight_min=-2.0,
        weight_max=2.0,
    )
    assert cleaned == {"warm": 0.75, "concise": 2.0, "direct": -2.0}
    assert sanitize_steering_weights({"unknown": 0.8}, allowed_axes=axes) == {}
    assert sanitize_steering_weights({"warm": float("inf")}, allowed_axes=axes) == {}
    assert sanitize_steering_weights(None, allowed_axes=axes) == {}


def test_build_messages_payload_steering_gating_and_omission() -> None:
    axes = ["warm", "concise"]
    body = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        steering={"Warm": 0.6, "unknown": 1.0, "concise": -4.0},
        include_steering=True,
        steering_allowed_axes=axes,
        steering_weight_min=-2.0,
        steering_weight_max=2.0,
    )
    assert body["steering"] == {"warm": 0.6, "concise": -2.0}

    # Unsupported model (include_steering=False) omits key completely
    body_gguf = build_messages_payload(
        model="llama-3.3-70b-Q4_K_M.gguf",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        steering={"warm": 0.6},
        include_steering=False,
        steering_allowed_axes=None,
    )
    assert "steering" not in body_gguf

    # All-zero or all-unknown omits key completely
    body_empty = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        steering={"warm": 0.0, "bogus": 1.2},
        include_steering=True,
        steering_allowed_axes=axes,
    )
    assert "steering" not in body_empty


@pytest.mark.asyncio
async def test_heylook_client_stream_turn_and_warm_cache_steering_wire() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [QWEN4_MODEL_API, GGUF_MODEL_API]})
        if request.url.path == "/v1/cache/warm":
            captured.append(("/v1/cache/warm", json.loads(request.content.decode("utf-8"))))
            return httpx.Response(200, json={"warmed": True, "cached_tokens": 64})
        if request.url.path == "/v1/messages":
            body = json.loads(request.content.decode("utf-8"))
            captured.append(("/v1/messages", body))
            sse = "\n".join(
                [
                    'data: {"type":"message_start","message":{"id":"msg_1"}}',
                    'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hi!"}}',
                    'data: {"type":"message_stop","performance":{"generation_tps":60.0,"cache":{"outcome":"reused","cached_tokens":128},"decoding":{"steering":{"warm":0.7}}}}',
                    "",
                ]
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        raise AssertionError(f"Unexpected path {request.url.path}")

    client = HeylookMessagesClient(
        HeylookConfig(
            backend="heylook_messages",
            base_url="http://heylook.test",
            model=QWEN4_MODEL_API["id"],
            preload_on_start=False,
        )
    )
    await client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://heylook.test",
        transport=httpx.MockTransport(handler),
    )

    try:
        # 1. Supported MLX model receives sanitized steering
        events = [
            ev
            async for ev in client.stream_turn(
                system_prompt="Hi",
                messages=[{"role": "user", "content": "Hello"}],
                model=QWEN4_MODEL_API["id"],
                steering={"WARM": 0.7, "not_real": 1.0, "playful": False},  # type: ignore[dict-item]
            )
        ]
        assert captured[-1][0] == "/v1/messages"
        assert captured[-1][1]["steering"] == {"warm": 0.7}
        perf_ev = next(e for e in events if e.kind == "performance")
        assert perf_ev.performance["decoding"]["steering"] == {"warm": 0.7}

        # 2. Unsupported GGUF model strictly omits `steering`
        _ = [
            ev
            async for ev in client.stream_turn(
                system_prompt="Hi",
                messages=[{"role": "user", "content": "Hello"}],
                model=GGUF_MODEL_API["id"],
                steering={"warm": 0.7},
            )
        ]
        assert captured[-1][0] == "/v1/messages"
        assert "steering" not in captured[-1][1]

        # 3. /v1/cache/warm never sends `steering`
        await client.warm_cache(
            system_prompt="Hi",
            messages=[],
            model=QWEN4_MODEL_API["id"],
        )
        assert captured[-1][0] == "/v1/cache/warm"
        assert "steering" not in captured[-1][1]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_turn_manager_gates_and_records_llm_steering() -> None:
    llm = MockHeylookClient(token_delay_s=0.001)
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    def policy(model_id: str | None) -> tuple[bool, list[str], float, float]:
        if model_id == "qwen4":
            return True, ["warm", "concise"], -2.0, 2.0
        return False, [], -2.0, 2.0

    mgr = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=InProcessRendererClient(MockAvatarBackend(target_fps=15)),
        emit=emit,
        model="qwen4",
        llm_steering_policy=policy,
        llm_steering={"warm": 0.8, "bogus": 1.0, "concise": 3.0},
    )
    assert mgr.supports_llm_steering() is True
    assert mgr.effective_llm_steering() == {"warm": 0.8, "concise": 2.0}

    await mgr.start_text_turn("Hello!")
    assert mgr._active_task is not None
    await mgr._active_task
    assert llm.last_call["steering"] == {"warm": 0.8, "concise": 2.0}
    done_ev = next(e for e in events if e["type"] == "turn_complete")
    assert done_ev["metrics"]["notes"]["llm_steering"] == {"warm": 0.8, "concise": 2.0}

    # Switching to unsupported model gates steering off cleanly
    mgr.model = "gguf-model"
    assert mgr.supports_llm_steering() is False
    assert mgr.effective_llm_steering() == {}
    await mgr.start_text_turn("Second turn")
    assert mgr._active_task is not None
    await mgr._active_task
    assert llm.last_call["steering"] is None


def _recv_type(ws: Any, want: str, max_skip: int = 12) -> dict[str, Any]:
    for _ in range(max_skip):
        msg = ws.receive_json()
        if msg.get("type") == want:
            return msg
    raise AssertionError(f"Did not receive WS message type={want!r} within {max_skip} frames")


def test_app_models_endpoint_and_ws_set_config_llm_steering(tmp_path: Path) -> None:
    cfg = AppConfig(
        heylook=HeylookConfig(backend="mock"),
        renderer=RendererConfig(backend="mock"),
        storage=StorageConfig(data_dir=str(tmp_path / "data")),
    )
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False
    cfg.orchestrator.auto_dream_on_close = False
    cfg.stt.backend = "mock"
    cfg.tts.backend = "mock"

    app = create_orchestrator_app(cfg, in_process_renderer=True)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session?profile_id=family") as ws:
            ready = _recv_type(ws, "session_ready")
            assert ready["llm_steering"] == {}

            # Valid steering update
            ws.send_json(
                {
                    "type": "set_config",
                    "llm_steering": {"warm": 0.7, "concise": -2.5, "bad": True, "zero": 0.0},
                }
            )
            upd = _recv_type(ws, "config_updated")
            assert upd["llm_steering"] == {"warm": 0.7, "concise": -2.0}

            # Reset via null
            ws.send_json({"type": "set_config", "llm_steering": None})
            upd2 = _recv_type(ws, "config_updated")
            assert upd2["llm_steering"] == {}

            # Set again, then verify reset_samplers clears llm_steering too
            ws.send_json({"type": "set_config", "llm_steering": {"playful": 0.6}})
            upd3 = _recv_type(ws, "config_updated")
            assert upd3["llm_steering"] == {"playful": 0.6}

            ws.send_json({"type": "set_config", "reset_samplers": "heylook"})
            upd4 = _recv_type(ws, "config_updated")
            assert upd4["llm_steering"] == {}

            # Non-object raises clean WS error
            ws.send_json({"type": "set_config", "llm_steering": "warm"})
            err = _recv_type(ws, "error")
            assert "llm_steering" in err["message"]


def test_app_models_exposes_steering_fields_and_filters_ws_by_active_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [QWEN4_MODEL_API, GGUF_MODEL_API]})
        if request.url.path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": [{"id": QWEN4_MODEL_API["id"], "loaded": True}]})
        if request.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"endpoints": {}})
        return httpx.Response(404, json={"error": "not found"})

    def _make_client(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(
            base_url="http://heylook.test",
            transport=httpx.MockTransport(handler),
        )
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _make_client)

    cfg = AppConfig(
        heylook=HeylookConfig(
            backend="heylook_messages",
            base_url="http://heylook.test",
            model=QWEN4_MODEL_API["id"],
            preload_on_start=False,
        ),
        renderer=RendererConfig(backend="mock"),
        storage=StorageConfig(data_dir=str(tmp_path / "data")),
    )
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False
    cfg.orchestrator.auto_dream_on_close = False
    cfg.stt.backend = "mock"
    cfg.tts.backend = "mock"

    app = create_orchestrator_app(cfg, in_process_renderer=True)
    with TestClient(app) as client:
        resp = client.get("/api/models")
        assert resp.status_code == 200
        models = {m["id"]: m for m in resp.json()["models"]}
        qwen = models[QWEN4_MODEL_API["id"]]
        assert qwen["supports_steering"] is True
        assert qwen["steering_axes"] == [
            "warm",
            "concise",
            "direct",
            "socratic",
            "skeptical",
            "playful",
        ]
        assert qwen["steering_weight_min"] == -2.0
        assert qwen["steering_weight_max"] == 2.0
        assert qwen["steering_layers"] == list(range(20, 34))

        gguf = models[GGUF_MODEL_API["id"]]
        assert gguf["supports_steering"] is False
        assert gguf["steering_axes"] == []

        with client.websocket_connect("/ws/session?profile_id=family") as ws:
            ready = _recv_type(ws, "session_ready")
            assert ready["type"] == "session_ready"
            ws.send_json(
                {
                    "type": "set_config",
                    "llm_steering": {"Warm": 0.65, "not_advertised": 1.2},
                }
            )
            upd = _recv_type(ws, "config_updated")
            # Unknown axis strictly stripped against Qwen4's advertised axes
            assert upd["llm_steering"] == {"warm": 0.65}

