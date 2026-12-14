"""Tests for patch-aligned vision geometry, heylook vision/embedding capabilities, and avatar self-awareness."""

from __future__ import annotations

import asyncio
import base64
import io
from typing import Any, AsyncIterator

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    HeylookModelInfo,
    LLMStreamEvent,
    build_messages_payload,
    select_best_ane_embedding_model,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient, STTResult
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, HeylookConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.vision_geometry import (
    VisionGeometry,
    prepare_aligned_jpeg_b64,
    snap_dimensions_for_vision,
)


def _make_rgb_jpeg_b64(w: int = 640, h: int = 480, color: tuple[int, int, int] = (90, 140, 210)) -> str:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_snap_dimensions_qwen4_and_gemma4_alignment() -> None:
    # 16:9 1280x720 under ambient 128-token budget on Qwen4 (32px grid, min_pixels=65536 = 64 tok)
    w, h, tok = snap_dimensions_for_vision(1280, 720, max_tokens=128, patch_align_px=32, min_pixels=65536)
    assert w % 32 == 0 and h % 32 == 0
    assert 64 <= tok <= 128
    assert w * h >= 65536
    assert abs((w / h) - (16 / 9)) < 0.25

    # Detail 260-token budget on 4:3 webcam -> 576x448 (252 tokens) or similar <= 260
    dw, dh, dtok = snap_dimensions_for_vision(640, 480, max_tokens=260, patch_align_px=32, min_pixels=65536)
    assert dw % 32 == 0 and dh % 32 == 0
    assert dtok <= 260
    assert dw * dh >= 65536

    # Gemma 4 48px alignment
    gw, gh, gtok = snap_dimensions_for_vision(640, 480, max_tokens=160, patch_align_px=48, min_pixels=65536)
    assert gw % 48 == 0 and gh % 48 == 0
    assert gtok == (gw // 48) * (gh // 48)

    # Tiny input respects min_pixels floor so server never upscales & blurs
    tw, th, ttok = snap_dimensions_for_vision(100, 80, max_tokens=128, patch_align_px=32, min_pixels=65536)
    assert tw % 32 == 0 and th % 32 == 0
    assert tw * th >= 65536
    assert ttok >= 64


def test_prepare_aligned_jpeg_b64_outputs_exact_snapped_jpeg() -> None:
    src = f"data:image/jpeg;base64,{_make_rgb_jpeg_b64(640, 480)}"
    out_b64, w, h, tok = prepare_aligned_jpeg_b64(src, max_tokens=144, patch_align_px=32, min_pixels=65536)
    assert not out_b64.startswith("data:")
    assert w % 32 == 0 and h % 32 == 0
    assert tok <= 144
    with Image.open(io.BytesIO(base64.b64decode(out_b64))) as im:
        assert im.size == (w, h)
        assert im.mode == "RGB"

    # Zero-reencode pass-through: feeding an already-aligned RGB JPEG returns byte-identical base64
    aligned_detail = _make_rgb_jpeg_b64(576, 448, (40, 180, 90))
    pass_b64, pw, ph, ptok = prepare_aligned_jpeg_b64(
        f"data:image/jpeg;base64,{aligned_detail}",
        max_tokens=260,
        patch_align_px=32,
        min_pixels=65536,
    )
    assert (pw, ph, ptok) == (576, 448, 252)
    assert pass_b64 == aligned_detail


@pytest.mark.asyncio
async def test_turn_manager_preserves_detail_webcam_frame_across_lowres_polls() -> None:
    """A 384x288 background poll must not overwrite a fresh 576x448 detail snap on voice deixis."""
    seen_images: list[str | None] = []

    class _CaptureLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            seen_images.append(kwargs.get("image_b64"))
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(kind="text", text="I see it clearly!")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    from talking_head.orchestrator.decisions_vision import DecisionsVisionObserver

    renderer = InProcessRendererClient(MockAvatarBackend())
    mgr = TurnManager(
        llm=_CaptureLLM(),
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
        vision_enabled=True,
        vision_mode="smart_kv",
        vision_observer=DecisionsVisionObserver(None),
        vision_geometry=VisionGeometry(patch_align_px=32, min_pixels=65536),
        ambient_vision_max_tokens=128,
        detail_vision_max_tokens=260,
    )
    detail_b64 = _make_rgb_jpeg_b64(576, 448, (200, 90, 40))
    poll_b64 = _make_rgb_jpeg_b64(384, 288, (30, 80, 200))
    await renderer.connect(mgr.on_renderer_frame)
    try:
        mgr.update_webcam_frame(detail_b64, is_detail=True)
        mgr.update_webcam_frame(poll_b64, is_detail=False)
        await mgr.start_text_turn("Hey look at this drawing!")
        await mgr.wait_active_turn()
        assert seen_images[-1] == detail_b64  # byte-identical zero-reencode pass-through!
    finally:
        await renderer.aclose()


def test_heylook_model_info_vision_geometry_and_strict_ane_embedding_gate() -> None:
    qwen = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen4-35B-A3B-MLX-8bit-e4bit",
            "provider": "mlx",
            "capabilities": ["chat", "vision", "system_media", "video"],
            "engine": {
                "runtime": {"value": "mlx-vlm"},
                "vision": {
                    "patch_align_px": 32,
                    "min_pixels": 65536,
                    "max_pixels": 16777216,
                    "native_grid_px": 768,
                    "temporal_patch_size": 2,
                    "supports_system_media": True,
                    "supports_video": True,
                },
            },
        }
    )
    geom = qwen.vision_geometry()
    assert geom.patch_align_px == 32
    assert geom.supports_system_media is True
    assert geom.supports_video is True
    assert geom.temporal_patch_size == 2

    gemma = HeylookModelInfo.from_api_dict(
        {
            "id": "gemma-4-26b-a4b-it-mlx",
            "provider": "mlx",
            "capabilities": ["chat", "vision"],
            "engine": {"runtime": {"value": "mlx-vlm"}},
        }
    )
    assert gemma.vision_patch_align_px == 48
    assert gemma.supports_system_media is False
    assert gemma.supports_video is False

    # MLX GPU embedding model MUST NOT be selected by select_best_ane_embedding_model
    mlx_emb = HeylookModelInfo.from_api_dict(
        {
            "id": "google/embeddinggemma-2-MLX-BF16",
            "provider": "mlx",
            "capabilities": ["embeddings"],
            "engine": {
                "runtime": {"value": "mlx-vlm"},
                "embedding": {"compute": "gpu", "modalities": ["text", "image"]},
            },
        }
    )
    ane_emb = HeylookModelInfo.from_api_dict(
        {
            "id": "google/embeddinggemma-2-ANE",
            "provider": "coreai",
            "capabilities": ["embeddings"],
            "engine": {
                "runtime": {"value": "coreai-ane"},
                "embedding": {
                    "compute": "ane",
                    "modalities": ["text", "image", "video"],
                    "prompts": {"Retrieval-query": "task: search result | query: "},
                },
            },
        }
    )
    assert mlx_emb.is_ane_embedding is False
    assert ane_emb.is_ane_embedding is True
    assert select_best_ane_embedding_model([qwen, mlx_emb]) is None
    assert select_best_ane_embedding_model([qwen, mlx_emb, ane_emb]).id == "google/embeddinggemma-2-ANE"


def test_build_messages_payload_avatar_modes_and_video_bursts() -> None:
    avatar = "QVZBVEFS"
    frame1 = "RlJBTUUx"
    frame2 = "RlJBTUUy"
    frame3 = "RlJBTUUz"

    # 1. Native system media when supported
    p_sys = build_messages_payload(
        model="qwen4",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        avatar_portrait_b64=avatar,
        avatar_portrait_mode="auto",
        supports_system_media=True,
    )
    assert isinstance(p_sys["system"], list)
    assert any(b.get("type") == "image" and b["source"]["data"] == avatar for b in p_sys["system"])
    assert len(p_sys["messages"]) == 1

    # 2. Pinned Turn-0 bootstrap outside caller messages
    p_t0 = build_messages_payload(
        model="qwen4",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        avatar_portrait_b64=avatar,
        avatar_portrait_mode="turn0_prefill",
        supports_system_media=False,
    )
    assert isinstance(p_t0["system"], str)
    assert len(p_t0["messages"]) == 3
    assert p_t0["messages"][0]["role"] == "user"
    assert p_t0["messages"][1]["role"] == "assistant"
    assert p_t0["messages"][2]["content"] == "Hi"

    # 3. Mirror pass does not attach portrait image blocks
    p_mp = build_messages_payload(
        model="qwen4",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        avatar_portrait_b64=avatar,
        avatar_portrait_mode="mirror_pass",
        supports_system_media=True,
    )
    assert isinstance(p_mp["system"], str)
    assert len(p_mp["messages"]) == 1

    # 4. Zero-MP4 video burst (odd 3 frames padded to 4 for temporal_patch_size=2)
    p_vid = build_messages_payload(
        model="qwen4",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Watch this!"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        video_frames_b64=[frame1, frame2, frame3],
        video_fps=2.0,
        allow_video=True,
        open_final_user_turn=True,
    )
    assert p_vid["open_final_user_turn"] is True
    last_blocks = p_vid["messages"][-1]["content"]
    assert last_blocks[0]["type"] == "video"
    assert last_blocks[0]["source"]["type"] == "frames"
    assert len(last_blocks[0]["source"]["frames"]) == 4
    assert last_blocks[0]["source"]["fps"] == 2.0

    # 5. Video burst gracefully degrades to latest still frame when allow_video=False
    p_still = build_messages_payload(
        model="qwen4",
        system_prompt="You are Dirk.",
        messages=[{"role": "user", "content": "Watch this!"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        video_frames_b64=[frame1, frame2],
        allow_video=False,
    )
    still_blocks = p_still["messages"][-1]["content"]
    assert still_blocks[0]["type"] == "image"
    assert still_blocks[0]["source"]["data"] == frame2


@pytest.mark.asyncio
async def test_warm_cache_auto_disables_on_404() -> None:
    warm_posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal warm_posts
        if request.url.path == "/v1/cache/warm":
            warm_posts += 1
        return httpx.Response(404, json={"error": "not found"})

    transport = httpx.MockTransport(handler)
    client = HeylookMessagesClient(
        HeylookConfig(backend="heylook_messages", base_url="http://127.0.0.1:8000", model="qwen4"),
    )
    await client._client.aclose()
    client._client = httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=transport)
    try:
        r1 = await client.warm_cache(system_prompt="sys", messages=[{"role": "user", "content": "hi"}])
        r2 = await client.warm_cache(system_prompt="sys", messages=[{"role": "user", "content": "hi"}])
        assert r1 is None and r2 is None
        assert warm_posts == 1  # second call short-circuited after 404
    finally:
        await client.aclose()


def test_mirror_pass_endpoint_caching_and_portrait_aware_draft(tmp_path) -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path)
    portrait_b64 = _make_rgb_jpeg_b64(400, 400, (120, 60, 180))

    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Captain Mirror",
                "system_prompt": "You are Captain Mirror.",
                "portrait_b64": f"data:image/jpeg;base64,{portrait_b64}",
                "appearance_summary": "",
                "show_own_portrait": True,
            },
        )
        assert created.status_code == 200
        char = created.json()
        cid = char["id"]

        # First Mirror Pass computes and caches in derived_caches
        m1 = client.post(f"/api/characters/{cid}/mirror", json={})
        assert m1.status_code == 200
        body1 = m1.json()
        assert body1["cached"] is False
        assert "Captain Mirror" in body1["appearance_summary"]

        # Second Mirror Pass hits derived_caches
        m2 = client.post(f"/api/characters/{cid}/mirror", json={"save": True})
        assert m2.status_code == 200
        body2 = m2.json()
        assert body2["cached"] is True
        assert body2["saved"] is True
        assert body2["character"]["active_version"]["appearance_summary"] == body1["appearance_summary"]

        # Patch show_own_portrait=False and verify persistence
        p = client.patch(
            f"/api/characters/{cid}",
            json={
                "row_version": body2["character"]["row_version"],
                "show_own_portrait": False,
            },
        )
        assert p.status_code == 200
        assert p.json()["active_version"]["show_own_portrait"] is False

        # Portrait-aware Workshop draft reports used_portrait=True
        draft = client.post(
            "/api/workshop/draft",
            json={
                "idea": "A cheerful pirate chef",
                "portrait_b64": portrait_b64,
            },
        )
        assert draft.status_code == 200
        assert draft.json()["used_portrait"] is True


@pytest.mark.asyncio
async def test_turn_manager_avatar_awareness_and_parallel_warm_during_stt() -> None:
    warm_started = asyncio.Event()
    warm_calls: list[dict[str, Any]] = []
    stream_calls: list[dict[str, Any]] = []
    aborted_ids: list[str] = []

    class _SpyWarmLLM:
        async def warm_cache(self, **kwargs: Any) -> dict[str, Any]:
            warm_calls.append(kwargs)
            warm_started.set()
            await asyncio.sleep(0.01)
            return {"warmed": True}

        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            stream_calls.append(kwargs)
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(kind="text", text="Hello there!")
            yield LLMStreamEvent(
                kind="performance",
                performance={
                    "generation_tps": 80.0,
                    "cache": {
                        "outcome": "reused",
                        "cached_tokens": 180,
                        "vision_cached_images": 1,
                        "vision_total_images": 2,
                    },
                },
            )
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            aborted_ids.append(req_id)
            return True

        async def end_reasoning(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    class _SlowSTT(MockSTTClient):
        async def transcribe(self, pcm16: bytes, sample_rate: int = 16000, request_id: str | None = None) -> STTResult:
            await asyncio.wait_for(warm_started.wait(), timeout=1.0)
            return STTResult(text="Hey Dirk!", latency_ms=25.0, backend="mock", model="mock")

    persona = DEFAULT_PERSONAS["dirk"].model_copy(
        update={
            "appearance_summary": "You wear a bright red velvet cape and brass monocle.",
            "show_own_portrait": True,
        }
    )
    renderer = InProcessRendererClient(MockAvatarBackend())
    events: list[dict[str, Any]] = []
    manager = TurnManager(
        llm=_SpyWarmLLM(),
        stt=_SlowSTT(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda ev: asyncio.sleep(0, result=events.append(ev)),
        persona=persona,
        avatar_portrait_b64=_make_rgb_jpeg_b64(320, 320),
        avatar_awareness_mode="auto",
        vision_geometry=VisionGeometry(supports_system_media=False),
        speculative_warm_on_stt=True,
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        # 1) supports_system_media=False -> auto mode uses Mirror Pass summary in system_prompt
        #    and cold Turn 1 with no media warms system-only (messages=[], open_final_user_turn=False)
        await manager.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        metrics = await manager.wait_active_turn()
        assert len(warm_calls) == 1
        assert warm_calls[0]["messages"] == []
        assert warm_calls[0]["open_final_user_turn"] is False
        assert "bright red velvet cape" in stream_calls[0]["system_prompt"]
        assert stream_calls[0]["avatar_portrait_b64"] is None
        assert metrics is not None
        assert metrics.vision_cached == 1
        assert metrics.vision_total == 2

        # 2) Audio turn with pending webcam frame sets open_final_user_turn=True
        warm_started.clear()
        manager.vision_enabled = True
        manager.vision_mode = "show_and_tell"
        manager.update_webcam_frame(_make_rgb_jpeg_b64(320, 240))
        await manager.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        await manager.wait_active_turn()
        assert len(warm_calls) == 2
        assert warm_calls[1]["open_final_user_turn"] is True
        assert warm_calls[1]["image_b64"] is not None

        # 3) Flip supports_system_media=True -> auto mode switches to native portrait block
        manager.vision_enabled = False
        manager.vision_mode = "off"
        manager.set_vision_geometry(VisionGeometry(supports_system_media=True))
        await manager.start_text_turn("How do you look?")
        await manager.wait_active_turn()
        assert stream_calls[2]["avatar_portrait_b64"] is not None
        assert stream_calls[2]["avatar_portrait_mode"] == "system_media"
        assert "bright red velvet cape" not in stream_calls[2]["system_prompt"]

        # 4) Background system prewarm on fresh/cleared history sends messages=[] + native portrait
        manager.clear_history()
        warm_started.clear()
        manager.schedule_system_prewarm()
        await asyncio.wait_for(warm_started.wait(), timeout=1.0)
        assert manager._prewarm_task is not None
        await manager._prewarm_task
        assert len(warm_calls) == 3
        assert warm_calls[2]["messages"] == []
        assert warm_calls[2]["open_final_user_turn"] is False
        assert warm_calls[2]["avatar_portrait_b64"] is not None
        assert warm_calls[2]["avatar_portrait_mode"] == "system_media"

        # 5) Turn 1 right after an identical completed system prewarm skips redundant warm_cache
        manager._stt = MockSTTClient()  # no wait on warm_started since warm is skipped
        await manager.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        await manager.wait_active_turn()
        assert len(warm_calls) == 3
    finally:
        await renderer.aclose()


def test_build_messages_payload_replays_historical_video_frames_for_kv_continuity() -> None:
    """Subsequent cues-only turns replay an earlier user turn's video_frames_b64 verbatim."""
    history = [
        {
            "role": "user",
            "content": "Watch me toss this ball!",
            "video_frames_b64": ["FA", "FB", "FC", "FD"],
            "video_fps": 2.0,
        },
        {"role": "assistant", "content": "Whoa, nice catch!"},
        {"role": "user", "content": "[Live camera cues: smiling]\nHaha thanks!"},
    ]

    # Video-capable model (Qwen4 on heylook v2.0.349): replays Turn 1 as type="video"
    body = build_messages_payload(
        model="Qwen4-35B-A3B",
        system_prompt="You are Dirk.",
        messages=history,
        thinking_enabled=False,
        thinking_budget_tokens=0,
        allow_images=True,
        allow_video=True,
    )
    assert body["messages"][0]["content"][0]["type"] == "video"
    src = body["messages"][0]["content"][0]["source"]
    assert src["type"] == "frames"
    assert [f["data"] for f in src["frames"]] == ["FA", "FB", "FC", "FD"]
    assert src["fps"] == 2.0
    assert body["messages"][0]["content"][1] == {"type": "text", "text": "Watch me toss this ball!"}
    assert body["messages"][2] == {
        "role": "user",
        "content": "[Live camera cues: smiling]\nHaha thanks!",
    }

    # Non-video model fallback: degrades historical video_frames_b64 to last frame still image
    body_still = build_messages_payload(
        model="Gemma4",
        system_prompt="You are Dirk.",
        messages=history,
        thinking_enabled=False,
        thinking_budget_tokens=0,
        allow_images=True,
        allow_video=False,
    )
    assert body_still["messages"][0]["content"][0]["type"] == "image"
    assert body_still["messages"][0]["content"][0]["source"]["data"] == "FD"


@pytest.mark.asyncio
async def test_bounded_media_retention_matches_warm_cache_and_live_turns_token_for_token() -> None:
    """Speculative warm_cache and live stream_turn must share identical pruned media history."""
    from talking_head.interfaces import VisionDecision

    warm_calls: list[dict[str, Any]] = []
    stream_calls: list[dict[str, Any]] = []

    class _ParityLLM:
        async def warm_cache(self, **kwargs: Any) -> dict[str, Any]:
            warm_calls.append(
                {
                    "messages": [dict(m) for m in kwargs["messages"]],
                    "image_b64": kwargs.get("image_b64"),
                    "video_frames_b64": list(kwargs.get("video_frames_b64") or []),
                    "open_final_user_turn": kwargs.get("open_final_user_turn"),
                }
            )
            return {"status": "warmed"}

        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            stream_calls.append(
                {
                    "messages": [dict(m) for m in kwargs["messages"]],
                    "image_b64": kwargs.get("image_b64"),
                    "video_frames_b64": list(kwargs.get("video_frames_b64") or []),
                }
            )
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(kind="text", text="Got it!")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    class _ScriptedDecisions:
        def __init__(self, decisions: list[VisionDecision]) -> None:
            self._decisions = list(decisions)

        async def inspect_turn(self, **_kw: Any) -> VisionDecision:
            return self._decisions.pop(0)

    decisions = [
        VisionDecision(attach_video_frames_b64=["A1", "A2"], attach_video_fps=2.0, reason="burst_a", media_tier="video_burst"),
        VisionDecision(attach_video_frames_b64=["B1", "B2"], attach_video_fps=2.0, reason="burst_b", media_tier="video_burst"),
        VisionDecision(attach_image_b64=None, reason="cues_only", media_tier="cues_only"),
        VisionDecision(attach_image_b64="STILL_C", reason="detail_c", media_tier="still_detail"),
    ]
    renderer = InProcessRendererClient(MockAvatarBackend())
    mgr = TurnManager(
        llm=_ParityLLM(),
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
        vision_enabled=True,
        vision_mode="smart_kv",
        vision_observer=_ScriptedDecisions(decisions),  # type: ignore[arg-type]
        speculative_warm_on_stt=True,
        allow_video_bursts=True,
        max_retained_media_turns=2,
    )
    mgr.update_webcam_frame("dummy")
    await renderer.connect(mgr.on_renderer_frame)
    try:
        # Turn 1: video A
        await mgr.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        await mgr.wait_active_turn()
        assert warm_calls[-1]["messages"][:-1] == stream_calls[-1]["messages"][:-1]
        assert warm_calls[-1]["video_frames_b64"] == ["A1", "A2"]

        # Turn 2: video B -> warm_cache AND stream_turn BOTH retain video A in history!
        await mgr.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        await mgr.wait_active_turn()
        assert warm_calls[-1]["messages"][:-1] == stream_calls[-1]["messages"][:-1]
        assert warm_calls[-1]["messages"][0].get("video_frames_b64") == ["A1", "A2"]
        assert stream_calls[-1]["messages"][0].get("video_frames_b64") == ["A1", "A2"]
        assert stream_calls[-1]["messages"][2].get("video_frames_b64") == ["B1", "B2"]

        # Turn 3: cues_only -> retains both video A and video B without calling warm_cache
        warm_before_t3 = len(warm_calls)
        await mgr.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        await mgr.wait_active_turn()
        assert len(warm_calls) == warm_before_t3
        assert stream_calls[-1]["messages"][0].get("video_frames_b64") == ["A1", "A2"]
        assert stream_calls[-1]["messages"][2].get("video_frames_b64") == ["B1", "B2"]

        # Turn 4: still C -> warm_cache AND stream_turn BOTH strip ONLY video A, retaining video B + still C!
        await mgr.start_audio_turn(b"\x00\x01" * 1600, sample_rate=16000)
        await mgr.wait_active_turn()
        assert warm_calls[-1]["messages"][:-1] == stream_calls[-1]["messages"][:-1]
        assert "video_frames_b64" not in warm_calls[-1]["messages"][0]
        assert "video_frames_b64" not in stream_calls[-1]["messages"][0]
        assert warm_calls[-1]["messages"][2].get("video_frames_b64") == ["B1", "B2"]
        assert stream_calls[-1]["messages"][2].get("video_frames_b64") == ["B1", "B2"]
        assert stream_calls[-1]["messages"][6].get("image_b64") == "STILL_C"
    finally:
        await renderer.aclose()


def test_prepare_aligned_jpeg_b64_with_meta_reports_passthrough_vs_resized() -> None:
    from talking_head.vision_geometry import prepare_aligned_jpeg_b64_with_meta

    # Already patch-aligned 672x384 RGB JPEG (21*12 = 252 tokens) -> zero-reencode passthrough
    aligned_in = _make_rgb_jpeg_b64(672, 384, (90, 120, 150))
    out_pass, meta_pass = prepare_aligned_jpeg_b64_with_meta(
        aligned_in, max_tokens=260, patch_align_px=32, min_pixels=65536
    )
    assert out_pass == aligned_in
    assert meta_pass["passthrough"] is True
    assert meta_pass["resized"] is False
    assert meta_pass["width"] == 672
    assert meta_pass["height"] == 384
    assert meta_pass["est_tokens"] == 252

    # Unaligned 640x360 JPEG -> resized to 32px grid, passthrough=False
    unaligned_in = _make_rgb_jpeg_b64(640, 360, (90, 120, 150))
    out_res, meta_res = prepare_aligned_jpeg_b64_with_meta(
        unaligned_in, max_tokens=260, patch_align_px=32, min_pixels=65536
    )
    assert out_res != unaligned_in
    assert meta_res["passthrough"] is False
    assert meta_res["resized"] is True
    assert meta_res["width"] % 32 == 0
    assert meta_res["height"] % 32 == 0

    # Transparent RGBA PNG with hidden bright-green RGB under alpha=0 composites onto neutral gray
    rgba_buf = io.BytesIO()
    rgba_img = Image.new("RGBA", (256, 256), (0, 255, 0, 0))
    rgba_img.paste((200, 100, 60, 255), (64, 64, 192, 192))
    rgba_img.save(rgba_buf, format="PNG")
    out_rgba_b64, meta_rgba = prepare_aligned_jpeg_b64_with_meta(
        rgba_buf.getvalue(), max_tokens=144, patch_align_px=32, min_pixels=65536
    )
    assert meta_rgba["passthrough"] is False
    decoded = Image.open(io.BytesIO(base64.b64decode(out_rgba_b64)))
    corner = decoded.getpixel((4, 4))
    assert all(abs(c - 128) <= 3 for c in corner)


