"""Tests for EmbeddingGemma 2 DecisionsVisionObserver, hysteresis, deixis escalation, and WS integration."""

from __future__ import annotations

import asyncio
import base64
import io
from typing import Any, AsyncIterator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.clients.heylook import HeylookModelInfo, LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, VADConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.decisions_vision import (
    DecisionsVisionObserver,
    FailoverVisionEmbedder,
    HeylookAneEmbeddingAdapter,
    LocalCudaEmbeddingGemma2,
    VisualDecisionEngine,
)
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vad import TurnEndpointDetector
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.vision_geometry import VisionGeometry


def _color_jpeg_b64(rgb: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> str:
    img = Image.new("RGB", size, color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _DeterministicVisionEmbedder:
    """Fast deterministic VisionEmbedder mapping RGB channel dominance to semantic axes.

    Axes (8-dim unit space):
      0: present / calm / looking at camera / non-waving / non-holding / no-pet
      1: waving
      2: holding_up_object
      3: looking_away
      4: smiling
      5: away (empty room)
      6: pet_visible
      7: active_motion
    """

    backend_name = "fake_embedder"
    dimensions = 8
    prompt_name = "Retrieval-query"

    def __init__(self, *, fail_on_image: bool = False) -> None:
        self.fail_on_image = fail_on_image
        self.image_calls = 0

    @staticmethod
    def _unit(vec: list[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None
    ) -> np.ndarray:
        rows: list[np.ndarray] = []
        for raw in texts:
            t = raw.lower()
            v = [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            if "not waving" in t or "without raising a hand" in t or "without giving" in t or "without holding" in t or "no dog" in t or "no pets" in t or "sitting still" in t or "nothing held up" in t:
                v[0] = 1.0
            elif "waving" in t:
                v[1] = 1.0
            elif "holding an object" in t or "presenting an item" in t:
                v[2] = 1.0
            elif "looking away" in t or "turned sideways" in t or "distracted" in t:
                v[3] = 1.0
            elif "smiling" in t or "laughing" in t or "warmly" in t:
                v[4] = 1.0
            elif "empty room" in t or "nobody in front" in t or "disengaged" in t:
                v[5] = 1.0
            elif "dog, cat, or pet" in t or "furry pet" in t:
                v[6] = 1.0
            elif "big animated" in t or "lively physical movement" in t:
                v[7] = 1.0
            else:
                v[0] = 1.0
            rows.append(self._unit(v))
        return np.stack(rows, axis=0)

    async def embed_image(
        self, jpeg_b64: str, *, request_id: str | None = None
    ) -> np.ndarray:
        self.image_calls += 1
        if self.fail_on_image:
            raise RuntimeError("simulated embedder failure")
        raw = base64.b64decode(jpeg_b64.split(",", 1)[-1])
        with Image.open(io.BytesIO(raw)) as im:
            r, g, b = im.convert("RGB").getpixel((0, 0))
        # Map distinct solid colors to distinct semantic cues
        if r > 200 and g < 80 and b < 80:  # red -> waving + smiling
            return self._unit([0.1, 0.95, 0.0, 0.0, 0.45, 0.0, 0.0, 0.2])
        if g > 200 and r < 80 and b < 80:  # green -> holding_up_object
            return self._unit([0.15, 0.0, 0.95, 0.0, 0.2, 0.0, 0.0, 0.0])
        if b > 200 and r < 80 and g < 80:  # blue -> looking_away
            return self._unit([0.15, 0.0, 0.0, 0.95, 0.0, 0.0, 0.0, 0.0])
        if r > 200 and g > 200 and b < 80:  # yellow -> smiling at camera
            return self._unit([0.55, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0])
        return self._unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    async def embed_frames(
        self, frames_b64: list[str], *, request_id: str | None = None
    ) -> np.ndarray:
        vecs = [await self.embed_image(f, request_id=request_id) for f in frames_b64]
        return self._unit(np.mean(np.stack(vecs, axis=0), axis=0).tolist())

    async def abort_request(self, request_id: str) -> None:
        return None

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_decisions_observer_proactive_hysteresis_and_vad_gaze_scaling() -> None:
    embedder = _DeterministicVisionEmbedder()
    obs = DecisionsVisionObserver(embedder, ema_alpha=0.8, proactive_cooldown_s=10.0)

    neutral = _color_jpeg_b64((120, 120, 120))
    waving = _color_jpeg_b64((240, 20, 20))
    looking_away = _color_jpeg_b64((20, 20, 240))

    # Frame 1: baseline never fires proactive
    r1 = await obs.process_frame(neutral, mode="proactive", now=100.0)
    assert r1.should_trigger_proactive is False
    assert r1.snapshot["ready"] is True
    assert r1.snapshot["choices"]["presence"]["top"] == "present"
    assert r1.vad_pause_scale == 1.0

    # Frame 2: waving after cooldown triggers proactive + reflex_pose_hint + video_burst escalation
    r2 = await obs.process_frame(waving, mode="proactive", now=115.0, allow_video=True)
    assert r2.should_trigger_proactive is True
    assert r2.proactive_reason == "cue:waving"
    assert r2.reflex_pose_hint == "wave"
    assert r2.escalate_media == "video_burst"
    assert r2.snapshot["binaries"]["waving"]["active"] is True

    # Frame 3: continuing wave stays active (hysteresis) and does NOT re-fire proactive
    r3 = await obs.process_frame(waving, mode="proactive", now=120.0, allow_video=True)
    assert r3.should_trigger_proactive is False
    assert r3.snapshot["binaries"]["waving"]["active"] is True

    # Frame 4: looking away widens VAD pause scale to 1.25
    r4 = await obs.process_frame(looking_away, mode="proactive", now=125.0)
    assert r4.snapshot["choices"]["gaze"]["top"] == "looking_away"
    assert r4.vad_pause_scale == 1.25


def test_vad_pause_scale_extends_silence_window() -> None:
    cfg = VADConfig(backend="energy", silence_ms=200, min_speech_ms=60, rms_threshold=0.02)
    vad = TurnEndpointDetector(cfg, sample_rate=16000)
    loud = (np.ones(1600, dtype=np.int16) * 8000).tobytes()  # 100ms loud
    silent = np.zeros(800, dtype=np.int16).tobytes()  # 50ms silence

    vad.set_pause_scale(1.5)  # effective silence = 300ms
    vad.push_pcm16(loud)
    # 200ms silence is NOT enough under 1.5x scale
    for _ in range(4):
        evs = vad.push_pcm16(silent)
        assert not any(e.kind == "utterance_ready" for e in evs)
    # Two more 50ms chunks (300ms total) finalize utterance
    got_ready = False
    for _ in range(2):
        evs = vad.push_pcm16(silent)
        if any(e.kind == "utterance_ready" for e in evs):
            got_ready = True
    assert got_ready is True


@pytest.mark.asyncio
async def test_decisions_observer_cues_only_deixis_and_video_burst_escalation() -> None:
    embedder = _DeterministicVisionEmbedder()
    obs = DecisionsVisionObserver(embedder, ema_alpha=0.85)
    geom = VisionGeometry(patch_align_px=32, min_pixels=65536, supports_video=True)

    smiling = _color_jpeg_b64((240, 240, 20), size=(640, 480))
    # First turn attaches ambient still aligned to 32px
    d1 = await obs.inspect_turn(
        latest_jpeg_b64=smiling,
        vision_enabled=True,
        mode="smart_kv",
        now=10.0,
        user_text="Hey how are you?",
        geometry=geom,
    )
    assert d1.media_tier == "still_ambient"
    assert d1.attach_image_b64 is not None
    # The frame goes along, so no cue text: the VLM reads the pixels, not our guesses.
    assert d1.visual_summary == ""

    # Second identical static turn stays cues_only (0 image tokens, KV cache reused!)
    d2 = await obs.inspect_turn(
        latest_jpeg_b64=smiling,
        vision_enabled=True,
        mode="smart_kv",
        now=12.0,
        user_text="Tell me a joke.",
        geometry=geom,
    )
    assert d2.media_tier == "cues_only"
    assert d2.attach_image_b64 is None
    assert "[Live camera cues:" in d2.visual_summary

    # Visual deixis ("look at this") escalates to still_detail even on unchanged frame
    d3 = await obs.inspect_turn(
        latest_jpeg_b64=smiling,
        vision_enabled=True,
        mode="smart_kv",
        now=13.0,
        user_text="Hey look at this drawing!",
        geometry=geom,
    )
    assert d3.media_tier == "still_detail"
    assert d3.attach_image_b64 is not None
    assert d3.visual_summary == ""

    # Push second frame into ring buffer -> motion deixis ("watch this") escalates to video_burst
    obs.push_frame(smiling, now=13.5)
    obs.push_frame(smiling, now=14.0)
    d4 = await obs.inspect_turn(
        latest_jpeg_b64=smiling,
        vision_enabled=True,
        mode="smart_kv",
        now=14.2,
        user_text="Watch this trick!",
        allow_video=True,
        geometry=geom,
    )
    assert d4.media_tier == "video_burst"
    assert d4.attach_image_b64 is None
    assert d4.attach_video_frames_b64 is not None
    assert len(d4.attach_video_frames_b64) >= 2
    assert len(d4.attach_video_frames_b64) % 2 == 0


@pytest.mark.asyncio
async def test_decisions_observer_degrades_gracefully_and_recovers_after_transient_error() -> None:
    flaky = _DeterministicVisionEmbedder(fail_on_image=True)
    obs = DecisionsVisionObserver(flaky, retry_cooldown_s=10.0)
    frame = _color_jpeg_b64((240, 240, 20))

    # Transient failure at t=1.0 -> falls back cleanly with retry_in_s
    res = await obs.process_frame(frame, mode="smart_kv", now=1.0)
    assert res.snapshot["backend"] == "pixel_diff"
    assert res.snapshot["retry_in_s"] == 10.0
    assert obs.active_backend == "pixel_diff"

    # Inside backoff window (t=2.0) -> stays on fallback without hammering embedder
    calls_before = flaky.image_calls
    dec = await obs.inspect_turn(latest_jpeg_b64=frame, vision_enabled=True, mode="smart_kv", now=2.0)
    assert dec.attach_image_b64 is not None
    assert flaky.image_calls == calls_before

    # Once GPU/backend recovers after cooldown (t=15.0) -> automatically resumes Tier-1
    flaky.fail_on_image = False
    res_rec = await obs.process_frame(frame, mode="smart_kv", now=15.0)
    assert res_rec.snapshot["backend"] == "fake_embedder"
    assert obs.active_backend == "fake_embedder"


@pytest.mark.asyncio
async def test_failover_vision_embedder_switches_to_secondary_and_recovers() -> None:
    primary = _DeterministicVisionEmbedder(fail_on_image=True)
    primary.backend_name = "local_cuda"
    secondary = _DeterministicVisionEmbedder(fail_on_image=False)
    secondary.backend_name = "heylook_ane"

    failover = FailoverVisionEmbedder(primary, secondary, primary_retry_cooldown_s=1.0)
    obs = DecisionsVisionObserver(failover)
    frame = _color_jpeg_b64((240, 240, 20))

    # Primary OOM -> seamlessly fails over to secondary (non-evicting ANE)
    r1 = await obs.process_frame(frame, mode="smart_kv", now=1.0)
    assert r1.snapshot["backend"] == "heylook_ane:failover"
    assert secondary.image_calls == 1

    # Recover primary after cooldown -> returns automatically to local_cuda
    primary.fail_on_image = False
    failover._primary_retry_after = 0.0
    r2 = await obs.process_frame(frame, mode="smart_kv", now=5.0)
    assert r2.snapshot["backend"] == "local_cuda"


@pytest.mark.asyncio
async def test_turn_manager_injects_live_cues_into_user_turn_not_system_prompt() -> None:
    embedder = _DeterministicVisionEmbedder()
    observer = DecisionsVisionObserver(embedder, ema_alpha=0.85)
    calls: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []

    class _RecordingLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            calls.append(
                {
                    "system_prompt": kwargs["system_prompt"],
                    "messages": [dict(m) for m in kwargs["messages"]],
                    "image_b64": kwargs.get("image_b64"),
                }
            )
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(kind="text", text="Nice smile!")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            return True

        async def end_reasoning(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=_RecordingLLM(),
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
        vision_enabled=True,
        vision_mode="smart_kv",
        vision_observer=observer,
        on_turn_finished=lambda rec: asyncio.sleep(0, result=finished.append(rec)),
    )
    smiling = _color_jpeg_b64((240, 240, 20))
    manager.update_webcam_frame(smiling)
    await renderer.connect(manager.on_renderer_frame)
    try:
        await manager.start_text_turn("Hi Dirk!")
        await manager.wait_active_turn()
        await manager.start_text_turn("How is your day?")
        await manager.wait_active_turn()

        # System prompt stays 100% identical across turns (KV cache safe) and has NO live cues
        assert calls[0]["system_prompt"] == calls[1]["system_prompt"]
        assert "[Live camera cues:" not in calls[0]["system_prompt"]

        # Turn 2 attaches 0 images (cues_only) and carries live cues in the user message
        assert calls[1]["image_b64"] is None
        assert "[Live camera cues:" in calls[1]["messages"][-1]["content"]
        # Persisted transcript stays clean spoken text (no cue tag pollution)
        assert finished[1]["user_text"] == "How is your day?"
        # Turn 1 user message stays byte-identical on Turn 2 so KV prefix cache matches
        assert calls[0]["messages"][0]["content"] == calls[1]["messages"][0]["content"]
    finally:
        await renderer.aclose()


def test_ws_session_emits_vision_cues_and_handles_show_and_tell(tmp_path) -> None:
    cfg = AppConfig().with_mock_mode()
    embedder = _DeterministicVisionEmbedder()
    app = create_orchestrator_app(
        cfg,
        in_process_renderer=True,
        data_dir=tmp_path,
        vision_embedder=embedder,
    )
    waving_frame = _color_jpeg_b64((240, 20, 20))

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["vision_patch_align_px"] == 32
            assert ready["classifier_backend"] == "fake_embedder"
            assert ready["avatar_awareness_mode"] == "auto"

            ws.send_json({"type": "set_config", "vision_enabled": True, "vision_mode": "smart_kv"})
            cfg_ev = None
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "config_updated":
                    cfg_ev = ev
                    break
            assert cfg_ev is not None
            assert cfg_ev["vision_enabled"] is True

            ws.send_json({"type": "webcam_frame", "jpeg_b64": waving_frame})
            seen_cues = None
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "vision_cues":
                    seen_cues = ev
                    break
            assert seen_cues is not None
            assert seen_cues["ready"] is True
            assert seen_cues["backend"] == "fake_embedder"
            assert "waving" in seen_cues["binaries"]

            # Trigger explicit show_and_tell turn
            ws.send_json({"type": "show_and_tell", "jpeg_b64": waving_frame})
            turn_start = None
            turn_done = None
            for _ in range(500):
                ev = ws.receive_json()
                if ev["type"] == "turn_start":
                    turn_start = ev
                elif ev["type"] == "turn_complete":
                    turn_done = ev
                    break
            assert turn_start is not None
            assert turn_start["vision_attached"] is True
            assert turn_start["vision_media_tier"] == "still_detail"
            assert turn_done is not None


@pytest.mark.asyncio
async def test_failover_per_backend_prototype_cache_and_single_frame_ane_guard() -> None:
    """Failover across orthogonal CUDA <-> ANE vector spaces re-embeds prototypes and skips embed_frames on ANE."""

    class _OrthogonalEmbedder:
        def __init__(self, name: str, *, offset: int, supports_video: bool) -> None:
            self.backend_name = name
            self.dimensions = 32
            self.prompt_name = "Retrieval-query"
            self.supports_video_frames = supports_video
            self._offset = offset
            self.fail_next = False
            self.text_calls = 0
            self.frame_calls = 0

        def _vec_for_text(self, t: str) -> np.ndarray:
            v = np.zeros(32, dtype=np.float32)
            low = t.lower()
            if "waving" in low and "not waving" not in low and "no raised hand" not in low:
                v[self._offset + 0] = 1.0
            elif "not waving" in low or "no raised hand" in low:
                v[self._offset + 1] = 1.0
            else:
                v[self._offset + 2] = 1.0
            return v

        async def embed_texts(self, texts: list[str], *, prompt_name: str | None = None) -> np.ndarray:
            if self.fail_next:
                raise RuntimeError("transient OOM")
            self.text_calls += 1
            return np.stack([self._vec_for_text(t) for t in texts], axis=0)

        async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
            if self.fail_next:
                raise RuntimeError("transient OOM")
            v = np.zeros(32, dtype=np.float32)
            v[self._offset + 0] = 1.0  # waving vector strictly inside this backend's subspace
            return v

        async def embed_frames(self, frames_b64: list[str], *, request_id: str | None = None) -> np.ndarray:
            self.frame_calls += 1
            return await self.embed_image(frames_b64[-1], request_id=request_id)

        async def abort_request(self, request_id: str) -> None:
            return None

        async def aclose(self) -> None:
            return None

    primary = _OrthogonalEmbedder("local_cuda", offset=0, supports_video=True)
    secondary = _OrthogonalEmbedder("heylook_ane", offset=8, supports_video=False)
    failover = FailoverVisionEmbedder(primary, secondary, primary_retry_cooldown_s=1.0)
    obs = DecisionsVisionObserver(failover, ema_alpha=1.0)

    f1 = _color_jpeg_b64((240, 20, 20))
    f2 = _color_jpeg_b64((20, 240, 20))
    f3 = _color_jpeg_b64((20, 20, 240))

    # 1) Primary (local_cuda) embeds prototypes in [0..7] and detects waving
    r1 = await obs.process_frame(f1, mode="smart_kv", now=10.0)
    assert r1.snapshot["backend"] == "local_cuda"
    assert r1.snapshot["binaries"]["waving"]["active"] is True
    assert primary.text_calls == 1 and secondary.text_calls == 0

    # 2) Primary transiently fails -> failover switches to heylook_ane [8..15], embeds ANE prototypes
    #    BEFORE scoring r2 (so waving still hits > 0.9 instead of 0.5 against CUDA vectors), and
    #    skips embed_frames because secondary.supports_video_frames is False!
    primary.fail_next = True
    r2 = await obs.process_frame(f2, mode="smart_kv", now=10.5)
    assert r2.snapshot["backend"] == "heylook_ane:failover"
    assert r2.snapshot["binaries"]["waving"]["active"] is True
    assert r2.snapshot["binaries"]["waving"]["margin"] > 0.5
    assert secondary.text_calls == 1
    assert secondary.frame_calls == 0

    # 3) Primary recovers after cooldown -> instant O(1) swap back to cached CUDA prototypes (no extra embed_texts)
    primary.fail_next = False
    failover._primary_retry_after = 0.0
    r3 = await obs.process_frame(f3, mode="smart_kv", now=11.0)
    assert r3.snapshot["backend"] == "local_cuda"
    assert r3.snapshot["binaries"]["waving"]["active"] is True
    assert primary.text_calls == 1
    assert primary.frame_calls == 1


def test_ws_webcam_frame_non_blocking_latest_frame_wins(tmp_path) -> None:
    """A slow/cold Tier-1 embedder must never block WS set_config / abort, and drops stale frames."""
    import threading

    started = threading.Event()
    gate = threading.Event()
    seen_frames: list[str] = []

    class _SlowBlockingEmbedder(_DeterministicVisionEmbedder):
        supports_video_frames = False

        async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
            seen_frames.append(jpeg_b64)
            if len(seen_frames) == 1:
                started.set()
                await asyncio.to_thread(gate.wait, 5.0)
            return await super().embed_image(jpeg_b64, request_id=request_id)

    def _recv_type(ws: Any, wanted: str, limit: int = 30) -> dict[str, Any]:
        for _ in range(limit):
            ev = ws.receive_json()
            if ev.get("type") == wanted:
                return ev
        raise AssertionError(f"Did not receive event type={wanted!r} within {limit} messages")

    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(
        cfg,
        in_process_renderer=True,
        data_dir=tmp_path,
        vision_embedder=_SlowBlockingEmbedder(),
    )
    f1 = _color_jpeg_b64((240, 20, 20))
    f2 = _color_jpeg_b64((20, 240, 20))
    f3 = _color_jpeg_b64((20, 20, 240))

    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ready = _recv_type(ws, "session_ready")
            assert ready["vision_detail_max_tokens"] == 260

            ws.send_json({"type": "set_config", "vision_enabled": True, "vision_mode": "smart_kv"})
            assert _recv_type(ws, "config_updated")["vision_enabled"] is True

            # Send 3 frames while frame #1 is blocked inside embed_image
            ws.send_json({"type": "webcam_frame", "jpeg_b64": f1})
            assert started.wait(timeout=2.0), "Background vision worker did not start on frame #1"
            ws.send_json({"type": "webcam_frame", "jpeg_b64": f2})
            ws.send_json({"type": "webcam_frame", "jpeg_b64": f3, "detail": True})

            # WS control plane MUST respond immediately without waiting for blocked embed_image!
            ws.send_json({"type": "set_config", "pause_classifier_during_speech": True})
            cfg_ack = _recv_type(ws, "config_updated")
            assert cfg_ack["pause_classifier_during_speech"] is True
            assert not gate.is_set()

            # Unblock embedder and verify both f1 and f3 emit cues while stale f2 was dropped
            gate.set()
            cues1 = _recv_type(ws, "vision_cues")
            cues2 = _recv_type(ws, "vision_cues")
            assert cues1["ready"] is True and cues2["ready"] is True
            assert seen_frames == [f1, f3]


@pytest.mark.asyncio
async def test_heylook_ane_embedding_adapter_wire_contract_and_batch_chunking() -> None:
    """HeylookAneEmbeddingAdapter must obey strict POST /v1/embeddings wire shape and limits.items."""
    calls: list[dict[str, Any]] = []

    class _FakeAneClient:
        async def list_model_info(self) -> list[HeylookModelInfo]:
            return [
                HeylookModelInfo(
                    id="embeddinggemma-2-ane",
                    capabilities={"embedding"},
                    engine_runtime="coreai-ane",
                    embedding_engine={
                        "compute": "ane",
                        "modalities": ["text", "image", "video", "audio"],
                        "prompts": {"Retrieval-query": "task: search result | query: "},
                        "limits": {"items": 16},
                    },
                )
            ]

        async def embed(
            self,
            *,
            model: str,
            inputs: list[dict[str, Any]],
            dimensions: int | None = None,
            request_id: str | None = None,
            timeout_seconds: float = 15.0,
        ) -> dict[str, Any]:
            assert len(inputs) <= 16, f"Exceeded limits.items=16: got {len(inputs)}"
            calls.append(
                {
                    "model": model,
                    "inputs": inputs,
                    "dimensions": dimensions,
                    "request_id": request_id,
                }
            )
            # Return rows in reverse index order to verify index-order unpacking.
            rows = []
            for idx in reversed(range(len(inputs))):
                vec = [0.0] * (dimensions or 8)
                vec[idx % len(vec)] = 1.0
                rows.append({"index": idx, "embedding": vec})
            return {"model": model, "dimensions": dimensions, "data": rows}

    adapter = HeylookAneEmbeddingAdapter(
        _FakeAneClient(), prompt_name="Retrieval-query", dimensions=128
    )
    texts = [f"probe {i}" for i in range(35)]
    mat = await adapter.embed_texts(texts)
    assert mat.shape == (35, 128)
    # 35 texts chunked at limits.items=16 -> [16, 16, 3]
    assert [len(c["inputs"]) for c in calls] == [16, 16, 3]
    assert calls[0]["inputs"][0] == {
        "content": [{"type": "text", "text": "probe 0"}],
        "prompt_name": "Retrieval-query",
    }
    # Index sorting preserved exact row alignment
    assert float(mat[0, 0]) == pytest.approx(1.0)
    assert float(mat[1, 1]) == pytest.approx(1.0)
    assert adapter.supports_video_frames is False

    # Image item omits prompt_name and uses {"content": [{"type": "image", "source": ...}]}
    img_b64 = _color_jpeg_b64((200, 100, 50))
    vec = await adapter.embed_image(f"data:image/jpeg;base64,{img_b64}", request_id="req-img-1")
    assert vec.shape == (128,)
    img_call = calls[-1]
    assert img_call["request_id"] == "req-img-1"
    assert len(img_call["inputs"]) == 1
    assert "prompt_name" not in img_call["inputs"][0]
    assert img_call["inputs"][0]["content"][0]["type"] == "image"
    assert img_call["inputs"][0]["content"][0]["source"]["data"] == img_b64


def test_local_cuda_embedding_gemma2_initializes_attributes_before_load(tmp_path) -> None:
    """LocalCudaEmbeddingGemma2 must initialize all runtime attributes in __init__."""
    emb = LocalCudaEmbeddingGemma2(tmp_path / "missing_dir", device="cpu")
    assert emb._device is None
    assert emb._dtype is None
    assert emb._processor is None
    assert emb._model is None
    assert emb._dense_layers == []
    assert emb._prompts == {}
    assert emb.available is False


@pytest.mark.asyncio
async def test_decisions_vision_first_frame_reason_and_no_double_ring_push() -> None:
    obs = DecisionsVisionObserver(_DeterministicVisionEmbedder())
    geom = VisionGeometry(patch_align_px=32, min_pixels=65536)
    frame = _color_jpeg_b64((240, 240, 20), size=(640, 480))
    d1 = await obs.inspect_turn(
        latest_jpeg_b64=frame,
        vision_enabled=True,
        mode="smart_kv",
        now=10.0,
        user_text="Hey there!",
        geometry=geom,
    )
    assert d1.reason == "first_frame"
    assert d1.media_tier == "still_ambient"
    assert len(obs._ring) == 0


