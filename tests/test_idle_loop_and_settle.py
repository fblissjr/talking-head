"""Tests for Feature #1: pre-baked 25 FPS FlashHead idle loop, mouth-settle tail, and WebRTC transitions."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from talking_head.clients.heylook import MockHeylookClient
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import RendererConfig, load_config
from talking_head.orchestrator.turn_manager import (
    TurnManager,
    clear_decoded_idle_clip_cache,
)
from talking_head.protocol import RenderedFrameEvent, RenderedIdleClipEvent
from talking_head.renderer.base import AvatarBackend
from talking_head.renderer.flashhead_backend import FlashHeadLiteBackend
from talking_head.renderer.server import create_renderer_app
from talking_head.transport.webrtc import MediaSyncBridge
from talking_head.tuner import GPUInfo, recommend_renderer_settings


def _jpeg_b64(rgb: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_fake_flashhead_backend(
    tmp_path: Path,
    *,
    idle_chunks: int = 3,
    settle_frames: int = 8,
    max_pose_bank: int = 24,
) -> tuple[FlashHeadLiteBackend, dict[str, Any]]:
    cfg = RendererConfig(
        backend="flashhead_lite",
        flashhead_idle_loop_chunks=idle_chunks,
        flashhead_settle_frames=settle_frames,
    )
    torch = pytest.importorskip("torch")
    backend = FlashHeadLiteBackend(cfg)
    backend._repo_dir = tmp_path
    backend._max_pose_bank = max_pose_bank
    backend._slice_len = 24
    backend._frame_num = 33
    backend._motion_frames_num = 9
    backend._cached_audio_duration = 2.0
    backend._bake_defer_s = 0.0

    state: dict[str, Any] = {
        "infer_calls": 0,
        "bake_motion_traces": [],
    }

    class _FakeVAE:
        def encode(self, _video_frames: torch.Tensor) -> torch.Tensor:
            return torch.ones((16, 2, 4, 4), dtype=torch.float32) * 1.0

    class _FakePipeline:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.param_dtype = torch.float32
            self.target_h = 512
            self.target_w = 512
            self.frame_num = 33
            self.vae = _FakeVAE()
            self.cond_image_dict: dict[str, Any] = {}
            self.cond_image_tensor_dict: dict[str, Any] = {}
            self.ref_img_latent_dict: dict[str, Any] = {}
            self.person_name: str | None = None
            self.ref_img_latent: torch.Tensor | None = None
            self.latent_motion_frames: torch.Tensor | None = None

        def reset_person_name(self, person_name: str | None = None) -> None:
            if person_name is not None and person_name in self.cond_image_dict:
                self.person_name = person_name
            if self.person_name and self.person_name in self.ref_img_latent_dict:
                self.ref_img_latent = self.ref_img_latent_dict[self.person_name]
                self.latent_motion_frames = self.ref_img_latent[:, :1].clone()

    pipe = _FakePipeline()
    backend._pipeline = pipe

    def fake_get_base_data(
        pipeline: Any, *, cond_image_path_or_dir: str, base_seed: int, use_face_crop: bool
    ) -> None:
        stem = Path(cond_image_path_or_dir).stem
        pipeline.cond_image_dict[stem] = Image.open(cond_image_path_or_dir).convert("RGB")
        pipeline.cond_image_tensor_dict[stem] = torch.zeros((1, 3, 1, 512, 512))
        pipeline.ref_img_latent_dict[stem] = torch.ones((16, 2, 4, 4))
        pipeline.person_name = stem
        pipeline.ref_img_latent = pipeline.ref_img_latent_dict[stem]
        pipeline.latent_motion_frames = pipeline.ref_img_latent[:, :1].clone()

    backend._fn_get_base_data = fake_get_base_data
    backend._fn_resize_and_centercrop = lambda _im, size: torch.zeros((1, 3, 1, size[0], size[1]))
    backend._fn_get_audio_embedding = lambda _p, audio, _s, _e: audio
    backend._fn_run_pipeline = lambda _p, _emb: None

    def fake_infer_sync(rolling_audio_16k: np.ndarray, emit_frames: int) -> list[str]:
        state["infer_calls"] += 1
        call_num = state["infer_calls"]
        is_silence = float(np.max(np.abs(rolling_audio_16k))) == 0.0
        if is_silence and pipe.latent_motion_frames is not None:
            state["bake_motion_traces"].append(float(pipe.latent_motion_frames.mean().item()))
            pipe.latent_motion_frames = pipe.latent_motion_frames + 1.0
        out = []
        for idx in range(emit_frames):
            val = min(255, 20 + ((call_num - 1) * 30 + idx) % 200)
            out.append(_jpeg_b64((val, 40 if is_silence else 220, 60)))
        backend._last_live_frame = Image.new("RGB", (32, 32), (240, 20, 20))
        return out

    backend._infer_chunk_sync = fake_infer_sync  # type: ignore[method-assign]
    return backend, state


def test_config_and_tuner_replace_dead_idle_flag(tmp_path: Path) -> None:
    cfg = RendererConfig()
    assert not hasattr(cfg, "flashhead_use_idle_diffusion")
    assert cfg.flashhead_idle_loop_chunks == 3
    assert cfg.flashhead_settle_frames == 8

    rec = recommend_renderer_settings(
        GPUInfo(available=True, name="RTX 4090", free_vram_mb=20000.0, total_vram_mb=24000.0)
    )
    assert "flashhead_use_idle_diffusion" not in rec

    # Old talking-head.tuned.toml containing the removed flag must still load cleanly
    primary = tmp_path / "talking-head.toml"
    primary.write_text("[renderer]\nbackend = 'mock'\n", encoding="utf-8")
    tuned = tmp_path / "talking-head.tuned.toml"
    tuned.write_text("[renderer]\nflashhead_use_idle_diffusion = false\n", encoding="utf-8")
    loaded = load_config(primary)
    assert loaded.renderer.flashhead_idle_loop_chunks == 3


@pytest.mark.asyncio
async def test_flashhead_incremental_bake_preserves_motion_state_and_evicts(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    backend, state = _make_fake_flashhead_backend(tmp_path, idle_chunks=3, max_pose_bank=2)
    pipe = backend._pipeline
    await backend.configure(portrait_b64=_jpeg_b64((100, 110, 120)), persona_id="dirk")

    # Simulate an active live conversation having evolved latent_motion_frames = 99.0
    pipe.latent_motion_frames = torch.full((16, 1, 4, 4), 99.0)
    prev_live_sentinel = Image.new("RGB", (32, 32), (11, 22, 33))
    backend._last_live_frame = prev_live_sentinel

    # Chunk 1/3 -> starts from portrait anchor (1.0), restores 99.0 + sentinel, returns None
    assert await backend.step_idle_bake() is None
    assert state["bake_motion_traces"] == [1.0]
    assert float(pipe.latent_motion_frames.mean().item()) == pytest.approx(99.0)
    assert backend._last_live_frame is prev_live_sentinel

    # Chunk 2/3 -> resumes bake chain (2.0), restores 99.0
    assert await backend.step_idle_bake() is None
    assert state["bake_motion_traces"] == [1.0, 2.0]
    assert float(pipe.latent_motion_frames.mean().item()) == pytest.approx(99.0)

    # Chunk 3/3 -> resumes bake chain (3.0), emits final 72-frame clip
    clip = await backend.step_idle_bake()
    assert clip is not None
    assert len(clip.frames_b64) == 72
    assert clip.ping_pong is True
    assert backend.get_idle_clip() is clip
    assert backend.pose_bank_stats()["idle_clips_cached"] == 1
    assert float(pipe.latent_motion_frames.mean().item()) == pytest.approx(99.0)

    # Subsequent step_idle_bake on already cached portrait is a no-op
    assert await backend.step_idle_bake() is None

    # Idle frames pull from cached ping-pong clip without hitting GPU
    calls_before = state["infer_calls"]
    f0 = await backend.render_idle_frame(0)
    f_rev = await backend.render_idle_frame(30)
    assert state["infer_calls"] == calls_before
    assert f0.jpeg_b64 == clip.frames_b64[0]
    assert f_rev.jpeg_b64 in clip.frames_b64

    # abort() marks _pending_motion_reset non-blockingly so live turns reset to portrait ref (1.0)
    await backend.abort("t-abort")
    assert backend._pending_motion_reset is True

    # Switch to 2 more portraits -> LRU capacity 2 evicts dirk's idle clip too
    dirk_key = backend._active_pose_key
    assert dirk_key is not None
    await backend.configure(portrait_b64=_jpeg_b64((10, 200, 10)), persona_id="bob")
    assert backend.get_idle_clip() is None
    # Unbaked render_idle_frame uses _portrait, NOT a leftover _last_live_frame
    unbaked_idle = await backend.render_idle_frame(1)
    assert unbaked_idle.is_idle is True
    await backend.configure(portrait_b64=_jpeg_b64((10, 10, 200)), persona_id="carol")
    assert dirk_key not in backend._idle_clip_bank
    await backend.aclose()


@pytest.mark.asyncio
async def test_flashhead_settle_tail_zero_cost_and_full_chunk_fallback(tmp_path: Path) -> None:
    backend, state = _make_fake_flashhead_backend(tmp_path, idle_chunks=0, settle_frames=6)
    await backend.configure(portrait_b64=_jpeg_b64((120, 120, 120)), persona_id="dirk")

    # 1. Partial flush: 10 frames of 24 kHz audio (0.4 s = 19200 bytes) + is_final=True
    #    1 single infer call diffuses 10 spoken + 6 settle frames (0 extra GPU calls!)
    pcm_10f = (np.ones(9600, dtype="<i2") * 3000).tobytes()
    ev_partial = [
        fr
        async for fr in backend.render_audio_chunk(
            turn_id="t-part",
            chunk_index=0,
            pcm16=pcm_10f,
            sample_rate=24000,
            is_final=True,
        )
    ]
    assert state["infer_calls"] == 1
    assert len(ev_partial) == 16
    spoken = [e for e in ev_partial if not e.is_settle]
    settle = [e for e in ev_partial if e.is_settle]
    assert len(spoken) == 10
    assert len(settle) == 6
    assert all(e.pcm16_b64 != "" for e in spoken)
    assert all(e.pcm16_b64 == "" and e.is_idle is False for e in settle)
    assert spoken[-1].is_turn_final is False
    assert settle[-1].is_turn_final is True

    # 2. Exact full chunk (24 frames = 0.96 s = 23040 samples @ 24 kHz) + is_final=True
    #    Emits a dedicated 6-frame silent settle chunk after the 24 spoken frames
    state["infer_calls"] = 0
    pcm_24f = (np.ones(23040, dtype="<i2") * 3000).tobytes()
    ev_full = [
        fr
        async for fr in backend.render_audio_chunk(
            turn_id="t-full",
            chunk_index=0,
            pcm16=pcm_24f,
            sample_rate=24000,
            is_final=True,
        )
    ]
    assert state["infer_calls"] == 2
    assert len(ev_full) == 30
    assert all(not e.is_settle for e in ev_full[:24])
    assert ev_full[23].is_turn_final is False
    assert all(e.is_settle and e.pcm16_b64 == "" for e in ev_full[24:])
    assert ev_full[-1].is_turn_final is True
    await backend.aclose()


def test_settle_frames_never_extend_audible_clocks_and_bridge_crossfades() -> None:
    bridge = MediaSyncBridge(target_fps=25, default_size=(32, 32))
    idle_rgb_a = _jpeg_b64((10, 20, 30))
    idle_rgb_b = _jpeg_b64((20, 40, 60))
    clip = RenderedIdleClipEvent(
        pose_key="dirk-1",
        fps=25.0,
        ping_pong=True,
        frames_b64=[idle_rgb_a, idle_rgb_b],
    )
    bridge.set_idle_clip(clip)
    assert bridge.has_idle_clip is True

    # Idle ping-pong advances frames
    i0 = bridge.pop_video_rgb()
    i1 = bridge.pop_video_rgb()
    assert int(i0[8, 8, 2]) < int(i1[8, 8, 2])

    # Spoken frame (bright red) + 2 settle frames (bright green)
    pcm40 = base64.b64encode((np.ones(960, dtype="<i2") * 2500).tobytes()).decode("ascii")
    spoken_ev = RenderedFrameEvent(
        turn_id="t1",
        chunk_index=0,
        frame_index=0,
        pts_ms=0.0,
        duration_ms=40.0,
        jpeg_b64=_jpeg_b64((220, 20, 20)),
        pcm16_b64=pcm40,
        sample_rate=24000,
        render_ms=5.0,
        fps=25.0,
        is_idle=False,
        is_settle=False,
    )
    settle_ev1 = RenderedFrameEvent(
        turn_id="t1",
        chunk_index=0,
        frame_index=1,
        pts_ms=40.0,
        duration_ms=40.0,
        jpeg_b64=_jpeg_b64((20, 220, 20)),
        pcm16_b64="",
        sample_rate=24000,
        render_ms=5.0,
        fps=25.0,
        is_idle=False,
        is_settle=True,
    )
    settle_ev2 = settle_ev1.model_copy(update={"frame_index": 2, "is_turn_final": True})

    bridge.push_frame(spoken_ev)
    # Stateful PyAV resampler holds ~16-sample FIR lookahead until final flush, so packet 1 emits now
    # and the remaining ~20 ms real speech remainder flushes once on the first settle frame.
    assert bridge.queued_audio_packets in (1, 2)
    bridge.push_frame(settle_ev1)
    assert bridge.queued_audio_packets == 2
    bridge.push_frame(settle_ev2)
    # Total audio packets never exceed the 40 ms of actual spoken audio (no silence added!)
    assert bridge.queued_audio_packets == 2
    bridge.push_frame(settle_ev2.model_copy(update={"frame_index": 3}))
    assert bridge.queued_audio_packets == 2

    # First spoken pop cross-fades from last idle frame rather than popping instantly
    v_speech_0 = bridge.pop_video_rgb()
    assert 30 < int(v_speech_0[8, 8, 0]) < 210

    # Drain the 40 ms audio queue
    while bridge.queued_audio_packets > 0:
        _, speaking = bridge.pop_audio_20ms()
        assert speaking is True
    assert bridge.is_playing(grace_ms=0) is False

    # Audio is quiet -> settle frames drain cleanly at 25 FPS while is_playing is False
    v_settle_0 = bridge.pop_video_rgb()
    v_settle_1 = bridge.pop_video_rgb()
    v_settle_2 = bridge.pop_video_rgb()
    assert int(v_settle_0[8, 8, 1]) >= 120
    assert int(v_settle_1[8, 8, 1]) > int(v_settle_0[8, 8, 1])
    assert int(v_settle_2[8, 8, 1]) > 180

    # Next pop transitions into idle with smooth cross-fade back toward idle_rgb_a
    v_fade = bridge.pop_video_rgb()
    assert 15 < int(v_fade[8, 8, 1]) < int(v_settle_2[8, 8, 1])

    # TurnManager also ignores settle frames when updating _ws_playback_end_s & first_frame_ms
    async def _check_tm() -> None:
        mgr = TurnManager(
            llm=MockHeylookClient(),
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=InProcessRendererClient(
                type("B", (AvatarBackend,), {
                    "name": "mock",
                    "warmup": lambda self: asyncio.sleep(0),
                    "configure": lambda self, **kw: asyncio.sleep(0),
                    "render_idle_frame": lambda self, i: asyncio.sleep(0),
                    "render_audio_chunk": lambda self, **kw: asyncio.sleep(0),
                })()
            ),
            emit=lambda _ev: asyncio.sleep(0),
        )
        mgr._ws_playback_end_s = 0.0
        await mgr.on_renderer_frame(settle_ev1)
        assert mgr._ws_playback_end_s == 0.0
        assert mgr.is_audio_playing(grace_ms=0) is False

    asyncio.run(_check_tm())

    # Passing an empty idle clip clears cached clip frames cleanly
    bridge.set_idle_clip(RenderedIdleClipEvent(pose_key="", frames_b64=[]))
    assert bridge.has_idle_clip is False


def test_renderer_ws_pushes_idle_clip_once_and_keeps_idle_at_4fps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BakingMockBackend(AvatarBackend):
        name = "baking_mock"

        def __init__(self) -> None:
            self.bake_steps = 0
            self.clip: RenderedIdleClipEvent | None = None

        async def warmup(self) -> None:
            return None

        async def configure(self, **kwargs: Any) -> None:
            self.clip = None
            self.bake_steps = 0

        async def render_idle_frame(self, frame_index: int) -> RenderedFrameEvent:
            return RenderedFrameEvent(
                turn_id="idle",
                chunk_index=0,
                frame_index=frame_index,
                jpeg_b64=_jpeg_b64((15, 25, 35)),
                render_ms=0.5,
                fps=25.0,
                is_idle=True,
                is_chunk_final=True,
            )

        async def render_audio_chunk(self, **_kwargs: Any):
            if False:
                yield  # pragma: no cover

        def get_idle_clip(self) -> RenderedIdleClipEvent | None:
            return self.clip

        async def step_idle_bake(self) -> RenderedIdleClipEvent | None:
            if self.clip is not None:
                return None
            self.bake_steps += 1
            if self.bake_steps >= 2:
                self.clip = RenderedIdleClipEvent(
                    pose_key="baked-1",
                    fps=25.0,
                    ping_pong=True,
                    frames_b64=[_jpeg_b64((10, 10, 10)), _jpeg_b64((20, 20, 20))],
                    backend=self.name,
                )
                return self.clip
            return None

    fake_backend = _BakingMockBackend()
    monkeypatch.setattr(
        "talking_head.renderer.server.create_renderer_backend", lambda _cfg: fake_backend
    )
    app = create_renderer_app(RendererConfig(backend="mock"))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws:
            seen_idle_clips: list[dict[str, Any]] = []
            seen_frames: list[dict[str, Any]] = []
            for _ in range(5):
                ev = ws.receive_json()
                if ev.get("type") == "idle_clip":
                    seen_idle_clips.append(ev)
                    break
                if ev.get("type") == "frame":
                    seen_frames.append(ev)
            assert len(seen_frames) >= 1
            assert len(seen_idle_clips) == 1
            assert seen_idle_clips[0]["pose_key"] == "baked-1"
            assert len(seen_idle_clips[0]["frames_b64"]) == 2


def test_config_idle_chunk_and_settle_bounds_and_size_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValidationError):
        RendererConfig(flashhead_idle_loop_chunks=9)
    with pytest.raises(ValidationError):
        RendererConfig(flashhead_settle_frames=25)

    backend, state = _make_fake_flashhead_backend(tmp_path, idle_chunks=5)

    async def _run() -> None:
        await backend.configure(portrait_b64=_jpeg_b64((50, 60, 70)), persona_id="dirk")
        one_b64 = len(_jpeg_b64((20, 40, 60)))
        monkeypatch.setattr(
            "talking_head.renderer.flashhead_backend._MAX_IDLE_CLIP_B64_BYTES",
            one_b64 * 10,
        )
        # First chunk yields 24 frames, exceeding 10*one_b64 -> trimmed & finalized at <=10 frames!
        clip = await backend.step_idle_bake()
        assert clip is not None
        assert 1 <= len(clip.frames_b64) <= 10
        assert state["infer_calls"] == 1
        await backend.aclose()

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_abort_is_non_blocking_and_bake_defers_for_speech(tmp_path: Path) -> None:
    backend, state = _make_fake_flashhead_backend(tmp_path, idle_chunks=2)
    await backend.configure(portrait_b64=_jpeg_b64((80, 90, 100)), persona_id="dirk")
    backend._bake_defer_s = 0.35

    # Newly configured portrait defers baking for _bake_defer_s so first turn starts immediately
    await backend.configure(portrait_b64=_jpeg_b64((110, 120, 130)), persona_id="bob")
    assert await backend.step_idle_bake() is None
    assert state["infer_calls"] == 0

    # Even once defer expires, holding _gpu_lock or waiting speech causes bake to yield immediately
    backend._bake_defer_until = 0.0
    backend._speech_waiting = 1
    assert await backend.step_idle_bake() is None
    backend._speech_waiting = 0

    hold_evt = threading.Event()
    ready_evt = threading.Event()

    def _hold_lock() -> None:
        with backend._gpu_lock:
            ready_evt.set()
            hold_evt.wait(timeout=2.0)

    t = threading.Thread(target=_hold_lock, daemon=True)
    t.start()
    ready_evt.wait(timeout=1.0)
    try:
        # step_idle_bake() does non-blocking lock acquire -> returns None immediately
        t0 = time.perf_counter()
        assert await backend.step_idle_bake() is None
        # abort() NEVER blocks on _gpu_lock!
        await asyncio.wait_for(backend.abort("t-busy"), timeout=0.15)
        assert (time.perf_counter() - t0) < 0.25
        assert backend._pending_motion_reset is True
    finally:
        hold_evt.set()
        t.join(timeout=1.0)

    # Next audio turn honors _pending_motion_reset and clears it
    backend._pipeline.latent_motion_frames = backend._pipeline.ref_img_latent[:, :1] + 5.0
    pcm_4f = (np.ones(3840, dtype="<i2") * 2000).tobytes()
    _ = [
        fr
        async for fr in backend.render_audio_chunk(
            turn_id="t-after-abort", chunk_index=0, pcm16=pcm_4f, sample_rate=24000, is_final=True
        )
    ]
    assert backend._pending_motion_reset is False
    await backend.aclose()


@pytest.mark.asyncio
async def test_full_settle_tail_tops_up_partial_overflow(tmp_path: Path) -> None:
    backend, state = _make_fake_flashhead_backend(tmp_path, idle_chunks=0, settle_frames=8)
    await backend.configure(portrait_b64=_jpeg_b64((120, 120, 120)), persona_id="dirk")

    # 22 frames @ 24 kHz = 21120 samples -> leaves 2 free settle slots in chunk + needs 6 more
    pcm_22f = (np.ones(21120, dtype="<i2") * 2500).tobytes()
    events = [
        fr
        async for fr in backend.render_audio_chunk(
            turn_id="t-22f", chunk_index=0, pcm16=pcm_22f, sample_rate=24000, is_final=True
        )
    ]
    spoken = [e for e in events if not e.is_settle]
    settle = [e for e in events if e.is_settle]
    assert state["infer_calls"] == 2
    assert len(spoken) == 22
    assert len(settle) == 8
    assert all(not e.is_turn_final for e in spoken)
    assert all(not e.is_turn_final for e in settle[:-1])
    assert settle[-1].is_turn_final is True
    await backend.aclose()


def test_server_idle_loop_survives_bake_error_and_syncs_all_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _MultiSessionBackend(AvatarBackend):
        name = "multi_mock"

        def __init__(self) -> None:
            self.bake_calls = 0
            self.clip: RenderedIdleClipEvent | None = None
            self.idle_renders = 0

        async def warmup(self) -> None:
            return None

        async def configure(self, **kwargs: Any) -> None:
            return None

        async def render_idle_frame(self, frame_index: int) -> RenderedFrameEvent:
            self.idle_renders += 1
            return RenderedFrameEvent(
                turn_id="idle",
                chunk_index=0,
                frame_index=frame_index,
                jpeg_b64=_jpeg_b64((20, 30, 40)),
                render_ms=0.5,
                fps=25.0,
                is_idle=True,
                is_chunk_final=True,
            )

        async def render_audio_chunk(self, **_kwargs: Any):
            if False:
                yield  # pragma: no cover

        def get_idle_clip(self) -> RenderedIdleClipEvent | None:
            return self.clip

        async def step_idle_bake(self) -> RenderedIdleClipEvent | None:
            if self.clip is not None:
                return None
            self.bake_calls += 1
            if self.bake_calls == 1:
                raise RuntimeError("transient GPU error on first tick")
            if self.bake_calls == 2:
                self.clip = RenderedIdleClipEvent(
                    pose_key="shared-clip",
                    fps=25.0,
                    ping_pong=True,
                    frames_b64=[_jpeg_b64((11, 22, 33))],
                    backend=self.name,
                )
                return self.clip
            return None

    fake = _MultiSessionBackend()
    monkeypatch.setattr("talking_head.renderer.server.create_renderer_backend", lambda _c: fake)
    app = create_renderer_app(RendererConfig(backend="mock"))
    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws1, client.websocket_connect("/ws/render") as ws2:
            clips1: list[dict[str, Any]] = []
            clips2: list[dict[str, Any]] = []
            frames_after_err = 0
            for _ in range(10):
                ev1 = ws1.receive_json()
                ev2 = ws2.receive_json()
                if ev1.get("type") == "idle_clip":
                    clips1.append(ev1)
                elif ev1.get("type") == "frame":
                    frames_after_err += 1
                if ev2.get("type") == "idle_clip":
                    clips2.append(ev2)
                if clips1 and clips2 and frames_after_err >= 2:
                    break
            assert len(clips1) == 1 and clips1[0]["pose_key"] == "shared-clip"
            assert len(clips2) == 1 and clips2[0]["pose_key"] == "shared-clip"
            assert frames_after_err >= 2


def test_webrtc_settle_flushes_full_audio_tail_and_turn_manager_decodes_off_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify FIR resampler tail (remainder + delay) flushes completely on first settle frame
    bridge = MediaSyncBridge(target_fps=25, default_size=(32, 32))
    pcm40 = base64.b64encode((np.ones(960, dtype="<i2") * 3000).tobytes()).decode("ascii")
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t-fir",
            chunk_index=0,
            frame_index=0,
            pts_ms=0.0,
            duration_ms=40.0,
            jpeg_b64=_jpeg_b64((180, 20, 20)),
            pcm16_b64=pcm40,
            sample_rate=24000,
            render_ms=5.0,
            fps=25.0,
        )
    )
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t-fir",
            chunk_index=0,
            frame_index=1,
            pts_ms=40.0,
            duration_ms=40.0,
            jpeg_b64=_jpeg_b64((20, 180, 20)),
            pcm16_b64="",
            sample_rate=24000,
            render_ms=5.0,
            fps=25.0,
            is_settle=True,
            is_turn_final=False,
        )
    )
    assert bridge._audio_resampler is None
    assert bridge.queued_audio_packets == 2
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t-fir",
            chunk_index=0,
            frame_index=2,
            pts_ms=80.0,
            duration_ms=40.0,
            jpeg_b64=_jpeg_b64((20, 180, 20)),
            pcm16_b64="",
            sample_rate=24000,
            render_ms=5.0,
            fps=25.0,
            is_settle=True,
            is_turn_final=True,
        )
    )
    assert bridge.queued_audio_packets == 2

    # Verify TurnManager decodes off-loop and guards against stale decode races
    async def _run_off_loop() -> None:
        clear_decoded_idle_clip_cache()
        decode_calls = 0
        orig_decode = MediaSyncBridge.decode_idle_clip_frames

        def _spy_decode(clip: RenderedIdleClipEvent):
            nonlocal decode_calls
            decode_calls += 1
            time.sleep(0.05)
            return orig_decode(clip)

        monkeypatch.setattr(MediaSyncBridge, "decode_idle_clip_frames", classmethod(lambda _c, clip: _spy_decode(clip)))
        mgr = TurnManager(
            llm=MockHeylookClient(),
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=InProcessRendererClient(
                type("B", (AvatarBackend,), {
                    "name": "mock",
                    "warmup": lambda self: asyncio.sleep(0),
                    "configure": lambda self, **kw: asyncio.sleep(0),
                    "render_idle_frame": lambda self, i: asyncio.sleep(0),
                    "render_audio_chunk": lambda self, **kw: asyncio.sleep(0),
                })()
            ),
            emit=lambda _ev: asyncio.sleep(0),
        )
        b2 = MediaSyncBridge(target_fps=25, default_size=(32, 32))
        mgr.set_media_bridge(b2)

        clip_a = RenderedIdleClipEvent(pose_key="a", frames_b64=[_jpeg_b64((10, 20, 30))])
        # Start decoding clip_a, then immediately clear while decode is in flight -> stale result dropped
        task_a = asyncio.create_task(mgr.on_renderer_idle_clip(clip_a))
        await asyncio.sleep(0.01)
        await mgr.on_renderer_idle_clip(RenderedIdleClipEvent(pose_key="", frames_b64=[]))
        await task_a
        assert decode_calls == 1
        assert b2.has_idle_clip is False

        # Normal clip installs decoded frames from shared cache; re-attaching a bridge reuses cached decode
        await mgr.on_renderer_idle_clip(clip_a)
        assert decode_calls == 1
        assert b2.has_idle_clip is True
        b3 = MediaSyncBridge(target_fps=25, default_size=(32, 32))
        mgr.set_media_bridge(b3)
        assert decode_calls == 1
        assert b3.has_idle_clip is True
        clear_decoded_idle_clip_cache()

    asyncio.run(_run_off_loop())
