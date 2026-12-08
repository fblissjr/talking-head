"""Regression tests for multi-session renderer isolation, idle reliability, and Studio sync."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.clients.heylook import MockHeylookClient
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, OrchestratorConfig, RendererConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import (
    TurnManager,
    clear_decoded_idle_clip_cache,
)
from talking_head.protocol import RenderedFrameEvent, RenderedIdleClipEvent
from talking_head.renderer.base import AvatarBackend
from talking_head.renderer.flashhead_backend import FlashHeadLiteBackend
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.renderer.server import create_renderer_app
from talking_head.transport.webrtc import MediaSyncBridge


def _jpeg_b64(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _jpeg_data_url(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> str:
    return f"data:image/jpeg;base64,{_jpeg_b64(rgb, size=size)}"


def _decode_b64_mean_rgb(jpeg_b64: str) -> tuple[float, float, float]:
    raw = base64.b64decode(jpeg_b64)
    arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)
    mean = arr.mean(axis=(0, 1))
    return float(mean[0]), float(mean[1]), float(mean[2])


def _make_color_aware_flashhead(
    tmp_path: Path,
    *,
    idle_chunks: int = 1,
    settle_frames: int = 0,
    max_pose_bank: int = 2,
    infer_error_fn: Any = None,
) -> tuple[FlashHeadLiteBackend, dict[str, Any]]:
    torch = pytest.importorskip("torch")
    cfg = RendererConfig(
        backend="flashhead_lite",
        flashhead_idle_loop_chunks=idle_chunks,
        flashhead_settle_frames=settle_frames,
    )
    backend = FlashHeadLiteBackend(cfg)
    backend._repo_dir = tmp_path
    backend._max_pose_bank = max_pose_bank
    backend._slice_len = 8
    backend._frame_num = 17
    backend._motion_frames_num = 9
    backend._cached_audio_duration = 1.0
    backend._bake_defer_s = 0.0

    state: dict[str, Any] = {"infer_calls": 0}

    class _FakeVAE:
        def encode(self, _video_frames: torch.Tensor) -> torch.Tensor:
            return torch.ones((16, 2, 4, 4), dtype=torch.float32)

    class _FakePipeline:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.param_dtype = torch.float32
            self.target_h = 512
            self.target_w = 512
            self.frame_num = 17
            self.vae = _FakeVAE()
            self.cond_image_dict: dict[str, Image.Image] = {}
            self.cond_image_tensor_dict: dict[str, Any] = {}
            self.ref_img_latent_dict: dict[str, torch.Tensor] = {}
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
        if infer_error_fn is not None:
            infer_error_fn(state["infer_calls"], rolling_audio_16k, pipe.person_name)
        cond_img = pipe.cond_image_dict.get(pipe.person_name or "")
        if cond_img is not None:
            px = cond_img.getpixel((cond_img.width // 2, cond_img.height // 2))
            color = (int(px[0]), int(px[1]), int(px[2]))
        else:
            color = (100, 100, 100)
        return [_jpeg_b64(color) for _ in range(emit_frames)]

    backend._infer_chunk_sync = fake_infer_sync  # type: ignore[method-assign]
    return backend, state


def _recv_until(ws: Any, predicate: Any, *, max_msgs: int = 20) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    for _ in range(max_msgs):
        ev = ws.receive_json()
        seen.append(ev)
        if predicate(ev):
            return ev, seen
    raise AssertionError(f"Did not receive matching event within {max_msgs} messages: {seen}")


def test_multisession_flashhead_ws_isolation_and_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _ = _make_color_aware_flashhead(tmp_path, idle_chunks=1, settle_frames=0, max_pose_bank=2)
    monkeypatch.setattr(backend, "warmup", lambda: asyncio.sleep(0))
    monkeypatch.setattr("talking_head.renderer.server.create_renderer_backend", lambda _c: backend)
    app = create_renderer_app(RendererConfig(backend="flashhead_lite"))

    red_b64 = _jpeg_b64((230, 20, 20))
    blue_b64 = _jpeg_b64((20, 20, 230))
    green_b64 = _jpeg_b64((20, 230, 20))

    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws1, client.websocket_connect("/ws/render") as ws2:
            ws1.send_json({"type": "configure", "persona_id": "char_a", "portrait_b64": red_b64})
            clip_a, _ = _recv_until(ws1, lambda e: e.get("type") == "idle_clip" and e.get("pose_key"))
            key_a = clip_a["pose_key"]

            ws2.send_json({"type": "configure", "persona_id": "char_b", "portrait_b64": blue_b64})
            clip_b, _ = _recv_until(
                ws2,
                lambda e: (
                    e.get("type") == "idle_clip"
                    and e.get("pose_key")
                    and e.get("pose_key") != key_a
                ),
            )
            key_b = clip_b["pose_key"]
            assert key_a != key_b

            # After ws2 configured blue, ws1's idle ticks stay strictly red (and show_inpaint_box does not reset)
            ws1.send_json({"type": "configure", "show_inpaint_box": True})
            idle_a, _ = _recv_until(ws1, lambda e: e.get("type") == "frame" and e.get("is_idle"))
            r_a, _, b_a = _decode_b64_mean_rgb(idle_a["jpeg_b64"])
            assert r_a > 170 and b_a < 60

            idle_b, _ = _recv_until(ws2, lambda e: e.get("type") == "frame" and e.get("is_idle"))
            r_b, _, b_b = _decode_b64_mean_rgb(idle_b["jpeg_b64"])
            assert b_b > 170 and r_b < 60

            # Interleaved speech turns render each connection's own character color
            pcm8f = base64.b64encode((np.ones(7680, dtype="<i2") * 2500).tobytes()).decode("ascii")
            ws1.send_json(
                {
                    "type": "audio_chunk",
                    "turn_id": "turn-red",
                    "chunk_index": 0,
                    "sample_rate": 24000,
                    "pcm16_b64": pcm8f,
                    "is_final": True,
                }
            )
            ws2.send_json(
                {
                    "type": "audio_chunk",
                    "turn_id": "turn-blue",
                    "chunk_index": 0,
                    "sample_rate": 24000,
                    "pcm16_b64": pcm8f,
                    "is_final": True,
                }
            )
            spoken_a, _ = _recv_until(ws1, lambda e: e.get("turn_id") == "turn-red")
            sr_a, _, sb_a = _decode_b64_mean_rgb(spoken_a["jpeg_b64"])
            assert sr_a > 170 and sb_a < 60

            spoken_b, _ = _recv_until(ws2, lambda e: e.get("turn_id") == "turn-blue")
            sr_b, _, sb_b = _decode_b64_mean_rgb(spoken_b["jpeg_b64"])
            assert sb_b > 170 and sr_b < 60

            # Aborting ws1 sets pending reset ONLY for key_a, not key_b
            ws1.send_json({"type": "abort", "turn_id": "turn-red"})
            _ = _recv_until(ws1, lambda e: e.get("type") == "frame")
            assert key_a in backend._pose_pending_reset
            assert key_b not in backend._pose_pending_reset

            # Third session on a third portrait must NOT evict pinned key_a or key_b despite max_pose_bank=2
            with client.websocket_connect("/ws/render") as ws3:
                ws3.send_json({"type": "configure", "persona_id": "char_c", "portrait_b64": green_b64})
                clip_c, _ = _recv_until(ws3, lambda e: e.get("type") == "idle_clip" and e.get("pose_key"))
                key_c = clip_c["pose_key"]
                assert key_a in backend._idle_clip_bank
                assert key_b in backend._idle_clip_bank
                assert key_c in backend._idle_clip_bank

        # Once ws1..ws3 disconnect cleanly, pose pins are released (Wait briefly for WS finally cleanup)
        time.sleep(0.05)
        assert not backend._pinned_pose_counts


def test_multisession_mock_backend_ws_isolation() -> None:
    app = create_renderer_app(RendererConfig(backend="mock"))
    red_b64 = _jpeg_b64((235, 25, 25), size=(128, 128))

    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws1, client.websocket_connect("/ws/render") as ws2:
            ws1.send_json({"type": "configure", "persona_id": "dirk", "portrait_b64": red_b64})
            _ = _recv_until(
                ws1,
                lambda e: e.get("type") == "frame" and _decode_b64_mean_rgb(e["jpeg_b64"])[0] > 180,
            )

            # ws2 configures procedural "teacher" (greenish palette, no portrait)
            ws2.send_json({"type": "configure", "persona_id": "teacher"})
            idle_2, _ = _recv_until(
                ws2,
                lambda e: e.get("type") == "frame" and _decode_b64_mean_rgb(e["jpeg_b64"])[0] < 160,
            )
            r2, _, _ = _decode_b64_mean_rgb(idle_2["jpeg_b64"])
            assert r2 < 160

            # ws1 still receives its red uploaded portrait frames even after ws2 configured teacher
            idle_1, _ = _recv_until(ws1, lambda e: e.get("type") == "frame" and e.get("is_idle"))
            r1, _, _ = _decode_b64_mean_rgb(idle_1["jpeg_b64"])
            assert r1 > 180


@pytest.mark.asyncio
async def test_flashhead_idle_bake_retry_backoff_and_configure_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_now = [100.0]
    monkeypatch.setattr("talking_head.renderer.flashhead_backend.time.monotonic", lambda: fake_now[0])

    def _fail_first_three(call_idx: int, _audio: np.ndarray, _person: str | None) -> None:
        if call_idx <= 3:
            raise RuntimeError(f"transient GPU glitch #{call_idx}")

    backend, state = _make_color_aware_flashhead(
        tmp_path, idle_chunks=1, settle_frames=0, infer_error_fn=_fail_first_three
    )
    key = await backend.configure(portrait_b64=_jpeg_b64((200, 50, 50)), persona_id="dirk")
    assert key is not None

    # Attempt 1 fails -> backoff 5s
    assert await backend.step_idle_bake(pose_key=key) is None
    assert state["infer_calls"] == 1

    # Inside backoff window -> skipped without calling GPU
    fake_now[0] = 102.0
    assert await backend.step_idle_bake(pose_key=key) is None
    assert state["infer_calls"] == 1

    # Cooldown elapsed -> Attempt 2 fails -> backoff 20s
    fake_now[0] = 106.0
    assert await backend.step_idle_bake(pose_key=key) is None
    assert state["infer_calls"] == 2

    # Attempt 3 fails -> reaches _IDLE_BAKE_MAX_RETRIES (3) -> blocked
    fake_now[0] = 127.0
    assert await backend.step_idle_bake(pose_key=key) is None
    assert state["infer_calls"] == 3

    fake_now[0] = 500.0
    assert await backend.step_idle_bake(pose_key=key) is None
    assert state["infer_calls"] == 3

    # Explicit configure (even a pose-bank HIT) clears failure budget and allows baking to recover
    await backend.configure(persona_id="dirk")
    fake_now[0] = 501.0
    clip = await backend.step_idle_bake(pose_key=key)
    assert clip is not None
    assert state["infer_calls"] == 4
    await backend.aclose()


@pytest.mark.asyncio
async def test_shared_lazy_idle_clip_cache_and_nonblocking_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_decoded_idle_clip_cache()
    decode_calls = 0
    orig_decode = MediaSyncBridge.decode_idle_clip_frames

    def _spy_decode(clip: RenderedIdleClipEvent) -> list[np.ndarray]:
        nonlocal decode_calls
        decode_calls += 1
        time.sleep(0.03)
        return orig_decode(clip)

    monkeypatch.setattr(
        MediaSyncBridge,
        "decode_idle_clip_frames",
        classmethod(lambda _cls, clip: _spy_decode(clip)),
    )

    def _make_mgr() -> TurnManager:
        dummy_backend = type(
            "B",
            (AvatarBackend,),
            {
                "name": "mock",
                "warmup": lambda self: asyncio.sleep(0),
                "configure": lambda self, **kw: asyncio.sleep(0),
                "render_idle_frame": lambda self, i, **kw: asyncio.sleep(0),
                "render_audio_chunk": lambda self, **kw: asyncio.sleep(0),
            },
        )()
        return TurnManager(
            llm=MockHeylookClient(),
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=InProcessRendererClient(dummy_backend),
            emit=lambda _ev: asyncio.sleep(0),
        )

    clip_a = RenderedIdleClipEvent(pose_key="shared-a", frames_b64=[_jpeg_b64((40, 80, 120))])
    clip_b = RenderedIdleClipEvent(pose_key="shared-b", frames_b64=[_jpeg_b64((120, 80, 40))])

    # 1. WS-only manager never decodes pre-baked WebRTC clips
    mgr_ws = _make_mgr()
    await mgr_ws.on_renderer_idle_clip(clip_a)
    assert decode_calls == 0

    # 2. Two WebRTC managers receive the same clip concurrently -> single coalesced decode
    mgr2 = _make_mgr()
    b2 = MediaSyncBridge(target_fps=25, default_size=(32, 32))
    mgr2.set_media_bridge(b2)

    mgr3 = _make_mgr()
    b3 = MediaSyncBridge(target_fps=25, default_size=(32, 32))
    mgr3.set_media_bridge(b3)

    await asyncio.gather(
        mgr2.on_renderer_idle_clip(clip_a),
        mgr3.on_renderer_idle_clip(clip_a),
    )
    assert decode_calls == 1
    assert b2.has_idle_clip is True
    assert b3.has_idle_clip is True

    # 3. Attaching a WebRTC bridge to mgr_ws hits the shared cache immediately (still 1 decode)
    b_ws = MediaSyncBridge(target_fps=25, default_size=(32, 32))
    mgr_ws.set_media_bridge(b_ws)
    assert decode_calls == 1
    assert b_ws.has_idle_clip is True

    # 4. Attaching a bridge onto a fresh uncached clip never decodes synchronously on the event loop
    mgr4 = _make_mgr()
    await mgr4.on_renderer_idle_clip(clip_b)
    assert decode_calls == 1
    b4 = MediaSyncBridge(target_fps=25, default_size=(32, 32))
    mgr4.set_media_bridge(b4)
    # Synchronous return before yielding -> decode runs off-loop via task, NOT inline in set_media_bridge
    assert b4.has_idle_clip is False
    if mgr4._idle_clip_decode_task is not None:
        await mgr4._idle_clip_decode_task
    assert decode_calls == 2
    assert b4.has_idle_clip is True
    clear_decoded_idle_clip_cache()


def test_server_idle_error_log_throttled_with_traceback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class _FlakyIdleBackend(AvatarBackend):
        name = "flaky_mock"

        def __init__(self) -> None:
            self.calls = 0

        async def warmup(self) -> None:
            return None

        async def configure(self, **kwargs: Any) -> str | None:
            return None

        async def render_idle_frame(self, frame_index: int) -> RenderedFrameEvent:
            if frame_index > 0:
                self.calls += 1
                if self.calls <= 3 or self.calls == 5:
                    raise RuntimeError("boom idle frame")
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

    fake = _FlakyIdleBackend()
    monkeypatch.setattr("talking_head.renderer.server.create_renderer_backend", lambda _c: fake)
    app = create_renderer_app(RendererConfig(backend="mock"))

    caplog.set_level(logging.WARNING, logger="talking_head.renderer.server")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws:
            # Initial frame (frame_index=0), then wait for recovery frame (calls==4) and next error (calls==5)
            initial = ws.receive_json()
            assert initial["type"] == "frame"
            deadline = time.monotonic() + 4.0
            while fake.calls < 6 and time.monotonic() < deadline:
                time.sleep(0.05)

    idle_warnings = [
        r for r in caplog.records if "Renderer idle tick failed" in r.getMessage()
    ]
    # Calls 1..3 collapsed to 1 warning, call 4 reset error state, call 5 logged a fresh warning
    assert len(idle_warnings) == 2
    assert all(r.exc_info is not None for r in idle_warnings)


def test_character_studio_edits_refresh_active_calls_without_crosstalk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
    ).with_mock_mode()

    configure_calls: list[dict[str, Any]] = []
    orig_configure = MockAvatarBackend.configure

    async def _spy_configure(
        self: MockAvatarBackend,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> str | None:
        configure_calls.append(
            {
                "persona_id": persona_id,
                "has_portrait": portrait_b64 is not None,
                "show_inpaint_box": show_inpaint_box,
            }
        )
        return await orig_configure(
            self,
            portrait_b64=portrait_b64,
            persona_id=persona_id,
            show_inpaint_box=show_inpaint_box,
        )

    monkeypatch.setattr(MockAvatarBackend, "configure", _spy_configure)

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        char_a = client.post(
            "/api/characters",
            json={
                "name": "Alpha",
                "system_prompt": "Prompt A v1",
                "tts_instruct": "Calm",
                "portrait_b64": _jpeg_data_url((220, 20, 20)),
            },
        ).json()
        char_b = client.post(
            "/api/characters",
            json={
                "name": "Beta",
                "system_prompt": "Prompt B v1",
                "tts_instruct": "Bright",
                "portrait_b64": _jpeg_data_url((20, 20, 220)),
            },
        ).json()
        v1_id = char_a["active_version_id"]

        with client.websocket_connect("/ws/session") as ws1, client.websocket_connect("/ws/session") as ws2:
            _ = _recv_until(ws1, lambda e: e.get("type") == "session_ready")
            _ = _recv_until(ws2, lambda e: e.get("type") == "session_ready")

            ws1.send_json({"type": "set_config", "character_id": char_a["id"]})
            _ = _recv_until(
                ws1,
                lambda e: e.get("type") == "config_updated" and e.get("character_id") == char_a["id"],
            )

            ws2.send_json({"type": "set_config", "character_id": char_b["id"]})
            _ = _recv_until(
                ws2,
                lambda e: e.get("type") == "config_updated" and e.get("character_id") == char_b["id"],
            )

            configure_calls.clear()

            # 1. Prompt & style PATCH on A refreshes ws1 WITHOUT calling renderer.configure
            r_patch = client.patch(
                f"/api/characters/{char_a['id']}",
                json={
                    "row_version": char_a["row_version"],
                    "system_prompt": "Prompt A v2",
                    "tts_instruct": "Crisp",
                },
            )
            assert r_patch.status_code == 200, r_patch.text
            char_a_v2 = r_patch.json()

            upd1, _ = _recv_until(
                ws1,
                lambda e: (
                    e.get("type") == "config_updated"
                    and (e.get("persona") or {}).get("system_prompt") == "Prompt A v2"
                ),
            )
            assert upd1["tts_instruct"] == "Crisp"
            assert configure_calls == []

            # 2. Portrait PATCH on A calls renderer.configure for ws1 and refreshes ws1
            r_port = client.patch(
                f"/api/characters/{char_a['id']}",
                json={
                    "row_version": char_a_v2["row_version"],
                    "portrait_b64": _jpeg_data_url((20, 220, 20)),
                },
            )
            assert r_port.status_code == 200, r_port.text
            char_a_v3 = r_port.json()

            _ = _recv_until(
                ws1,
                lambda e: (
                    e.get("type") == "config_updated"
                    and e.get("character_version_id") == char_a_v3["active_version_id"]
                ),
            )
            assert len(configure_calls) == 1
            assert configure_calls[0]["persona_id"] == char_a["slug"]
            assert configure_calls[0]["has_portrait"] is True

            # 3. Version rollback on A restores v1 prompt & portrait on ws1
            configure_calls.clear()
            r_act = client.post(
                f"/api/characters/{char_a['id']}/versions/{v1_id}/activate",
                json={"row_version": char_a_v3["row_version"]},
            )
            assert r_act.status_code == 200, r_act.text

            upd_rb, _ = _recv_until(
                ws1,
                lambda e: (
                    e.get("type") == "config_updated"
                    and (e.get("persona") or {}).get("system_prompt") == "Prompt A v1"
                ),
            )
            assert upd_rb["tts_instruct"] == "Calm"
            assert len(configure_calls) == 1
            assert configure_calls[0]["persona_id"] == char_a["slug"]
            assert configure_calls[0]["has_portrait"] is True

            # 4. ws2 (on Beta) received zero stale config updates for Alpha; its config stays Beta
            ws2.send_json({"type": "set_config", "dumb_mode": False})
            beta_ev, _ = _recv_until(ws2, lambda e: e.get("type") == "config_updated")
            assert beta_ev["character_id"] == char_b["id"]
            assert beta_ev["persona"]["system_prompt"] == "Prompt B v1"


def test_studio_save_preserves_session_overrides_custom_portrait_and_retries_failed_configure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
    ).with_mock_mode()

    configure_calls: list[dict[str, Any]] = []
    fail_next = [False]
    orig_configure = MockAvatarBackend.configure

    async def _spy_configure(
        self: MockAvatarBackend,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> str | None:
        configure_calls.append(
            {
                "persona_id": persona_id,
                "has_portrait": portrait_b64 is not None,
            }
        )
        if fail_next[0]:
            fail_next[0] = False
            raise RuntimeError("transient renderer failure")
        return await orig_configure(
            self,
            portrait_b64=portrait_b64,
            persona_id=persona_id,
            show_inpaint_box=show_inpaint_box,
        )

    monkeypatch.setattr(MockAvatarBackend, "configure", _spy_configure)

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        char_a = client.post(
            "/api/characters",
            json={
                "name": "Alpha",
                "system_prompt": "Prompt A v1",
                "tts_instruct": "Calm",
                "portrait_b64": _jpeg_data_url((220, 20, 20)),
            },
        ).json()
        char_b = client.post(
            "/api/characters",
            json={
                "name": "Beta",
                "system_prompt": "Prompt B v1",
                "tts_instruct": "Bright",
                "portrait_b64": _jpeg_data_url((20, 20, 220)),
            },
        ).json()

        with client.websocket_connect("/ws/session") as ws1:
            _ = _recv_until(ws1, lambda e: e.get("type") == "session_ready")
            ws1.send_json({"type": "set_config", "character_id": char_a["id"]})
            _ = _recv_until(
                ws1,
                lambda e: e.get("type") == "config_updated" and e.get("character_id") == char_a["id"],
            )

            # Apply in-call tweaks + custom portrait upload
            ws1.send_json(
                {
                    "type": "set_config",
                    "speech_speed": 1.2,
                    "system_prompt": "In-call custom prompt",
                    "tts_voice": "vivian",
                    "portrait_b64": _jpeg_data_url((240, 240, 10)),
                }
            )
            _ = _recv_until(
                ws1,
                lambda e: (
                    e.get("type") == "config_updated"
                    and (e.get("persona") or {}).get("speech_speed") == pytest.approx(1.2)
                ),
            )
            configure_calls.clear()

            # Studio PATCH updates non-overridden tts_instruct AND portrait, while call keeps tweaks + custom portrait
            r_p2 = client.patch(
                f"/api/characters/{char_a['id']}",
                json={
                    "row_version": char_a["row_version"],
                    "tts_instruct": "Warm studio cue",
                    "portrait_b64": _jpeg_data_url((10, 240, 240)),
                },
            )
            assert r_p2.status_code == 200, r_p2.text
            char_a2 = r_p2.json()

            upd, _ = _recv_until(
                ws1,
                lambda e: (
                    e.get("type") == "config_updated"
                    and e.get("character_version_id") == char_a2["active_version_id"]
                ),
            )
            assert upd["persona"]["speech_speed"] == pytest.approx(1.2)
            assert upd["persona"]["system_prompt"] == "In-call custom prompt"
            assert upd["tts_voice"] == "vivian"
            assert upd["tts_instruct"] == "Warm studio cue"
            assert configure_calls == []

            # Switch away and back clears session overrides + custom portrait
            ws1.send_json({"type": "set_config", "character_id": char_b["id"]})
            _ = _recv_until(
                ws1,
                lambda e: e.get("type") == "config_updated" and e.get("character_id") == char_b["id"],
            )
            ws1.send_json({"type": "set_config", "character_id": char_a["id"]})
            back_ev, _ = _recv_until(
                ws1,
                lambda e: e.get("type") == "config_updated" and e.get("character_id") == char_a["id"],
            )
            assert back_ev["persona"]["speech_speed"] == pytest.approx(1.0)

            # Transient renderer failure during Studio portrait PATCH does NOT mark SHA synced -> retried next save
            configure_calls.clear()
            fail_next[0] = True
            r_fail = client.patch(
                f"/api/characters/{char_a['id']}",
                json={
                    "row_version": char_a2["row_version"],
                    "portrait_b64": _jpeg_data_url((120, 40, 200)),
                },
            )
            assert r_fail.status_code == 200, r_fail.text
            char_a3 = r_fail.json()
            assert len(configure_calls) == 1

            # Next non-portrait Studio save sees pending portrait mismatch and retries renderer.configure
            r_retry = client.patch(
                f"/api/characters/{char_a['id']}",
                json={
                    "row_version": char_a3["row_version"],
                    "system_prompt": "Retried prompt",
                },
            )
            assert r_retry.status_code == 200, r_retry.text
            char_a4 = r_retry.json()
            _ = _recv_until(
                ws1,
                lambda e: (
                    e.get("type") == "config_updated"
                    and e.get("character_version_id") == char_a4["active_version_id"]
                ),
            )
            assert len(configure_calls) == 2
            assert configure_calls[1]["has_portrait"] is True


def test_banter_restore_preserves_host_and_session_tweaks_even_on_reload_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talking_head.db import Repository

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_dream_on_close=False),
    ).with_mock_mode()

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        char_a = client.post(
            "/api/characters",
            json={
                "name": "Alpha",
                "system_prompt": "Host base prompt",
                "tts_instruct": "Calm",
                "portrait_b64": _jpeg_data_url((220, 20, 20)),
            },
        ).json()
        char_b = client.post(
            "/api/characters",
            json={
                "name": "Beta",
                "system_prompt": "Guest prompt",
                "tts_instruct": "Bright",
                "portrait_b64": _jpeg_data_url((20, 20, 220)),
            },
        ).json()

        with client.websocket_connect("/ws/session") as ws1:
            _ = _recv_until(ws1, lambda e: e.get("type") == "session_ready")
            ws1.send_json(
                {
                    "type": "set_config",
                    "character_id": char_a["id"],
                    "speech_speed": 1.15,
                    "system_prompt": "Tweaked host prompt",
                    "tts_voice": "aiden",
                }
            )
            _ = _recv_until(
                ws1,
                lambda e: (
                    e.get("type") == "config_updated"
                    and e.get("character_id") == char_a["id"]
                    and (e.get("persona") or {}).get("speech_speed") == pytest.approx(1.15)
                ),
            )

            # 1. Normal banter preserves in-call host tweaks upon restore
            ws1.send_json(
                {
                    "type": "banter_turn",
                    "partner_character_id": char_b["id"],
                    "topic": "rainbows",
                    "rounds": 1,
                }
            )
            bc, _ = _recv_until(ws1, lambda e: e.get("type") == "banter_complete", max_msgs=400)
            assert bc["restored_character_id"] == char_a["id"]
            restored, _ = _recv_until(ws1, lambda e: e.get("type") == "config_updated", max_msgs=20)
            assert restored["character_id"] == char_a["id"]
            assert restored["persona"]["speech_speed"] == pytest.approx(1.15)
            assert restored["persona"]["system_prompt"] == "Tweaked host prompt"
            assert restored["tts_voice"] == "aiden"

            # 2. Even if repo.get_character raises during restore, host state is NOT stuck on guest
            orig_get = Repository.get_character
            seen_after_start = [0]

            def _flaky_get(self: Repository, character_id: str, **kwargs: Any):
                if character_id == char_a["id"]:
                    seen_after_start[0] += 1
                    if seen_after_start[0] >= 2:
                        raise RuntimeError("transient db error during banter restore")
                return orig_get(self, character_id, **kwargs)

            monkeypatch.setattr(Repository, "get_character", _flaky_get)
            ws1.send_json(
                {
                    "type": "banter_turn",
                    "partner_character_id": char_b["id"],
                    "topic": "clouds",
                    "rounds": 1,
                }
            )
            bc2, _ = _recv_until(ws1, lambda e: e.get("type") == "banter_complete", max_msgs=400)
            assert bc2["restored_character_id"] == char_a["id"]
            restored2, _ = _recv_until(ws1, lambda e: e.get("type") == "config_updated", max_msgs=20)
            assert restored2["character_id"] == char_a["id"]
            assert restored2["persona"]["speech_speed"] == pytest.approx(1.15)


@pytest.mark.asyncio
async def test_warmup_pins_default_pose_against_lru_eviction(tmp_path: Path) -> None:
    backend, _ = _make_color_aware_flashhead(tmp_path, idle_chunks=1, max_pose_bank=2)
    def_key = await backend.configure(portrait_b64=_jpeg_b64((200, 180, 160)), persona_id="default")
    assert def_key is not None
    backend._default_pose_key = def_key
    backend.pin_pose_key(def_key)
    backend._default_pose_pinned = True
    clip = await backend.step_idle_bake(pose_key=def_key)
    assert clip is not None

    await backend.configure(portrait_b64=_jpeg_b64((220, 20, 20)), persona_id="p1")
    await backend.configure(portrait_b64=_jpeg_b64((20, 220, 20)), persona_id="p2")
    await backend.configure(portrait_b64=_jpeg_b64((20, 20, 220)), persona_id="p3")

    assert def_key in backend._pose_bank_order
    assert def_key in backend._idle_clip_bank

    await backend.aclose()
    assert not backend._pinned_pose_counts


def test_server_drops_stale_idle_frame_after_configure_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SlowSwitchBackend(AvatarBackend):
        name = "slow_switch"

        def __init__(self) -> None:
            self._pose = "a"

        async def warmup(self) -> None:
            return None

        async def configure(self, **kwargs: Any) -> str | None:
            pid = kwargs.get("persona_id")
            if pid:
                self._pose = str(pid)
                return f"pose-{self._pose}"
            return None

        async def render_idle_frame(
            self, frame_index: int, *, pose_key: str | None = None
        ) -> RenderedFrameEvent:
            target = pose_key or f"pose-{self._pose}"
            if target == "pose-a" and frame_index > 0:
                await asyncio.sleep(0.4)
            color = (220, 20, 20) if target == "pose-a" else (20, 220, 20)
            return RenderedFrameEvent(
                turn_id="idle",
                chunk_index=0,
                frame_index=frame_index,
                jpeg_b64=_jpeg_b64(color),
                render_ms=0.5,
                fps=25.0,
                is_idle=True,
                is_chunk_final=True,
            )

        async def render_audio_chunk(self, **_kwargs: Any):
            if False:
                yield  # pragma: no cover

    fake = _SlowSwitchBackend()
    monkeypatch.setattr("talking_head.renderer.server.create_renderer_backend", lambda _c: fake)
    app = create_renderer_app(RendererConfig(backend="mock"))

    with TestClient(app) as client:
        with client.websocket_connect("/ws/render") as ws:
            _ = ws.receive_json()  # initial frame
            ws.send_json({"type": "configure", "persona_id": "a"})
            _ = _recv_until(ws, lambda e: e.get("type") == "frame" and e.get("frame_index") == 0)
            # Let idle_loop enter the slow 0.4s pose-a render, then immediately configure pose-b
            time.sleep(0.3)
            ws.send_json({"type": "configure", "persona_id": "b"})

            # Wait for pose-b configured green frame_index == 0
            _ = _recv_until(
                ws,
                lambda e: (
                    e.get("type") == "frame"
                    and e.get("frame_index") == 0
                    and _decode_b64_mean_rgb(e["jpeg_b64"])[1] > 180
                ),
            )
            # Subsequent idle frames must all be green (pose-b); stale red (pose-a) frame was dropped!
            next_idle = ws.receive_json()
            r, g, _ = _decode_b64_mean_rgb(next_idle["jpeg_b64"])
            assert g > 180 and r < 60
