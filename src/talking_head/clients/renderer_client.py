"""Client connecting the Mac orchestrator to the RTX 4090 renderer worker.

Supports two transports with the exact same interface:
1. `WebSocketRendererClient`: connects over LAN to `talking-head-renderer`
   running on your CUDA / RTX 4090 box.
2. `InProcessRendererClient`: wraps any `AvatarBackend` directly in-process
   (handy for single-command `--mock` dev mode or single-machine Linux boxes).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from typing import Awaitable, Callable, Protocol

import websockets
from websockets.asyncio.client import ClientConnection

from talking_head.background import ThrottledWarning
from talking_head.protocol import (
    BoundedIdSet,
    RenderAbortRequest,
    RenderChunkRequest,
    RenderConfigureRequest,
    RenderedFrameEvent,
    RenderedIdleClipEvent,
)
from talking_head.renderer.base import AvatarBackend

logger = logging.getLogger(__name__)

FrameCallback = Callable[[RenderedFrameEvent], Awaitable[None]]
IdleClipCallback = Callable[[RenderedIdleClipEvent], Awaitable[None]]


class RendererClient(Protocol):
    async def connect(
        self,
        on_frame: FrameCallback,
        *,
        on_idle_clip: IdleClipCallback | None = None,
    ) -> None: ...

    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> None: ...

    async def send_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
        is_final: bool = False,
    ) -> None: ...

    async def abort(self, turn_id: str) -> None: ...

    async def aclose(self) -> None: ...


class WebSocketRendererClient:
    """Streams PCM audio chunks to remote 4090 renderer WS and receives synced frames."""

    def __init__(self, ws_url: str) -> None:
        self._ws_url = ws_url
        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._on_frame: FrameCallback | None = None
        self._on_idle_clip: IdleClipCallback | None = None
        self._closing = False
        self._message_failed = ThrottledWarning(logger, "Handling a renderer message failed")

    async def connect(
        self,
        on_frame: FrameCallback,
        *,
        on_idle_clip: IdleClipCallback | None = None,
    ) -> None:
        self._on_frame = on_frame
        self._on_idle_clip = on_idle_clip
        self._ws = await websockets.connect(self._ws_url, max_size=16 * 1024 * 1024)
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def _recv_loop(self) -> None:
        assert self._ws is not None and self._on_frame is not None
        try:
            async for raw in self._ws:
                # One bad message, or a callback that raises on it, costs that message only.
                # It used to end the loop, and the call got no frames from then on.
                try:
                    await self._dispatch(raw)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._message_failed(exc)
        except asyncio.CancelledError:
            raise
        except websockets.ConnectionClosed as exc:
            if not self._closing:
                logger.error(
                    "Renderer connection %s closed (%s); this call gets no more frames",
                    self._ws_url,
                    exc,
                )

    async def _dispatch(self, raw: str | bytes) -> None:
        assert self._on_frame is not None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        msg_type = data.get("type")
        if msg_type == "frame":
            await self._on_frame(RenderedFrameEvent.model_validate(data))
        elif msg_type == "idle_clip" and self._on_idle_clip is not None:
            await self._on_idle_clip(RenderedIdleClipEvent.model_validate(data))

    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> None:
        if self._ws is None:
            return
        msg = RenderConfigureRequest(
            portrait_b64=portrait_b64,
            persona_id=persona_id,
            show_inpaint_box=show_inpaint_box,
        )
        await self._ws.send(msg.model_dump_json())

    async def send_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
        is_final: bool = False,
    ) -> None:
        if self._ws is None:
            raise RuntimeError("Renderer WebSocket is not connected")
        msg = RenderChunkRequest(
            turn_id=turn_id,
            chunk_index=chunk_index,
            sample_rate=sample_rate,
            pcm16_b64=base64.b64encode(pcm16).decode("ascii") if pcm16 else "",
            text=text,
            is_final=is_final,
        )
        await self._ws.send(msg.model_dump_json())

    async def abort(self, turn_id: str) -> None:
        if self._ws is None:
            return
        await self._ws.send(RenderAbortRequest(turn_id=turn_id).model_dump_json())

    async def aclose(self) -> None:
        self._closing = True
        if self._recv_task:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        if self._ws:
            await self._ws.close()
            self._ws = None


class InProcessRendererClient:
    """Runs an AvatarBackend locally inside the orchestrator (zero extra process for mock/single-box).

    Serializes chunks through an internal lock matching the remote server's FIFO worker
    contract so stateful backends never race.
    """

    def __init__(self, backend: AvatarBackend) -> None:
        self._backend = backend
        self._on_frame: FrameCallback | None = None
        self._on_idle_clip: IdleClipCallback | None = None
        self._aborted_turns = BoundedIdSet(256)
        self._idle_task: asyncio.Task[None] | None = None
        self._speaking_turns: set[str] = set()
        self._configuring: bool = False
        self._conn_pose_key: str | None = None
        self._pose_gen: int = 0
        self._sent_idle_clip_key: str = ""
        self._idle_clip_lock = asyncio.Lock()
        self._render_lock = asyncio.Lock()

    def _pose_kwargs(self) -> dict[str, str]:
        return {"pose_key": self._conn_pose_key} if self._conn_pose_key is not None else {}

    async def _sync_idle_clip(self) -> None:
        if self._on_idle_clip is None:
            return
        async with self._idle_clip_lock:
            clip = self._backend.get_idle_clip(**self._pose_kwargs())
            cur_key = clip.pose_key if (clip is not None and clip.frames_b64) else ""
            if cur_key != self._sent_idle_clip_key:
                payload = (
                    clip
                    if cur_key
                    else RenderedIdleClipEvent(
                        pose_key="", frames_b64=[], backend=self._backend.name
                    )
                )
                await self._on_idle_clip(payload)
                self._sent_idle_clip_key = cur_key

    async def connect(
        self,
        on_frame: FrameCallback,
        *,
        on_idle_clip: IdleClipCallback | None = None,
    ) -> None:
        self._on_frame = on_frame
        self._on_idle_clip = on_idle_clip
        await self._backend.warmup()
        await self._sync_idle_clip()
        self._idle_task = asyncio.create_task(self._idle_loop())

    async def _idle_loop(self) -> None:
        assert self._on_frame is not None
        frame_idx = 0
        last_err_s = 0.0
        last_err_msg = ""
        suppressed_errs = 0
        try:
            while True:
                await asyncio.sleep(0.25)
                if not self._speaking_turns and not self._configuring:
                    try:
                        gen_before = self._pose_gen
                        pose_kw = self._pose_kwargs()
                        await self._backend.step_idle_bake(**pose_kw)
                        if self._pose_gen != gen_before or self._configuring:
                            continue
                        await self._sync_idle_clip()
                        frame = await self._backend.render_idle_frame(frame_idx, **pose_kw)
                        if self._pose_gen != gen_before or self._configuring:
                            continue
                        frame_idx += 1
                        await self._on_frame(frame)
                        last_err_msg = ""
                        suppressed_errs = 0
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        now_err = time.monotonic()
                        err_msg = str(exc)
                        if err_msg != last_err_msg or (now_err - last_err_s) >= 30.0:
                            logger.warning(
                                "In-process renderer idle tick failed (suppressed=%d): %s",
                                suppressed_errs,
                                exc,
                                exc_info=True,
                            )
                            last_err_s = now_err
                            last_err_msg = err_msg
                            suppressed_errs = 0
                        else:
                            suppressed_errs += 1
        except asyncio.CancelledError:
            raise

    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> None:
        async with self._render_lock:
            self._configuring = True
            self._pose_gen += 1
            try:
                new_key = await self._backend.configure(
                    portrait_b64=portrait_b64,
                    persona_id=persona_id,
                    show_inpaint_box=show_inpaint_box,
                )
                if new_key is not None and new_key != self._conn_pose_key:
                    self._backend.pin_pose_key(new_key)
                    if self._conn_pose_key is not None:
                        self._backend.unpin_pose_key(self._conn_pose_key)
                    self._conn_pose_key = new_key
                    self._pose_gen += 1
            finally:
                self._configuring = False
            if self._on_frame is not None:
                frame = await self._backend.render_idle_frame(0, **self._pose_kwargs())
                await self._on_frame(frame)
            await self._sync_idle_clip()

    async def send_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
        is_final: bool = False,
    ) -> None:
        if turn_id in self._aborted_turns or self._on_frame is None:
            return
        self._speaking_turns.add(turn_id)
        try:
            async with self._render_lock:
                if turn_id in self._aborted_turns:
                    return
                async for frame in self._backend.render_audio_chunk(
                    turn_id=turn_id,
                    chunk_index=chunk_index,
                    pcm16=pcm16,
                    sample_rate=sample_rate,
                    text=text,
                    is_final=is_final,
                    **self._pose_kwargs(),
                ):
                    if turn_id in self._aborted_turns:
                        break
                    await self._on_frame(frame)
        finally:
            if is_final or turn_id in self._aborted_turns:
                self._speaking_turns.discard(turn_id)

    async def abort(self, turn_id: str) -> None:
        self._aborted_turns.add(turn_id)
        self._speaking_turns.discard(turn_id)
        await self._backend.abort(turn_id, **self._pose_kwargs())

    async def aclose(self) -> None:
        if self._idle_task:
            self._idle_task.cancel()
            try:
                await self._idle_task
            except asyncio.CancelledError:
                pass
        if self._conn_pose_key is not None:
            self._backend.unpin_pose_key(self._conn_pose_key)
            self._conn_pose_key = None
        await self._backend.aclose()
