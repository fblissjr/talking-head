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
from typing import Awaitable, Callable, Protocol

import websockets
from websockets.asyncio.client import ClientConnection

from talking_head.protocol import (
    BoundedIdSet,
    RenderAbortRequest,
    RenderChunkRequest,
    RenderConfigureRequest,
    RenderedFrameEvent,
)
from talking_head.renderer.base import AvatarBackend

logger = logging.getLogger(__name__)

FrameCallback = Callable[[RenderedFrameEvent], Awaitable[None]]


class RendererClient(Protocol):
    async def connect(self, on_frame: FrameCallback) -> None: ...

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

    async def connect(self, on_frame: FrameCallback) -> None:
        self._on_frame = on_frame
        self._ws = await websockets.connect(self._ws_url, max_size=16 * 1024 * 1024)
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def _recv_loop(self) -> None:
        assert self._ws is not None and self._on_frame is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                data = json.loads(raw)
                if data.get("type") == "frame":
                    await self._on_frame(RenderedFrameEvent.model_validate(data))
        except asyncio.CancelledError:
            raise
        except websockets.ConnectionClosed:
            return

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
        self._aborted_turns = BoundedIdSet(256)
        self._idle_task: asyncio.Task[None] | None = None
        self._speaking_turns: set[str] = set()
        self._render_lock = asyncio.Lock()

    async def connect(self, on_frame: FrameCallback) -> None:
        self._on_frame = on_frame
        await self._backend.warmup()
        self._idle_task = asyncio.create_task(self._idle_loop())

    async def _idle_loop(self) -> None:
        assert self._on_frame is not None
        frame_idx = 0
        try:
            while True:
                await asyncio.sleep(0.25)
                if not self._speaking_turns:
                    frame = await self._backend.render_idle_frame(frame_idx)
                    frame_idx += 1
                    await self._on_frame(frame)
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
            await self._backend.configure(
                portrait_b64=portrait_b64,
                persona_id=persona_id,
                show_inpaint_box=show_inpaint_box,
            )
            if self._on_frame is not None:
                frame = await self._backend.render_idle_frame(0)
                await self._on_frame(frame)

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
        await self._backend.abort(turn_id)

    async def aclose(self) -> None:
        if self._idle_task:
            self._idle_task.cancel()
            try:
                await self._idle_task
            except asyncio.CancelledError:
                pass
        await self._backend.aclose()
