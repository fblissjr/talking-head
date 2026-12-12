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

from talking_head.background import ThrottledWarning
from talking_head.protocol import (
    RenderAbortRequest,
    RenderChunkRequest,
    RenderConfigureRequest,
    RenderedFrameEvent,
    RenderedIdleClipEvent,
)
from talking_head.renderer.base import AvatarBackend
from talking_head.renderer.connection import RenderConnection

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
    """Runs an AvatarBackend inside the orchestrator (`--mock` and tests).

    Uses the same `RenderConnection` as the renderer server, so the face rule, the
    one-request-at-a-time worker and the idle loop behave the same in both. Unlike the
    WebSocket client, `configure` and `send_audio_chunk` wait until the request has run.
    """

    def __init__(self, backend: AvatarBackend) -> None:
        self._backend = backend
        self._conn: RenderConnection | None = None

    async def connect(
        self,
        on_frame: FrameCallback,
        *,
        on_idle_clip: IdleClipCallback | None = None,
    ) -> None:
        await self._backend.warmup()
        self._conn = RenderConnection(
            self._backend, send_frame=on_frame, send_idle_clip=on_idle_clip
        )
        self._conn.start()

    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> None:
        if self._conn is None:
            return
        done = self._conn.configure(
            RenderConfigureRequest(
                portrait_b64=portrait_b64,
                persona_id=persona_id,
                show_inpaint_box=show_inpaint_box,
            ),
            wait=True,
        )
        if done is not None:
            await done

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
        if self._conn is None:
            return
        done = self._conn.audio_chunk(
            RenderChunkRequest(
                turn_id=turn_id,
                chunk_index=chunk_index,
                sample_rate=sample_rate,
                pcm16_b64=base64.b64encode(pcm16).decode("ascii") if pcm16 else "",
                text=text,
                is_final=is_final,
            ),
            wait=True,
        )
        if done is not None:
            await done

    @property
    def speaking_turns(self) -> frozenset[str]:
        return self._conn.speaking_turns if self._conn is not None else frozenset()

    async def abort(self, turn_id: str) -> None:
        if self._conn is not None:
            await self._conn.abort(turn_id)

    async def aclose(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        await self._backend.aclose()
