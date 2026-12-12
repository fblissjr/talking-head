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

    def __init__(
        self,
        ws_url: str,
        *,
        reconnect: bool = True,
        reconnect_delays: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
        max_reconnect_attempts: int | None = None,
    ) -> None:
        self._ws_url = ws_url
        self._ws: ClientConnection | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._on_frame: FrameCallback | None = None
        self._on_idle_clip: IdleClipCallback | None = None
        self._closing = False
        self._reconnect = bool(reconnect)
        self._reconnect_delays = reconnect_delays or (0.5,)
        self._max_reconnect_attempts = max_reconnect_attempts
        self._connected = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._configured = False
        self._last_persona_id: str | None = None
        self._last_portrait_b64: str | None = None
        self._last_show_inpaint_box: bool | None = None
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
        self._connected.set()
        self._recv_task = asyncio.create_task(self._recv_loop())

    async def _reconnect_loop(self) -> bool:
        """Reconnect to the renderer WS with bounded backoff and replay active face config."""
        attempt = 0
        while not self._closing:
            if self._max_reconnect_attempts is not None and attempt >= self._max_reconnect_attempts:
                return False
            delay = self._reconnect_delays[min(attempt, len(self._reconnect_delays) - 1)]
            attempt += 1
            if delay > 0:
                await asyncio.sleep(delay)
            if self._closing:
                return False
            try:
                new_ws = await websockets.connect(self._ws_url, max_size=16 * 1024 * 1024)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Renderer reconnect attempt %d to %s failed: %s",
                    attempt,
                    self._ws_url,
                    exc,
                )
                continue
            try:
                async with self._send_lock:
                    if self._closing:
                        try:
                            await new_ws.close()
                        except Exception:
                            pass
                        return False
                    self._ws = new_ws
                    if self._configured:
                        cfg_msg = RenderConfigureRequest(
                            portrait_b64=self._last_portrait_b64,
                            persona_id=self._last_persona_id,
                            show_inpaint_box=self._last_show_inpaint_box,
                        )
                        try:
                            await new_ws.send(cfg_msg.model_dump_json())
                        except Exception as exc:
                            logger.warning(
                                "Renderer configure replay failed after reconnect (%s): %s",
                                self._ws_url,
                                exc,
                            )
                            try:
                                await new_ws.close()
                            except Exception:
                                pass
                            self._ws = None
                            continue
                    self._connected.set()
            except BaseException:
                if self._ws is not new_ws:
                    try:
                        await new_ws.close()
                    except Exception:
                        pass
                raise
            logger.info("Reconnected to renderer %s after %d attempt(s)", self._ws_url, attempt)
            return True
        return False

    async def _recv_loop(self) -> None:
        assert self._on_frame is not None
        while not self._closing:
            ws = self._ws
            if ws is None:
                break
            disconnect_reason: object | None = None
            try:
                async for raw in ws:
                    # One bad message, or a callback that raises on it, costs that message only.
                    # It used to end the loop, and the call got no frames from then on.
                    try:
                        await self._dispatch(raw)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self._message_failed(exc)
                # Real websockets connections swallow ConnectionClosedOK and exit `async for`
                # cleanly on a normal close frame (1000/1001 during a graceful renderer restart).
                # Reconnect on that too; finite test doubles with no close metadata still exit.
                close_exc = getattr(ws, "close_exc", None)
                close_code = getattr(ws, "close_code", None)
                if close_exc is None and close_code is None:
                    break
                disconnect_reason = (
                    close_exc if close_exc is not None else f"close code {close_code}"
                )
            except asyncio.CancelledError:
                raise
            except (websockets.ConnectionClosed, OSError) as exc:
                disconnect_reason = exc

            self._ws = None
            self._connected.clear()
            if self._closing:
                break
            if not self._reconnect:
                logger.error(
                    "Renderer connection %s closed (%s); this call gets no more frames",
                    self._ws_url,
                    disconnect_reason,
                )
                break
            logger.warning(
                "Renderer connection %s closed (%s); attempting reconnect",
                self._ws_url,
                disconnect_reason,
            )
            reconnected = await self._reconnect_loop()
            if not reconnected:
                self._connected.set()  # wake any waiting send_audio_chunk to fail fast
                if not self._closing:
                    logger.error(
                        "Renderer connection %s lost after reconnect attempts; "
                        "this call gets no more frames",
                        self._ws_url,
                    )
                break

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
        # Remember merged face/debug state first so reconnect replays the active character face.
        if persona_id is not None:
            self._last_persona_id = persona_id
            self._last_portrait_b64 = portrait_b64
        elif portrait_b64 is not None:
            self._last_portrait_b64 = portrait_b64
        if show_inpaint_box is not None:
            self._last_show_inpaint_box = show_inpaint_box
        self._configured = True

        msg = RenderConfigureRequest(
            portrait_b64=portrait_b64,
            persona_id=persona_id,
            show_inpaint_box=show_inpaint_box,
        )
        async with self._send_lock:
            ws = self._ws
            if ws is None:
                return
            try:
                await ws.send(msg.model_dump_json())
            except (websockets.ConnectionClosed, OSError) as exc:
                logger.warning("Renderer configure send failed (%s); will replay on reconnect", exc)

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
        if self._ws is None and self._reconnect and not self._closing:
            try:
                await asyncio.wait_for(self._connected.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
        msg = RenderChunkRequest(
            turn_id=turn_id,
            chunk_index=chunk_index,
            sample_rate=sample_rate,
            pcm16_b64=base64.b64encode(pcm16).decode("ascii") if pcm16 else "",
            text=text,
            is_final=is_final,
        )
        async with self._send_lock:
            ws = self._ws
            if ws is None:
                raise RuntimeError("Renderer WebSocket is not connected")
            try:
                await ws.send(msg.model_dump_json())
            except (websockets.ConnectionClosed, OSError) as exc:
                self._ws = None
                self._connected.clear()
                raise RuntimeError(f"Renderer WebSocket disconnected: {exc}") from exc

    async def abort(self, turn_id: str) -> None:
        payload = RenderAbortRequest(turn_id=turn_id).model_dump_json()
        async with self._send_lock:
            ws = self._ws
            if ws is None:
                return
            try:
                await ws.send(payload)
            except (websockets.ConnectionClosed, OSError):
                return

    async def aclose(self) -> None:
        self._closing = True
        self._connected.set()  # wake any send_audio_chunk waiting on reconnect so it exits immediately
        if self._recv_task:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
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
