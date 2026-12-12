"""One renderer connection: the face rule, the one-request-at-a-time worker and the idle loop.

Used by the renderer server (one per WebSocket) and by the in-process client (`--mock` and the
tests), so a fix here reaches both. Before this class each had its own copy, and fixes made to
the server's copy never reached the in-process one.

Rules it keeps:
- Nothing is drawn until the connection has a face of its own: its `configure`, or the
  renderer's startup face once `UNCONFIGURED_GRACE_S` passes without one. Drawing straight away
  used whichever face another connection configured last.
- Requests run one at a time, in order. One that fails is logged and the next one runs; a
  failed audio chunk ends its turn so the idle loop does not wait on it forever.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any, Awaitable, Callable

from talking_head.protocol import (
    BoundedIdSet,
    RenderChunkRequest,
    RenderConfigureRequest,
    RenderedFrameEvent,
    RenderedIdleClipEvent,
)
from talking_head.renderer.base import AvatarBackend

logger = logging.getLogger(__name__)

# How long a new connection waits for its own `configure` before it is shown the renderer's
# startup face. The orchestrator configures right after connecting, so it never waits this out.
UNCONFIGURED_GRACE_S = 2.0

# How often the idle loop checks whether to draw an idle frame.
IDLE_TICK_S = 0.25

SendFrame = Callable[[RenderedFrameEvent], Awaitable[None]]
SendIdleClip = Callable[[RenderedIdleClipEvent], Awaitable[None]]

# Queued by the grace timer: show the startup face to a connection that never configured.
_SHOW_DEFAULT_FACE = object()


class RenderConnection:
    def __init__(
        self,
        backend: AvatarBackend,
        *,
        send_frame: SendFrame,
        send_idle_clip: SendIdleClip | None = None,
        grace_s: float | None = None,
    ) -> None:
        self._backend = backend
        self._send_frame = send_frame
        self._send_idle_clip = send_idle_clip
        self._grace_s = UNCONFIGURED_GRACE_S if grace_s is None else grace_s
        self._queue: asyncio.Queue[tuple[Any, asyncio.Future[None] | None]] = asyncio.Queue()
        self._aborted_turns = BoundedIdSet(256)
        self._speaking_turns: set[str] = set()
        self._current_turn_id: str | None = None
        self._current_render: asyncio.Task[None] | None = None
        self._configuring = False
        self._closed = False
        self._pose_key: str | None = None
        self._has_face = False
        self._configure_seen = False
        self._pose_gen = 0
        self._sent_idle_clip_key = ""
        self._idle_clip_lock = asyncio.Lock()
        self._tasks: list[asyncio.Task[None]] = []

    # -- lifecycle -------------------------------------------------------------------------

    def start(self) -> None:
        self._tasks = [
            asyncio.create_task(self._worker_loop(), name="render-worker"),
            asyncio.create_task(self._idle_loop(), name="render-idle"),
            asyncio.create_task(self._default_face_after_grace(), name="render-grace"),
        ]

    def mark_disconnected(self) -> None:
        """The other end is gone: stop drawing and sending."""
        self._closed = True

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def speaking_turns(self) -> frozenset[str]:
        """Turns whose audio is queued or rendering (idle frames wait until it is empty)."""
        return frozenset(self._speaking_turns)

    async def close(self) -> None:
        self._closed = True
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks = []
        while not self._queue.empty():
            _req, done = self._queue.get_nowait()
            if done is not None and not done.done():
                done.set_result(None)
        if self._pose_key is not None:
            self._backend.unpin_pose_key(self._pose_key)
            self._pose_key = None

    # -- requests --------------------------------------------------------------------------

    def configure(self, req: RenderConfigureRequest, *, wait: bool = False) -> asyncio.Future[None] | None:
        """Queue a configure. With `wait`, the returned future resolves once it has run, or
        carries its error; without, a failure is only logged."""
        self._configure_seen = True
        return self._enqueue(req, wait)

    def audio_chunk(self, req: RenderChunkRequest, *, wait: bool = False) -> asyncio.Future[None] | None:
        """Queue an audio chunk; with `wait`, as for `configure`."""
        if req.turn_id in self._aborted_turns:
            return self._done_future() if wait else None
        self._speaking_turns.add(req.turn_id)
        return self._enqueue(req, wait)

    async def abort(self, turn_id: str) -> None:
        self._aborted_turns.add(turn_id)
        self._speaking_turns.discard(turn_id)
        await self._backend.abort(turn_id, **self._pose_kwargs())
        render = self._current_render
        if self._current_turn_id == turn_id and render is not None and not render.done():
            render.cancel()

    def _enqueue(self, req: Any, wait: bool) -> asyncio.Future[None] | None:
        done = asyncio.get_running_loop().create_future() if wait else None
        if self._closed:
            if done is not None:
                done.set_result(None)
            return done
        self._queue.put_nowait((req, done))
        return done

    @staticmethod
    def _done_future() -> asyncio.Future[None]:
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done

    # -- face ------------------------------------------------------------------------------

    def _pose_kwargs(self) -> dict[str, str]:
        return {"pose_key": self._pose_key} if self._pose_key is not None else {}

    def _adopt_pose(self, key: str | None) -> None:
        if key is None or key == self._pose_key:
            return
        self._backend.pin_pose_key(key)
        if self._pose_key is not None:
            self._backend.unpin_pose_key(self._pose_key)
        self._pose_key = key
        self._pose_gen += 1

    async def _default_face_after_grace(self) -> None:
        await asyncio.sleep(self._grace_s)
        if not self._configure_seen and not self._closed:
            self._queue.put_nowait((_SHOW_DEFAULT_FACE, None))

    async def _show_face(self) -> None:
        frame = await self._backend.render_idle_frame(0, **self._pose_kwargs())
        await self._send(frame)
        await self._sync_idle_clip()

    async def _send(self, frame: RenderedFrameEvent) -> None:
        if not self._closed:
            await self._send_frame(frame)

    async def _sync_idle_clip(self) -> None:
        if self._send_idle_clip is None:
            return
        async with self._idle_clip_lock:
            if self._closed:
                return
            clip = self._backend.get_idle_clip(**self._pose_kwargs())
            cur_key = clip.pose_key if (clip is not None and clip.frames_b64) else ""
            if cur_key != self._sent_idle_clip_key:
                payload = (
                    clip
                    if clip is not None and cur_key
                    else RenderedIdleClipEvent(pose_key="", frames_b64=[], backend=self._backend.name)
                )
                await self._send_idle_clip(payload)
                if not self._closed:
                    self._sent_idle_clip_key = cur_key

    # -- worker ----------------------------------------------------------------------------

    async def _render_chunk(self, req: RenderChunkRequest) -> None:
        pcm = base64.b64decode(req.pcm16_b64) if req.pcm16_b64 else b""
        async for frame in self._backend.render_audio_chunk(
            turn_id=req.turn_id,
            chunk_index=req.chunk_index,
            pcm16=pcm,
            sample_rate=req.sample_rate,
            text=req.text,
            is_final=req.is_final,
            **self._pose_kwargs(),
        ):
            if req.turn_id in self._aborted_turns or self._closed:
                break
            await self._send(frame)

    async def _handle(self, req: Any) -> None:
        if req is _SHOW_DEFAULT_FACE:
            if not self._has_face:
                self._adopt_pose(self._backend.default_pose_key())
                self._has_face = True
                await self._show_face()
            return
        if isinstance(req, RenderConfigureRequest):
            self._configuring = True
            self._pose_gen += 1
            try:
                new_key = await self._backend.configure(
                    portrait_b64=req.portrait_b64,
                    persona_id=req.persona_id,
                    show_inpaint_box=req.show_inpaint_box,
                )
                if new_key is not None:
                    self._adopt_pose(new_key)
                elif self._pose_key is None:
                    # A configure that named no portrait (only the inpaint overlay, say) still
                    # must not fall through to another connection's face.
                    self._adopt_pose(self._backend.default_pose_key())
                self._has_face = True
                await self._show_face()
            finally:
                self._configuring = False
            return
        if req.turn_id in self._aborted_turns:
            self._speaking_turns.discard(req.turn_id)
            return
        if self._pose_key is None:
            # Speech before any configure: name the startup face rather than leave the backend
            # to use whichever face it drew last, which may be another connection's.
            self._adopt_pose(self._backend.default_pose_key())
            self._has_face = True
        self._current_turn_id = req.turn_id
        self._speaking_turns.add(req.turn_id)
        self._current_render = asyncio.create_task(self._render_chunk(req))
        failed = False
        try:
            await self._current_render
        except asyncio.CancelledError:
            if self._closed:
                raise
        except Exception:
            failed = True
            raise
        finally:
            self._current_render = None
            self._current_turn_id = None
            # A failed chunk ends its turn: left in `_speaking_turns`, the idle loop would wait
            # on a turn that never finishes and the face would freeze.
            if failed or req.is_final or req.turn_id in self._aborted_turns:
                self._speaking_turns.discard(req.turn_id)

    async def _worker_loop(self) -> None:
        try:
            while True:
                req, done = await self._queue.get()
                try:
                    await self._handle(req)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if done is not None and not done.done():
                        done.set_exception(exc)
                    logger.exception(
                        "Renderer request failed (%s); connection continues",
                        "configure"
                        if isinstance(req, RenderConfigureRequest)
                        else "startup face"
                        if req is _SHOW_DEFAULT_FACE
                        else f"audio chunk turn={getattr(req, 'turn_id', '?')}",
                    )
                    if not self._has_face and not self._closed:
                        # A connection whose first configure failed would otherwise stay
                        # blank; show the startup face rather than nothing.
                        try:
                            self._adopt_pose(self._backend.default_pose_key())
                            self._has_face = True
                            await self._show_face()
                        except Exception:
                            logger.exception("Renderer startup-face fallback failed")
                finally:
                    if done is not None and not done.done():
                        done.set_result(None)
        except asyncio.CancelledError:
            render = self._current_render
            if render is not None and not render.done():
                render.cancel()
            raise

    # -- idle ------------------------------------------------------------------------------

    async def _idle_loop(self) -> None:
        frame_idx = 1
        last_err_s = 0.0
        last_err_msg = ""
        suppressed = 0
        while not self._closed:
            await asyncio.sleep(IDLE_TICK_S)
            if not (
                self._has_face
                and not self._speaking_turns
                and self._queue.empty()
                and not self._configuring
            ):
                continue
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
                await self._send(frame)
                last_err_msg = ""
                suppressed = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                now = time.monotonic()
                msg = str(exc)
                if msg != last_err_msg or (now - last_err_s) >= 30.0:
                    logger.warning(
                        "Renderer idle tick failed (suppressed=%d): %s", suppressed, exc, exc_info=True
                    )
                    last_err_s, last_err_msg, suppressed = now, msg, 0
                else:
                    suppressed += 1
