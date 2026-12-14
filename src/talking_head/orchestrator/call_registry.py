"""Typed registry of live calls (`CallSession` instances) for HTTP routes and background tasks.

Replaces the untyped `active_sessions: dict[str, dict[str, Any]]` bag so routes, background
preloads, tuning, WebRTC signalling, and tests interact with live calls through explicit methods.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from typing import Any

from talking_head.background import ThrottledWarning
from talking_head.config import AppConfig
from talking_head.vision_geometry import VisionGeometry

logger = logging.getLogger(__name__)


class CallRegistry:
    """Thread-affine (event-loop) directory of active live calls keyed by WebSocket `session_id`."""

    def __init__(self) -> None:
        self._sessions: dict[str, Any] = {}
        self.broadcast_failed = ThrottledWarning(logger, "Broadcast to a live session failed")
        self.dreamed_ephemeral_turn_ids: set[str] = set()
        self._closing_db_sessions: dict[str, asyncio.Event] = {}

    def register(self, session_id: str, session: Any) -> None:
        self._sessions[session_id] = session

    def unregister(self, session_id: str) -> Any | None:
        return self._sessions.pop(session_id, None)

    def get(self, session_id: str) -> Any | None:
        return self._sessions.get(session_id)

    def all(self) -> list[Any]:
        return list(self._sessions.values())

    def items(self) -> list[tuple[str, Any]]:
        return list(self._sessions.items())

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, session_id: object) -> bool:
        return session_id in self._sessions

    def mark_db_session_closing(self, db_session_id: str) -> None:
        """Block reconnect resume on `db_session_id` until `_cleanup()` finishes `conversation.end()`."""
        clean = str(db_session_id or "").strip()
        if clean and clean not in self._closing_db_sessions:
            self._closing_db_sessions[clean] = asyncio.Event()

    def unmark_db_session_closing(self, db_session_id: str) -> None:
        clean = str(db_session_id or "").strip()
        ev = self._closing_db_sessions.pop(clean, None)
        if ev is not None:
            ev.set()

    async def wait_db_session_closed(self, db_session_id: str, *, timeout: float = 2.0) -> bool:
        """Wait briefly for an in-flight disconnect cleanup on `db_session_id` before resuming."""
        clean = str(db_session_id or "").strip()
        ev = self._closing_db_sessions.get(clean)
        if ev is None:
            return True
        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout)
            return True
        except TimeoutError:
            return clean not in self._closing_db_sessions

    async def wait_all_closed(self, *, timeout: float = 1.5) -> None:
        """Await any in-flight CallSession cleanups before DB shutdown purge/close."""
        events = list(self._closing_db_sessions.values())
        if not events:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*(ev.wait() for ev in events), return_exceptions=True),
                timeout=timeout,
            )
        except TimeoutError:
            pass

    def active_and_closing_db_session_ids(self) -> set[str]:
        """All DB session IDs currently owned by active calls or finishing disconnect cleanup."""
        ids = set(self._closing_db_sessions.keys())
        for sess in self._sessions.values():
            conv = getattr(sess, "conversation", None)
            if conv is not None and conv.db_session_created and conv.db_session_id:
                ids.add(str(conv.db_session_id))
            elif getattr(sess, "db_session_id", None):
                ids.add(str(sess.db_session_id))
        return ids

    def prune_dreamed_ephemeral_ids(
        self, turn_ids: Iterable[str] = (), *, max_size: int = 4096
    ) -> None:
        """Discard deleted turn IDs and cap long-lived process set size."""
        for tid in turn_ids:
            self.dreamed_ephemeral_turn_ids.discard(str(tid))
        while len(self.dreamed_ephemeral_turn_ids) > max_size:
            self.dreamed_ephemeral_turn_ids.pop()

    def has_active_db_session(self, db_session_id: str) -> bool:
        """True when any connected or closing call currently owns `db_session_id`."""
        clean = str(db_session_id or "").strip()
        if not clean:
            return False
        if clean in self._closing_db_sessions:
            return True
        return any(
            str(getattr(sess, "db_session_id", "") or "") == clean
            for sess in self._sessions.values()
        )

    def active_character_version_ids(self, character_id: str) -> set[str]:
        """Return `character_version_id`s currently pinned by connected live calls for `character_id`."""
        clean_cid = str(character_id or "").strip()
        if not clean_cid:
            return set()
        out: set[str] = set()
        for sess in self._sessions.values():
            if str(getattr(sess, "character_id", "") or "") == clean_cid:
                vid = getattr(sess, "character_version_id", None)
                if vid:
                    out.add(str(vid))
        return out

    async def close_all(self, *, code: int = 1012, reason: str = "server_shutdown") -> None:
        """Close every active call WebSocket concurrently before lifespan teardown."""
        coros = []
        for sess in list(self._sessions.values()):
            close_fn = getattr(sess, "close_ws", None)
            if callable(close_fn):
                coros.append(close_fn(code=code, reason=reason))
        if coros:
            await asyncio.gather(*coros, return_exceptions=True)

    def any_busy(self) -> bool:
        """True if any live call currently has a turn in progress."""
        return any(
            bool(getattr(getattr(sess, "manager", None), "is_busy", False))
            for sess in self._sessions.values()
        )

    def set_vision_geometry(self, geom: VisionGeometry) -> None:
        """Push refreshed model vision geometry onto every active call's TurnManager."""
        for sess in list(self._sessions.values()):
            mgr = getattr(sess, "manager", None)
            if mgr is not None and hasattr(mgr, "set_vision_geometry"):
                mgr.set_vision_geometry(geom)

    async def broadcast(self, event: dict[str, Any]) -> None:
        """Send an event to every live call; throttle repeated transport errors."""
        for sess in list(self._sessions.values()):
            emit_fn = getattr(sess, "emit", None)
            if emit_fn is None:
                continue
            try:
                await emit_fn(event)
            except Exception as exc:
                self.broadcast_failed(exc)

    async def sync_character(self, character_id: str) -> int:
        """Refresh active calls currently talking to `character_id` after a Workshop save."""
        refreshed = 0
        for sid, sess in list(self._sessions.items()):
            refresh_fn = getattr(sess, "apply_character_refresh", None)
            if refresh_fn is None:
                continue
            try:
                if await refresh_fn(character_id):
                    refreshed += 1
            except Exception as exc:
                logger.warning(
                    "Live session refresh failed session=%s char=%s: %s",
                    sid,
                    character_id,
                    exc,
                )
        return refreshed

    async def rotate_deleted(self, target_ids: set[str]) -> None:
        """Rotate any live call whose persisted DB session row is being deleted."""
        if not target_ids:
            return
        for sess in list(self._sessions.values()):
            rotator = getattr(sess, "rotate_if_deleted", None)
            if callable(rotator):
                try:
                    await rotator(target_ids)
                except Exception as exc:
                    logger.warning("Failed to rotate live session after delete: %s", exc)

    async def apply_tuned_knobs(
        self,
        session_knobs: dict[str, str],
        before: dict[str, Any],
        config: AppConfig,
    ) -> None:
        """Propagate newly tuned config knobs to live calls that have not overridden them."""
        for sid, sess in list(self._sessions.items()):
            mgr = getattr(sess, "manager", None)
            if mgr is None:
                continue
            changed_knobs: set[str] = set()
            for knob, sec in session_knobs.items():
                now_val = getattr(getattr(config, sec), knob)
                if now_val != before[knob] and getattr(mgr, knob) == before[knob]:
                    setattr(mgr, knob, now_val)
                    changed_knobs.add(knob)
            if (
                changed_knobs & {"first_chunk_min_chars", "chunk_min_chars", "chunk_max_chars"}
                and hasattr(mgr, "chunk_max_chars")
                and hasattr(mgr, "chunk_min_chars")
                and hasattr(mgr, "first_chunk_min_chars")
            ):
                mgr.chunk_max_chars = max(
                    int(mgr.chunk_max_chars),
                    int(mgr.chunk_min_chars),
                    int(mgr.first_chunk_min_chars),
                )
            if "reasoning_effort" in changed_knobs and not getattr(mgr, "is_busy", False):
                prewarm = getattr(mgr, "schedule_system_prewarm", None)
                if callable(prewarm):
                    prewarm()
            emit_config = getattr(sess, "emit_config", None)
            if emit_config is not None:
                try:
                    await emit_config()
                except Exception as exc:
                    logger.warning("Failed to push tuned config to session=%s: %s", sid, exc)

    def collect_ephemeral_turns(
        self, profile_id: str, character_id: str
    ) -> tuple[list[dict[str, Any]], list[tuple[Callable[[list[str]], None], list[str]]]]:
        """Collect undreamed RAM-only turns across live calls for one `(profile, character)`."""
        turns: list[dict[str, Any]] = []
        mark_callbacks: list[tuple[Callable[[list[str]], None], list[str]]] = []
        for sess in list(self._sessions.values()):
            if str(getattr(sess, "profile_id", "") or "") != profile_id:
                continue
            peeker = getattr(sess, "peek_ephemeral_turns", None)
            marker = getattr(sess, "mark_ephemeral_turns_dreamed", None)
            if callable(peeker):
                picked = peeker(character_id)
                if picked:
                    turns.extend(picked)
                    if callable(marker):
                        mark_callbacks.append((marker, [str(t["id"]) for t in picked]))
        return turns, mark_callbacks

    def active_db_session_ids(
        self, profile_id: str, *, character_id: str | None = None
    ) -> set[str]:
        """Return persisted DB session IDs currently active for `profile_id` (optionally filtered)."""
        ids: set[str] = set()
        for sess in list(self._sessions.values()):
            if str(getattr(sess, "profile_id", "") or "") != profile_id:
                continue
            if character_id is not None and str(getattr(sess, "character_id", "") or "") != character_id:
                continue
            conv = getattr(sess, "conversation", None)
            if conv is not None and conv.save_conversations and conv.db_session_created and conv.db_session_id:
                ids.add(str(conv.db_session_id))
        return ids

    def on_memories_changed(self, character_id: str | None = None) -> None:
        """Notify live calls that saved memories changed (invalidates cache + re-warms if idle)."""
        for sess in list(self._sessions.values()):
            hook = getattr(sess, "on_memories_changed", None)
            if callable(hook):
                hook(character_id)
