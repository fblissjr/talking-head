"""Pushing changes made over HTTP to the calls that are live."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

from talking_head.background import ThrottledWarning
from talking_head.orchestrator.services import AppServices

logger = logging.getLogger(__name__)


def build(s: AppServices) -> SimpleNamespace:
    """The helpers, bound to one app's services."""
    active_sessions = s.active_sessions

    broadcast_failed = ThrottledWarning(logger, "Broadcast to a live session failed")

    async def _broadcast(event: dict[str, Any]) -> None:
        for sess in list(active_sessions.values()):
            emit_fn = sess.get("emit")
            if emit_fn is not None:
                try:
                    await emit_fn(event)
                except Exception as exc:
                    broadcast_failed(exc)

    async def _sync_live_sessions_for_character(character_id: str) -> int:
        """Refresh active call sessions currently talking to `character_id` after a Studio edit."""
        refreshed = 0
        for sid, sess in list(active_sessions.items()):
            refresh_fn = sess.get("apply_character_refresh")
            if refresh_fn is None:
                continue
            try:
                if await refresh_fn(character_id):
                    refreshed += 1
            except Exception as exc:
                logger.warning("Live session refresh failed session=%s char=%s: %s", sid, character_id, exc)
        return refreshed

    async def _rotate_deleted_live_sessions(target_ids: set[str]) -> None:
        if not target_ids:
            return
        for sess in list(active_sessions.values()):
            rotator = sess.get("rotate_if_deleted")
            if callable(rotator):
                try:
                    await rotator(target_ids)
                except Exception as exc:
                    logger.warning("Failed to rotate live session after delete: %s", exc)

    return SimpleNamespace(
        broadcast_failed=broadcast_failed,
        _broadcast=_broadcast,
        _sync_live_sessions_for_character=_sync_live_sessions_for_character,
        _rotate_deleted_live_sessions=_rotate_deleted_live_sessions,
    )
