"""Pushing changes made over HTTP to the calls that are live (delegates to `CallRegistry`)."""

from __future__ import annotations

from types import SimpleNamespace

from talking_head.orchestrator.services import AppServices


def build(s: AppServices) -> SimpleNamespace:
    """The helpers, bound to one app's `CallRegistry`."""
    calls = s.calls
    return SimpleNamespace(
        broadcast_failed=calls.broadcast_failed,
        _broadcast=calls.broadcast,
        _sync_live_sessions_for_character=calls.sync_character,
        _rotate_deleted_live_sessions=calls.rotate_deleted,
    )
