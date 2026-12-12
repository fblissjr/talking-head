"""Shared helpers for talking-head tests (WS event draining, app/session access)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def recv_until(
    ws: Any,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    max_msgs: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Receive JSON messages from a TestClient WebSocket until `predicate` matches.

    Raises AssertionError with a compact type summary if `max_msgs` are exhausted so
    tests never silently pass on missing events or dump megabytes of JPEG base64.
    """
    seen: list[dict[str, Any]] = []
    for _ in range(max_msgs):
        ev = ws.receive_json()
        seen.append(ev)
        if predicate(ev):
            return ev, seen
    types = [str(e.get("type")) for e in seen[:30]]
    suffix = f" (+{len(seen) - 30} more)" if len(seen) > 30 else ""
    raise AssertionError(
        f"Did not receive matching WS event within {max_msgs} messages; saw types={types}{suffix}"
    )


def recv_type(
    ws: Any,
    msg_type: str,
    *,
    max_msgs: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Receive JSON messages from a TestClient WebSocket until `ev.get('type') == msg_type`."""
    return recv_until(ws, lambda e: e.get("type") == msg_type, max_msgs=max_msgs)
