"""Background work that can't fail silently.

`spawn` starts a fire-and-forget task, keeps a reference so it isn't garbage-collected
mid-flight, and logs its failure with a traceback when it ends with an error. Nothing awaits
these tasks, so without it an error would surface only as asyncio's "Task exception was never
retrieved", at garbage-collection time if at all (docs/FOUNDATION_PLAN.md, F1 to F6).

`ThrottledWarning` is for failures on per-frame or per-message paths: the first one is logged
in full, then at most one line per interval with a count of what was suppressed, so a
persistent fault is visible without flooding the log.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Coroutine
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Strong references to running background tasks: the event loop holds tasks only weakly.
_live: set[asyncio.Task[Any]] = set()


def spawn(coro: Coroutine[Any, Any, T], *, name: str) -> asyncio.Task[T]:
    """Start `coro` as a background task whose failure is logged, not lost."""
    task = asyncio.create_task(coro, name=name)
    _live.add(task)
    task.add_done_callback(_finished)
    return task


def _finished(task: asyncio.Task[Any]) -> None:
    _live.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("Background task %s failed", task.get_name(), exc_info=exc)


class ThrottledWarning:
    """A warning logged at most once per `interval_s`, counting what it suppressed."""

    def __init__(self, log: logging.Logger, message: str, *, interval_s: float = 60.0) -> None:
        self._log = log
        self._message = message
        self._interval_s = interval_s
        self._last = float("-inf")
        self._suppressed = 0

    def __call__(self, exc: BaseException | None = None) -> None:
        now = time.monotonic()
        if now - self._last < self._interval_s:
            self._suppressed += 1
            return
        first = self._last == float("-inf")
        suffix = f" ({self._suppressed} more since the last report)" if self._suppressed else ""
        detail = f": {exc}" if exc is not None else ""
        # The traceback once; afterwards the line is enough to see it is still happening.
        self._log.warning(
            "%s%s%s", self._message, detail, suffix, exc_info=exc if first and exc else None
        )
        self._last = now
        self._suppressed = 0
