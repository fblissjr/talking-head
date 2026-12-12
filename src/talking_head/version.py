"""Which code a running process is: its git commit, worked out from the code's own location.

The bench used to record the commit of the checkout it ran from, which is not the server's code
when the server runs from another copy. The server now reports this instead.

`TALKING_HEAD_CODE_VERSION` names the code when it is not in a git checkout (a copy made with
`git archive`, say).
"""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

CODE_VERSION_ENV = "TALKING_HEAD_CODE_VERSION"


def _git(where: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(where), *args], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip()


@lru_cache(maxsize=1)
def code_version() -> dict[str, Any]:
    """`{"commit": ..., "dirty": ..., "source": "env" | "git" | "unknown"}` for this process's code."""
    named = os.environ.get(CODE_VERSION_ENV, "").strip()
    if named:
        return {"commit": named, "dirty": None, "source": "env"}
    here = Path(__file__).resolve().parent
    commit = _git(here, "rev-parse", "--short", "HEAD")
    if not commit:
        return {"commit": None, "dirty": None, "source": "unknown"}
    status = _git(here, "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status), "source": "git"}
