"""Suite-wide isolation: no test may read or write the developer's real data directory."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the default data directory at a per-test temp dir.

    `create_orchestrator_app` falls back to `./data` when a test builds an `AppConfig()`
    with a non-mock LLM backend and passes no `data_dir`. Without this, such a test opens
    the real SQLite database: it inherits whatever characters the developer edited and
    leaves session rows behind.
    """
    monkeypatch.setenv("TALKING_HEAD_DATA_DIR", str(tmp_path_factory.mktemp("th_data")))
