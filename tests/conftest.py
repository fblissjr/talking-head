"""Suite-wide isolation and fast mock defaults."""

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


@pytest.fixture(autouse=True)
def _fast_mocks(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable real-time demo sleeps in mock backends unless marked `realtime_mocks`.

    CLI `--mock` runs keep their natural real-time pacing defaults. Tests that replay
    live audio mid-reply (e.g. `test_bench.py`) opt back in with `@pytest.mark.realtime_mocks`.
    """
    if "realtime_mocks" in request.keywords:
        return

    from talking_head.clients.heylook import MockHeylookClient
    from talking_head.clients.tts import MockTTSClient
    from talking_head.renderer.mock_backend import MockAvatarBackend

    monkeypatch.setattr(MockHeylookClient, "DEFAULT_TOKEN_DELAY_S", 0.0)
    monkeypatch.setattr(MockTTSClient, "DEFAULT_CHUNK_DELAY_S", 0.0)
    monkeypatch.setattr(MockTTSClient, "DEFAULT_MAX_DURATION_S", 0.32)
    monkeypatch.setattr(MockAvatarBackend, "PACE_REALTIME", False)
