"""A key set once under [heylook] is used by the live speech clients too."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from talking_head.clients import stt as stt_mod
from talking_head.clients import tts as tts_mod
from talking_head.clients.stt import HTTPSTTClient, create_stt_client
from talking_head.clients.tts import HTTPTTSClient, create_tts_client
from talking_head.config import AppConfig, STTConfig, TTSConfig
from talking_head.orchestrator import app as app_mod


def _key(client: Any) -> str | None:
    return client._client.headers.get("x-api-key")


async def test_heylook_key_is_the_fallback_for_speech_clients() -> None:
    stt = create_stt_client(
        STTConfig(backend="heylook_audio", base_url="http://heylook.test"),
        fallback_api_key="from-heylook-section",
    )
    tts = create_tts_client(
        TTSConfig(backend="heylook_audio", base_url="http://heylook.test"),
        fallback_api_key="from-heylook-section",
    )
    try:
        assert isinstance(stt, HTTPSTTClient) and isinstance(tts, HTTPTTSClient)
        assert _key(stt) == "from-heylook-section"
        assert _key(tts) == "from-heylook-section"
    finally:
        await stt.aclose()
        await tts.aclose()


async def test_a_section_key_wins_and_other_servers_never_get_the_heylook_key() -> None:
    own = HTTPTTSClient(
        TTSConfig(backend="heylook_audio", base_url="http://heylook.test", api_key="own-key"),
        fallback_api_key="from-heylook-section",
    )
    other = HTTPSTTClient(
        STTConfig(backend="openai_compat", base_url="http://elsewhere.test"),
        fallback_api_key="from-heylook-section",
    )
    try:
        assert _key(own) == "own-key"
        assert _key(other) is None
    finally:
        await own.aclose()
        await other.aclose()


def test_the_app_hands_the_heylook_key_to_both_speech_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, tuple[str, str]] = {}

    def record(name: str, real: Any) -> Any:
        def factory(
            config: Any,
            *,
            fallback_api_key: str = "",
            fallback_api_key_file: str = "",
            http_client: Any = None,
        ) -> Any:
            seen[name] = (fallback_api_key, fallback_api_key_file)
            return real(
                config,
                fallback_api_key=fallback_api_key,
                fallback_api_key_file=fallback_api_key_file,
                http_client=http_client,
            )

        return factory

    monkeypatch.setattr(app_mod, "create_stt_client", record("stt", stt_mod.create_stt_client))
    monkeypatch.setattr(app_mod, "create_tts_client", record("tts", tts_mod.create_tts_client))
    cfg = AppConfig().with_mock_mode()
    cfg.heylook.api_key = "from-heylook-section"
    cfg.heylook.api_key_file = "/tmp/fake-key-file"
    app_mod.create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    assert seen == {
        "stt": ("from-heylook-section", "/tmp/fake-key-file"),
        "tts": ("from-heylook-section", "/tmp/fake-key-file"),
    }
