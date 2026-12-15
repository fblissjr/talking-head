"""Unit tests for unified logging, correlation IDs, BoundedIdSet, and client wire contracts."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from talking_head.clients.heylook import (
    HeylookMessagesClient,
    MockHeylookClient,
    VOICE_NAME_RE,
)
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import HTTPSTTClient, MockSTTClient, STTResult
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient, TTSAudioChunk
from talking_head.config import HeylookConfig, STTConfig, TTSConfig
from talking_head.logging_setup import configure_logging, normalize_log_level, uvicorn_log_level
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.protocol import BoundedIdSet, DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend


def test_configure_logging_file_and_level_normalization(tmp_path: Path) -> None:
    assert normalize_log_level("warn") == "WARNING"
    assert normalize_log_level("not-a-level") == "INFO"
    assert uvicorn_log_level("DEBUG") == "debug"

    root = logging.getLogger("talking_head")
    orig_handlers = list(root.handlers)
    orig_level = root.level
    orig_propagate = root.propagate
    log_file = tmp_path / "logs" / "test_orch.log"
    try:
        log = configure_logging(level="DEBUG", log_file=log_file, component="test-orch")
        log.debug("debug line visible")
        log.info("info line visible")
        for h in root.handlers:
            h.flush()

        text = log_file.read_text(encoding="utf-8")
        assert "Logging configured (component=test-orch, level=DEBUG" in text
        assert "debug line visible" in text
        assert "info line visible" in text
    finally:
        for h in list(root.handlers):
            if h not in orig_handlers:
                root.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        root.handlers[:] = orig_handlers
        root.setLevel(orig_level)
        root.propagate = orig_propagate


def test_bounded_id_set_evicts_oldest() -> None:
    seen = BoundedIdSet(maxlen=3)
    seen.add("a")
    seen.add("b")
    seen.add("c")
    assert "a" in seen and "b" in seen and "c" in seen

    # Re-adding an existing item should not bloat past maxlen
    seen.add("b")
    assert len(seen) == 3

    seen.add("d")
    assert len(seen) == 3
    assert "a" not in seen
    assert "b" in seen and "c" in seen and "d" in seen

    seen.discard("c")
    assert "c" not in seen
    assert len(seen) == 2


def test_turn_manager_correlates_request_ids_and_metrics() -> None:
    async def run() -> None:
        recorded_stt_req_ids: list[str | None] = []
        recorded_llm_req_ids: list[str | None] = []
        recorded_tts_req_ids: list[str | None] = []
        finished_payloads: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []

        class SpySTT(MockSTTClient):
            async def transcribe(
                self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
            ) -> STTResult:
                recorded_stt_req_ids.append(request_id)
                return STTResult(
                    text="Explain inertia briefly.",
                    latency_ms=4.0,
                    backend="mock",
                    model="mock-stt",
                    request_id=request_id,
                )

        class SpyLLM(MockHeylookClient):
            async def stream_turn(self, **kwargs: Any):  # type: ignore[override]
                recorded_llm_req_ids.append(kwargs.get("request_id"))
                async for ev in super().stream_turn(**kwargs):
                    yield ev

        class SpyTTS(MockTTSClient):
            async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
                recorded_tts_req_ids.append(kwargs.get("request_id"))
                async for ch in super().synthesize_stream(text, **kwargs):
                    yield ch

        async def emit(ev: dict[str, Any]) -> None:
            events.append(ev)

        async def on_done(payload: dict[str, Any]) -> None:
            finished_payloads.append(payload)

        renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))

        mgr = TurnManager(
            llm=SpyLLM(token_delay_s=0.002),
            stt=SpySTT(),
            tts=SpyTTS(sample_rate=24000, chunk_ms=160),
            renderer=renderer,
            emit=emit,
            on_turn_finished=on_done,
        )
        await renderer.connect(mgr.on_renderer_frame)

        pcm = (np.zeros(3200, dtype=np.int16)).tobytes()
        turn_id = await mgr.start_audio_turn(pcm, sample_rate=16000)
        metrics = await mgr.wait_active_turn()
        assert metrics is not None

        assert recorded_stt_req_ids == [f"th-{turn_id}-stt"]
        assert recorded_llm_req_ids == [f"th-{turn_id}-llm"]
        assert len(recorded_tts_req_ids) >= 1
        assert recorded_tts_req_ids[0] == f"th-{turn_id}-tts-c0"

        complete_events = [e for e in events if e.get("type") == "turn_complete"]
        assert len(complete_events) == 1
        m = complete_events[0]["metrics"]
        assert m["heylook_stt_req_id"] == f"th-{turn_id}-stt"
        assert m["heylook_request_id"] == f"th-{turn_id}-llm"
        assert m["heylook_tts_req_ids"][0] == f"th-{turn_id}-tts-c0"
        assert m["e2e_turn_ms"] is not None and m["e2e_turn_ms"] >= 0.0

        assert len(finished_payloads) == 1
        assert finished_payloads[0]["turn_id"] == turn_id
        assert finished_payloads[0]["status"] == "completed"

        await renderer.aclose()

    asyncio.run(run())


def test_http_tts_eager_chunk1_80ms_and_knobs() -> None:
    async def run() -> None:
        captured_headers: dict[str, str] = {}
        captured_body: dict[str, Any] = {}

        # Emit 400ms of PCM16 at 24kHz (19200 bytes) in 160ms slices -> verifies chunk 1 flushes at 80ms (3840 B)
        sr = 24000
        total_samples = int(sr * 0.40)
        pcm_all = (np.arange(total_samples, dtype=np.int16) % 500).tobytes()

        cfg = TTSConfig(
            backend="heylook_audio",
            base_url="http://heylook.test:8080",
            api_key="hlk-test",
            model="qwen3-tts",
            voice="vivian",
            sample_rate=sr,
        )
        client = HTTPTTSClient(cfg)

        # Deliver small TCP pieces (960 B = 20 ms each) via AsyncByteStream so buffering/flush sizes are tested
        class PacedStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for i in range(0, len(pcm_all), 960):
                    yield pcm_all[i : i + 960]

        def stream_handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_headers, captured_body
            captured_headers = dict(request.headers)
            captured_body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, stream=PacedStream())

        await client._client.aclose()
        client._client = httpx.AsyncClient(
            base_url="http://heylook.test:8080",
            headers={"x-api-key": "hlk-test"},
            transport=httpx.MockTransport(stream_handler),
        )

        chunks: list[TTSAudioChunk] = []
        async for ch in client.synthesize_stream(
            "Hello there.",
            request_id="th-turn9-tts-c0",
            language="en",
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
            streaming_interval=0.16,
        ):
            chunks.append(ch)
        await client.aclose()

        assert captured_headers.get("x-request-id") == "th-turn9-tts-c0"
        assert captured_headers.get("x-api-key") == "hlk-test"
        assert captured_body["language"] == "en"
        assert captured_body["temperature"] == 0.7
        assert captured_body["top_p"] == 0.9
        assert captured_body["repetition_penalty"] == 1.05
        assert captured_body["streaming_interval"] == 0.16

        # Chunk 1 target is ~80ms = 24000 * 2 * 0.08 = 3840 bytes; chunk 2 is ~160ms = 7680 bytes
        assert len(chunks) == 3
        assert len(chunks[0].pcm16) == int(sr * 2 * 0.08)
        assert len(chunks[1].pcm16) == int(sr * 2 * 0.16)
        assert sum(len(c.pcm16) for c in chunks) == len(pcm_all)

    asyncio.run(run())


def test_http_stt_resamples_to_16k_and_forwards_request_id() -> None:
    async def run() -> None:
        captured_headers: dict[str, str] = {}
        captured_body = b""

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_headers, captured_body
            captured_headers = dict(request.headers)
            captured_body = request.content
            return httpx.Response(200, json={"text": "hello from 48k mic"})

        client = HTTPSTTClient(
            STTConfig(
                backend="heylook_audio",
                base_url="http://heylook.test:8080",
                api_key="hlk-test",
                model="parakeet-tdt-0.6b-v3",
            )
        )
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            base_url="http://heylook.test:8080",
            headers={"x-api-key": "hlk-test"},
            transport=httpx.MockTransport(handler),
        )

        # 0.5s at 48kHz -> should resample to 0.5s at 16kHz inside WAV
        pcm_48k = (np.sin(np.linspace(0, 10, 24000)) * 5000).astype(np.int16).tobytes()
        res = await client.transcribe(pcm_48k, sample_rate=48000, request_id="th-t1-stt")
        await client.aclose()

        assert res.text == "hello from 48k mic"
        assert res.request_id == "th-t1-stt"
        assert captured_headers.get("x-request-id") == "th-t1-stt"
        # Resampled WAV at 16kHz for 0.5s is ~16KB (vs ~48KB if unresampled)
        assert 15000 < len(captured_body) < 20000

    asyncio.run(run())


def test_heylook_voice_registry_and_warm_vision() -> None:
    assert VOICE_NAME_RE.match("socrates_warm-1")
    assert not VOICE_NAME_RE.match("../bad name")

    async def run() -> None:
        requests_seen: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests_seen.append((request.method, str(request.url)))
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": []})
            return httpx.Response(200, json={"status": "ok", "name": "atlas_v1"})

        client = HeylookMessagesClient(HeylookConfig(backend="heylook_messages", base_url="http://heylook.test:8080"))
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            base_url="http://heylook.test:8080",
            transport=httpx.MockTransport(handler),
        )

        with pytest.raises(ValueError, match="Invalid voice name"):
            await client.register_voice("qwen3-tts-base", "bad name!", b"RIFF...")

        reg = await client.register_voice("qwen3-tts-base", "atlas_v1", b"RIFFfakewav", ref_text="Hello.")
        assert reg["name"] == "atlas_v1"

        await client.delete_voice("qwen3-tts-base", "atlas_v1")
        await client.load_model("qwen4-35b", warm=True, warm_vision=True)
        await client.aclose()

        assert any(m == "POST" and u.endswith("/v1/audio/voices") for m, u in requests_seen)
        assert any(m == "DELETE" and u.endswith("/v1/audio/voices/atlas_v1") for m, u in requests_seen)
        assert any(m == "POST" and "warm=true" in u and "warm_vision=true" in u for m, u in requests_seen)

    asyncio.run(run())


def test_heylook_delete_voice_legacy_fallback() -> None:
    async def run() -> None:
        paths_seen: list[str] = []

        def handler_405(request: httpx.Request) -> httpx.Response:
            paths_seen.append(request.url.path)
            if request.url.path == "/v1/audio/voices/atlas_v1" and request.method == "DELETE":
                return httpx.Response(405, json={"error": {"message": "method not allowed"}})
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": []})
            return httpx.Response(200, json={"deleted": True})

        client = HeylookMessagesClient(HeylookConfig(backend="heylook_messages", base_url="http://heylook.test:8080"))
        await client._client.aclose()
        client._client = httpx.AsyncClient(
            base_url="http://heylook.test:8080",
            transport=httpx.MockTransport(handler_405),
        )
        await client.delete_voice("qwen3-tts-base", "atlas_v1")
        assert paths_seen[:2] == ["/v1/audio/voices/atlas_v1", "/v1/audio/voices/qwen3-tts-base/atlas_v1"]

        # Known pre-2.0.429 server skips global route and calls legacy route directly.
        paths_seen.clear()
        client.server_version = "2.0.428"
        await client.delete_voice("qwen3-tts-base", "atlas_v1")
        await client.aclose()
        assert paths_seen[0] == "/v1/audio/voices/qwen3-tts-base/atlas_v1"

    asyncio.run(run())
