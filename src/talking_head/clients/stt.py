"""Pluggable Speech-to-Text (STT) clients.

Supports:
- `heylook_audio` / `openai_compat`: POST /v1/audio/transcriptions (multipart WAV)
  which works directly against `mlx-audio` servers, `whisper.cpp`, or the
  proposed heylookitsanllm audio endpoint (docs/HEYLOOK_AUDIO_SPEC.md).
- `mock`: instant deterministic transcript for zero-dep pipeline testing.
"""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass
from typing import Protocol

import httpx

from talking_head.config import STTConfig


@dataclass
class STTResult:
    text: str
    latency_ms: float
    backend: str
    model: str


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit little-endian PCM in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


class STTClient(Protocol):
    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> STTResult: ...

    async def aclose(self) -> None: ...


class HTTPSTTClient:
    """Calls POST {base_url}/v1/audio/transcriptions (heylook / mlx-audio / OpenAI)."""

    def __init__(self, config: STTConfig) -> None:
        self._cfg = config
        headers: dict[str, str] = {}
        if config.api_key:
            headers["x-api-key"] = config.api_key
        elif config.backend == "heylook_audio":
            from talking_head.clients.heylook import resolve_heylook_api_key

            key = resolve_heylook_api_key()
            if key:
                headers["x-api-key"] = key
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(connect=5.0, read=config.timeout_seconds, write=10.0, pool=5.0),
        )

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> STTResult:
        t0 = time.perf_counter()
        wav_bytes = pcm16_to_wav_bytes(pcm16, sample_rate=sample_rate)
        files = {"file": ("utterance.wav", wav_bytes, "audio/wav")}
        data = {"model": self._cfg.model, "language": self._cfg.language}
        resp = await self._client.post("/v1/audio/transcriptions", files=files, data=data)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"STT {self._cfg.base_url}/v1/audio/transcriptions failed "
                f"({resp.status_code}): {resp.text[:400]}"
            )
        body = resp.json()
        text = (body.get("text") or "").strip()
        return STTResult(
            text=text,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self._cfg.backend,
            model=self._cfg.model,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class MockSTTClient:
    """Zero-dep mock STT that converts audio duration into a realistic test utterance."""

    def __init__(self, canned_text: str | None = None) -> None:
        self._canned = canned_text
        self._counter = 0

    async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> STTResult:
        t0 = time.perf_counter()
        duration_s = len(pcm16) / (sample_rate * 2) if sample_rate > 0 else 0.0
        self._counter += 1
        text = self._canned or (
            f"Testing voice input number {self._counter} ({duration_s:.1f} seconds of audio)"
        )
        return STTResult(
            text=text,
            latency_ms=(time.perf_counter() - t0) * 1000.0 + 18.0,
            backend="mock",
            model="mock-stt",
        )

    async def aclose(self) -> None:
        return None


def create_stt_client(config: STTConfig) -> STTClient:
    if config.backend == "mock":
        return MockSTTClient()
    return HTTPSTTClient(config)
