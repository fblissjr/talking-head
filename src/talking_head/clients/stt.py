"""Pluggable Speech-to-Text (STT) clients.

Supports:
- `heylook_audio` / `openai_compat`: POST /v1/audio/transcriptions (multipart WAV)
  which works directly against `mlx-audio` servers, `whisper.cpp`, or the
  proposed heylookitsanllm audio endpoint (docs/HEYLOOK_AUDIO_SPEC.md).
- `mock`: instant deterministic transcript for zero-dep pipeline testing.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Protocol

import httpx

from talking_head.audio_utils import pcm16_to_wav_bytes, resample_pcm16_bytes
from talking_head.clients.heylook import build_heylook_headers
from talking_head.config import STTConfig

logger = logging.getLogger(__name__)


@dataclass
class STTResult:
    text: str
    latency_ms: float
    backend: str
    model: str
    request_id: str | None = None


class STTClient(Protocol):
    async def transcribe(
        self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
    ) -> STTResult: ...

    async def abort_request(self, request_id: str) -> bool: ...

    async def aclose(self) -> None: ...


class HTTPSTTClient:
    """Calls POST {base_url}/v1/audio/transcriptions (heylook / mlx-audio / OpenAI)."""

    def __init__(self, config: STTConfig, *, fallback_api_key: str = "") -> None:
        self._cfg = config
        headers = build_heylook_headers(
            config.api_key, backend=config.backend, fallback_api_key=fallback_api_key
        )
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(connect=5.0, read=config.timeout_seconds, write=10.0, pool=5.0),
        )

    async def transcribe(
        self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
    ) -> STTResult:
        t0 = time.perf_counter()
        req_id = request_id or f"th-stt-{uuid.uuid4().hex[:10]}"
        pcm_16k = resample_pcm16_bytes(pcm16, sample_rate, 16000) if sample_rate != 16000 else pcm16
        wav_bytes = pcm16_to_wav_bytes(pcm_16k, sample_rate=16000)
        files = {"file": ("utterance.wav", wav_bytes, "audio/wav")}
        data = {"model": self._cfg.model, "language": self._cfg.language}
        logger.debug(
            "STT request req=%s model=%s src_sr=%d wav_bytes=%d",
            req_id,
            self._cfg.model,
            sample_rate,
            len(wav_bytes),
        )
        resp = await self._client.post(
            "/v1/audio/transcriptions",
            files=files,
            data=data,
            headers={"X-Request-ID": req_id},
        )
        if resp.status_code >= 400:
            logger.error("STT failed req=%s status=%d body=%s", req_id, resp.status_code, resp.text[:300])
            raise RuntimeError(
                f"STT {self._cfg.base_url}/v1/audio/transcriptions failed "
                f"({resp.status_code}): {resp.text[:400]}"
            )
        body = resp.json()
        text = (body.get("text") or "").strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("STT done req=%s latency_ms=%.1f chars=%d", req_id, latency_ms, len(text))
        return STTResult(
            text=text,
            latency_ms=latency_ms,
            backend=self._cfg.backend,
            model=self._cfg.model,
            request_id=req_id,
        )

    async def abort_request(self, request_id: str) -> bool:
        """Send server-side cancel via DELETE /v1/requests/{id} (supported by heylook)."""
        if self._cfg.backend != "heylook_audio" or not request_id:
            return False
        try:
            resp = await self._client.delete(f"/v1/requests/{request_id}", timeout=2.0)
            logger.info("STT abort req=%s status=%d", request_id, resp.status_code)
            return resp.status_code < 400
        except httpx.HTTPError as exc:
            logger.warning("STT abort failed req=%s err=%s", request_id, exc)
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


class MockSTTClient:
    """Zero-dep mock STT that converts audio duration into a realistic test utterance."""

    def __init__(self, canned_text: str | None = None) -> None:
        self._canned = canned_text
        self._counter = 0
        self.last_request_id: str | None = None
        self.aborted_request_ids: list[str] = []

    async def transcribe(
        self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
    ) -> STTResult:
        t0 = time.perf_counter()
        self.last_request_id = request_id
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
            request_id=request_id,
        )

    async def abort_request(self, request_id: str) -> bool:
        self.aborted_request_ids.append(request_id)
        return True

    async def aclose(self) -> None:
        return None


def create_stt_client(config: STTConfig, *, fallback_api_key: str = "") -> STTClient:
    """`fallback_api_key` is `[heylook].api_key`: used when `[stt]` has no key of its own
    and the backend is the heylook server."""
    if config.backend == "mock":
        return MockSTTClient()
    return HTTPSTTClient(config, fallback_api_key=fallback_api_key)
