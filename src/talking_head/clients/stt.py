"""Pluggable Speech-to-Text (STT) clients.

Supports:
- `heylook_audio` / `openai_compat`: POST /v1/audio/transcriptions (multipart WAV)
  which works directly against `heylookitsanllm`'s isolated `/v1/audio/*` worker,
  `mlx-audio` servers, or `whisper.cpp`.
- `mock`: instant deterministic transcript for zero-dep pipeline testing.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from talking_head.audio_utils import pcm16_to_wav_bytes, resample_pcm16_bytes
from talking_head.clients.heylook import build_heylook_headers, build_http_async_client
from talking_head.config import STTConfig

logger = logging.getLogger(__name__)


@dataclass
class STTResult:
    text: str
    latency_ms: float
    backend: str
    model: str
    request_id: str | None = None
    duration_s: float | None = None
    acoustics: dict[str, Any] | None = None


class STTClient(Protocol):
    async def transcribe(
        self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
    ) -> STTResult: ...

    async def abort_request(self, request_id: str) -> bool: ...

    async def aclose(self) -> None: ...


class HTTPSTTClient:
    """Calls POST {base_url}/v1/audio/transcriptions (heylook / mlx-audio / OpenAI)."""

    def __init__(
        self,
        config: STTConfig,
        *,
        fallback_api_key: str = "",
        fallback_api_key_file: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._cfg = config
        self._timeout = httpx.Timeout(connect=5.0, read=config.timeout_seconds, write=10.0, pool=5.0)
        if http_client is not None:
            self._client = http_client
            self._owns_client = False
        else:
            headers = build_heylook_headers(
                config.api_key,
                explicit_key_file=config.api_key_file,
                backend=config.backend,
                fallback_api_key=fallback_api_key,
                fallback_api_key_file=fallback_api_key_file,
            )
            self._client = build_http_async_client(
                base_url=config.base_url,
                headers=headers,
                timeout=self._timeout,
            )
            self._owns_client = True

    async def transcribe(
        self, pcm16: bytes, *, sample_rate: int = 16000, request_id: str | None = None
    ) -> STTResult:
        t0 = time.perf_counter()
        req_id = request_id or f"th-stt-{uuid.uuid4().hex[:10]}"
        pcm_16k = resample_pcm16_bytes(pcm16, sample_rate, 16000) if sample_rate != 16000 else pcm16
        wav_bytes = pcm16_to_wav_bytes(pcm_16k, sample_rate=16000)
        files = {"file": ("utterance.wav", wav_bytes, "audio/wav")}
        data: dict[str, str] = {"model": self._cfg.model}
        clean_lang = (self._cfg.language or "").strip()
        if clean_lang:
            data["language"] = clean_lang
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
            timeout=self._timeout,
        )
        if resp.status_code >= 400:
            logger.error("STT failed req=%s status=%d body=%s", req_id, resp.status_code, resp.text[:300])
            raise RuntimeError(
                f"STT {self._cfg.base_url}/v1/audio/transcriptions failed "
                f"({resp.status_code}): {resp.text[:400]}"
            )
        body = resp.json()
        text = (body.get("text") or "").strip()
        raw_dur = body.get("duration_s")
        duration_s = (
            float(raw_dur)
            if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool)
            else None
        )
        raw_ac = body.get("acoustics")
        acoustics = dict(raw_ac) if isinstance(raw_ac, dict) else None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        logger.info("STT done req=%s latency_ms=%.1f chars=%d", req_id, latency_ms, len(text))
        return STTResult(
            text=text,
            latency_ms=latency_ms,
            backend=self._cfg.backend,
            model=self._cfg.model,
            request_id=req_id,
            duration_s=duration_s,
            acoustics=acoustics,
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
            err_detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.warning("STT abort failed req=%s err=%s", request_id, err_detail)
            return False

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class MockSTTClient:
    """Zero-dep mock STT that converts audio duration into a realistic test utterance."""

    def __init__(self, canned_text: str | None = None) -> None:
        self._canned = canned_text
        self._counter = 0
        self.last_request_id: str | None = None
        self.aborted_request_ids: list[str] = []

    @property
    def canned_text(self) -> str | None:
        return self._canned

    @canned_text.setter
    def canned_text(self, value: str | None) -> None:
        self._canned = value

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


def create_stt_client(
    config: STTConfig,
    *,
    fallback_api_key: str = "",
    fallback_api_key_file: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> STTClient:
    """`fallback_api_key` / `fallback_api_key_file` come from `[heylook]` when `[stt]`
    has no key of its own and the backend is `heylook_audio`."""
    if config.backend == "mock":
        return MockSTTClient()
    return HTTPSTTClient(
        config,
        fallback_api_key=fallback_api_key,
        fallback_api_key_file=fallback_api_key_file,
        http_client=http_client,
    )
