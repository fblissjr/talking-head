"""Pluggable streaming Text-to-Speech (TTS) clients.

Supports:
- `heylook_audio` / `openai_compat`: POST /v1/audio/speech with streaming raw
  PCM16 output (works with `mlx-audio`, `vLLM-Omni`, `Qwen3-TTS`, or the
  isolated heylookitsanllm audio worker in docs/HEYLOOK_AUDIO_SPEC.md).
- `mock`: generates clean, speech-cadence modulated PCM16 audio locally so
  the full pipeline (chunking -> audio playback -> avatar lip-sync) can be
  verified with zero external models.
"""

from __future__ import annotations

import asyncio
import base64
import math
import mimetypes
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Protocol

import httpx
import numpy as np

from talking_head.config import TTSConfig


@dataclass
class TTSAudioChunk:
    pcm16: bytes
    sample_rate: int
    text: str


class TTSClient(Protocol):
    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
    ) -> AsyncIterator[TTSAudioChunk]: ...

    async def abort_active(self) -> list[str]: ...

    async def aclose(self) -> None: ...


def build_ref_audio_payload(ref_audio_path: str, *, backend: str) -> Any:
    """Format optional voice-cloning reference audio safely for the target backend.

    For `heylook_audio`, never sends a raw local filesystem path over the wire:
    encodes readable local files into an inline base64 AudioBlock-compatible
    object (`{"type": "base64", "media_type": ..., "data": ...}`) or passes
    http(s) URLs as `{"type": "url", "url": ...}`.
    """
    raw = ref_audio_path.strip()
    if not raw:
        return None
    if backend != "heylook_audio":
        return raw

    if raw.startswith(("http://", "https://")):
        return {"type": "url", "url": raw}

    path = Path(raw)
    if not path.is_file():
        raise FileNotFoundError(
            f"TTS ref_audio_path not found for heylook_audio inline upload: {raw}"
        )
    media_type, _ = mimetypes.guess_type(path.name)
    if not media_type or not media_type.startswith("audio/"):
        media_type = "audio/wav"
    data_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": "base64",
        "media_type": media_type,
        "data": data_b64,
    }


class HTTPTTSClient:
    """Streams PCM16 chunks from POST {base_url}/v1/audio/speech with X-Request-ID abort."""

    def __init__(self, config: TTSConfig) -> None:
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
        self._inflight_request_ids: set[str] = set()
        self._cached_ref_audio: Any = None
        self._cached_ref_audio_src: str = ""

    def _get_ref_audio(self) -> Any:
        src = self._cfg.ref_audio_path.strip()
        if not src:
            return None
        if src != self._cached_ref_audio_src:
            self._cached_ref_audio = build_ref_audio_payload(src, backend=self._cfg.backend)
            self._cached_ref_audio_src = src
        return self._cached_ref_audio

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
    ) -> AsyncIterator[TTSAudioChunk]:
        payload: dict[str, Any] = {
            "model": model or self._cfg.model,
            "input": text,
            "voice": voice or self._cfg.voice,
            "response_format": "pcm",
            "stream": True,
        }
        raw_instruct = self._cfg.instruct if instruct is None else instruct
        clean_instruct = raw_instruct.strip()
        # Only attach `instruct` for heylook_audio when non-blank (heylook rejects blank with 422).
        if clean_instruct and self._cfg.backend == "heylook_audio":
            payload["instruct"] = clean_instruct[:512]
        ref_audio = self._get_ref_audio()
        if ref_audio is not None:
            payload["ref_audio"] = ref_audio
        if self._cfg.ref_text:
            payload["ref_text"] = self._cfg.ref_text

        # Emit ~160ms PCM16 slices (24kHz * 2 bytes * 0.16s = 7680 bytes) so the
        # 4090 renderer can start animating immediately instead of waiting on a full clause.
        target_bytes = int(self._cfg.sample_rate * 2 * 0.16)
        buf = bytearray()
        checked_wav_header = False

        req_id = f"th-tts-{uuid.uuid4().hex}"
        req_headers = {"X-Request-ID": req_id}
        self._inflight_request_ids.add(req_id)
        try:
            async with self._client.stream(
                "POST", "/v1/audio/speech", json=payload, headers=req_headers
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"TTS {self._cfg.base_url}/v1/audio/speech failed "
                        f"({resp.status_code}): {body.decode('utf-8', errors='replace')[:400]}"
                    )
                sr = int(resp.headers.get("x-audio-sample-rate", self._cfg.sample_rate))

                async for raw in resp.aiter_bytes():
                    if not raw:
                        continue
                    buf.extend(raw)
                    # Strip RIFF/WAV header if an OpenAI-compat backend ignored `pcm`
                    if not checked_wav_header and len(buf) >= 44:
                        checked_wav_header = True
                        if buf[:4] == b"RIFF" and buf[8:12] == b"WAVE":
                            del buf[:44]

                    while len(buf) >= target_bytes:
                        # Keep 2-byte sample alignment
                        take = target_bytes - (target_bytes % 2)
                        chunk = bytes(buf[:take])
                        del buf[:take]
                        yield TTSAudioChunk(pcm16=chunk, sample_rate=sr, text=text)

            if len(buf) >= 2:
                if len(buf) % 2 == 1:
                    buf.pop()
                yield TTSAudioChunk(pcm16=bytes(buf), sample_rate=sr, text=text)
        finally:
            self._inflight_request_ids.discard(req_id)

    async def abort_request(self, request_id: str) -> bool:
        """Send server-side cancel via DELETE /v1/requests/{id} (supported by heylook)."""
        try:
            resp = await self._client.delete(f"/v1/requests/{request_id}", timeout=2.0)
            return resp.status_code < 400
        except httpx.HTTPError:
            return False

    async def abort_active(self) -> list[str]:
        """Cancel any in-flight TTS requests on the server (barge-in safety)."""
        active = list(self._inflight_request_ids)
        if not active or self._cfg.backend != "heylook_audio":
            return []
        cancelled: list[str] = []
        for req_id in active:
            if await self.abort_request(req_id):
                cancelled.append(req_id)
        return cancelled

    async def aclose(self) -> None:
        await self._client.aclose()


class MockTTSClient:
    """Synthesizes gentle, syllable-modulated PCM16 so lip-sync reacts realistically offline."""

    def __init__(self, sample_rate: int = 24000, chunk_ms: int = 160) -> None:
        self._sr = sample_rate
        self._chunk_ms = chunk_ms
        self._inflight_ids: set[str] = set()
        self.aborted_ids: list[str] = []
        self.last_call: dict[str, Any] = {}

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
    ) -> AsyncIterator[TTSAudioChunk]:
        self.last_call = {
            "text": text,
            "voice": voice,
            "model": model,
            "instruct": instruct,
        }
        req_id = f"mock-tts-{uuid.uuid4().hex[:8]}"
        self._inflight_ids.add(req_id)
        try:
            words = max(1, len(text.split()))
            # Rough natural speech pace (~3.3 words/sec), bounded so tests stay snappy
            total_s = min(max(0.32, words * 0.24), 4.0)
            total_samples = int(total_s * self._sr)
            t = np.arange(total_samples, dtype=np.float32) / self._sr

            # Syllable envelope: open/close cadence at ~4.2 Hz so avatar mouth visibly articulates
            syllable_rate = 4.2
            env = np.maximum(0.0, np.sin(2.0 * math.pi * syllable_rate * t)) ** 1.4
            # Soft warm dual-harmonic tone (low volume, pleasant rather than harsh beep)
            f0 = 185.0 + 22.0 * np.sin(2.0 * math.pi * 1.1 * t)
            phase = np.cumsum(2.0 * math.pi * f0 / self._sr)
            wave_f = (
                0.14 * np.sin(phase) + 0.06 * np.sin(2.0 * phase) + 0.03 * np.sin(3.0 * phase)
            ) * env
            pcm = np.clip(wave_f * 32767.0, -32768, 32767).astype("<i2").tobytes()

            chunk_bytes = int(self._sr * 2 * (self._chunk_ms / 1000.0))
            chunk_bytes -= chunk_bytes % 2
            for offset in range(0, len(pcm), chunk_bytes):
                await asyncio.sleep(0.015)
                yield TTSAudioChunk(
                    pcm16=pcm[offset : offset + chunk_bytes],
                    sample_rate=self._sr,
                    text=text,
                )
        finally:
            self._inflight_ids.discard(req_id)

    async def abort_active(self) -> list[str]:
        active = list(self._inflight_ids)
        self.aborted_ids.extend(active)
        return active

    async def aclose(self) -> None:
        return None


def create_tts_client(config: TTSConfig) -> TTSClient:
    if config.backend == "mock":
        return MockTTSClient(sample_rate=config.sample_rate)
    return HTTPTTSClient(config)
