"""Pluggable streaming Text-to-Speech (TTS) clients.

Supports:
- `heylook_audio` / `openai_compat`: POST /v1/audio/speech with streaming raw
  PCM16 output (works with `mlx-audio`, `vLLM-Omni`, `Qwen3-TTS`, or the
  isolated `heylookitsanllm` `/v1/audio/*` worker).
- `mock`: generates clean, speech-cadence modulated PCM16 audio locally so
  the full pipeline (chunking -> audio playback -> avatar lip-sync) can be
  verified with zero external models.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import mimetypes
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Protocol

import httpx
import numpy as np

from talking_head.audio_utils import pcm16_to_wav_bytes
from talking_head.clients.heylook import build_heylook_headers, build_http_async_client
from talking_head.config import TTSConfig

logger = logging.getLogger(__name__)

# Single source of truth for per-character `engine_overrides.qwen3_tts` / `Persona.tts_overrides`
# keys forwarded into `TTSClient.{synthesize_stream,synthesize_wav}`.
TTS_OVERRIDE_KEYS: tuple[str, ...] = (
    "language",
    "temperature",
    "top_k",
    "top_p",
    "subtalker_temperature",
    "subtalker_top_k",
    "subtalker_top_p",
    "repetition_penalty",
    "streaming_interval",
    "seed",
)

# Subset of sampling controls that also have optional `[tts]` config defaults.
TTS_SAMPLING_CONFIG_KEYS: tuple[str, ...] = (
    "temperature",
    "top_k",
    "top_p",
    "subtalker_temperature",
    "subtalker_top_k",
    "subtalker_top_p",
    "repetition_penalty",
    "seed",
)

# Fields rejected by `heylook < 2.0.425` (`extra="forbid"` on POST /v1/audio/speech).
DECOUPLED_TTS_SAMPLING_KEYS: frozenset[str] = frozenset(
    {
        "top_k",
        "subtalker_temperature",
        "subtalker_top_k",
        "subtalker_top_p",
        "repetition_penalty",
    }
)

_TTS_OVERRIDE_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature": (0.05, 2.0),
    "top_p": (0.05, 1.0),
    "subtalker_temperature": (0.0, 2.0),
    "subtalker_top_p": (0.05, 1.0),
    "repetition_penalty": (1.0, 3.0),
    "streaming_interval": (0.08, 2.0),
}
_TTS_OVERRIDE_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "top_k": (0, 2048),
    "subtalker_top_k": (0, 2048),
    "seed": (0, 4294967294),
}


def sanitize_tts_overrides(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and coerce per-character `qwen3_tts` overrides against heylook bounds.

    Raises `ValueError` on unknown keys, booleans, non-finite numbers, or out-of-range
    values. Keys mapped to `None` are omitted (callers merging patches handle removal).
    """
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("tts_overrides must be a mapping")
    cleaned: dict[str, Any] = {}
    for k, val in raw.items():
        key = str(k)
        if key not in TTS_OVERRIDE_KEYS:
            raise ValueError(f"Unknown tts_overrides key: {key}")
        if val is None:
            continue
        if key == "language":
            if not isinstance(val, str):
                raise ValueError("tts_overrides.language must be a string")
            s = val.strip()
            if len(s) > 64:
                raise ValueError("tts_overrides.language must be <= 64 characters")
            if s:
                cleaned[key] = s
            continue
        if key in _TTS_OVERRIDE_INT_BOUNDS:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"tts_overrides.{key} must be an integer")
            lo, hi = _TTS_OVERRIDE_INT_BOUNDS[key]
            if not (lo <= val <= hi):
                raise ValueError(f"tts_overrides.{key} must be in [{lo}, {hi}]")
            cleaned[key] = int(val)
            continue
        if key in _TTS_OVERRIDE_FLOAT_BOUNDS:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"tts_overrides.{key} must be a number")
            fval = float(val)
            lo_f, hi_f = _TTS_OVERRIDE_FLOAT_BOUNDS[key]
            if not math.isfinite(fval) or not (lo_f <= fval <= hi_f):
                raise ValueError(f"tts_overrides.{key} must be in [{lo_f}, {hi_f}]")
            cleaned[key] = fval
    return cleaned


@dataclass
class TTSAudioChunk:
    pcm16: bytes
    sample_rate: int
    text: str
    voice_cache: str | None = None


class TTSClient(Protocol):
    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        request_id: str | None = None,
        language: str | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> AsyncIterator[TTSAudioChunk]: ...

    async def abort_request(self, request_id: str) -> bool: ...

    async def abort_active(self, *, prefix: str | None = None) -> list[str]: ...

    async def synthesize_wav(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        language: str | None = None,
        request_id: str | None = None,
        include_ref_audio: bool = False,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> bytes: ...

    async def aclose(self) -> None: ...


def sanitize_prosody_weights(
    prosody: Mapping[str, Any] | None,
    *,
    allowed_axes: Iterable[str] | None = None,
    weight_min: float = -2.0,
    weight_max: float = 2.0,
    max_axes: int = 16,
    eps: float = 1e-3,
) -> dict[str, float]:
    """Validate, clamp, and filter `prosody` weights for heylook v2.0.353+ (`StrictFloat`).

    Rejects booleans (`isinstance(True, int)`), NaNs/infs, unknown axes (when `allowed_axes`
    is supplied), and near-zero values. Returns `{}` when empty so callers omit the wire key.
    """
    if not prosody or not isinstance(prosody, Mapping):
        return {}
    allowed_map = (
        {str(a).strip().lower(): str(a).strip() for a in allowed_axes if str(a).strip()}
        if allowed_axes is not None
        else None
    )
    lo = float(min(weight_min, weight_max))
    hi = float(max(weight_min, weight_max))
    cleaned: dict[str, float] = {}
    for raw_k, raw_v in prosody.items():
        key = str(raw_k or "").strip()
        if not key:
            continue
        if allowed_map is not None:
            canonical = allowed_map.get(key.lower())
            if canonical is None:
                continue
            key = canonical
        else:
            key = key.lower()
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            continue
        val = float(raw_v)
        if not math.isfinite(val):
            continue
        val = max(lo, min(hi, val))
        if abs(val) < eps:
            continue
        cleaned[key] = round(val, 3)
    cap = max(1, int(max_axes))
    if len(cleaned) > cap:
        top_keys = sorted(cleaned.keys(), key=lambda k: abs(cleaned[k]), reverse=True)[:cap]
        cleaned = {k: cleaned[k] for k in top_keys}
    return cleaned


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


def build_tts_speech_payload(
    text: str,
    *,
    model: str,
    voice: str = "default",
    language: str = "",
    response_format: str = "pcm",
    stream: bool = True,
) -> dict[str, Any]:
    """Build the base `/v1/audio/speech` JSON payload shared by TTS synthesis and probes."""
    payload: dict[str, Any] = {
        "model": model,
        "input": text,
        "voice": voice,
        "response_format": response_format,
        "stream": stream,
    }
    clean_lang = (language or "").strip()
    if clean_lang:
        payload["language"] = clean_lang
    return payload


class HTTPTTSClient:
    """Streams PCM16 chunks from POST {base_url}/v1/audio/speech with X-Request-ID abort."""

    def __init__(
        self,
        config: TTSConfig,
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

    def _apply_heylook_sampling_fields(
        self,
        payload: dict[str, Any],
        *,
        temperature: float | None,
        top_k: int | None,
        top_p: float | None,
        subtalker_temperature: float | None,
        subtalker_top_k: int | None,
        subtalker_top_p: float | None,
        repetition_penalty: float | None,
        streaming_interval: float | None,
        seed: int | None,
        inherit_config: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
    ) -> None:
        explicit = {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "subtalker_temperature": subtalker_temperature,
            "subtalker_top_k": subtalker_top_k,
            "subtalker_top_p": subtalker_top_p,
            "repetition_penalty": repetition_penalty,
            "seed": seed,
        }
        excluded = {str(k) for k in exclude_sampling_keys}
        for key in TTS_SAMPLING_CONFIG_KEYS:
            if key in excluded:
                continue
            val = explicit[key]
            if val is None and inherit_config:
                val = getattr(self._cfg, key, None)
            if val is not None:
                payload[key] = val
        if streaming_interval is not None:
            payload["streaming_interval"] = streaming_interval

    def _build_speech_payload(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        language: str | None = None,
        response_format: str = "pcm",
        stream: bool = True,
        include_ref_audio: bool = False,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> dict[str, Any]:
        eff_voice = (voice or self._cfg.voice or "default").strip() or "default"
        raw_lang = self._cfg.language if language is None else language
        payload = build_tts_speech_payload(
            text,
            model=model or self._cfg.model,
            voice=eff_voice,
            language=(raw_lang or "") if self._cfg.backend == "heylook_audio" else "",
            response_format=response_format,
            stream=stream,
        )
        clean_instruct = (self._cfg.instruct if instruct is None else instruct).strip()
        instruct_limit = max(1, int(max_instruct_chars)) if max_instruct_chars is not None else 512
        p_lo, p_hi = prosody_bounds if prosody_bounds is not None else (-2.0, 2.0)
        p_cap = max(1, int(max_prosody_axes)) if max_prosody_axes is not None else 16
        clean_prosody = (
            sanitize_prosody_weights(prosody, weight_min=p_lo, weight_max=p_hi, max_axes=p_cap)
            if prosody
            else {}
        )
        # Only attach `instruct`, `prosody`, `ref_audio`, and extended knobs for heylook_audio.
        if self._cfg.backend == "heylook_audio":
            if clean_instruct:
                payload["instruct"] = clean_instruct[:instruct_limit]
            if clean_prosody:
                payload["prosody"] = clean_prosody
            self._apply_heylook_sampling_fields(
                payload,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                subtalker_temperature=subtalker_temperature,
                subtalker_top_k=subtalker_top_k,
                subtalker_top_p=subtalker_top_p,
                repetition_penalty=repetition_penalty,
                streaming_interval=streaming_interval,
                seed=seed,
                inherit_config=inherit_config_sampling,
                exclude_sampling_keys=exclude_sampling_keys,
            )
            if include_ref_audio:
                ref_audio = self._get_ref_audio()
                if ref_audio is not None:
                    payload["ref_audio"] = ref_audio
                    if self._cfg.ref_text:
                        payload["ref_text"] = self._cfg.ref_text
        return payload

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        request_id: str | None = None,
        language: str | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> AsyncIterator[TTSAudioChunk]:
        eff_voice = (voice or self._cfg.voice or "default").strip() or "default"
        payload = self._build_speech_payload(
            text,
            voice=eff_voice,
            model=model,
            instruct=instruct,
            prosody=prosody,
            language=language,
            response_format="pcm",
            stream=True,
            include_ref_audio=(eff_voice == "default"),
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            subtalker_temperature=subtalker_temperature,
            subtalker_top_k=subtalker_top_k,
            subtalker_top_p=subtalker_top_p,
            repetition_penalty=repetition_penalty,
            streaming_interval=streaming_interval,
            seed=seed,
            inherit_config_sampling=inherit_config_sampling,
            exclude_sampling_keys=exclude_sampling_keys,
            max_instruct_chars=max_instruct_chars,
            prosody_bounds=prosody_bounds,
            max_prosody_axes=max_prosody_axes,
        )

        buf = bytearray()
        checked_wav_header = False
        first_emitted = False

        req_id = request_id or f"th-tts-{uuid.uuid4().hex}"
        req_headers = {"X-Request-ID": req_id}
        self._inflight_request_ids.add(req_id)
        t0 = time.perf_counter()
        chunks_emitted = 0
        logger.debug(
            "TTS stream start req=%s model=%s voice=%s chars=%d",
            req_id,
            payload["model"],
            payload["voice"],
            len(text),
        )
        try:
            async with self._client.stream(
                "POST",
                "/v1/audio/speech",
                json=payload,
                headers=req_headers,
                timeout=self._timeout,
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    err_text = body.decode("utf-8", errors="replace")[:400]
                    logger.error("TTS failed req=%s status=%d body=%s", req_id, resp.status_code, err_text)
                    raise RuntimeError(
                        f"TTS {self._cfg.base_url}/v1/audio/speech failed "
                        f"({resp.status_code}): {err_text}"
                    )
                try:
                    sr = int(resp.headers.get("x-audio-sample-rate") or self._cfg.sample_rate)
                except (TypeError, ValueError):
                    sr = self._cfg.sample_rate
                if sr <= 0:
                    sr = self._cfg.sample_rate
                # Eagerly flush chunk 1 at ~80 ms (aligned with heylook W1.4 adaptive chunk-1)
                # then stream ~160 ms steady-state slices so lip-sync starts right away.
                first_target_bytes = max(2, int(sr * 2 * 0.08))
                first_target_bytes -= first_target_bytes % 2
                steady_target_bytes = max(2, int(sr * 2 * 0.16))
                steady_target_bytes -= steady_target_bytes % 2
                voice_cache = (resp.headers.get("x-audio-voice-cache") or "").strip() or None

                async for raw in resp.aiter_bytes():
                    if not raw:
                        continue
                    buf.extend(raw)
                    # Strip RIFF/WAV header if an OpenAI-compat backend ignored `pcm`
                    if not checked_wav_header and len(buf) >= 44:
                        checked_wav_header = True
                        if buf[:4] == b"RIFF" and buf[8:12] == b"WAVE":
                            del buf[:44]

                    while True:
                        target_bytes = steady_target_bytes if first_emitted else first_target_bytes
                        if len(buf) < target_bytes:
                            break
                        chunk = bytes(buf[:target_bytes])
                        del buf[:target_bytes]
                        if not first_emitted:
                            first_emitted = True
                            logger.debug(
                                "TTS first audio req=%s ttfa_ms=%.1f bytes=%d voice_cache=%s",
                                req_id,
                                (time.perf_counter() - t0) * 1000.0,
                                len(chunk),
                                voice_cache,
                            )
                        chunks_emitted += 1
                        yield TTSAudioChunk(
                            pcm16=chunk,
                            sample_rate=sr,
                            text=text,
                            voice_cache=voice_cache,
                        )

            self._inflight_request_ids.discard(req_id)
            if len(buf) >= 2:
                if len(buf) % 2 == 1:
                    buf.pop()
                chunks_emitted += 1
                yield TTSAudioChunk(
                    pcm16=bytes(buf),
                    sample_rate=sr,
                    text=text,
                    voice_cache=voice_cache,
                )
            logger.debug(
                "TTS stream done req=%s chunks=%d total_ms=%.1f",
                req_id,
                chunks_emitted,
                (time.perf_counter() - t0) * 1000.0,
            )
        finally:
            self._inflight_request_ids.discard(req_id)

    async def abort_request(self, request_id: str) -> bool:
        """Send server-side cancel via DELETE /v1/requests/{id} (supported by heylook)."""
        if self._cfg.backend != "heylook_audio" or not request_id:
            return False
        try:
            resp = await self._client.delete(f"/v1/requests/{request_id}", timeout=2.0)
            logger.info("TTS abort req=%s status=%d", request_id, resp.status_code)
            return resp.status_code < 400
        except httpx.HTTPError as exc:
            err_detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.warning("TTS abort failed req=%s err=%s", request_id, err_detail)
            return False

    async def abort_active(self, *, prefix: str | None = None) -> list[str]:
        """Cancel any in-flight TTS requests on the server matching optional `prefix`."""
        active = [
            req_id
            for req_id in list(self._inflight_request_ids)
            if not prefix or req_id.startswith(prefix)
        ]
        for req_id in active:
            self._inflight_request_ids.discard(req_id)
        if not active or self._cfg.backend != "heylook_audio":
            return []
        cancelled: list[str] = []
        for req_id in active:
            if await self.abort_request(req_id):
                cancelled.append(req_id)
        return cancelled

    async def synthesize_wav(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        language: str | None = None,
        request_id: str | None = None,
        include_ref_audio: bool = False,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> bytes:
        """Synthesize non-streaming WAV audio (ideal for VoiceDesign previews and Base locking)."""
        payload = self._build_speech_payload(
            text,
            voice=voice,
            model=model,
            instruct=instruct,
            prosody=prosody,
            language=language,
            response_format="wav",
            stream=False,
            include_ref_audio=include_ref_audio,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            subtalker_temperature=subtalker_temperature,
            subtalker_top_k=subtalker_top_k,
            subtalker_top_p=subtalker_top_p,
            repetition_penalty=repetition_penalty,
            streaming_interval=streaming_interval,
            seed=seed,
            inherit_config_sampling=inherit_config_sampling,
            exclude_sampling_keys=exclude_sampling_keys,
            max_instruct_chars=max_instruct_chars,
            prosody_bounds=prosody_bounds,
            max_prosody_axes=max_prosody_axes,
        )

        req_id = request_id or f"th-tts-wav-{uuid.uuid4().hex[:8]}"
        resp = await self._client.post(
            "/v1/audio/speech",
            json=payload,
            headers={"X-Request-ID": req_id},
            timeout=self._timeout,
        )
        if resp.status_code >= 400:
            err_text = resp.text[:400]
            logger.error("TTS WAV failed req=%s status=%d body=%s", req_id, resp.status_code, err_text)
            raise RuntimeError(
                f"TTS {self._cfg.base_url}/v1/audio/speech failed ({resp.status_code}): {err_text}"
            )
        raw = resp.content
        if raw[:4] == b"RIFF":
            return raw
        try:
            sr = int(resp.headers.get("x-audio-sample-rate") or self._cfg.sample_rate)
        except (TypeError, ValueError):
            sr = self._cfg.sample_rate
        if sr <= 0:
            sr = self._cfg.sample_rate
        return pcm16_to_wav_bytes(raw, sample_rate=sr)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class MockTTSClient:
    """Synthesizes gentle, syllable-modulated PCM16 so lip-sync reacts realistically offline."""

    DEFAULT_CHUNK_DELAY_S: float = 0.015
    DEFAULT_MAX_DURATION_S: float = 4.0

    def __init__(
        self,
        sample_rate: int = 24000,
        chunk_ms: int = 160,
        chunk_delay_s: float | None = None,
        max_duration_s: float | None = None,
    ) -> None:
        self._sr = sample_rate
        self._chunk_ms = chunk_ms
        self._chunk_delay_s = (
            self.DEFAULT_CHUNK_DELAY_S if chunk_delay_s is None else chunk_delay_s
        )
        self._max_duration_s = (
            self.DEFAULT_MAX_DURATION_S if max_duration_s is None else max_duration_s
        )
        self._inflight_ids: set[str] = set()
        self.aborted_ids: list[str] = []
        self.last_call: dict[str, Any] = {}
        self.last_wav_call: dict[str, Any] = {}

    def _build_speech_payload(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        language: str | None = None,
        response_format: str = "pcm",
        stream: bool = True,
        include_ref_audio: bool = False,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> dict[str, Any]:
        eff_voice = (voice or self._cfg.voice or "default").strip() or "default"
        raw_lang = self._cfg.language if language is None else language
        payload = build_tts_speech_payload(
            text,
            model=model or self._cfg.model,
            voice=eff_voice,
            language=(raw_lang or "") if self._cfg.backend == "heylook_audio" else "",
            response_format=response_format,
            stream=stream,
        )
        clean_instruct = (self._cfg.instruct if instruct is None else instruct).strip()
        instruct_limit = max(1, int(max_instruct_chars)) if max_instruct_chars is not None else 512
        p_lo, p_hi = prosody_bounds if prosody_bounds is not None else (-2.0, 2.0)
        p_cap = max(1, int(max_prosody_axes)) if max_prosody_axes is not None else 16
        clean_prosody = (
            sanitize_prosody_weights(prosody, weight_min=p_lo, weight_max=p_hi, max_axes=p_cap)
            if prosody
            else {}
        )
        # Only attach `instruct`, `prosody`, `ref_audio`, and extended knobs for heylook_audio.
        if self._cfg.backend == "heylook_audio":
            if clean_instruct:
                payload["instruct"] = clean_instruct[:instruct_limit]
            if clean_prosody:
                payload["prosody"] = clean_prosody
            self._apply_heylook_sampling_fields(
                payload,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                subtalker_temperature=subtalker_temperature,
                subtalker_top_k=subtalker_top_k,
                subtalker_top_p=subtalker_top_p,
                repetition_penalty=repetition_penalty,
                streaming_interval=streaming_interval,
                seed=seed,
                inherit_config=inherit_config_sampling,
                exclude_sampling_keys=exclude_sampling_keys,
            )
            if include_ref_audio:
                ref_audio = self._get_ref_audio()
                if ref_audio is not None:
                    payload["ref_audio"] = ref_audio
                    if self._cfg.ref_text:
                        payload["ref_text"] = self._cfg.ref_text
        return payload

    async def synthesize_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        request_id: str | None = None,
        language: str | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> AsyncIterator[TTSAudioChunk]:
        self.last_call = {
            "text": text,
            "voice": voice,
            "model": model,
            "instruct": instruct,
            "prosody": dict(prosody) if prosody else None,
            "request_id": request_id,
            "language": language,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "subtalker_temperature": subtalker_temperature,
            "subtalker_top_k": subtalker_top_k,
            "subtalker_top_p": subtalker_top_p,
            "repetition_penalty": repetition_penalty,
            "streaming_interval": streaming_interval,
            "seed": seed,
        }
        req_id = request_id or f"mock-tts-{uuid.uuid4().hex[:8]}"
        self._inflight_ids.add(req_id)
        try:
            words = max(1, len(text.split()))
            # Rough natural speech pace (~3.3 words/sec), bounded so tests stay snappy
            total_s = min(max(0.32, words * 0.24), self._max_duration_s)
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
                if self._chunk_delay_s > 0:
                    await asyncio.sleep(self._chunk_delay_s)
                yield TTSAudioChunk(
                    pcm16=pcm[offset : offset + chunk_bytes],
                    sample_rate=self._sr,
                    text=text,
                )
        finally:
            self._inflight_ids.discard(req_id)

    async def abort_request(self, request_id: str) -> bool:
        if not request_id or request_id not in self._inflight_ids:
            return False
        self._inflight_ids.discard(request_id)
        self.aborted_ids.append(request_id)
        return True

    async def abort_active(self, *, prefix: str | None = None) -> list[str]:
        active = [
            req_id
            for req_id in list(self._inflight_ids)
            if not prefix or req_id.startswith(prefix)
        ]
        for req_id in active:
            self._inflight_ids.discard(req_id)
        self.aborted_ids.extend(active)
        return active

    async def synthesize_wav(
        self,
        text: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        instruct: str | None = None,
        prosody: Mapping[str, float] | None = None,
        language: str | None = None,
        request_id: str | None = None,
        include_ref_audio: bool = False,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        subtalker_temperature: float | None = None,
        subtalker_top_k: int | None = None,
        subtalker_top_p: float | None = None,
        repetition_penalty: float | None = None,
        streaming_interval: float | None = None,
        seed: int | None = None,
        inherit_config_sampling: bool = True,
        exclude_sampling_keys: Iterable[str] = (),
        max_instruct_chars: int | None = None,
        prosody_bounds: tuple[float, float] | None = None,
        max_prosody_axes: int | None = None,
    ) -> bytes:
        del inherit_config_sampling, exclude_sampling_keys
        self.last_wav_call = {
            "text": text,
            "voice": voice,
            "model": model,
            "instruct": instruct,
            "prosody": dict(prosody) if prosody else None,
            "language": language,
            "request_id": request_id,
            "include_ref_audio": include_ref_audio,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "subtalker_temperature": subtalker_temperature,
            "subtalker_top_k": subtalker_top_k,
            "subtalker_top_p": subtalker_top_p,
            "repetition_penalty": repetition_penalty,
            "streaming_interval": streaming_interval,
            "seed": seed,
        }
        parts: list[bytes] = []
        async for ch in self.synthesize_stream(
            text,
            voice=voice,
            model=model,
            instruct=instruct,
            prosody=prosody,
            language=language,
            request_id=request_id,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            subtalker_temperature=subtalker_temperature,
            subtalker_top_k=subtalker_top_k,
            subtalker_top_p=subtalker_top_p,
            repetition_penalty=repetition_penalty,
            streaming_interval=streaming_interval,
            seed=seed,
        ):
            if ch.pcm16:
                parts.append(ch.pcm16)
        return pcm16_to_wav_bytes(b"".join(parts), sample_rate=self._sr)

    async def aclose(self) -> None:
        return None


async def probe_tts_stream(
    *,
    base_url: str,
    model: str,
    voice: str = "default",
    language: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 20.0,
    read_full_stream: bool = False,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Shared streaming PCM16 TTS probe used by `doctor.py` and `tuner.py`."""
    t0 = time.perf_counter()
    ttfa_ms: float | None = None
    total_bytes = 0
    head = b""
    sr_hdr = "(unspecified)"
    voice_cache_hdr: str | None = None
    req_id = f"th-tts-probe-{uuid.uuid4().hex[:10]}"
    req_headers: dict[str, str] = {"X-Request-ID": req_id}
    if client is None and headers:
        req_headers.update(headers)
    req_body = build_tts_speech_payload(
        "Hello there.",
        model=model,
        voice=voice,
        language=language or "",
        response_format="pcm",
        stream=True,
    )

    owns_client = client is None
    hc = (
        client
        if client is not None
        else httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers or {},
            timeout=timeout_seconds,
        )
    )
    broke_early = False
    try:
        stream_url = "/v1/audio/speech" if client is None else f"{base_url.rstrip('/')}/v1/audio/speech"
        async with hc.stream(
            "POST",
            stream_url,
            json=req_body,
            headers=req_headers,
            timeout=timeout_seconds,
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                return {"ok": False, "status_code": resp.status_code, "error": body}
            sr_hdr = resp.headers.get("x-audio-sample-rate", "(unspecified)")
            voice_cache_hdr = (resp.headers.get("x-audio-voice-cache") or "").strip() or None
            async for chunk in resp.aiter_bytes():
                if not chunk:
                    continue
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                if len(head) < 16:
                    head += chunk[: 16 - len(head)]
                total_bytes += len(chunk)
                if not read_full_stream and len(head) >= 16 and ttfa_ms is not None:
                    broke_early = True
                    break
        if broke_early:
            # Cancel server-side synthesis cleanly so back-to-back probe samples never collide.
            try:
                cancel_url = (
                    f"/v1/requests/{req_id}"
                    if client is None
                    else f"{base_url.rstrip('/')}/v1/requests/{req_id}"
                )
                await hc.delete(cancel_url, headers=req_headers, timeout=2.0)
            except Exception:
                pass
    finally:
        if owns_client:
            await hc.aclose()
    is_wav = len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    return {
        "ok": True,
        "ttfa_ms": round(ttfa_ms, 1) if ttfa_ms is not None else None,
        "total_bytes": total_bytes,
        "sample_rate_header": sr_hdr,
        "voice_cache": voice_cache_hdr,
        "is_wav": is_wav,
        "raw_pcm": not is_wav,
    }


def create_tts_client(
    config: TTSConfig,
    *,
    fallback_api_key: str = "",
    fallback_api_key_file: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> TTSClient:
    """`fallback_api_key` / `fallback_api_key_file` come from `[heylook]` when `[tts]`
    has no key of its own and the backend is `heylook_audio`."""
    if config.backend == "mock":
        return MockTTSClient(sample_rate=config.sample_rate)
    return HTTPTTSClient(
        config,
        fallback_api_key=fallback_api_key,
        fallback_api_key_file=fallback_api_key_file,
        http_client=http_client,
    )
