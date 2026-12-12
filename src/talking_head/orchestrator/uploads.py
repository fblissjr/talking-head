"""Decoding and size limits for media a browser sends."""

from __future__ import annotations

import base64
import binascii


MAX_PORTRAIT_BYTES = 12 * 1024 * 1024


MAX_WAV_B64_BYTES = 25 * 1024 * 1024


def _decode_data_url(raw_b64: str, *, max_bytes: int = MAX_PORTRAIT_BYTES) -> tuple[bytes, str]:
    payload = raw_b64.strip()
    if "," in payload and payload.startswith("data:"):
        _, payload = payload.split(",", 1)
    compact = "".join(payload.split())
    if not compact:
        raise ValueError("Empty image payload")
    max_b64_chars = ((max_bytes + 2) // 3) * 4 + 16
    if len(compact) > max_b64_chars:
        raise ValueError(f"Image payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    if not raw:
        raise ValueError("Empty decoded image payload")
    if len(raw) > max_bytes:
        raise ValueError(f"Image payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    if raw.startswith(b"\xff\xd8\xff"):
        return raw, "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return raw, "image/png"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return raw, "image/webp"
    raise ValueError("Unsupported image format (expected JPEG, PNG, or WebP)")


def _decode_wav_b64(raw_b64: str, *, max_bytes: int = MAX_WAV_B64_BYTES) -> bytes:
    payload = raw_b64.strip()
    if "," in payload and payload.startswith("data:"):
        _, payload = payload.split(",", 1)
    compact = "".join(payload.split())
    if not compact:
        raise ValueError("Empty audio payload")
    max_b64_chars = ((max_bytes + 2) // 3) * 4 + 16
    if len(compact) > max_b64_chars:
        raise ValueError(f"Audio payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 WAV payload: {exc}") from exc
    if len(raw) > max_bytes:
        raise ValueError(f"Audio payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Unsupported audio format (expected RIFF WAVE)")
    return raw


def _ext_for_mime(mime: str) -> str:
    if "png" in mime:
        return "png"
    if "webp" in mime:
        return "webp"
    return "jpg"
