"""Shared PCM16 audio resampling and WAV container utilities."""

from __future__ import annotations

import io
import math
import wave

import numpy as np

try:
    from scipy.signal import resample_poly as _scipy_resample_poly
except ImportError:  # pragma: no cover - optional minimal-env fallback
    _scipy_resample_poly = None

try:
    import soxr as _soxr
except ImportError:  # pragma: no cover - optional minimal-env fallback
    _soxr = None


def _linear_resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linearly resample a 1-D float64/float32 array from `src_rate` to `dst_rate`."""
    out_len = max(1, int(round(len(samples) * (dst_rate / float(src_rate)))))
    src_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, num=out_len, endpoint=False, dtype=np.float64)
    return np.interp(dst_x, src_x, samples)


def _bandlimited_resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Bandlimited polyphase resample of a 1-D float array with linear-extrapolated edges.

    Uses `scipy.signal.resample_poly(..., padtype="line")` (anti-aliased FIR lowpass with
    clean boundary behavior on short streaming chunks) when available and the rational ratio
    is compact, falling back to `soxr` and finally linear interpolation in minimal installs.
    """
    n = len(samples)
    if n == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return samples.astype(np.float64, copy=True)

    out_len = max(1, int(round(n * (dst_rate / float(src_rate)))))
    if _scipy_resample_poly is not None:
        g = math.gcd(int(src_rate), int(dst_rate))
        up = int(dst_rate) // g
        down = int(src_rate) // g
        if max(up, down) <= 2048:
            # `padtype="line"` needs at least 2 samples; fall back to constant edge for 1 sample.
            pad = "line" if n >= 2 else "edge"
            y = np.asarray(
                _scipy_resample_poly(samples.astype(np.float64, copy=False), up, down, padtype=pad),
                dtype=np.float64,
            )
            if len(y) > out_len:
                y = y[:out_len]
            elif len(y) < out_len and len(y) > 0:
                y = np.pad(y, (0, out_len - len(y)), mode="edge")
            return y

    if _soxr is not None:
        y = np.asarray(
            _soxr.resample(samples.astype(np.float32, copy=False), float(src_rate), float(dst_rate), quality="HQ"),
            dtype=np.float64,
        )
        if len(y) > out_len:
            y = y[:out_len]
        elif len(y) < out_len and len(y) > 0:
            y = np.pad(y, (0, out_len - len(y)), mode="edge")
        return y

    return _linear_resample(samples, src_rate, dst_rate)


def resample_pcm16_mono(pcm16: bytes, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample raw little-endian mono PCM16 bytes from `src_rate` to `dst_rate` int16."""
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even < 2:
        return np.zeros(0, dtype=np.int16)
    samples = np.frombuffer(pcm16[:n_even], dtype="<i2")
    if src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return samples.astype(np.int16, copy=True)
    interp = _bandlimited_resample(samples.astype(np.float64), src_rate, dst_rate)
    return np.clip(np.round(interp), -32768, 32767).astype(np.int16)


def resample_pcm16_bytes(pcm16: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample raw little-endian mono PCM16 bytes and return raw `<i2` bytes."""
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even < 2:
        return b""
    if src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return pcm16[:n_even]
    return resample_pcm16_mono(pcm16[:n_even], src_rate, dst_rate).astype("<i2", copy=False).tobytes()


def resample_pcm16_to_16k_float32(pcm16: bytes, sample_rate: int) -> np.ndarray:
    """Convert raw little-endian mono PCM16 bytes at `sample_rate` into 16 kHz float32 [-1, 1]."""
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even < 2:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm16[:n_even], dtype="<i2").astype(np.float32) / 32768.0
    if sample_rate <= 0 or sample_rate == 16000:
        return samples
    out = _bandlimited_resample(samples.astype(np.float64), sample_rate, 16000)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit little-endian PCM in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()
