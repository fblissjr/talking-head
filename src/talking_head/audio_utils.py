"""Shared PCM16 audio resampling and WAV container utilities."""

from __future__ import annotations

import io
import wave

import numpy as np


def resample_pcm16_mono(pcm16: bytes, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample raw little-endian mono PCM16 bytes from `src_rate` to `dst_rate` int16."""
    if not pcm16:
        return np.zeros(0, dtype=np.int16)
    samples = np.frombuffer(pcm16, dtype="<i2")
    if len(samples) == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return samples.astype(np.int16, copy=True)
    out_len = max(1, int(round(len(samples) * (dst_rate / float(src_rate)))))
    src_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, num=out_len, endpoint=False, dtype=np.float64)
    interp = np.interp(dst_x, src_x, samples.astype(np.float64))
    return np.clip(np.round(interp), -32768, 32767).astype(np.int16)


def resample_pcm16_bytes(pcm16: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample raw little-endian mono PCM16 bytes and return raw `<i2` bytes."""
    if not pcm16 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return pcm16
    return resample_pcm16_mono(pcm16, src_rate, dst_rate).astype("<i2", copy=False).tobytes()


def resample_pcm16_to_16k_float32(pcm16: bytes, sample_rate: int) -> np.ndarray:
    """Convert raw little-endian mono PCM16 bytes at `sample_rate` into 16 kHz float32 [-1, 1]."""
    if not pcm16:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
    if len(samples) == 0 or sample_rate <= 0 or sample_rate == 16000:
        return samples
    out_len = max(1, int(round(len(samples) * (16000.0 / float(sample_rate)))))
    src_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False, dtype=np.float64)
    dst_x = np.linspace(0.0, 1.0, num=out_len, endpoint=False, dtype=np.float64)
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit little-endian PCM in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()
