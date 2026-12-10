"""Pre-renderer PyAV audio DSP (speed, pitch, voice FX) applied before avatar rendering.

Processing happens on raw TTS PCM16 chunks *before* FlashHead / MuseTalk so lip-sync
remains sample-accurate even when speed or pitch are shifted.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

VoiceFXPreset = Literal["none", "warm", "radio", "robot", "phone", "whisper"]
VALID_VOICE_FX: tuple[str, ...] = ("none", "warm", "radio", "robot", "phone", "whisper")


@dataclass(slots=True)
class AudioDSPConfig:
    speech_speed: float = 1.0
    speech_pitch_semitones: float = 0.0
    voice_fx_preset: VoiceFXPreset | str = "none"

    def normalized(self) -> "AudioDSPConfig":
        spd = max(0.75, min(1.35, float(self.speech_speed or 1.0)))
        pitch = max(-6.0, min(6.0, float(self.speech_pitch_semitones or 0.0)))
        fx = (self.voice_fx_preset or "none").strip().lower()
        if fx not in VALID_VOICE_FX:
            fx = "none"
        return AudioDSPConfig(
            speech_speed=spd,
            speech_pitch_semitones=pitch,
            voice_fx_preset=fx,
        )

    def is_identity(self) -> bool:
        n = self.normalized()
        return (
            abs(n.speech_speed - 1.0) < 0.01
            and abs(n.speech_pitch_semitones) < 0.05
            and n.voice_fx_preset == "none"
        )


def _split_atempo(factor: float) -> list[float]:
    """Split arbitrary tempo multiplier into chained FFmpeg `atempo` factors in [0.5, 2.0]."""
    stages: list[float] = []
    rem = max(0.25, min(4.0, float(factor)))
    while rem > 2.0 + 1e-6:
        stages.append(2.0)
        rem /= 2.0
    while rem < 0.5 - 1e-6:
        stages.append(0.5)
        rem /= 0.5
    if abs(rem - 1.0) >= 0.005:
        stages.append(rem)
    return stages


class AudioDSPProcessor:
    """Stateful streaming PCM16 mono filter chain backed by PyAV (`av.filter.Graph`)."""

    def __init__(self, sample_rate: int, config: AudioDSPConfig) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.config = config.normalized()
        self._identity = self.config.is_identity()
        self._flushed = False
        self._pts = 0
        self._graph = None
        self._src = None
        self._sink = None
        self._av_module = None
        self._passthrough = self._identity
        if not self._identity:
            self._init_graph()

    def _init_graph(self) -> None:
        try:
            import av  # type: ignore[import-not-found]
        except ImportError:
            logger.warning("PyAV not installed; falling back to dry PCM16 passthrough")
            self._passthrough = True
            return

        sr = self.sample_rate
        spd = self.config.speech_speed
        semi = self.config.speech_pitch_semitones
        fx = self.config.voice_fx_preset

        try:
            g = av.filter.Graph()
            src = g.add_abuffer(sample_rate=sr, format="s16", layout="mono")
            nodes = [src]

            def chain(filter_name: str, args: str | None = None) -> None:
                node = g.add(filter_name, args) if args is not None else g.add(filter_name)
                nodes[-1].link_to(node)
                nodes.append(node)

            if abs(semi) >= 0.05:
                pitch_factor = math.pow(2.0, semi / 12.0)
                shifted_sr = max(4000, int(round(sr * pitch_factor)))
                chain("asetrate", str(shifted_sr))
                chain("aresample", str(sr))
                tempo = spd / pitch_factor
                for stage in _split_atempo(tempo):
                    chain("atempo", f"{stage:.5f}")
            elif abs(spd - 1.0) >= 0.01:
                for stage in _split_atempo(spd):
                    chain("atempo", f"{stage:.5f}")

            if fx == "warm":
                chain("equalizer", "f=180:width_type=o:width=1.5:g=3")
                chain("lowpass", "f=7200")
            elif fx == "radio":
                chain("highpass", "f=300")
                chain("lowpass", "f=3400")
                chain("acompressor", "threshold=-18dB:ratio=3")
            elif fx == "phone":
                chain("highpass", "f=400")
                chain("lowpass", "f=3000")
            elif fx == "robot":
                chain("aecho", "0.8:0.7:12:0.55")
                chain("highpass", "f=250")
            elif fx == "whisper":
                chain("highpass", "f=700")
                chain("lowpass", "f=6000")
                chain("volume", "0.85")

            chain(
                "aformat",
                f"sample_fmts=s16:channel_layouts=mono:sample_rates={sr}",
            )
            sink = g.add("abuffersink")
            nodes[-1].link_to(sink)
            g.configure()

            self._av_module = av
            self._graph = g
            self._src = src
            self._sink = sink
        except Exception as exc:
            logger.warning("Failed to configure PyAV DSP graph (%s); falling back to dry audio", exc)
            self._passthrough = True
            self._graph = None
            self._src = None
            self._sink = None

    def _drain_frames(self) -> bytes:
        assert self._sink is not None and self._av_module is not None
        av = self._av_module
        chunks: list[bytes] = []
        while True:
            try:
                frame = self._sink.pull()
            except (av.BlockingIOError, av.EOFError):
                break
            arr = np.asarray(frame.to_ndarray(), dtype=np.int16).reshape(-1)
            if arr.size > 0:
                chunks.append(arr.astype("<i2", copy=False).tobytes())
        return b"".join(chunks)

    def process(self, pcm16: bytes) -> bytes:
        if not pcm16 or self._passthrough:
            return pcm16
        if self._flushed or self._src is None or self._av_module is None:
            return pcm16
        n_even = len(pcm16) - (len(pcm16) % 2)
        if n_even <= 0:
            return b""
        arr = np.frombuffer(pcm16[:n_even], dtype="<i2").reshape(1, -1)
        frame = self._av_module.AudioFrame.from_ndarray(arr, format="s16", layout="mono")
        frame.sample_rate = self.sample_rate
        frame.pts = self._pts
        frame.time_base = Fraction(1, self.sample_rate)
        self._pts += arr.shape[1]
        self._src.push(frame)
        return self._drain_frames()

    def flush(self) -> bytes:
        if self._flushed:
            return b""
        self._flushed = True
        if self._passthrough or self._src is None or self._av_module is None:
            return b""
        self._src.push(None)
        return self._drain_frames()


def apply_audio_dsp(pcm16: bytes, sample_rate: int, config: AudioDSPConfig) -> bytes:
    """One-shot convenience helper for processing a complete PCM16 buffer."""
    if not pcm16 or config.is_identity():
        return pcm16
    proc = AudioDSPProcessor(sample_rate=sample_rate, config=config)
    head = proc.process(pcm16)
    tail = proc.flush()
    return head + tail
