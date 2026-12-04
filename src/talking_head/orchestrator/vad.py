"""Voice Activity Detection (VAD) and end-of-turn endpointing.

Provides a zero-dep RMS energy gate out of the box and a clean hook for
Pipecat Smart Turn v3.2 (8 MB INT8 ONNX audio-native prosody classifier)
when `onnxruntime` and `smart_turn_onnx_path` are configured.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from talking_head.config import VADConfig


@dataclass
class VADEvent:
    kind: str  # "speech_start" | "utterance_ready" | "rms"
    rms: float = 0.0
    pcm16: bytes = b""
    duration_ms: float = 0.0
    smart_turn_prob: float | None = None


class TurnEndpointDetector:
    """Streaming 16 kHz PCM16 voice activity + end-of-turn detector with circular pre-roll."""

    def __init__(self, config: VADConfig, *, sample_rate: int = 16000) -> None:
        self._cfg = config
        self._sr = sample_rate
        self._speaking = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._buffer = bytearray()
        self._pre_roll: deque[bytes] = deque()
        self._pre_roll_bytes = 0
        self._max_pre_roll_bytes = max(0, int(sample_rate * 2 * (config.pre_roll_ms / 1000.0)))
        self._smart_turn_session = None

        if config.backend == "silero_smart_turn":
            self._init_smart_turn(config.smart_turn_onnx_path)

    def _init_smart_turn(self, onnx_path: str) -> None:
        if not onnx_path:
            raise RuntimeError(
                "vad.backend='silero_smart_turn' requires [vad].smart_turn_onnx_path "
                "(e.g. smart-turn-v3.0.onnx from huggingface.co/pipecat-ai/smart-turn-v3)."
            )
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "vad.backend='silero_smart_turn' requires onnxruntime (`uv sync --extra vad`)."
            ) from exc
        self._smart_turn_session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def reset(self) -> None:
        self._speaking = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._buffer.clear()
        self._pre_roll.clear()
        self._pre_roll_bytes = 0

    def _append_pre_roll(self, pcm16: bytes) -> None:
        if self._max_pre_roll_bytes <= 0:
            return
        self._pre_roll.append(pcm16)
        self._pre_roll_bytes += len(pcm16)
        while self._pre_roll and self._pre_roll_bytes > self._max_pre_roll_bytes:
            dropped = self._pre_roll.popleft()
            self._pre_roll_bytes -= len(dropped)

    def push_pcm16(self, pcm16: bytes) -> list[VADEvent]:
        """Ingest one 16 kHz PCM16 audio chunk; emit speech_start / utterance_ready events."""
        if not pcm16:
            return []
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) == 0:
            return []

        rms = float(np.sqrt(np.mean(samples * samples)))
        chunk_ms = (len(samples) / self._sr) * 1000.0
        events: list[VADEvent] = [VADEvent(kind="rms", rms=round(rms, 5))]

        if rms >= self._cfg.rms_threshold:
            if not self._speaking:
                self._speaking = True
                self._speech_ms = 0.0
                self._silence_ms = 0.0
                self._buffer.clear()
                # Prepend circular pre-roll so initial consonants/plosives aren't clipped
                for pre in self._pre_roll:
                    self._buffer.extend(pre)
                self._pre_roll.clear()
                self._pre_roll_bytes = 0
                events.append(VADEvent(kind="speech_start", rms=round(rms, 5)))
            self._buffer.extend(pcm16)
            self._speech_ms += chunk_ms
            self._silence_ms = 0.0
        elif self._speaking:
            self._buffer.extend(pcm16)
            self._silence_ms += chunk_ms
            if self._silence_ms >= self._cfg.silence_ms:
                utterance = bytes(self._buffer)
                duration_ms = self._speech_ms
                self.reset()
                if duration_ms >= self._cfg.min_speech_ms:
                    events.append(
                        VADEvent(
                            kind="utterance_ready",
                            rms=round(rms, 5),
                            pcm16=utterance,
                            duration_ms=round(duration_ms, 1),
                        )
                    )
        else:
            self._append_pre_roll(pcm16)
        return events
