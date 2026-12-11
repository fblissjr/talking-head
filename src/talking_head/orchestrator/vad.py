"""Voice Activity Detection (VAD) and prosodic end-of-turn endpointing.

Supports two modes:
1. `energy` (zero extra deps): RMS gate with circular pre-roll buffer + silence timeout.
2. `silero_smart_turn` (`uv sync --extra vad`):
   - Optional **Silero VAD v5** ONNX (`silero_vad.onnx`, 512-sample / 32 ms frames @ 16 kHz)
     for robust speech framing (falls back to RMS framing if `silero_onnx_path` is omitted).
   - **Pipecat Smart Turn v3.2** ONNX (`smart-turn-v3.2-cpu.onnx`, BSD-2-Clause, ~8 MB INT8,
     ~10-12 ms on CPU) taking an 80x800 Whisper log-mel spectrogram over the last 8 seconds
     of 16 kHz audio to distinguish finished turns from mid-thought pauses ("umm...").
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from talking_head.config import VADConfig

logger = logging.getLogger(__name__)

_SR = 16000
_SMART_TURN_SECONDS = 8
_SMART_TURN_SAMPLES = _SR * _SMART_TURN_SECONDS  # 128,000 samples -> 800 frames @ hop=160
_N_FFT = 400
_HOP_LENGTH = 160
_N_MELS = 80


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    """Slaney mel scale matching OpenAI Whisper / librosa default."""
    f = np.asarray(freq, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    mels = (f - f_min) / f_sp
    if np.ndim(f) == 0:
        if float(f) >= min_log_hz:
            return np.asarray(min_log_mel + math.log(float(f) / min_log_hz) / logstep)
        return mels
    mask = f >= min_log_hz
    mels = np.where(mask, min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep, mels)
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = f_min + f_sp * mels
    mask = mels >= min_log_mel
    freqs = np.where(mask, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)
    return freqs


def _whisper_mel_filterbank(
    sr: int = _SR, n_fft: int = _N_FFT, n_mels: int = _N_MELS
) -> np.ndarray:
    """Build Whisper-compatible (80, 201) Slaney-normalized mel filterbank in pure NumPy."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_min = float(_hz_to_mel_slaney(0.0))
    mel_max = float(_hz_to_mel_slaney(sr / 2.0))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(hz_pts)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = (fft_freqs - hz_pts[i]) / max(fdiff[i], 1e-12)
        upper = (hz_pts[i + 2] - fft_freqs) / max(fdiff[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / np.maximum(hz_pts[2 : n_mels + 2] - hz_pts[:n_mels], 1e-12)
    weights *= enorm[:, np.newaxis]
    return weights.astype(np.float32)


_MEL_FILTERS = _whisper_mel_filterbank()
_HANN_WINDOW = np.hanning(_N_FFT + 1)[:-1].astype(np.float32)


def extract_whisper_mel_8s(audio_16k: np.ndarray) -> np.ndarray:
    """Compute Smart Turn v3 Whisper-tiny log-mel features of shape `(1, 80, 800)` float32.

    Matches Pipecat Smart Turn v3 preprocessing:
    - Keeps the trailing 8 seconds (128,000 samples @ 16 kHz); left-pads with zeros if shorter.
    - Applies 400-sample Hann STFT (hop=160, reflect center pad) + 80 Slaney mel bins.
    - Applies Whisper log10 compression, 8 dB floor clamp, and `(x + 4.0) / 4.0` scaling.
    """
    wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if len(wav) > _SMART_TURN_SAMPLES:
        wav = wav[-_SMART_TURN_SAMPLES:]
    elif len(wav) < _SMART_TURN_SAMPLES:
        wav = np.pad(wav, (_SMART_TURN_SAMPLES - len(wav), 0), mode="constant")

    # Center-reflect pad matching PyTorch/Whisper STFT
    pad = _N_FFT // 2
    padded = np.pad(wav, (pad, pad), mode="reflect")
    num_frames = 1 + (len(padded) - _N_FFT) // _HOP_LENGTH
    # Drop final frame to yield exact 800 frames for 128,000 samples
    target_frames = _SMART_TURN_SAMPLES // _HOP_LENGTH
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(min(num_frames, target_frames), _N_FFT),
        strides=(_HOP_LENGTH * stride, stride),
    )
    windowed = frames * _HANN_WINDOW[np.newaxis, :]
    spec = np.fft.rfft(windowed, n=_N_FFT, axis=1)
    magnitudes = (spec.real * spec.real + spec.imag * spec.imag).T  # (201, T)

    mel_spec = _MEL_FILTERS @ magnitudes  # (80, T)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    if log_spec.shape[1] < target_frames:
        log_spec = np.pad(log_spec, ((0, 0), (0, target_frames - log_spec.shape[1])), mode="constant")
    else:
        log_spec = log_spec[:, :target_frames]
    return log_spec[np.newaxis, :, :].astype(np.float32)


class SileroVADOnnx:
    """Streaming Silero VAD v5/v6 ONNX runner (512-sample / 32 ms frames @ 16 kHz)."""

    WINDOW_SAMPLES = 512

    def __init__(
        self,
        session: Any,
        *,
        sample_rate: int = _SR,
        context_samples: int | None = None,
    ) -> None:
        self._session = session
        self._sr = sample_rate
        if context_samples is None:
            # Real onnxruntime Silero v5/v6 models expect 64 context samples @ 16 kHz (576 total).
            context_samples = (64 if sample_rate == 16000 else 32) if hasattr(session, "get_inputs") else 0
        self._context_samples = max(0, int(context_samples))
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._last_prob: float = 0.0

    @classmethod
    def from_path(cls, onnx_path: str, *, sample_rate: int = _SR) -> "SileroVADOnnx":
        import onnxruntime as ort  # type: ignore[import-not-found]

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        return cls(sess, sample_rate=sample_rate)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0

    def score_chunk(self, samples_f32: np.ndarray) -> float:
        """Process arbitrary-length 16 kHz float32 samples; return max speech prob in chunk."""
        if len(samples_f32) == 0:
            return self._last_prob
        buf = np.concatenate([self._pending, samples_f32.astype(np.float32)])
        sr_in = np.array(self._sr, dtype=np.int64)
        max_prob = 0.0
        ran = False

        offset = 0
        while offset + self.WINDOW_SAMPLES <= len(buf):
            win = buf[offset : offset + self.WINDOW_SAMPLES].reshape(1, self.WINDOW_SAMPLES)
            model_in = (
                np.concatenate([self._context, win], axis=1)
                if self._context_samples > 0
                else win
            )
            out_prob, new_state = self._session.run(
                None,
                {"input": model_in, "state": self._state, "sr": sr_in},
            )
            self._state = new_state
            if self._context_samples > 0:
                self._context = win[:, -self._context_samples :]
            prob = float(np.asarray(out_prob).reshape(-1)[0])
            max_prob = max(max_prob, prob)
            self._last_prob = prob
            ran = True
            offset += self.WINDOW_SAMPLES

        self._pending = buf[offset:]
        return max_prob if ran else self._last_prob


class SmartTurnV3Onnx:
    """Pipecat Smart Turn v3 / v3.2 ONNX end-of-turn prosody classifier."""

    def __init__(self, session: Any) -> None:
        self._session = session
        inputs = session.get_inputs() if hasattr(session, "get_inputs") else []
        self._input_name = inputs[0].name if inputs else "input_features"

    @classmethod
    def from_path(cls, onnx_path: str) -> "SmartTurnV3Onnx":
        import onnxruntime as ort  # type: ignore[import-not-found]

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        return cls(sess)

    def predict_complete_prob(self, audio_16k: np.ndarray) -> float:
        """Return probability [0, 1] that the speaker finished their conversational turn."""
        features = extract_whisper_mel_8s(audio_16k)
        outputs = self._session.run(None, {self._input_name: features})
        raw = float(np.asarray(outputs[0]).reshape(-1)[0])
        # Smart Turn v3.2 outputs a probability in [0, 1]; guard raw logits cleanly just in case
        if raw < 0.0 or raw > 1.0:
            return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, raw))))
        return raw


@dataclass
class VADEvent:
    # "rms" on every chunk, then as speech develops: "soft_duck" / "soft_duck_release" (possible
    # barge-in building or fading), "speech_start" (first speech frame), "speech_confirmed"
    # (the speech has lasted `min_speech_ms`, so it is not a click or a cough),
    # "turn_incomplete" (paused mid-thought), and finally "utterance_ready" or
    # "speech_discarded" (ended before it was ever confirmed).
    kind: str
    rms: float = 0.0
    pcm16: bytes = b""
    duration_ms: float = 0.0
    smart_turn_prob: float | None = None
    vad_prob: float | None = None
    # utterance_ready only: the trailing silence waited before ending the turn.
    trailing_silence_ms: float | None = None


def calibrate_noise_floor(pcm16: bytes, sample_rate: int = _SR) -> dict[str, float]:
    """Compute room ambient RMS stats and recommended VAD / barge-in thresholds."""
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even < 64:
        return {
            "median_rms": 0.004,
            "p90_rms": 0.006,
            "ambient_db": -44.4,
            "rms_threshold": 0.015,
            "barge_in_rms_multiplier": 2.4,
            "silero_barge_in_threshold": 0.85,
        }
    samples = np.frombuffer(pcm16[:n_even], dtype="<i2").astype(np.float32) / 32768.0
    win = max(160, int(round(sample_rate * 0.032)))
    frame_rms: list[float] = []
    for off in range(0, len(samples) - win + 1, win):
        seg = samples[off : off + win]
        frame_rms.append(float(np.sqrt(np.mean(seg * seg))))
    if not frame_rms:
        frame_rms = [float(np.sqrt(np.mean(samples * samples)))]
    arr = np.asarray(frame_rms, dtype=np.float64)
    median_rms = float(np.median(arr))
    p90_rms = float(np.percentile(arr, 90))
    ambient_db = round(20.0 * math.log10(max(p90_rms, 1e-6)), 1)
    rms_threshold = round(max(0.014, min(0.08, p90_rms * 2.8)), 5)
    barge_in_mult = round(max(2.4, min(4.5, 2.4 + p90_rms * 20.0)), 2)
    silero_barge = round(max(0.80, min(0.94, 0.80 + p90_rms * 4.0)), 2)
    return {
        "median_rms": round(median_rms, 5),
        "p90_rms": round(p90_rms, 5),
        "ambient_db": ambient_db,
        "rms_threshold": rms_threshold,
        "barge_in_rms_multiplier": barge_in_mult,
        "silero_barge_in_threshold": silero_barge,
    }


def load_shared_vad_sessions(config: VADConfig) -> tuple[Any | None, SmartTurnV3Onnx | None]:
    """Pre-load shared CPU ONNX sessions once at startup so WS connects don't block."""
    if config.backend != "silero_smart_turn":
        return None, None
    if not config.smart_turn_onnx_path:
        raise RuntimeError(
            "vad.backend='silero_smart_turn' requires [vad].smart_turn_onnx_path "
            "(e.g. smart-turn-v3.2-cpu.onnx from huggingface.co/pipecat-ai/smart-turn-v3)."
        )
    try:
        import onnxruntime as _ort  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "vad.backend='silero_smart_turn' requires onnxruntime (`uv sync --extra vad`)."
        ) from exc
    smart_turn = SmartTurnV3Onnx.from_path(config.smart_turn_onnx_path)
    silero_session = (
        SileroVADOnnx.from_path(config.silero_onnx_path)._session
        if config.silero_onnx_path
        else None
    )
    return silero_session, smart_turn


# Echo learning: a stretch of playback shorter than this says too little about the leak level
# (reasoned), and the leak level is the 95th percentile of the mic's frame level over it, so a
# click or two doesn't count. The highest of the last few stretches is used.
_ECHO_LEARN_MIN_SPAN_MS = 1500.0
_ECHO_LEARN_PERCENTILE = 95.0
_ECHO_LEVELS_KEPT = 3
_ECHO_SPAN_MAX_FRAMES = 3000


class TurnEndpointDetector:
    """Streaming 16 kHz PCM16 voice activity + Smart Turn v3.2 end-of-turn detector."""

    def __init__(
        self,
        config: VADConfig,
        *,
        sample_rate: int = _SR,
        silero_runner: SileroVADOnnx | None = None,
        smart_turn_runner: SmartTurnV3Onnx | None = None,
    ) -> None:
        self._cfg = config
        self._sr = sample_rate
        self._speaking = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._barge_in_ms = 0.0
        self._barge_in_gap_ms = 0.0
        self._barge_in_chunks: list[bytes] = []
        self._soft_ducked = False
        self._confirmed = False
        self._pause_scale: float = 1.0
        self._last_smart_turn_eval_ms = 0.0
        self._buffer = bytearray()
        self._pre_roll: deque[bytes] = deque()
        self._pre_roll_bytes = 0
        self._max_pre_roll_bytes = max(0, int(sample_rate * 2 * (config.pre_roll_ms / 1000.0)))
        # Look-back for an interruption: frames since the plain detector heard speech (B10).
        self._onset: deque[bytes] = deque()
        self._onset_ms = 0.0
        self._onset_quiet_ms = 0.0
        # What the mic hears while the avatar talks and nobody interrupts (B9). Kept across
        # reset(): it describes the room, not one utterance.
        self._echo_levels: deque[float] = deque(maxlen=_ECHO_LEVELS_KEPT)
        self._span_rms: list[float] = []
        self._span_ms = 0.0
        self._span_interrupted = False

        self._silero: SileroVADOnnx | None = silero_runner
        self._smart_turn: SmartTurnV3Onnx | None = smart_turn_runner

        if config.backend == "silero_smart_turn":
            if self._smart_turn is None:
                self._init_smart_turn(config.smart_turn_onnx_path)
            if self._silero is None and config.silero_onnx_path:
                self._silero = SileroVADOnnx.from_path(
                    config.silero_onnx_path, sample_rate=sample_rate
                )

    def _init_smart_turn(self, onnx_path: str) -> None:
        if not onnx_path:
            raise RuntimeError(
                "vad.backend='silero_smart_turn' requires [vad].smart_turn_onnx_path "
                "(e.g. smart-turn-v3.2-cpu.onnx from huggingface.co/pipecat-ai/smart-turn-v3)."
            )
        try:
            import onnxruntime as _ort  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "vad.backend='silero_smart_turn' requires onnxruntime (`uv sync --extra vad`)."
            ) from exc
        self._smart_turn = SmartTurnV3Onnx.from_path(onnx_path)

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def set_pause_scale(self, scale: float) -> None:
        """Gently scale end-of-speech silence window (e.g. 1.25x when caller looks away thinking)."""
        self._pause_scale = max(0.85, min(1.5, float(scale)))

    def reset(self) -> None:
        self._speaking = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._barge_in_ms = 0.0
        self._barge_in_gap_ms = 0.0
        self._barge_in_chunks.clear()
        self._soft_ducked = False
        self._confirmed = False
        self._pause_scale: float = 1.0
        self._last_smart_turn_eval_ms = 0.0
        self._buffer.clear()
        self._pre_roll.clear()
        self._pre_roll_bytes = 0
        self._clear_onset()
        if self._silero is not None:
            self._silero.reset()

    def forget_echo_level(self) -> None:
        """Drop what was learned about speaker leak, e.g. after switching speakers/headphones."""
        self._echo_levels.clear()
        self._span_rms.clear()
        self._span_ms = 0.0
        self._span_interrupted = False

    def barge_in_rms_threshold(self) -> float:
        """The level a frame must reach to count toward interrupting the avatar."""
        static = self._cfg.rms_threshold * self._cfg.barge_in_rms_multiplier
        if not self._cfg.barge_in_adaptive or not self._echo_levels:
            return static
        learned = max(self._echo_levels) * self._cfg.barge_in_echo_margin
        return min(static, max(self._cfg.rms_threshold, learned))

    def _note_playback(self, rms: float, chunk_ms: float, speaking_playback: bool) -> None:
        if speaking_playback:
            if self._speaking:
                self._span_interrupted = True
            elif len(self._span_rms) < _ECHO_SPAN_MAX_FRAMES:
                self._span_rms.append(rms)
            self._span_ms += chunk_ms
            return
        if self._span_ms <= 0.0:
            return
        if not self._span_interrupted and self._span_ms >= _ECHO_LEARN_MIN_SPAN_MS and self._span_rms:
            level = float(np.percentile(self._span_rms, _ECHO_LEARN_PERCENTILE))
            self._echo_levels.append(level)
            logger.debug(
                "Speaker leak level %.4f; barge-in level now %.4f",
                level,
                self.barge_in_rms_threshold(),
            )
        self._span_rms.clear()
        self._span_ms = 0.0
        self._span_interrupted = False

    def _clear_onset(self) -> None:
        self._onset.clear()
        self._onset_ms = 0.0
        self._onset_quiet_ms = 0.0

    def _track_onset(self, pcm16: bytes, chunk_ms: float, plain_speech: bool) -> bool:
        """Keep the frame if it belongs to a possible interruption; True when it was kept."""
        if plain_speech:
            self._onset_quiet_ms = 0.0
        elif not self._onset:
            return False
        else:
            self._onset_quiet_ms += chunk_ms
            if self._onset_quiet_ms > self._cfg.barge_in_onset_hold_ms:
                # Not an interruption after all: what was held becomes ordinary pre-roll.
                for frame in self._onset:
                    self._append_pre_roll(frame)
                self._clear_onset()
                return False
        self._onset.append(pcm16)
        self._onset_ms += chunk_ms
        limit = float(self._cfg.barge_in_lookback_ms)
        while len(self._onset) > 1 and self._onset_ms > limit:
            dropped = self._onset.popleft()
            self._onset_ms -= (len(dropped) / 2 / self._sr) * 1000.0
        return True

    def _append_pre_roll(self, pcm16: bytes) -> None:
        if self._max_pre_roll_bytes <= 0:
            return
        self._pre_roll.append(pcm16)
        self._pre_roll_bytes += len(pcm16)
        while self._pre_roll and self._pre_roll_bytes > self._max_pre_roll_bytes:
            dropped = self._pre_roll.popleft()
            self._pre_roll_bytes -= len(dropped)

    def _confirm_if_sustained(
        self, events: list[VADEvent], rms: float, vad_prob: float | None
    ) -> None:
        if self._confirmed or self._speech_ms < self._cfg.min_speech_ms:
            return
        self._confirmed = True
        events.append(
            VADEvent(
                kind="speech_confirmed",
                rms=round(rms, 5),
                duration_ms=round(self._speech_ms, 1),
                vad_prob=round(vad_prob, 3) if vad_prob is not None else None,
            )
        )

    def push_pcm16(
        self, pcm16: bytes, *, speaking_playback: bool = False
    ) -> list[VADEvent]:
        """Ingest one 16 kHz PCM16 chunk; emit speech_start / turn_incomplete / utterance_ready.

        When `speaking_playback=True` (avatar audio is actively playing over room speakers),
        speech onset uses stricter thresholds (`barge_in_rms_multiplier` /
        `silero_barge_in_threshold`) as a secondary echo guard alongside browser WebRTC AEC.
        """
        if not pcm16:
            return []
        n_even = len(pcm16) - (len(pcm16) % 2)
        if n_even < 2:
            return []
        pcm16 = pcm16[:n_even]
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) == 0:
            return []

        rms = float(np.sqrt(np.mean(samples * samples)))
        chunk_ms = (len(samples) / self._sr) * 1000.0
        vad_prob: float | None = None
        if self._silero is not None:
            vad_prob = self._silero.score_chunk(samples)
            plain_speech = vad_prob >= self._cfg.silero_threshold and rms >= self._cfg.rms_threshold
            if speaking_playback and not self._speaking:
                barge_rms_thresh = self.barge_in_rms_threshold()
                is_speech_frame = (
                    vad_prob >= self._cfg.silero_barge_in_threshold
                    and rms >= barge_rms_thresh
                )
            elif not self._speaking:
                # Gentle floor blocks faint post-AEC residual echo ghosts while
                # pre_roll_ms preserves quiet onset consonants once speech begins.
                idle_rms_floor = min(0.006, self._cfg.rms_threshold * 0.25)
                is_speech_frame = (
                    vad_prob >= self._cfg.silero_threshold and rms >= idle_rms_floor
                )
            else:
                is_speech_frame = vad_prob >= self._cfg.silero_threshold
        else:
            plain_speech = rms >= self._cfg.rms_threshold
            rms_thresh = (
                self.barge_in_rms_threshold()
                if (speaking_playback and not self._speaking)
                else self._cfg.rms_threshold
            )
            is_speech_frame = rms >= rms_thresh

        self._note_playback(rms, chunk_ms, speaking_playback)
        # While the avatar talks (or right after, if a look-back is open), frames the plain
        # detector calls speech are held so an interruption keeps its first words.
        held = False
        if not self._speaking and (speaking_playback or self._onset):
            held = self._track_onset(pcm16, chunk_ms, plain_speech)

        events: list[VADEvent] = [
            VADEvent(
                kind="rms",
                rms=round(rms, 5),
                vad_prob=round(vad_prob, 3) if vad_prob is not None else None,
            )
        ]

        if is_speech_frame:
            if not self._speaking:
                min_barge_ms = float(max(0, self._cfg.barge_in_min_speech_ms))
                if speaking_playback and min_barge_ms > 0.0:
                    self._barge_in_ms += chunk_ms
                    self._barge_in_gap_ms = 0.0
                    self._barge_in_chunks.append(pcm16)
                    soft_duck_min_ms = min(80.0, min_barge_ms * 0.5)
                    if self._barge_in_ms < min_barge_ms:
                        if not self._soft_ducked and self._barge_in_ms >= soft_duck_min_ms:
                            self._soft_ducked = True
                            events.append(
                                VADEvent(
                                    kind="soft_duck",
                                    rms=round(rms, 5),
                                    vad_prob=round(vad_prob, 3) if vad_prob is not None else None,
                                )
                            )
                        return events
                    self._soft_ducked = False
                self._speaking = True
                self._confirmed = False
                self._speech_ms = 0.0
                self._silence_ms = 0.0
                self._last_smart_turn_eval_ms = 0.0
                self._buffer.clear()
                # Prepend circular pre-roll so initial consonants/plosives aren't clipped
                for pre in self._pre_roll:
                    self._buffer.extend(pre)
                self._pre_roll.clear()
                self._pre_roll_bytes = 0
                if self._onset:
                    # The held look-back already contains this frame and every barge-in frame.
                    for frame in self._onset:
                        self._buffer.extend(frame)
                elif self._barge_in_chunks:
                    for bchunk in self._barge_in_chunks:
                        self._buffer.extend(bchunk)
                else:
                    self._buffer.extend(pcm16)
                if self._barge_in_chunks:
                    # The held look-back is speech too (with at most onset_hold gaps inside).
                    self._speech_ms = max(self._barge_in_ms, self._onset_ms)
                    self._barge_in_ms = 0.0
                    self._barge_in_gap_ms = 0.0
                    self._barge_in_chunks.clear()
                else:
                    self._speech_ms += chunk_ms
                self._clear_onset()
                if speaking_playback:
                    self._span_interrupted = True
                events.append(
                    VADEvent(
                        kind="speech_start",
                        rms=round(rms, 5),
                        vad_prob=round(vad_prob, 3) if vad_prob is not None else None,
                    )
                )
            else:
                self._buffer.extend(pcm16)
                self._speech_ms += chunk_ms
            self._confirm_if_sustained(events, rms, vad_prob)
            self._silence_ms = 0.0
            self._last_smart_turn_eval_ms = 0.0
        elif self._speaking:
            self._buffer.extend(pcm16)
            self._silence_ms += chunk_ms
            effective_silence_ms = self._cfg.silence_ms * self._pause_scale
            if self._silence_ms >= effective_silence_ms:
                turn_prob: float | None = None
                should_finalize = True

                if self._smart_turn is not None and self._speech_ms >= self._cfg.min_speech_ms:
                    # Re-evaluate at silence boundary and every ~300ms while waiting on incomplete pause
                    if (
                        self._last_smart_turn_eval_ms == 0.0
                        or (self._silence_ms - self._last_smart_turn_eval_ms) >= 300.0
                        or self._silence_ms >= self._cfg.max_incomplete_silence_ms
                    ):
                        utt_f32 = (
                            np.frombuffer(bytes(self._buffer), dtype="<i2").astype(np.float32)
                            / 32768.0
                        )
                        turn_prob = self._smart_turn.predict_complete_prob(utt_f32)
                        self._last_smart_turn_eval_ms = self._silence_ms
                        if (
                            turn_prob < self._cfg.smart_turn_threshold
                            and self._silence_ms < self._cfg.max_incomplete_silence_ms
                        ):
                            should_finalize = False
                            events.append(
                                VADEvent(
                                    kind="turn_incomplete",
                                    rms=round(rms, 5),
                                    duration_ms=round(self._speech_ms, 1),
                                    smart_turn_prob=round(turn_prob, 3),
                                    vad_prob=round(vad_prob, 3) if vad_prob is not None else None,
                                )
                            )
                    else:
                        should_finalize = False

                if should_finalize:
                    utterance = bytes(self._buffer)
                    duration_ms = self._speech_ms
                    trailing_silence_ms = self._silence_ms
                    self.reset()
                    if duration_ms >= self._cfg.min_speech_ms:
                        events.append(
                            VADEvent(
                                kind="utterance_ready",
                                rms=round(rms, 5),
                                pcm16=utterance,
                                duration_ms=round(duration_ms, 1),
                                trailing_silence_ms=round(trailing_silence_ms, 1),
                                smart_turn_prob=(
                                    round(turn_prob, 3) if turn_prob is not None else None
                                ),
                                vad_prob=round(vad_prob, 3) if vad_prob is not None else None,
                            )
                        )
                    else:
                        events.append(
                            VADEvent(
                                kind="speech_discarded",
                                rms=round(rms, 5),
                                duration_ms=round(duration_ms, 1),
                            )
                        )
        else:
            if self._barge_in_chunks:
                self._barge_in_gap_ms += chunk_ms
                if speaking_playback and self._barge_in_gap_ms <= self._cfg.barge_in_gap_ms:
                    # A short dip inside real speech (a stop consonant, a breath). Requiring
                    # every single frame to clear the strict playback thresholds made
                    # interrupting the avatar a matter of luck.
                    self._barge_in_chunks.append(pcm16)
                    return events
                if not self._onset:
                    for bchunk in self._barge_in_chunks:
                        self._append_pre_roll(bchunk)
                self._barge_in_chunks.clear()
                self._barge_in_ms = 0.0
                self._barge_in_gap_ms = 0.0
            if self._soft_ducked:
                self._soft_ducked = False
                events.append(
                    VADEvent(
                        kind="soft_duck_release",
                        rms=round(rms, 5),
                        vad_prob=round(vad_prob, 3) if vad_prob is not None else None,
                    )
                )
            if not held:
                self._append_pre_roll(pcm16)
        return events
