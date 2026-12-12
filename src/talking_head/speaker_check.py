"""Who is talking in an upload: one voice, or a second one the clone should leave out.

A Workshop voice is cloned from a few seconds of an upload. When the upload holds two people (an
interviewer, someone off camera), the clip must come from one of them. Speech is cut into short
windows, each window gets a speaker embedding from Wespeaker ResNet34-LM (ONNX, CPU), and the windows
are split into two groups. The split counts as two voices only when the groups are far apart compared
with how alike each group is inside (`TWO_VOICE_RATIO`); otherwise the upload is one voice, as before.
The voice with more speech is the one cloned.

Model: Wespeaker ResNet34-LM, trained on VoxCeleb (CC-BY-4.0, https://github.com/wenet-e2e/wespeaker).
Its input, per wespeaker's own runtime: 16 kHz mono, Kaldi fbank with 80 mel bins, 25 ms frames every
10 ms, hamming window, no dither, int16-scaled samples, per-window mean subtracted. `fbank` below
matches `torchaudio.compliance.kaldi.fbank` (tests/test_speaker_check.py holds reference values), so
no torchaudio is needed.

How the cut-off was chosen: `internal/clone_audit/speaker_eval.py` forced every single-speaker sample
on this machine into two groups and compared them with two-voice mixes built from different samples.
At `TWO_VOICE_RATIO`, no single-speaker input was called two voices. The mixes join different
recordings, so their voices differ in room and microphone too; two people in one room will look more
alike, and the check then errs toward "one voice", which leaves the clip as it was without it.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
ONNX_NAME = "voxceleb_resnet34_LM.onnx"
WINDOW_S = 1.5  # embedding window inside speech
HOP_S = 0.75
MIN_WINDOW_S = 1.0  # a stretch of speech shorter than this gets no window of its own
MIN_COUNT_S = 0.5  # but from this length it is still counted toward the closer voice
MIN_GROUP_WINDOWS = 2  # one stray window is not a second voice
# Two voices when the mean similarity across the groups is below this share of the mean similarity
# inside them. Uncalibrated on real two-person recordings; see the module docstring.
TWO_VOICE_RATIO = 0.45
_THREADS = 2  # the upload shares the CPU with a live call

_SESSIONS: dict[str, Any] = {}
_LOCK = threading.Lock()


# --- Kaldi fbank (numpy) ---------------------------------------------------------------------


def _mel(f: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_banks(num_bins: int, padded: int, sample_rate: float, low_freq: float = 20.0) -> np.ndarray:
    """Triangular mel filters over rfft bins, shape [num_bins, padded // 2 + 1]."""
    high_freq = 0.5 * sample_rate
    mel_low, mel_high = _mel(low_freq), _mel(high_freq)
    delta = (mel_high - mel_low) / (num_bins + 1)
    b = np.arange(num_bins, dtype=np.float64)[:, None]
    left, center, right = mel_low + b * delta, mel_low + (b + 1.0) * delta, mel_low + (b + 2.0) * delta
    mel = _mel((sample_rate / padded) * np.arange(padded // 2, dtype=np.float64))[None, :]
    banks = np.maximum(0.0, np.minimum((mel - left) / (center - left), (right - mel) / (right - center)))
    return np.pad(banks, ((0, 0), (0, 1)))


def fbank(wave: np.ndarray, sample_rate: int = SAMPLE_RATE, num_mel_bins: int = 80) -> np.ndarray:
    """Kaldi log-mel filterbank, [frames, num_mel_bins] float32: 25 ms hamming frames every 10 ms.

    Same steps as `torchaudio.compliance.kaldi.fbank` with dither 0: remove each frame's DC offset,
    pre-emphasis 0.97, window, power spectrum over the next power-of-two FFT size, mel filters from
    20 Hz to Nyquist, log with a float32-epsilon floor. `wave` keeps its scale.
    """
    x = np.asarray(wave, dtype=np.float64).reshape(-1)
    win = int(sample_rate * 0.025)
    shift = int(sample_rate * 0.010)
    if x.size < win:
        return np.zeros((0, num_mel_bins), dtype=np.float32)
    n_frames = 1 + (x.size - win) // shift
    frames = x[np.arange(win)[None, :] + shift * np.arange(n_frames)[:, None]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = frames - 0.97 * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames * (0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(win) / (win - 1)))[None, :]
    padded = 1 << int(np.ceil(np.log2(win)))
    power = np.abs(np.fft.rfft(frames, n=padded, axis=1)) ** 2
    energies = power @ _mel_banks(num_mel_bins, padded, float(sample_rate)).T
    return np.log(np.maximum(energies, float(np.finfo(np.float32).eps))).astype(np.float32)


def _features(wave16k: np.ndarray) -> np.ndarray:
    """Wespeaker ResNet34 input for float audio in [-1, 1]: int16 scale, mean over time removed."""
    f = fbank(np.asarray(wave16k, dtype=np.float64) * 32768.0)
    return (f - f.mean(axis=0, keepdims=True)).astype(np.float32) if f.shape[0] else f


# --- Model ------------------------------------------------------------------------------------


def _session(model_path: str | None) -> Any:
    """One shared ONNX session per model path, or None (reported once) when it cannot load."""
    if not model_path:
        return None
    path = Path(model_path).expanduser()
    if path.is_dir():
        path = path / ONNX_NAME
    key = str(path)
    with _LOCK:
        if key in _SESSIONS:
            return _SESSIONS[key]
        session = None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = _THREADS
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception as exc:
            logger.warning(
                "Voice clips are not checked for a second speaker: the model at %s could not be loaded (%s)",
                key,
                exc,
            )
        _SESSIONS[key] = session
        return session


def embed_windows(session: Any, wave16k: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    """L2-normalised speaker embeddings [len(spans), 256] for `(start_s, end_s)` spans of the audio."""
    feats = [_features(wave16k[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)]) for s, e in spans]
    name_in = session.get_inputs()[0].name
    rows: list[np.ndarray] = [np.zeros(0)] * len(spans)
    by_len: dict[int, list[int]] = {}
    for i, f in enumerate(feats):
        by_len.setdefault(f.shape[0], []).append(i)
    for idx in by_len.values():  # equal-length windows go through the model together
        for k in range(0, len(idx), 16):
            part = idx[k : k + 16]
            (embs,) = session.run(None, {name_in: np.stack([feats[i] for i in part])})
            for i, e in zip(part, np.asarray(embs, dtype=np.float64)):
                rows[i] = e / max(float(np.linalg.norm(e)), 1e-12)
    return np.stack(rows)


# --- Voices -----------------------------------------------------------------------------------


@dataclass
class VoiceSplit:
    """What the check found. `segments` cover every speech run: (start_s, end_s, label), where label
    is "main" (the voice to clone), "other" (a second voice) or "unknown" (too short to tell)."""

    voices: int
    segments: list[tuple[float, float, str]] = field(default_factory=list)
    windows: int = 0
    cross_over_within: float | None = None

    @property
    def other_s(self) -> float:
        return round(sum(e - s for s, e, lab in self.segments if lab == "other"), 2)


def _windows(runs: list[tuple[float, float]]) -> list[tuple[float, float, int]]:
    """(start_s, end_s, run index): `WINDOW_S` windows every `HOP_S` inside each run long enough."""
    out: list[tuple[float, float, int]] = []
    for k, (s, e) in enumerate(runs):
        if e - s < MIN_WINDOW_S:
            continue
        if e - s < WINDOW_S:
            out.append((s, e, k))
            continue
        t = s
        while t + WINDOW_S <= e + 1e-6:
            out.append((t, t + WINDOW_S, k))
            t += HOP_S
        if out[-1][1] < e - HOP_S / 2:  # the run's tail gets a window of its own
            out.append((e - WINDOW_S, e, k))
    return out


def _two_groups(emb: np.ndarray, iters: int = 20) -> np.ndarray:
    """Spherical 2-means. Seeds: the most central window, and the window least like it."""
    sim = emb @ emb.T
    a = int(np.argmax(sim.sum(axis=1)))
    b = int(np.argmin(sim[a]))
    cents = emb[[a, b]].copy()
    labels = np.zeros(len(emb), dtype=int)
    for _ in range(iters):
        new = np.argmax(emb @ cents.T, axis=1)
        if new.min() == new.max():
            break
        labels = new
        for g in (0, 1):
            c = emb[labels == g].mean(axis=0)
            cents[g] = c / max(float(np.linalg.norm(c)), 1e-12)
    return labels


def split_voices(
    wave16k: np.ndarray, runs: list[tuple[float, float]], model_path: str | None
) -> VoiceSplit | None:
    """One voice or two in the speech `runs` of `wave16k`; None when the model is unavailable."""
    session = _session(model_path)
    if session is None:
        return None
    one = VoiceSplit(voices=1, segments=[(s, e, "main") for s, e in runs])
    wins = _windows(runs)
    one.windows = len(wins)
    if len(wins) < 2 * MIN_GROUP_WINDOWS:
        return one
    emb = embed_windows(session, wave16k, [(s, e) for s, e, _ in wins])
    labels = _two_groups(emb)
    sizes = [int((labels == g).sum()) for g in (0, 1)]
    if min(sizes) < MIN_GROUP_WINDOWS:
        return one
    sim = emb @ emb.T
    iu = np.triu_indices(len(emb), 1)
    same = labels[iu[0]] == labels[iu[1]]
    within = float(sim[iu][same].mean())
    cross = float(sim[iu][~same].mean())
    ratio = cross / max(within, 1e-6)
    one.cross_over_within = round(ratio, 3)
    if ratio >= TWO_VOICE_RATIO:
        return one

    # The voice with more speech is the one to clone, not the louder one. Speech is counted in
    # seconds, each run split where its windows change group: window counts would favour a voice
    # that gets the extra window at the end of a run or a window that straddles the change.
    seconds = [0.0, 0.0]
    for k, (s, e) in enumerate(runs):
        run_wins = [(ws, we, lab) for (ws, we, rk), lab in zip(wins, labels) if rk == k]
        cur_start = s
        for (_, prev_end, prev_lab), (next_start, _, next_lab) in zip(run_wins, run_wins[1:]):
            if next_lab != prev_lab:
                cut = (next_start + prev_end) / 2.0
                seconds[prev_lab] += max(0.0, cut - cur_start)
                cur_start = cut
        if run_wins:
            seconds[run_wins[-1][2]] += max(0.0, e - cur_start)
    # Stretches too short for a window still count toward the voice they sound closest to (they
    # stay out of the clip either way): Silero often splits one person's sentence into a short and
    # a long stretch, and leaving the short one out of the count can hand the clip to the other voice.
    short = [(s, e) for k, (s, e) in enumerate(runs) if e - s >= MIN_COUNT_S and not any(rk == k for _, _, rk in wins)]
    if short:
        cents = np.stack([emb[labels == g].mean(axis=0) for g in (0, 1)])
        cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
        for (s, e), v in zip(short, embed_windows(session, wave16k, short)):
            seconds[int(np.argmax(cents @ v))] += e - s
    main = 0 if seconds[0] >= seconds[1] else 1
    segments: list[tuple[float, float, str]] = []
    for k, (s, e) in enumerate(runs):
        run_wins = [(ws, we, "main" if lab == main else "other") for (ws, we, rk), lab in zip(wins, labels) if rk == k]
        if not run_wins:
            segments.append((s, e, "unknown"))
            continue
        # A run whose windows change voice is cut on the main voice's safe side. The change lies
        # where the two windows overlap (each window is mostly its own voice), so the main voice
        # ends where the first "other" window starts, and resumes where the last one ends.
        cur_start, cur_lab = s, run_wins[0][2]
        for (_, prev_end, prev_lab), (next_start, _, next_lab) in zip(run_wins, run_wins[1:]):
            if next_lab != prev_lab:
                cut = min(e, max(cur_start, next_start if prev_lab == "main" else prev_end))
                if cut > cur_start:
                    segments.append((cur_start, cut, cur_lab))
                cur_start, cur_lab = cut, next_lab
        if e > cur_start:
            segments.append((cur_start, e, cur_lab))
    return VoiceSplit(voices=2, segments=segments, windows=len(wins), cross_over_within=round(ratio, 3))
