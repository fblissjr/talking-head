"""Tier-1 Paralinguistic Voice Observer over heylook v2.0.361+ `/v1/audio/transcriptions` acoustics.

Turns raw stateless AGC-safe acoustics (`rms_db`, `peak_db`, `voiced_s`, `voiced_ratio`,
`pause_ratio`, `f0_median_hz`, `f0_iqr_st`, `hf_lf_db`, `words_per_sec`) into concise
relative caller-voice cues (e.g. `[Caller voice: hushed whisper]`, `[Caller voice: bright and
animated]`) normalized against a per-session rolling EMA baseline for THIS caller.

Design invariants:
- **AGC-safe & speaker-invariant:** Pitch shifts are measured in semitones relative to the
  caller's own geometric-mean F0 (`12 * log2(f0 / base_f0)`), so adult-vs-child voices and
  WebRTC AGC gain leveling do not misfire.
- **Whisper-first guard:** Whispered speech drops `voiced_ratio` and surges high-frequency
  breath tilt (`hf_lf_db`), while pitch trackers often latch onto upper formants (`f0` spikes).
  Whisper is therefore classified first and never allowed to trigger high-pitch/animated cues
  or pollute the caller's normal F0 / spectral baseline.
- **KV-cache safe:** Cues are injected onto the user turn (never into `system_prompt`) and
  omitted completely on normal/unremarkable turns.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


def _finite_float(mapping: Mapping[str, Any], key: str) -> float | None:
    raw = mapping.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


@dataclass
class VoiceCueObservation:
    """Result of evaluating one transcribed utterance's paralinguistic acoustics."""

    cues: list[str] = field(default_factory=list)
    summary: str = ""
    acoustics: dict[str, float] = field(default_factory=dict)
    deltas: dict[str, float] = field(default_factory=dict)
    baseline_turns: int = 0
    is_whisper: bool = False


class ParalinguisticVoiceObserver:
    """Per-session rolling EMA baseline converting raw STT acoustics into relative voice cues."""

    def __init__(
        self,
        *,
        ema_alpha: float = 0.22,
        min_voiced_s: float = 0.50,
        min_words: int = 3,
        min_whisper_voiced_s: float = 0.30,
        min_whisper_words: int = 2,
        min_whisper_duration_s: float = 0.45,
        min_baseline_turns: int = 2,
    ) -> None:
        self.ema_alpha = max(0.05, min(0.8, float(ema_alpha)))
        self.min_voiced_s = max(0.1, float(min_voiced_s))
        self.min_words = max(1, int(min_words))
        self.min_whisper_voiced_s = max(0.1, float(min_whisper_voiced_s))
        self.min_whisper_words = max(1, int(min_whisper_words))
        self.min_whisper_duration_s = max(0.1, float(min_whisper_duration_s))
        self.min_baseline_turns = max(1, int(min_baseline_turns))
        self.reset()

    def reset(self) -> None:
        self._turns_seen: int = 0
        self._base_rms_db: float | None = None
        self._base_log2_f0: float | None = None
        self._base_f0_iqr_st: float | None = None
        self._base_hf_lf_db: float | None = None
        self._base_voiced_ratio: float | None = None
        self._base_pause_ratio: float | None = None
        self._base_wps: float | None = None

    @property
    def turns_seen(self) -> int:
        return self._turns_seen

    @property
    def baseline_f0_hz(self) -> float | None:
        return round(2.0 ** self._base_log2_f0, 1) if self._base_log2_f0 is not None else None

    def _ema(self, prev: float | None, value: float | None) -> float | None:
        if value is None:
            return prev
        if prev is None:
            return value
        return (1.0 - self.ema_alpha) * prev + self.ema_alpha * value

    def observe(
        self,
        acoustics: Mapping[str, Any] | None,
        *,
        duration_s: float | None = None,
        text: str | None = None,
    ) -> VoiceCueObservation:
        """Analyze one utterance's raw acoustics, emit relative cues, and update the baseline.

        Short backchannel utterances ("yeah", "ok", "wait" — `< min_voiced_s` or `< min_words`
        when transcript text is provided) expose raw telemetry without emitting spurious pace/
        pitch-spread cues or polluting the caller's rolling EMA baseline.
        """
        if not acoustics or not isinstance(acoustics, Mapping):
            return VoiceCueObservation(baseline_turns=self._turns_seen)

        rms_db = _finite_float(acoustics, "rms_db")
        peak_db = _finite_float(acoustics, "peak_db")
        voiced_s = _finite_float(acoustics, "voiced_s")
        voiced_ratio = _finite_float(acoustics, "voiced_ratio")
        pause_ratio = _finite_float(acoustics, "pause_ratio")
        f0_hz = _finite_float(acoustics, "f0_median_hz")
        if f0_hz is not None and f0_hz <= 20.0:
            f0_hz = None
        f0_iqr_st = _finite_float(acoustics, "f0_iqr_st")
        hf_lf_db = _finite_float(acoustics, "hf_lf_db")
        wps = _finite_float(acoustics, "words_per_sec")
        if wps is not None and wps <= 0.0:
            wps = None

        clean: dict[str, float] = {}
        for k, v in (
            ("rms_db", rms_db),
            ("peak_db", peak_db),
            ("voiced_s", voiced_s),
            ("voiced_ratio", voiced_ratio),
            ("pause_ratio", pause_ratio),
            ("f0_median_hz", f0_hz),
            ("f0_iqr_st", f0_iqr_st),
            ("hf_lf_db", hf_lf_db),
            ("words_per_sec", wps),
        ):
            if v is not None:
                clean[k] = round(v, 3)
        if isinstance(duration_s, (int, float)) and not isinstance(duration_s, bool) and math.isfinite(duration_s):
            clean["duration_s"] = round(float(duration_s), 2)

        word_count = len(text.split()) if isinstance(text, str) else None
        # Whisper eligibility uses speaking time, not voiced time: a truly unvoiced whisper
        # ("Shhh, listen!") can have voiced_s near zero while lasting a full second. Prefer
        # words / words_per_sec (heylook's active-speech estimate) over duration_s, which
        # includes browser VAD padding at either end.
        speech_s: float | None = None
        if word_count and wps:
            speech_s = word_count / wps
        elif "duration_s" in clean:
            speech_s = clean["duration_s"]
        long_enough_for_whisper = (voiced_s is not None and voiced_s >= self.min_whisper_voiced_s) or (
            speech_s is not None and speech_s >= self.min_whisper_duration_s
        )
        enough_for_whisper = long_enough_for_whisper and (
            word_count is None or word_count >= self.min_whisper_words
        )
        enough_for_full = (
            voiced_s is not None
            and voiced_s >= self.min_voiced_s
            and (word_count is None or word_count >= self.min_words)
        )

        # Too brief / single-word backchannel -> expose raw telemetry only, skip cues & EMA update.
        if not enough_for_whisper:
            return VoiceCueObservation(acoustics=clean, baseline_turns=self._turns_seen)

        deltas: dict[str, float] = {}
        f0_delta_st: float | None = None
        hf_delta_db: float | None = None
        rms_delta_db: float | None = None
        voiced_delta: float | None = None
        pause_delta: float | None = None
        wps_ratio: float | None = None

        if self._turns_seen > 0:
            if f0_hz is not None and self._base_log2_f0 is not None:
                f0_delta_st = 12.0 * (math.log2(f0_hz) - self._base_log2_f0)
                deltas["f0_delta_st"] = round(f0_delta_st, 2)
            if hf_lf_db is not None and self._base_hf_lf_db is not None:
                hf_delta_db = hf_lf_db - self._base_hf_lf_db
                deltas["hf_delta_db"] = round(hf_delta_db, 2)
            if rms_db is not None and self._base_rms_db is not None:
                rms_delta_db = rms_db - self._base_rms_db
                deltas["rms_delta_db"] = round(rms_delta_db, 2)
            if voiced_ratio is not None and self._base_voiced_ratio is not None:
                voiced_delta = voiced_ratio - self._base_voiced_ratio
                deltas["voiced_delta"] = round(voiced_delta, 3)
            if pause_ratio is not None and self._base_pause_ratio is not None:
                pause_delta = pause_ratio - self._base_pause_ratio
                deltas["pause_delta"] = round(pause_delta, 3)
            if wps is not None and self._base_wps is not None and self._base_wps >= 0.8:
                wps_ratio = wps / self._base_wps
                deltas["wps_ratio"] = round(wps_ratio, 2)

        # ── 1) Whisper detection FIRST (AGC-safe via voicing drop + breathy HF tilt) ──
        is_whisper = False
        # heylook returns f0 = null on whispers and silence; transcribed words rule out silence.
        if f0_hz is None and voiced_ratio is not None and voiced_ratio <= 0.40:
            is_whisper = True
        if not is_whisper and voiced_ratio is not None and hf_lf_db is not None:
            if voiced_ratio <= 0.62 and hf_lf_db >= -13.0:
                is_whisper = True
            elif voiced_ratio <= 0.55 and hf_lf_db >= -16.5:
                is_whisper = True
            elif (
                hf_delta_db is not None
                and voiced_delta is not None
                and hf_delta_db >= 5.0
                and voiced_delta <= -0.18
                and voiced_ratio <= 0.72
            ):
                is_whisper = True
        if (
            not is_whisper
            and rms_delta_db is not None
            and voiced_ratio is not None
            and rms_delta_db <= -8.0
            and voiced_ratio <= 0.66
        ):
            is_whisper = True

        cues: list[str] = []
        if is_whisper:
            cues.append("hushed whisper")
            # Do not let unvoiced formant pitch or breath tilt corrupt the caller's modal baseline.
            summary = "[Caller voice: hushed whisper]"
            return VoiceCueObservation(
                cues=cues,
                summary=summary,
                acoustics=clean,
                deltas=deltas,
                baseline_turns=self._turns_seen,
                is_whisper=True,
            )

        # Short 2-word / <0.5s non-whisper utterances ("oh yeah", "not yet") have noisy pitch
        # spread and wps estimates — skip non-whisper cues and leave the rolling EMA untouched.
        if not enough_for_full:
            return VoiceCueObservation(
                acoustics=clean,
                deltas=deltas,
                baseline_turns=self._turns_seen,
                is_whisper=False,
            )

        crest_db = (peak_db - rms_db) if (peak_db is not None and rms_db is not None) else None

        if self._turns_seen < self.min_baseline_turns:
            # Seeding: relative cues need a few normal turns of this caller first. Absolute
            # thresholds would misfire across mics, rooms, and kids vs adults.
            pass
        else:
            # Calibrated Turn 2+: relative cues against this caller's rolling baseline.
            high_energy = (
                f0_delta_st is not None
                and (
                    (
                        f0_delta_st >= 3.0
                        and (
                            (hf_delta_db is not None and hf_delta_db >= 3.5)
                            or (rms_delta_db is not None and rms_delta_db >= 4.0)
                            or (wps_ratio is not None and wps_ratio >= 1.15)
                        )
                    )
                    or (
                        f0_delta_st >= 2.2
                        and wps_ratio is not None
                        and wps_ratio >= 1.22
                        and hf_delta_db is not None
                        and hf_delta_db >= 2.5
                    )
                )
            )
            if high_energy:
                is_urgent = (
                    (crest_db is not None and crest_db >= 20.5 and (hf_delta_db or 0.0) >= 6.0)
                    or (wps_ratio is not None and wps_ratio >= 1.22)
                )
                cues.append("urgent and intense" if is_urgent else "bright and animated")
            elif (
                f0_iqr_st is not None
                and self._base_f0_iqr_st is not None
                and f0_iqr_st >= max(7.0, self._base_f0_iqr_st + 3.0)
                and (f0_delta_st is None or f0_delta_st >= 1.5)
            ):
                cues.append("expressive and upbeat")

            heavy_pauses = (
                pause_ratio is not None
                and self._base_pause_ratio is not None
                and pause_ratio >= max(0.35, self._base_pause_ratio + 0.18)
            )
            low_flat_pitch = (
                (f0_delta_st is not None and f0_delta_st <= -2.0)
                or (f0_iqr_st is not None and f0_iqr_st <= 3.5)
            )
            if heavy_pauses and low_flat_pitch:
                cues.append("low-energy and hesitant")
            elif heavy_pauses:
                cues.append("pausing thoughtfully")
            elif (
                f0_delta_st is not None
                and f0_delta_st <= -2.8
                and f0_iqr_st is not None
                and f0_iqr_st <= 4.2
            ):
                cues.append("quiet and subdued")

            # Volume shifts (helpful when AGC is off or bypassed)
            if rms_delta_db is not None and rms_delta_db <= -6.0 and not cues:
                cues.append("speaking softly")
            elif rms_delta_db is not None and rms_delta_db >= 6.0 and not high_energy:
                cues.append("speaking loudly")

            # Relative speaking pace
            if wps_ratio is not None and wps is not None:
                if wps_ratio >= 1.32 and wps >= 3.6 and voiced_s >= 0.8:
                    cues.append("speaking quickly")
                elif wps_ratio <= 0.70 and wps <= 2.2 and voiced_s >= 1.2:
                    cues.append("speaking slowly")

        # Update rolling EMA baseline using this non-whispered utterance.
        self._base_rms_db = self._ema(self._base_rms_db, rms_db)
        self._base_log2_f0 = self._ema(
            self._base_log2_f0, math.log2(f0_hz) if f0_hz is not None else None
        )
        self._base_f0_iqr_st = self._ema(self._base_f0_iqr_st, f0_iqr_st)
        self._base_hf_lf_db = self._ema(self._base_hf_lf_db, hf_lf_db)
        self._base_voiced_ratio = self._ema(self._base_voiced_ratio, voiced_ratio)
        self._base_pause_ratio = self._ema(self._base_pause_ratio, pause_ratio)
        self._base_wps = self._ema(self._base_wps, wps)
        self._turns_seen += 1

        cues = cues[:2]
        summary = f"[Caller voice: {', '.join(cues)}]" if cues else ""
        return VoiceCueObservation(
            cues=cues,
            summary=summary,
            acoustics=clean,
            deltas=deltas,
            baseline_turns=self._turns_seen,
            is_whisper=False,
        )
