"""Interrupting the avatar: the opening words stay in the transcript (B10), and the barge-in
level follows what the mic actually hears from the speakers (B9)."""

from __future__ import annotations

import math

import numpy as np

from talking_head.config import VADConfig
from talking_head.orchestrator.vad import TurnEndpointDetector

SR = 16000
FRAME = 320  # 20 ms


def _frame(rms: float) -> bytes:
    """20 ms of a 220 Hz tone at the given RMS (0 for silence)."""
    t = np.arange(FRAME) / SR
    amp = rms * math.sqrt(2.0)
    return (np.sin(2 * math.pi * 220 * t) * amp * 32767).astype("<i2").tobytes()


def _cfg(**overrides: object) -> VADConfig:
    base: dict[str, object] = {
        "backend": "energy",
        "rms_threshold": 0.022,
        "barge_in_rms_multiplier": 2.4,  # the speakers preset
        "barge_in_min_speech_ms": 280,
        "pre_roll_ms": 250,
        "silence_ms": 400,
        "min_speech_ms": 200,
    }
    base.update(overrides)
    return VADConfig(**base)  # type: ignore[arg-type]


def _push(vad: TurnEndpointDetector, rms: float, ms: int, *, playback: bool) -> list:
    events = []
    for _ in range(ms // 20):
        events.extend(vad.push_pcm16(_frame(rms), speaking_playback=playback))
    return events


QUIET_SPEECH = 0.035  # above rms_threshold, below the speakers barge-in level (0.0528)
LOUD_SPEECH = 0.08


def test_an_interruption_keeps_the_words_said_before_it_registered() -> None:
    vad = TurnEndpointDetector(_cfg(barge_in_adaptive=False))
    _push(vad, 0.0, 400, playback=True)
    # "Can you" at a normal level, then louder: only the loud part crosses the barge-in level.
    assert not any(e.kind == "speech_start" for e in _push(vad, QUIET_SPEECH, 600, playback=True))
    started = _push(vad, LOUD_SPEECH, 400, playback=True)
    assert any(e.kind == "speech_start" for e in started)
    ready = [e for e in _push(vad, 0.0, 600, playback=False) if e.kind == "utterance_ready"]
    assert ready
    # The utterance ends after silence_ms (400) of trailing silence. Lead-in 600 + loud 400 +
    # trailing 400: the whole lead-in is there, not just the 250 ms pre-roll it was cut to.
    assert len(ready[0].pcm16) / 2 / SR * 1000 >= 600 + 400 + 400


def test_the_look_back_is_capped_and_closes_after_a_pause() -> None:
    vad = TurnEndpointDetector(_cfg(barge_in_adaptive=False, barge_in_lookback_ms=500))
    _push(vad, QUIET_SPEECH, 2000, playback=True)
    _push(vad, LOUD_SPEECH, 300, playback=True)
    ready = [e for e in _push(vad, 0.0, 600, playback=False) if e.kind == "utterance_ready"]
    held_ms = len(ready[0].pcm16) / 2 / SR * 1000 - 600
    assert held_ms <= 500 + 250 + 20, "look-back plus pre-roll, no more"

    vad = TurnEndpointDetector(_cfg(barge_in_adaptive=False, barge_in_lookback_ms=1500))
    _push(vad, QUIET_SPEECH, 600, playback=True)
    _push(vad, 0.0, 400, playback=True)  # longer than barge_in_onset_hold_ms: not one phrase
    _push(vad, LOUD_SPEECH, 300, playback=True)
    ready = [e for e in _push(vad, 0.0, 600, playback=False) if e.kind == "utterance_ready"]
    held_ms = len(ready[0].pcm16) / 2 / SR * 1000 - 600
    assert held_ms < 600, "speech before the pause is not prepended"


def test_barge_in_level_learns_a_quiet_speaker_leak() -> None:
    vad = TurnEndpointDetector(_cfg())
    static = 0.022 * 2.4
    assert vad.barge_in_rms_threshold() == static
    # The avatar talks for a while; the mic hears only a faint leak and nobody interrupts.
    _push(vad, 0.004, 2000, playback=True)
    _push(vad, 0.0, 40, playback=False)
    assert vad.barge_in_rms_threshold() == 0.022, "falls to rms_threshold, never below"
    # Now speech at a normal level interrupts, which it could not before.
    _push(vad, 0.0, 200, playback=True)
    started = _push(vad, QUIET_SPEECH, 400, playback=True)
    assert any(e.kind == "speech_start" for e in started)


def test_barge_in_level_never_rises_above_todays() -> None:
    vad = TurnEndpointDetector(_cfg())
    _push(vad, 0.04, 2000, playback=True)  # loud leak: learned level would be above static
    _push(vad, 0.0, 40, playback=False)
    assert vad.barge_in_rms_threshold() == 0.022 * 2.4


def test_an_interrupted_or_short_playback_teaches_nothing() -> None:
    vad = TurnEndpointDetector(_cfg())
    _push(vad, 0.0, 400, playback=True)
    _push(vad, LOUD_SPEECH, 400, playback=True)  # the caller interrupts
    _push(vad, 0.0, 800, playback=False)
    assert vad.barge_in_rms_threshold() == 0.022 * 2.4

    vad = TurnEndpointDetector(_cfg())
    _push(vad, 0.0, 600, playback=True)  # too short to say anything about the room
    _push(vad, 0.0, 40, playback=False)
    assert vad.barge_in_rms_threshold() == 0.022 * 2.4


def test_learning_is_off_for_push_to_talk_and_forgotten_on_a_new_setup() -> None:
    vad = TurnEndpointDetector(_cfg(barge_in_rms_multiplier=99.0, barge_in_adaptive=False))
    _push(vad, 0.0, 2000, playback=True)
    _push(vad, 0.0, 40, playback=False)
    assert vad.barge_in_rms_threshold() == 0.022 * 99.0

    vad = TurnEndpointDetector(_cfg())
    _push(vad, 0.0, 2000, playback=True)
    _push(vad, 0.0, 40, playback=False)
    assert vad.barge_in_rms_threshold() == 0.022
    vad.forget_echo_level()
    assert vad.barge_in_rms_threshold() == 0.022 * 2.4


def test_the_look_back_does_not_change_a_turn_without_playback() -> None:
    vad = TurnEndpointDetector(_cfg())
    _push(vad, 0.0, 400, playback=False)
    _push(vad, QUIET_SPEECH, 600, playback=False)
    ready = [e for e in _push(vad, 0.0, 600, playback=False) if e.kind == "utterance_ready"]
    assert ready
    assert abs(len(ready[0].pcm16) / 2 / SR * 1000 - (250 + 600 + 400)) <= 40


def test_a_short_interruption_counts_its_look_back_as_speech() -> None:
    # Headphones-like: a short loud burst is enough to interrupt. "Wait" at a normal level,
    # then a short "stop!": the utterance is long enough only with the look-back counted.
    vad = TurnEndpointDetector(
        _cfg(barge_in_adaptive=False, barge_in_min_speech_ms=100, min_speech_ms=260)
    )
    _push(vad, 0.0, 200, playback=True)
    _push(vad, QUIET_SPEECH, 300, playback=True)
    _push(vad, LOUD_SPEECH, 100, playback=True)
    events = _push(vad, 0.0, 600, playback=False)
    assert any(e.kind == "utterance_ready" for e in events)
    assert not any(e.kind == "speech_discarded" for e in events)
