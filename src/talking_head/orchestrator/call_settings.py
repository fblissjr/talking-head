"""A call's character settings, layered and resolved in one place.

    character's saved settings      (the LoadedCharacter being put on the call)
      + call-wide modes             (CallModes: dumb mode, kept across character switches)
      + the caller's in-call tweaks (CallOverrides: cleared by a switch, kept by a reload)
      = ResolvedSettings            (what the TurnManager is given)

The per-turn mood is applied later, at turn time, on top of `ResolvedSettings.tts_prosody`.

Survival rules, decided here once (docs/FOUNDATION_PLAN.md, "Call settings"):
- switching to a different character clears CallOverrides;
- reloading the same character (Workshop save, banter restore, re-select) keeps them;
- "New conversation" keeps them;
- CallModes survive all three.

`resolve_call_settings` is pure: model capabilities come in as lookup functions and the
result is a new object, so every rule above is a plain unit test
(tests/test_call_settings.py).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from talking_head.clients.heylook import sanitize_steering_weights
from talking_head.clients.tts import sanitize_prosody_weights
from talking_head.protocol import Persona

# Persona fields the caller can change mid-call.
PERSONA_OVERRIDE_FIELDS: tuple[str, ...] = (
    "system_prompt",
    "tts_instruct",
    "speech_speed",
    "speech_pitch_semitones",
    "voice_fx_preset",
)
# TurnManager controls the caller can change mid-call that a character also saves.
LIVE_OVERRIDE_FIELDS: tuple[str, ...] = (
    "temperature",
    "tts_prosody",
    "llm_steering",
    "dynamic_emotion_instruct",
)
OVERRIDE_FIELDS: tuple[str, ...] = (
    *PERSONA_OVERRIDE_FIELDS,
    "tts_voice",
    "tts_model",
    *LIVE_OVERRIDE_FIELDS,
)

# Bounds the Workshop and X-Ray use for a saved character temperature.
_TEMPERATURE_MIN = 0.0
_TEMPERATURE_MAX = 2.0

# (supported, axes, weight_min, weight_max, max_axes) for a TTS model id.
ProsodyPolicy = Callable[[str | None], tuple[bool, list[str], float, float, int]]
# (supported, axes, weight_min, weight_max) for an LLM model id.
SteeringPolicy = Callable[[str | None], tuple[bool, list[str], float, float]]


class CallOverrides:
    """Every setting the caller changed during the call, and only those.

    A field that was never set is absent, which is different from a field set to an empty
    value: `temperature=None` means "the caller asked for the server's default", while an
    absent temperature means "use the character's".
    """

    def __init__(self) -> None:
        self._values: dict[str, Any] = {}
        self._not_chosen: set[str] = set()

    def set(self, name: str, value: Any, *, chosen: bool = True) -> None:
        """Record a tweak. `chosen=False` marks a value the caller reset to rather than picked
        (X-Ray "Reset to Config"), which modes may still adjust."""
        if name not in OVERRIDE_FIELDS:
            raise KeyError(f"not an in-call override: {name}")
        self._values[name] = copy.deepcopy(value)
        if chosen:
            self._not_chosen.discard(name)
        else:
            self._not_chosen.add(name)

    def unset(self, name: str) -> None:
        self._values.pop(name, None)
        self._not_chosen.discard(name)

    def clear(self) -> None:
        self._values.clear()
        self._not_chosen.clear()

    def is_chosen(self, name: str) -> bool:
        return name in self._values and name not in self._not_chosen

    def is_set(self, name: str) -> bool:
        return name in self._values

    def get(self, name: str, default: Any = None) -> Any:
        return copy.deepcopy(self._values.get(name, default))

    def names(self) -> list[str]:
        return list(self._values)


@dataclass
class CallModes:
    """Call-wide modes. Unlike CallOverrides they apply to every character on the call.

    `dumb_mode`: None follows each character's saved setting; True or False applies to
    every character until the caller changes it again.
    """

    dumb_mode: bool | None = None


@dataclass(frozen=True)
class ResolvedSettings:
    persona: Persona
    tts_model: str | None
    voice: str
    tts_prosody: dict[str, float]
    llm_steering: dict[str, float]
    temperature: Any
    temperature_from_caller: bool
    dynamic_emotion_instruct: bool
    dumb_mode: bool


def _saved_temperature(persona: Persona, default: Any) -> Any:
    raw = persona.llm_temperature
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return round(max(_TEMPERATURE_MIN, min(_TEMPERATURE_MAX, float(raw))), 2)
    return default


def _resolve_prosody(
    raw: Any, tts_model: str | None, policy: ProsodyPolicy, *, strict_caps: bool
) -> dict[str, float]:
    if not isinstance(raw, dict) or not raw:
        return {}
    supported, axes, lo, hi, cap = policy(tts_model)
    if strict_caps and (not supported or not axes):
        return {}
    return sanitize_prosody_weights(
        raw, allowed_axes=axes if axes else None, weight_min=lo, weight_max=hi, max_axes=cap
    )


def _resolve_steering(
    raw: Any, llm_model: str | None, policy: SteeringPolicy, *, strict_caps: bool
) -> dict[str, float]:
    if not isinstance(raw, dict) or not raw:
        return {}
    supported, axes, lo, hi = policy(llm_model)
    if strict_caps and (not supported or not axes):
        return {}
    return sanitize_steering_weights(
        raw, allowed_axes=axes if axes else None, weight_min=lo, weight_max=hi
    )


def resolve_call_settings(
    *,
    persona: Persona,
    tts_model: str | None,
    voice: str,
    overrides: CallOverrides | None,
    modes: CallModes,
    llm_model: str | None,
    prosody_policy: ProsodyPolicy,
    steering_policy: SteeringPolicy,
    strict_caps: bool,
    default_tts_model: str | None,
    default_temperature: Any,
    default_dynamic_emotion: bool,
) -> ResolvedSettings:
    """Combine a character's saved settings with the call's modes and the caller's tweaks.

    `persona`, `tts_model` and `voice` are the character as loaded (its voice already checked
    against the TTS server). Pass `overrides=None` for a character that must not take the
    caller's tweaks (a banter guest). `strict_caps` drops prosody or steering the active model
    does not support instead of passing it through unchecked (the real heylook client).
    """
    ov = overrides if overrides is not None else CallOverrides()

    persona_updates: dict[str, Any] = {
        name: ov.get(name) for name in PERSONA_OVERRIDE_FIELDS if ov.is_set(name)
    }
    eff_voice = str(ov.get("tts_voice")) if ov.is_set("tts_voice") else voice
    persona_updates["voice"] = eff_voice
    eff_persona = persona.model_copy(update=persona_updates, deep=True)

    eff_tts_model = (
        str(ov.get("tts_model")) if ov.is_set("tts_model") else (tts_model or default_tts_model)
    )

    raw_prosody = ov.get("tts_prosody") if ov.is_set("tts_prosody") else persona.tts_prosody
    raw_steering = ov.get("llm_steering") if ov.is_set("llm_steering") else persona.llm_steering

    if ov.is_set("temperature"):
        temperature = ov.get("temperature")
        temperature_from_caller = temperature is not None and ov.is_chosen("temperature")
    else:
        temperature = _saved_temperature(persona, default_temperature)
        temperature_from_caller = False

    if ov.is_set("dynamic_emotion_instruct"):
        dynamic = bool(ov.get("dynamic_emotion_instruct"))
    elif isinstance(persona.dynamic_emotion_instruct, bool):
        dynamic = persona.dynamic_emotion_instruct
    else:
        dynamic = bool(default_dynamic_emotion)

    dumb = modes.dumb_mode if modes.dumb_mode is not None else bool(persona.dumb_mode)

    return ResolvedSettings(
        persona=eff_persona,
        tts_model=eff_tts_model,
        voice=eff_voice,
        # Re-checked against the model that will actually speak, so a TTS model change drops
        # axes the new model does not have.
        tts_prosody=_resolve_prosody(
            raw_prosody, eff_tts_model, prosody_policy, strict_caps=strict_caps
        ),
        llm_steering=_resolve_steering(
            raw_steering, llm_model, steering_policy, strict_caps=strict_caps
        ),
        temperature=temperature,
        temperature_from_caller=temperature_from_caller,
        dynamic_emotion_instruct=dynamic,
        dumb_mode=dumb,
    )


def settings_keys(keys: Iterable[str]) -> set[str]:
    """The subset of a `set_config` message's keys that change resolved settings."""
    return set(keys) & {*OVERRIDE_FIELDS, "dumb_mode", "model", "reset_samplers"}
