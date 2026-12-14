"""Pure TTS delivery resolution shared by live calls (`TurnManager`) and Workshop `/audition`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from talking_head.clients.tts import (
    DECOUPLED_TTS_SAMPLING_KEYS as DECOUPLED_SAMPLING_KEYS,
    TTS_OVERRIDE_KEYS,
    sanitize_prosody_weights,
)
from talking_head.prompts import (
    DUMB_CLONE_VOICE_PROSODY,
    DUMB_VOICE_INSTRUCT,
    DUMB_VOICE_PROSODY,
    DUMB_VOICE_SUBTALKER_TEMPERATURE,
    DUMB_VOICE_TEMPERATURE,
    DUMB_VOICE_TOP_K,
    compose_tts_instruct,
    compose_tts_prosody,
)

# Default Code Predictor temperature for CustomVoice `x_vector_only` clones: cools timbre
# drift on codebooks 1..15 while keeping Talker codebook 0 at checkpoint defaults (0.9 / 50).
CLONE_SUBTALKER_TEMPERATURE: float = 0.30


@dataclass(frozen=True)
class TTSDelivery:
    """Resolved per-utterance TTS target, steering, sampling overrides, and Glass-Box receipt."""

    tts_model: str | None
    voice: str
    instruct: str
    prosody: dict[str, float]
    sampling: dict[str, Any]
    receipt: dict[str, Any]


def resolve_tts_delivery(
    *,
    tts_model: str | None,
    voice: str,
    is_clone: bool,
    supports_instruct: bool,
    max_instruct_chars: int = 512,
    supports_prosody: bool = False,
    prosody_axes: Iterable[str] = (),
    prosody_bounds: tuple[float, float] = (-2.0, 2.0),
    max_prosody_axes: int = 16,
    decoupled_sampling_ok: bool = False,
    strip_decoupled_overrides: bool = False,
    persona_tts_instruct: str = "",
    standing_prosody: Mapping[str, Any] | None = None,
    persona_tts_overrides: Mapping[str, Any] | None = None,
    config_tts_subtalker_temperature: float | None = None,
    request_overrides: Mapping[str, Any] | None = None,
    cleared_override_keys: Iterable[str] = (),
    mood: str | None = None,
    dynamic_emotion_enabled: bool = False,
    dumb_mode: bool = False,
) -> TTSDelivery:
    """Resolve `(instruct, prosody, sampling, receipt)` solely from explicit capability & config inputs.

    Option A prosody/instruct rule (matches `heylook` `#/audio`):
    - Suppress `instruct` (`""`) whenever `eff_prosody` is active AND either a non-neutral per-turn
      `[mood]` is active OR user standing `tts_prosody` contributes non-zero weights (preventing
      `heylook`'s 44% stacked L2 damping cap).
    - Keep `persona_tts_instruct` intact on neutral turns where only Dumb AI's light `amused`
      nudge (`0.15`/`0.25`) is active, preserving character accents.
    """
    axes_list = [str(a).strip() for a in prosody_axes if str(a).strip()]
    p_lo, p_hi = float(prosody_bounds[0]), float(prosody_bounds[1])
    p_cap = max(1, int(max_prosody_axes or 16))
    can_prosody = bool(supports_prosody and axes_list)

    user_standing: dict[str, float] = {}
    eff_prosody: dict[str, float] = {}
    if can_prosody:
        if standing_prosody:
            user_standing = sanitize_prosody_weights(
                standing_prosody,
                allowed_axes=axes_list,
                weight_min=p_lo,
                weight_max=p_hi,
                max_axes=p_cap,
            )
        combined_standing = dict(user_standing)
        if dumb_mode:
            dumb_layer = DUMB_CLONE_VOICE_PROSODY if is_clone else DUMB_VOICE_PROSODY
            for axis, weight in dumb_layer.items():
                combined_standing[axis] = combined_standing.get(axis, 0.0) + weight
        eff_prosody = compose_tts_prosody(
            mood if dynamic_emotion_enabled else None,
            overrides=combined_standing,
            allowed_axes=axes_list,
            weight_min=p_lo,
            weight_max=p_hi,
            max_axes=p_cap,
        )

    active_mood = bool(mood and str(mood).strip().lower() != "neutral" and dynamic_emotion_enabled)
    has_user_standing = bool(user_standing) and bool(eff_prosody)
    suppress_instruct = bool(eff_prosody and (active_mood or has_user_standing))
    instruct_suppressed_by_prosody = bool(
        suppress_instruct and supports_instruct and (persona_tts_instruct or "").strip()
    )

    limit = max(1, int(max_instruct_chars or 512))
    if not supports_instruct or suppress_instruct:
        eff_instruct = ""
    else:
        raw = (persona_tts_instruct or "").strip()
        if dumb_mode and not can_prosody:
            raw = f"{raw.rstrip(' .')}. {DUMB_VOICE_INSTRUCT}" if raw else DUMB_VOICE_INSTRUCT
        if active_mood and not can_prosody:
            eff_instruct = compose_tts_instruct(raw, mood, max_chars=limit)
        else:
            eff_instruct = raw[:limit] if raw else ""

    cleared = {str(k) for k in cleared_override_keys}
    sampling: dict[str, Any] = {}
    if persona_tts_overrides:
        for opt_key in TTS_OVERRIDE_KEYS:
            if opt_key in cleared:
                continue
            val = persona_tts_overrides.get(opt_key)
            if val is not None:
                sampling[opt_key] = val
    if request_overrides:
        for opt_key in TTS_OVERRIDE_KEYS:
            val = request_overrides.get(opt_key)
            if val is not None:
                sampling[opt_key] = val

    clone_subtalker_applied = False
    is_custom_voice_clone = bool(is_clone and supports_instruct)
    if dumb_mode:
        if "temperature" not in sampling:
            sampling["temperature"] = DUMB_VOICE_TEMPERATURE
        if decoupled_sampling_ok:
            if "top_k" not in sampling:
                sampling["top_k"] = DUMB_VOICE_TOP_K
            if "subtalker_temperature" not in sampling:
                if is_custom_voice_clone:
                    sampling["subtalker_temperature"] = CLONE_SUBTALKER_TEMPERATURE
                    clone_subtalker_applied = True
                else:
                    sampling["subtalker_temperature"] = DUMB_VOICE_SUBTALKER_TEMPERATURE
    elif (
        is_custom_voice_clone
        and decoupled_sampling_ok
        and "subtalker_temperature" not in sampling
        and config_tts_subtalker_temperature is None
    ):
        sampling["subtalker_temperature"] = CLONE_SUBTALKER_TEMPERATURE
        clone_subtalker_applied = True

    if not decoupled_sampling_ok and strip_decoupled_overrides:
        for key in DECOUPLED_SAMPLING_KEYS:
            sampling.pop(key, None)

    receipt: dict[str, Any] = {
        "tts_model": tts_model,
        "voice": voice,
        "is_clone": bool(is_clone),
        "instruct_suppressed_by_prosody": instruct_suppressed_by_prosody,
        "clone_subtalker_applied": clone_subtalker_applied,
        "sampling": dict(sampling),
    }

    return TTSDelivery(
        tts_model=tts_model,
        voice=voice,
        instruct=eff_instruct,
        prosody=eff_prosody,
        sampling=sampling,
        receipt=receipt,
    )


def build_tts_stream_kwargs(
    delivery: TTSDelivery,
    *,
    request_id: str,
    is_http_client: bool,
    supports_instruct: bool = False,
    max_instruct_chars: int = 512,
    supports_prosody: bool = False,
    prosody_bounds: tuple[float, float] = (-2.0, 2.0),
    max_prosody_axes: int = 16,
    strip_decoupled_overrides: bool = False,
) -> dict[str, Any]:
    """Convert a resolved `TTSDelivery` into keyword arguments for `synthesize_stream()`."""
    kwargs: dict[str, Any] = {
        "voice": delivery.voice,
        "model": delivery.tts_model,
        "instruct": delivery.instruct,
        "request_id": request_id,
    }
    if delivery.prosody:
        kwargs["prosody"] = delivery.prosody
    if is_http_client:
        if supports_instruct:
            kwargs["max_instruct_chars"] = max_instruct_chars
        if supports_prosody:
            kwargs["prosody_bounds"] = prosody_bounds
            kwargs["max_prosody_axes"] = max_prosody_axes
        if strip_decoupled_overrides:
            kwargs["exclude_sampling_keys"] = DECOUPLED_SAMPLING_KEYS
    kwargs.update(delivery.sampling)
    return kwargs
