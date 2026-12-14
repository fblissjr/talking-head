"""What the active LLM and TTS models support."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Any

from talking_head.orchestrator.services import AppServices
from talking_head.prompts import KNOWN_TTS_SPEAKER_HINTS
from talking_head.tuner import RuntimeProfile
from talking_head.vision_geometry import VisionGeometry

logger = logging.getLogger(__name__)

# `top_k` and `subtalker_temperature` on POST /v1/audio/speech were added in heylook v2.0.425
# (the endpoint uses extra="forbid", so older servers would answer 422 if auto-injected).
DECOUPLED_TTS_SAMPLING_MIN_VERSION: tuple[int, int, int] = (2, 0, 425)


def parse_server_version(raw: str | None) -> tuple[int, ...] | None:
    """Parse a numeric semver prefix like `'2.0.427'` or `'v2.0.425-rc1'` into ints."""
    text = str(raw or "").strip()
    if not text:
        return None
    if text.startswith(("v", "V")):
        text = text[1:]
    parts: list[int] = []
    for chunk in text.split("."):
        digits: list[str] = []
        for ch in chunk:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if not digits:
            break
        parts.append(int("".join(digits)))
    return tuple(parts) if len(parts) >= 2 else None


def build(s: AppServices) -> SimpleNamespace:
    """The helpers, bound to one app's services."""
    config = s.config
    llm = s.llm
    runtime_state = s.runtime_state

    caps_last_attempt_s: float | None = None
    caps_retry_cooldown_s: float = 10.0

    def _raw_server_version() -> str | None:
        prof_now: RuntimeProfile | None = runtime_state.get("profile")
        raw = getattr(prof_now, "server_version", None) if prof_now is not None else None
        if raw and str(raw).strip():
            return str(raw).strip()
        fallback = getattr(llm, "server_version", None)
        return str(fallback).strip() if isinstance(fallback, str) and fallback.strip() else None

    async def _ensure_model_info(model_id: str | None) -> Any | None:
        """Return cached `HeylookModelInfo` for `model_id`, refreshing `/v1/models` once on miss."""
        nonlocal caps_last_attempt_s
        now_s = time.monotonic()
        if (
            _raw_server_version() is None
            and (caps_last_attempt_s is None or (now_s - caps_last_attempt_s) >= caps_retry_cooldown_s)
            and config.tts.backend == "heylook_audio"
            and llm.supports_model_catalog
            and callable(getattr(llm, "get_capabilities", None))
        ):
            caps_last_attempt_s = now_s
            try:
                caps = await llm.get_capabilities()
                if isinstance(caps, dict) and isinstance(caps.get("server_version"), str):
                    ver_s = caps["server_version"].strip()
                    if ver_s:
                        llm.server_version = ver_s
            except Exception as exc:
                logger.debug("Lazy capabilities refresh failed: %s", exc)
        if not model_id or not llm.supports_model_catalog:
            return None
        info = llm.get_cached_model_info(model_id)
        if info is not None:
            return info
        try:
            await llm.list_model_info()
            return llm.get_cached_model_info(model_id)
        except Exception as exc:
            logger.debug("Model metadata refresh failed for model=%s: %s", model_id, exc)
            return None

    def _supports_vision_model(model_id: str) -> bool:
        if config.heylook.backend == "mock":
            return True
        if not llm.supports_model_catalog:
            return False
        info = llm.get_cached_model_info(model_id)
        return bool(info is not None and info.supports_vision)

    def _active_llm_model_id(model_id: str | None = None) -> str:
        if model_id and str(model_id).strip():
            return str(model_id).strip()
        if config.heylook.model and str(config.heylook.model).strip():
            return str(config.heylook.model).strip()
        prof_now: RuntimeProfile | None = runtime_state.get("profile")
        if prof_now is not None and prof_now.selected_model:
            return str(prof_now.selected_model).strip()
        return ""

    def _active_vision_geometry(model_id: str | None = None) -> VisionGeometry:
        mid = _active_llm_model_id(model_id)
        if llm.supports_model_catalog and mid:
            info = llm.get_cached_model_info(mid)
            if info is not None:
                return info.vision_geometry()
        prof_now: RuntimeProfile | None = runtime_state.get("profile")
        if prof_now is not None:
            return VisionGeometry(
                patch_align_px=int(prof_now.vision_patch_align_px or 32),
                min_pixels=int(prof_now.vision_min_pixels or 65536),
                supports_system_media=bool(prof_now.supports_system_media),
                supports_video=bool(prof_now.supports_video),
            )
        return VisionGeometry()

    def _fallback_prompt_speakers(live_speakers: list[str]) -> list[str]:
        if live_speakers:
            return list(live_speakers)
        cfg_voice = (config.tts.voice or "").strip()
        if cfg_voice and cfg_voice.lower() != "default":
            return [cfg_voice]
        if config.tts.backend == "mock" or config.heylook.backend == "mock":
            return list(KNOWN_TTS_SPEAKER_HINTS.keys())
        return []

    def _match_tts_model_from_cache(voice_mode: str) -> str | None:
        if not llm.supports_model_catalog:
            return config.tts.model or None
        infos = [info for info in llm.cached_model_infos() if info.supports_tts]
        configured_id = (config.tts.model or "").strip()
        configured = next((i for i in infos if i.id == configured_id), None) if configured_id else None

        def _is_custom(info: Any) -> bool:
            mt = (info.tts_model_type or "").lower()
            return mt in ("custom_voice", "customvoice") or "customvoice" in info.id.lower()

        def _is_design(info: Any) -> bool:
            mt = (info.tts_model_type or "").lower()
            return mt in ("voice_design", "voicedesign") or "voicedesign" in info.id.lower()

        def _is_base(info: Any) -> bool:
            mt = (info.tts_model_type or "").lower()
            return mt == "base" or "-base" in info.id.lower() or "base-" in info.id.lower()

        if voice_mode == "cloned_voice":
            dual = [i for i in infos if i.supports_voice_cloning and i.supports_tts_instruct]
            base_models = [i for i in infos if _is_base(i)]
            clonable_base = [i for i in base_models if i.supports_voice_cloning] or base_models

            def _pick_dual() -> str | None:
                if not dual:
                    return None
                if configured is not None and configured in dual:
                    return configured.id
                custom_dual = [i for i in dual if _is_custom(i)]
                return (custom_dual or dual)[0].id

            def _pick_base() -> str | None:
                if not clonable_base:
                    return None
                if configured is not None and configured in clonable_base:
                    return configured.id
                return clonable_base[0].id

            if config.tts.prefer_base_for_clones:
                # Full ICL on Base (ref_audio + ref_text) for closer voice clones; falls back
                # to dual-capable CustomVoice when no Base model is available on heylook.
                chosen = _pick_base() or _pick_dual()
            else:
                # Prefer dual-capable models (voice_cloning + tts_instruct, e.g. CustomVoice v2.0.351+)
                # so built-in and cloned characters run on one hot TTS model with live style steering.
                chosen = _pick_dual() or _pick_base()
            if chosen:
                return chosen
            cloners = [i for i in infos if i.supports_voice_cloning]
            if configured is not None and configured in cloners:
                return configured.id
            return cloners[0].id if cloners else None
        if voice_mode == "voice_design":
            if configured is not None and _is_design(configured):
                return configured.id
            for info in infos:
                if _is_design(info):
                    return info.id
            return None
        if voice_mode == "custom_voice":
            if configured is not None and _is_custom(configured):
                return configured.id
            for info in infos:
                if _is_custom(info):
                    return info.id
        return None

    async def _resolve_tts_model_for_mode(voice_mode: str) -> str | None:
        if not llm.supports_model_catalog:
            return config.tts.model or None
        matched = _match_tts_model_from_cache(voice_mode)
        if matched:
            return matched
        try:
            await llm.list_model_info()
        except Exception as exc:
            logger.debug("TTS model discovery failed for mode=%s: %s", voice_mode, exc)
        matched = _match_tts_model_from_cache(voice_mode)
        if matched:
            return matched
        if voice_mode in ("cloned_voice", "voice_design"):
            return None
        infos = [info for info in llm.cached_model_infos() if info.supports_tts]
        return config.tts.model or (infos[0].id if infos else None)

    def _tts_instruct_policy(tts_model_id: str | None) -> tuple[bool, int]:
        if config.tts.backend == "mock":
            return True, 512
        if config.tts.backend != "heylook_audio":
            return False, 512
        if llm.supports_model_catalog:
            mid = tts_model_id or config.tts.model
            info = llm.get_cached_model_info(mid)
            if info is None:
                return False, 512
            return info.supports_tts_instruct, info.tts_max_instruct_chars
        return False, 512

    def _tts_prosody_policy(tts_model_id: str | None) -> tuple[bool, list[str], float, float, int]:
        if config.tts.backend != "heylook_audio":
            return False, [], -2.0, 2.0, 16
        if llm.supports_model_catalog:
            mid = tts_model_id or config.tts.model
            info = llm.get_cached_model_info(mid)
            if info is None or not info.supports_tts_prosody or not info.tts_prosody_axes:
                return False, [], -2.0, 2.0, 16
            lo, hi, cap = info.tts_prosody_bounds
            return True, list(info.tts_prosody_axes), lo, hi, cap
        return False, [], -2.0, 2.0, 16

    def _tts_decoupled_sampling_policy() -> bool:
        """Fail-closed check for heylook >= 2.0.425 (`top_k` & `subtalker_temperature`)."""
        if config.tts.backend != "heylook_audio":
            return False
        ver = parse_server_version(_raw_server_version())
        if ver is None:
            return False
        padded = ver + (0,) * max(0, 3 - len(ver))
        return padded[:3] >= DECOUPLED_TTS_SAMPLING_MIN_VERSION

    def _tts_strip_decoupled_overrides() -> bool:
        """True only when connected to a verified pre-2.0.425 `heylook_audio` server."""
        if config.tts.backend != "heylook_audio":
            return False
        ver = parse_server_version(_raw_server_version())
        if ver is None:
            return False
        padded = ver + (0,) * max(0, 3 - len(ver))
        return padded[:3] < DECOUPLED_TTS_SAMPLING_MIN_VERSION

    return SimpleNamespace(
        _ensure_model_info=_ensure_model_info,
        _supports_vision_model=_supports_vision_model,
        _active_llm_model_id=_active_llm_model_id,
        _active_vision_geometry=_active_vision_geometry,
        _fallback_prompt_speakers=_fallback_prompt_speakers,
        _match_tts_model_from_cache=_match_tts_model_from_cache,
        _resolve_tts_model_for_mode=_resolve_tts_model_for_mode,
        _tts_instruct_policy=_tts_instruct_policy,
        _tts_prosody_policy=_tts_prosody_policy,
        _tts_decoupled_sampling_policy=_tts_decoupled_sampling_policy,
        _tts_strip_decoupled_overrides=_tts_strip_decoupled_overrides,
    )
