"""Choosing and validating a character's voice."""

from __future__ import annotations

import asyncio
import logging
import re
from types import SimpleNamespace
from typing import Any, Iterable

import httpx
from fastapi import HTTPException

from talking_head.clients.heylook import VOICE_NAME_RE, HeylookHTTPStatusError
from talking_head.orchestrator.services import AppServices

logger = logging.getLogger(__name__)


def build(s: AppServices) -> SimpleNamespace:
    """The helpers, bound to one app's services."""
    config = s.config
    repo = s.repo
    blobs = s.blobs
    llm = s.llm
    _is_admin_profile = s.access._is_admin_profile
    _resolve_tts_model_for_mode = s.model_info._resolve_tts_model_for_mode
    _ensure_model_info = s.model_info._ensure_model_info
    _match_tts_model_from_cache = s.model_info._match_tts_model_from_cache

    def _scope_voice_name(
        char: dict[str, Any], raw_name: str, fallback_sha: str, caller: dict[str, Any]
    ) -> str:
        base_clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_name).strip("._-")
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{char['slug']}_{char['id'][:6]}").strip("_")
            if not base_clean.startswith(f"{prefix}_"):
                base_clean = f"{prefix}_{base_clean or fallback_sha[:6]}"
        safe_name = (base_clean or f"v_{fallback_sha[:8]}")[:60].strip("._-")
        if not safe_name or not VOICE_NAME_RE.match(safe_name):
            safe_name = f"v_{fallback_sha[:8]}"
        if repo.is_voice_owned_by_other_character(safe_name, exclude_character_id=char["id"]):
            raise HTTPException(
                status_code=409,
                detail=f"Voice name {safe_name!r} is already owned by another character",
            )
        return safe_name

    def _avoid_builtin_voice_collision(
        tts_model_id: str | None, name: str, fallback_sha: str
    ) -> str:
        """Suffix clone name if it collides with a built-in speaker on any cached TTS model."""
        if not llm.supports_model_catalog:
            return name
        builtin_lower: set[str] = set()
        cached_fn = getattr(llm, "cached_model_infos", None)
        if callable(cached_fn):
            raw_infos = cached_fn() or ()
            infos = raw_infos.values() if isinstance(raw_infos, dict) else raw_infos
            for m_info in infos:
                builtin_lower.update(
                    v.lower() for v in (getattr(m_info, "audio_builtin_voices", None) or ())
                )
        if tts_model_id:
            info = llm.get_cached_model_info(tts_model_id)
            if info is not None:
                builtin_lower.update(
                    v.lower() for v in (getattr(info, "audio_builtin_voices", None) or ())
                )
        if name.lower() in builtin_lower:
            base = name[:57].rstrip("._-") or "v"
            return f"{base}_{str(fallback_sha)[:6]}"
        return name

    def _match_builtin_speaker(voice_name: str, speakers: Iterable[str]) -> str | None:
        return {s.lower(): s for s in speakers}.get(voice_name.lower())

    async def _register_character_clone_voice(
        char: dict[str, Any],
        *,
        safe_name: str,
        voice_sha: str,
        wav_bytes: bytes,
        ref_text: str,
        origin: str,
        register_on_heylook: bool = True,
    ) -> tuple[str, str | None, Any]:
        """Register a character's WAV clone on heylook + `registered_voices`."""
        reg_model: str | None = None
        reg_resp: Any = None
        if register_on_heylook and llm.supports_voice_registry:
            if llm.supports_model_catalog and not llm.cached_model_infos():
                try:
                    await llm.list_model_info()
                except Exception:
                    pass
            reg_model = await _resolve_tts_model_for_mode("cloned_voice")
            if not reg_model:
                raise HTTPException(
                    status_code=503,
                    detail="No voice-cloning TTS model available on heylook",
                )
            await _ensure_model_info(reg_model)
            safe_name = _avoid_builtin_voice_collision(reg_model, safe_name, voice_sha)
            if repo.is_voice_owned_by_other_character(safe_name, exclude_character_id=char["id"]):
                raise HTTPException(
                    status_code=409,
                    detail=f"Voice name {safe_name!r} is already owned by another character",
                )
            try:
                reg_resp = await llm.register_voice(
                    reg_model,
                    safe_name,
                    wav_bytes,
                    ref_text=ref_text,
                    overwrite=True,
                )
            except HeylookHTTPStatusError as exc:
                if exc.status_code == 413:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "heylook voice store quota reached (too many registered voices or bytes). "
                            "Prune unused voices on heylook and try again."
                        ),
                    ) from exc
                if exc.status_code in (409, 422, 503):
                    raise HTTPException(
                        status_code=exc.status_code,
                        detail=f"heylook register_voice error: {exc}",
                    ) from exc
                raise HTTPException(
                    status_code=502, detail=f"heylook register_voice error: {exc}"
                ) from exc
            except (httpx.HTTPError, RuntimeError) as exc:
                raise HTTPException(
                    status_code=502, detail=f"heylook register_voice failed: {exc}"
                ) from exc
            repo.upsert_registered_voice(
                reg_model,
                safe_name,
                source_blob_sha256=voice_sha,
                ref_text=ref_text,
                origin=origin,
            )
        return safe_name, reg_model, reg_resp

    async def _sync_persona_voice(persona: Any) -> tuple[str | None, str]:
        voice_mode = str(getattr(persona, "voice_mode", "custom_voice") or "custom_voice")
        voice_name = str(getattr(persona, "voice", "default") or "default").strip() or "default"
        target_tts = await _resolve_tts_model_for_mode(voice_mode)

        if (
            voice_mode == "custom_voice"
            and voice_name != "default"
            and llm.supports_model_catalog
            and target_tts
        ):
            tts_info = llm.get_cached_model_info(target_tts)
            builtin_list = tts_info.audio_builtin_voices if tts_info is not None else []
            if builtin_list:
                matched = _match_builtin_speaker(voice_name, builtin_list)
                if matched:
                    voice_name = matched
                else:
                    fallback = (
                        _match_builtin_speaker(config.tts.voice or "", builtin_list)
                        or builtin_list[0]
                    )
                    logger.warning(
                        "TTS speaker %r is not offered by %s; falling back to %r",
                        voice_name,
                        target_tts,
                        fallback,
                    )
                    voice_name = fallback

        if (
            voice_mode == "cloned_voice"
            and getattr(persona, "voice_ref_sha256", None)
            and llm.supports_voice_registry
            and target_tts
        ):
            tts_info = await _ensure_model_info(target_tts)
            audio_eng = (tts_info.audio_engine or {}) if tts_info is not None else {}
            if tts_info is not None and isinstance(audio_eng.get("registered_voices"), list):
                known_voices = set(tts_info.audio_registered_voices)
            else:
                known_voices = (
                    set(tts_info.audio_voices) - set(tts_info.audio_builtin_voices)
                    if tts_info is not None
                    else set()
                )
            safe_name = (
                re.sub(r"[^a-zA-Z0-9._-]+", "_", voice_name)[:60].strip("._-")
                or f"v_{str(persona.voice_ref_sha256)[:8]}"
            )
            safe_name = _avoid_builtin_voice_collision(
                target_tts, safe_name, str(persona.voice_ref_sha256)
            )
            known_by_lower = {v.lower(): v for v in known_voices}
            matched_safe = known_by_lower.get(safe_name.lower())
            matched_voice = (
                known_by_lower.get(voice_name.lower())
                if safe_name.lower() == voice_name.lower()
                else None
            )
            if matched_safe is not None:
                voice_name = matched_safe
            elif matched_voice is not None:
                voice_name = matched_voice
            else:
                wav_bytes = blobs.read_bytes(str(persona.voice_ref_sha256))
                if wav_bytes:
                    try:
                        await llm.register_voice(
                            target_tts,
                            safe_name,
                            wav_bytes,
                            ref_text=str(getattr(persona, "voice_ref_text", "") or ""),
                            overwrite=True,
                        )
                        repo.upsert_registered_voice(
                            target_tts,
                            safe_name,
                            source_blob_sha256=str(persona.voice_ref_sha256),
                            ref_text=str(getattr(persona, "voice_ref_text", "") or ""),
                            origin="auto_sync",
                        )
                        voice_name = safe_name
                    except Exception as exc:
                        logger.warning("Self-healing register_voice failed for %s: %s", safe_name, exc)
        return target_tts, voice_name

    # ── Character voice consistency ───────────────────────────────────────
    # A character's voice is stored as (voice_mode, voice_id, voice_ref_sha256). Every
    # write goes through _resolve_voice_fields so the stored triple can always speak:
    #   custom_voice  -> a built-in speaker of the TTS model, or "default"
    #   cloned_voice  -> a named voice backed by a reference recording we hold, or a
    #                    name the caller says is already registered on the speech server
    voice_catalog_timeout_s = 4.0

    async def _tts_voices_for_mode(voice_mode: str) -> tuple[str | None, list[str], bool]:
        """(model id, voice names, verified) for the TTS model that serves `voice_mode`.

        `verified` is True only when the names come from the speech server's own model
        listing. An empty list means "cannot check", never "this model has no voices".
        """
        if not llm.supports_model_catalog:
            return (config.tts.model or None), [], False
        try:
            model_id = await asyncio.wait_for(
                _resolve_tts_model_for_mode(voice_mode), timeout=voice_catalog_timeout_s
            )
        except Exception:
            model_id = _match_tts_model_from_cache(voice_mode)
        info = llm.get_cached_model_info(model_id) if model_id else None
        if info is None:
            return model_id, [], False
        if voice_mode == "custom_voice":
            raw_list = info.audio_builtin_voices
        elif voice_mode == "cloned_voice" and isinstance(
            (info.audio_engine or {}).get("registered_voices"), list
        ):
            raw_list = info.audio_registered_voices
        else:
            raw_list = info.audio_voices
        voices = [str(v) for v in (raw_list or []) if str(v).strip()]
        return model_id, voices, bool(voices)

    def _is_generated_clone_name(char: dict[str, Any], voice_id: str, ref: str | None) -> bool:
        """True when `voice_id` is a name this app derives from one of the character's recordings."""
        refs = set(repo.list_character_voice_refs(str(char["id"])))
        if ref:
            refs.add(str(ref))
        low = voice_id.lower()
        return any(
            low.endswith(f"_{sha[:6].lower()}") or low == f"v_{sha[:8].lower()}" for sha in refs if sha
        )

    async def _resolve_voice_fields(
        char: dict[str, Any],
        *,
        current: dict[str, Any],
        requested: dict[str, Any],
        caller: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        """Turn a requested voice change into voice fields that can actually speak.

        `current` is the active version's voice fields ({} for a new character);
        `requested` holds only the voice keys the request carried. Returns the fields to
        store plus a plain-language notice when the request had to be adjusted. Raises
        HTTP 400 when the request explicitly asks for something that cannot speak.
        """
        cur_mode = str(current.get("voice_mode") or "custom_voice")
        cur_id = str(current.get("voice_id") or "default").strip() or "default"
        cur_ref = current.get("voice_ref_sha256") or None

        mode = str(requested.get("voice_mode") or cur_mode)
        if mode not in ("custom_voice", "cloned_voice", "external"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown voice source {mode!r}. Use 'custom_voice' for a built-in voice "
                    "or 'cloned_voice' for a cloned one."
                ),
            )
        mode_requested = "voice_mode" in requested
        mode_changed = mode != cur_mode

        ref = requested.get("voice_ref_sha256") or cur_ref
        ref_changed = bool(requested.get("voice_ref_sha256")) and requested["voice_ref_sha256"] != cur_ref
        if ref and blobs.get_metadata(str(ref)) is None:
            if requested.get("voice_ref_sha256"):
                raise HTTPException(
                    status_code=400,
                    detail="That voice recording is not in the library. Upload it again.",
                )
            ref = None

        if "voice_id" in requested:
            vid = str(requested["voice_id"] or "").strip()
        elif mode_changed or (ref_changed and mode == "cloned_voice"):
            # The stored name belongs to the other source or to the previous recording.
            vid = ""
        else:
            vid = cur_id
        if vid.lower() == "default":
            vid = ""

        out: dict[str, Any] = {
            "voice_mode": mode,
            "voice_id": vid or "default",
            "voice_ref_sha256": ref,
        }
        if mode == "external":
            # An external voice is a name some other speech backend understands. It must not
            # become a way around the ownership rules the other sources enforce: a cloned
            # voice that belongs to a different character cannot be borrowed by naming it.
            if (
                vid
                and repo.find_character_clone(str(char["id"]), vid) is None
                and (
                    repo.is_known_clone_name(vid)
                    or repo.is_voice_owned_by_other_character(
                        vid, exclude_character_id=char["id"]
                    )
                )
            ):
                raise HTTPException(
                    status_code=409,
                    detail=f"Voice name {vid!r} belongs to another character.",
                )
            return out, None

        notice: str | None = None
        if mode == "custom_voice":
            if not vid:
                return out, None
            _model, speakers, _verified = await _tts_voices_for_mode("custom_voice")
            matched_speaker = _match_builtin_speaker(vid, speakers)
            if matched_speaker is not None:
                out["voice_id"] = matched_speaker
                return out, None
            clone = repo.find_character_clone(str(char["id"]), vid)
            if clone is None:
                if vid == (config.tts.voice or ""):
                    return out, None
                if speakers:
                    out["voice_id"] = "default"
                    names = ", ".join(sorted(speakers, key=str.lower))
                    return out, (
                        f"'{vid}' is not one of the built-in speakers, so the default built-in "
                        f"voice was saved instead. Available speakers: {names}."
                    )
                if repo.is_known_clone_name(vid) or _is_generated_clone_name(char, vid, ref):
                    out["voice_id"] = "default"
                    return out, (
                        f"'{vid}' is a cloned-voice name, not a built-in speaker, so the default "
                        "built-in voice was saved instead. To use a recording, choose "
                        "'Clone from a recording'."
                    )
                # The speaker list is unavailable and nothing marks this as a clone: keep it.
                return out, None
            # A built-in source carrying this character's own clone name: it is a clone.
            mode = "cloned_voice"
            mode_changed = mode != cur_mode
            if clone.get("voice_ref_sha256"):
                if clone["voice_ref_sha256"] != ref:
                    out["voice_ref_text"] = str(clone.get("voice_ref_text") or "")
                ref = clone["voice_ref_sha256"]
            notice = (
                f"'{vid}' is this character's cloned voice, not a built-in speaker, "
                "so it was saved as a cloned voice."
            )

        # cloned_voice
        if not vid:
            if ref:
                vid = (
                    repo.find_clone_name_for_ref(str(char["id"]), str(ref))
                    or f"{char['slug']}_{str(ref)[:6]}"
                )
            elif mode_requested:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "A cloned voice needs a recording. Add one under "
                        "'Clone from a recording' first."
                    ),
                )
            else:
                return (
                    {"voice_mode": "custom_voice", "voice_id": "default", "voice_ref_sha256": None},
                    "This character was set to a cloned voice but has no recording, so the "
                    "default built-in voice was saved instead.",
                )
        # Re-scope the name only when this request produced it; an untouched stored name
        # is left alone so saving other fields can never rename (and break) the voice.
        if "voice_id" in requested or mode_changed or ref_changed or vid != cur_id:
            vid = _scope_voice_name(char, vid, str(ref or char["id"]), caller)
        out.update({"voice_mode": "cloned_voice", "voice_id": vid, "voice_ref_sha256": ref})
        return out, notice

    return SimpleNamespace(
        _scope_voice_name=_scope_voice_name,
        _avoid_builtin_voice_collision=_avoid_builtin_voice_collision,
        _match_builtin_speaker=_match_builtin_speaker,
        _register_character_clone_voice=_register_character_clone_voice,
        _sync_persona_voice=_sync_persona_voice,
        _tts_voices_for_mode=_tts_voices_for_mode,
        _resolve_voice_fields=_resolve_voice_fields,
    )
