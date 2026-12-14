"""Voice catalogue, per-character voices, voice design and auditions."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response

from talking_head.audio_dsp import AudioDSPConfig, apply_audio_dsp
from talking_head.audio_utils import pcm16_to_wav_bytes
from talking_head.clients.tts import (
    TTS_OVERRIDE_KEYS,
    TTS_SAMPLING_CONFIG_KEYS,
    HTTPTTSClient,
    sanitize_prosody_weights,
)
from talking_head.db import ConflictError
from talking_head.ingest import normalize_voice_wav_bytes_with_stats
from talking_head.orchestrator.routes.schemas import (
    AuditionRequest,
    CharacterVoiceRequest,
    VoiceDesignRequest,
)
from talking_head.orchestrator.services import AppServices
from talking_head.orchestrator.uploads import _decode_wav_b64


def register(app: FastAPI, s: AppServices) -> Callable[..., Any]:
    config = s.config
    repo = s.repo
    blobs = s.blobs
    llm = s.llm
    clients = s.clients
    _tts_instruct_policy = s.model_info._tts_instruct_policy
    _tts_voices_for_mode = s.voices._tts_voices_for_mode
    _avoid_builtin_voice_collision = s.voices._avoid_builtin_voice_collision
    _request_profile = s.access._request_profile
    _require_admin = s.access._require_admin
    _resolve_tts_model_for_mode = s.model_info._resolve_tts_model_for_mode
    _scope_voice_name = s.voices._scope_voice_name
    _sync_live_sessions_for_character = s.live_sessions._sync_live_sessions_for_character
    _sync_persona_voice = s.voices._sync_persona_voice
    _tts_prosody_policy = s.model_info._tts_prosody_policy
    _ensure_model_info = s.model_info._ensure_model_info

    @app.get("/api/voices")
    async def voice_catalog() -> dict[str, Any]:
        """Which voice sources the Workshop can offer right now, and the built-in speakers."""
        default_voice = (config.tts.voice or "default").strip() or "default"
        heylook_backed = llm.supports_model_catalog
        builtin_model, speakers, verified = await _tts_voices_for_mode("custom_voice")
        supports_style, max_style_chars = _tts_instruct_policy(builtin_model)

        clone_model: str | None = None
        design_model: str | None = None
        clone_reason = ""
        design_reason = ""
        reachable = True
        if not heylook_backed:
            clone_model = design_model = config.tts.model or None
            clone_ok = design_ok = True
        else:
            reachable = any(info.supports_tts for info in llm.cached_model_infos())
            if reachable:
                clone_model, _, _ = await _tts_voices_for_mode("cloned_voice")
                design_model, _, _ = await _tts_voices_for_mode("voice_design")
            clone_ok = bool(clone_model)
            design_ok = bool(design_model)
            if not reachable:
                clone_reason = design_reason = "The speech server could not be reached."
            else:
                if not clone_ok:
                    clone_reason = "The speech server has no voice-cloning model."
                if not design_ok:
                    design_reason = "The speech server has no voice-design model."
        clone_supports_style, clone_max_style_chars = (
            _tts_instruct_policy(clone_model) if clone_ok else (False, 512)
        )
        _, max_description_chars = _tts_instruct_policy(design_model)
        return {
            "reachable": reachable,
            "default_voice": default_voice,
            "builtin": {
                "available": True,
                "model": builtin_model,
                "voices": speakers,
                "verified": verified,
                "supports_style": supports_style,
                "max_style_chars": max_style_chars,
            },
            "clone": {
                "available": clone_ok,
                "model": clone_model,
                "supports_style": clone_supports_style,
                "max_style_chars": clone_max_style_chars,
                "reason": clone_reason,
            },
            "design": {
                "available": design_ok,
                "model": design_model,
                "max_description_chars": max_description_chars,
                "reason": design_reason,
            },
        }

    def _active_clone_delivery_overrides(
        version: dict[str, Any],
        *,
        supports_style: bool,
        supports_prosody: bool,
    ) -> list[str]:
        """Plain-language labels for saved delivery settings that can disguise a cloned voice."""
        active: list[str] = []
        pitch = float(version.get("speech_pitch_semitones") or 0.0)
        speed = float(version.get("speech_speed") or 1.0)
        fx = str(version.get("voice_fx_preset") or "none").strip().lower()
        if abs(pitch) >= 0.05:
            active.append(f"pitch {pitch:+.1f} st")
        if abs(speed - 1.0) >= 0.01:
            active.append(f"speed {speed:g}x")
        if fx and fx != "none":
            active.append(f"{fx} effect")
        if supports_style and str(version.get("tts_instruct") or "").strip():
            active.append("speaking style")
        overrides = version.get("engine_overrides") or {}
        raw_prosody = overrides.get("tts_prosody") if isinstance(overrides, dict) else None
        if (
            supports_prosody
            and isinstance(raw_prosody, dict)
            and any(
                isinstance(v, (int, float)) and not isinstance(v, bool) and abs(float(v)) >= 0.01
                for v in raw_prosody.values()
            )
        ):
            active.append("prosody sliders")
        return active

    @app.post("/api/characters/{character_id}/voice")
    async def register_character_voice(
        character_id: str, request: Request, req: CharacterVoiceRequest
    ) -> dict[str, Any]:
        char = repo.get_character(character_id)
        if char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if char.get("is_builtin"):
            _require_admin(request, "Built-in character voices require admin role")

        voice_sha = (req.voice_ref_sha256 or "").strip() or None
        wav_bytes: bytes | None = None
        if req.wav_b64:
            try:
                wav_bytes, wav_meta = normalize_voice_wav_bytes_with_stats(
                    _decode_wav_b64(req.wav_b64)
                )
            except ValueError as exc:
                status = 413 if "exceeds maximum" in str(exc) else 400
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            voice_sha = blobs.put_bytes(
                wav_bytes,
                kind="audio_isolated",
                mime_type="audio/wav",
                ext="wav",
                sample_rate=wav_meta.get("sample_rate"),
                duration_ms=(
                    int(round(float(wav_meta["duration_s"]) * 1000))
                    if wav_meta.get("duration_s") is not None
                    else None
                ),
                meta=wav_meta or None,
            )
        elif voice_sha:
            wav_bytes = blobs.read_bytes(voice_sha)
        if not voice_sha or not wav_bytes:
            raise HTTPException(status_code=400, detail="Provide voice_ref_sha256 or wav_b64")

        caller = _request_profile(request)
        raw_name = req.voice_name.strip() or f"{char['slug']}_{voice_sha[:6]}"
        safe_name = _scope_voice_name(char, raw_name, voice_sha, caller)

        reg_model: str | None = None
        if req.register_on_heylook and llm.supports_voice_registry:
            reg_model = await _resolve_tts_model_for_mode("cloned_voice")
            if not reg_model:
                raise HTTPException(
                    status_code=503,
                    detail="No voice-cloning TTS model available on heylook",
                )
            safe_name = _avoid_builtin_voice_collision(reg_model, safe_name, voice_sha)
            await llm.register_voice(
                reg_model,
                safe_name,
                wav_bytes,
                ref_text=req.ref_text.strip(),
                overwrite=True,
            )
            repo.upsert_derived_cache(
                f"voice:{reg_model}:{safe_name}",
                source_blob_sha256=voice_sha,
                backend_id="heylook_audio",
                backend_version=reg_model,
                external_ref=safe_name,
                meta={"voice_name": safe_name, "ref_text": req.ref_text.strip()},
            )

        updates: dict[str, Any] = {
            "voice_mode": "cloned_voice",
            "voice_id": safe_name,
            "voice_ref_sha256": voice_sha,
            "voice_ref_text": req.ref_text.strip(),
            "extras": {"voice_source": "recording"},
        }
        if req.reset_delivery_overrides:
            updates["speech_speed"] = 1.0
            updates["speech_pitch_semitones"] = 0.0
            updates["voice_fx_preset"] = "none"
            updates["tts_instruct"] = ""
            updates["engine_overrides"] = {"tts_prosody": {}}

        try:
            updated = repo.patch_character(
                char["id"],
                row_version=req.row_version,
                updates=updates,
                change_note=f"Voice cloned from a recording ({safe_name})",
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        updated["registered_model"] = reg_model

        eff_clone_model = reg_model or (
            await _resolve_tts_model_for_mode("cloned_voice")
            if llm.supports_model_catalog
            else (config.tts.model or None)
        )
        if eff_clone_model and llm.supports_model_catalog:
            await _ensure_model_info(eff_clone_model)
        clone_supports_style, _ = _tts_instruct_policy(eff_clone_model)
        clone_supports_prosody, *_ = _tts_prosody_policy(eff_clone_model)
        active_ver = updated.get("active_version") or {}
        active_overrides = _active_clone_delivery_overrides(
            active_ver,
            supports_style=clone_supports_style,
            supports_prosody=clone_supports_prosody,
        )
        dumb_active = bool((active_ver.get("extras") or {}).get("dumb_mode"))
        if active_overrides:
            notice = (
                "Voice cloned, but this character still has delivery overrides active ("
                + ", ".join(active_overrides)
                + ") that can alter or disguise the cloned voice. Reset them under Voice / "
                "Fine-tune delivery to hear the clean clone."
            )
            if dumb_active:
                notice += (
                    " Dumb AI mode is also on (live calls apply looser comedy cadence while "
                    "preserving voice identity)."
                )
            updated["voice_notice"] = notice
        elif dumb_active:
            updated["voice_notice"] = (
                "Voice cloned cleanly. Dumb AI mode is on: live calls apply looser comedy "
                "cadence and slightly slower pacing while preserving your voice identity."
            )
        else:
            updated["voice_notice"] = None
        await _sync_live_sessions_for_character(char["id"])
        return updated

    # Previews generated by /voice-design, newest last. VoiceDesign is not repeatable:
    # a second synthesis gives a different voice, so "keep" must reuse the audio heard.
    voice_design_samples: dict[str, dict[str, Any]] = {}

    voice_design_samples_max = 8

    def _expand_voice_design_sample(text: str, *, name: str) -> str:
        base = text.strip() or f"Hey there! It's {name} — so glad you called."
        if len(base) < 120:
            if base[-1] not in ".!?":
                base = f"{base}."
            base = (
                f"{base} Pull up a chair, settle in, and tell me what you've been up to today — "
                "I've got plenty of stories to share, and I'd love to hear yours too!"
            )
        return base

    @app.post("/api/characters/{character_id}/voice-design")
    async def design_character_voice(
        character_id: str, request: Request, req: VoiceDesignRequest
    ) -> Any:
        char = repo.get_character(character_id)
        if char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        clean_instruct = req.instruct.strip()
        if not clean_instruct:
            raise HTTPException(status_code=400, detail="Voice design instruct must not be empty")
        if req.lock_to_base and char.get("is_builtin"):
            _require_admin(request, "Built-in character voices require admin role")

        design_model = await _resolve_tts_model_for_mode("voice_design")
        if llm.supports_model_catalog and not design_model:
            raise HTTPException(
                status_code=503,
                detail="No VoiceDesign TTS model available on heylook",
            )
        await _ensure_model_info(design_model)
        _, max_instruct_chars = _tts_instruct_policy(design_model)
        clean_instruct = clean_instruct[: max(1, max_instruct_chars)]

        v = char.get("active_version") or {}
        explicit_sample = req.sample_text.strip()
        char_name = str(v.get("name") or char["display_name"] or "your friend").strip()
        sample_text = explicit_sample or str(v.get("greeting") or "").strip()
        held = voice_design_samples.get(req.sample_id.strip()) if req.sample_id.strip() else None
        if held is not None and held.get("character_id") != char["id"]:
            held = None
        kept_previewed_sample = bool(req.lock_to_base and held is not None)
        if kept_previewed_sample and held is not None:
            # Register the exact audio the user listened to, with the text and
            # description that produced it.
            wav_bytes = held["wav"]
            sample_text = held["text"]
            clean_instruct = held["instruct"]
        else:
            if (
                (not explicit_sample)
                or req.expand_short_sample
                or (req.lock_to_base and len(sample_text) < 48)
            ):
                sample_text = _expand_voice_design_sample(sample_text, name=char_name)
            wav_bytes = await clients["tts"].synthesize_wav(
                sample_text,
                voice="default",
                model=design_model,
                instruct=clean_instruct,
                request_id=f"th-vd-{uuid.uuid4().hex[:8]}",
                include_ref_audio=False,
                seed=req.seed,
            )
        if not req.lock_to_base:
            sample_id = hashlib.sha256(wav_bytes).hexdigest()[:16]
            voice_design_samples.pop(sample_id, None)
            voice_design_samples[sample_id] = {
                "wav": wav_bytes,
                "text": sample_text,
                "instruct": clean_instruct,
                "character_id": char["id"],
            }
            while len(voice_design_samples) > voice_design_samples_max:
                voice_design_samples.pop(next(iter(voice_design_samples)))
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={"X-Voice-Sample-Id": sample_id},
            )

        voice_sha = blobs.put_bytes(
            wav_bytes, kind="audio_isolated", mime_type="audio/wav", ext="wav"
        )
        caller = _request_profile(request)
        raw_name = req.voice_name.strip() or f"{char['slug']}_vd_{voice_sha[:6]}"
        safe_name = _scope_voice_name(char, raw_name, voice_sha, caller)

        reg_model = await _resolve_tts_model_for_mode("cloned_voice")
        if llm.supports_voice_registry:
            if not reg_model:
                raise HTTPException(
                    status_code=503,
                    detail="No voice-cloning TTS model available on heylook",
                )
            safe_name = _avoid_builtin_voice_collision(reg_model, safe_name, voice_sha)
            await llm.register_voice(
                reg_model,
                safe_name,
                wav_bytes,
                ref_text=sample_text,
                overwrite=True,
            )
            repo.upsert_derived_cache(
                f"voice:{reg_model}:{safe_name}",
                source_blob_sha256=voice_sha,
                backend_id="heylook_audio",
                backend_version=reg_model,
                external_ref=safe_name,
                meta={"voice_name": safe_name, "ref_text": sample_text, "source": "voice_design"},
            )

        try:
            updated = repo.patch_character(
                char["id"],
                row_version=req.row_version,
                updates={
                    "voice_mode": "cloned_voice",
                    "voice_id": safe_name,
                    "voice_ref_sha256": voice_sha,
                    "voice_ref_text": sample_text,
                    "extras": {
                        "voice_source": "description",
                        "voice_design_description": clean_instruct,
                    },
                },
                change_note=f"Voice designed from a description ({safe_name})",
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        updated["wav_url"] = f"/api/blobs/{voice_sha}"
        updated["design_model"] = design_model
        updated["registered_model"] = reg_model
        updated["kept_previewed_sample"] = kept_previewed_sample
        updated["voice_notice"] = None
        await _sync_live_sessions_for_character(char["id"])
        return updated

    @app.post("/api/characters/{character_id}/audition")
    async def audition_character(character_id: str, req: AuditionRequest) -> Response:
        char = repo.get_character(character_id)
        if char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        persona = repo.to_persona(char["id"])
        if persona is None:
            raise HTTPException(status_code=404, detail=f"No active version for {character_id}")

        if req.voice_mode is not None and req.voice_mode not in ("custom_voice", "cloned_voice"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported voice_mode for audition: {req.voice_mode!r}",
            )
        eff_voice_mode = req.voice_mode if req.voice_mode in ("custom_voice", "cloned_voice") else persona.voice_mode
        if eff_voice_mode == "custom_voice":
            target_tts = await _resolve_tts_model_for_mode("custom_voice")
            raw_voice = (
                (req.voice_id.strip() or "default")
                if req.voice_id is not None
                else (persona.voice or "default")
            )
            if raw_voice != "default" and raw_voice != (config.tts.voice or ""):
                # A test must not succeed (or fail obscurely) with a voice a call cannot use.
                _aud_model, speakers, _aud_verified = await _tts_voices_for_mode("custom_voice")
                by_lower = {s.lower(): s for s in speakers}
                if speakers and raw_voice.lower() not in by_lower:
                    whose = "is not" if req.voice_id is not None else "is saved on this character but is not"
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"'{raw_voice}' {whose} one of the built-in speakers. "
                            "Pick a speaker from the list and save."
                        ),
                    )
                raw_voice = by_lower.get(raw_voice.lower(), raw_voice)
            eff_voice = (config.tts.voice or "default") if raw_voice == "default" else raw_voice
        else:
            target_tts, eff_voice = await _sync_persona_voice(persona)
        eff_tts_model = target_tts or config.tts.model or None
        await _ensure_model_info(eff_tts_model)
        supported_instruct, max_instruct_chars = _tts_instruct_policy(eff_tts_model)
        p_ok, p_axes, p_lo, p_hi, p_cap = _tts_prosody_policy(eff_tts_model)
        raw_prosody = req.tts_prosody if req.tts_prosody is not None else getattr(persona, "tts_prosody", {})
        eff_prosody: dict[str, float] = {}
        if p_ok and raw_prosody:
            eff_prosody = sanitize_prosody_weights(
                raw_prosody,
                allowed_axes=p_axes if p_axes else None,
                weight_min=p_lo,
                weight_max=p_hi,
                max_axes=p_cap,
            )
        raw_instruct = (
            req.tts_instruct.strip()
            if req.tts_instruct is not None
            else (persona.tts_instruct or "").strip()
        )
        opposing_prosody = any(float(eff_prosody.get(ax, 0.0)) >= 0.5 for ax in ("whisper", "stern", "sigh"))
        eff_instruct = (
            raw_instruct[: max(1, max_instruct_chars)]
            if (supported_instruct and raw_instruct and not opposing_prosody)
            else ""
        )

        sample_text = (req.text or "").strip() or (char.get("active_version") or {}).get("greeting", "").strip()
        if not sample_text:
            sample_text = f"Hey there! It's {persona.name}. Can you hear me loud and clear?"

        pcm_parts: list[bytes] = []
        sr = config.tts.sample_rate
        tts_kwargs: dict[str, Any] = {
            "voice": eff_voice,
            "model": eff_tts_model,
            "instruct": eff_instruct,
            "request_id": f"th-aud-{uuid.uuid4().hex[:8]}",
        }
        if eff_prosody:
            tts_kwargs["prosody"] = eff_prosody
        if isinstance(clients["tts"], HTTPTTSClient):
            if supported_instruct:
                tts_kwargs["max_instruct_chars"] = max_instruct_chars
            if p_ok:
                tts_kwargs["prosody_bounds"] = (p_lo, p_hi)
                tts_kwargs["max_prosody_axes"] = p_cap
        for k in TTS_OVERRIDE_KEYS:
            if k in persona.tts_overrides and persona.tts_overrides[k] is not None:
                tts_kwargs[k] = persona.tts_overrides[k]
        for k in TTS_SAMPLING_CONFIG_KEYS:
            req_val = getattr(req, k, None)
            if req_val is not None:
                tts_kwargs[k] = req_val
            elif k in req.model_fields_set:
                # Explicit JSON null in an audition preview clears an unsaved character override
                # back to the global [tts] default without requiring a Save first.
                tts_kwargs.pop(k, None)
        async for chunk in clients["tts"].synthesize_stream(sample_text, **tts_kwargs):
            if chunk.pcm16:
                sr = chunk.sample_rate
                pcm_parts.append(chunk.pcm16)

        raw_pcm = b"".join(pcm_parts)
        dsp_cfg = AudioDSPConfig(
            speech_speed=req.speech_speed if req.speech_speed is not None else persona.speech_speed,
            speech_pitch_semitones=(
                req.speech_pitch_semitones
                if req.speech_pitch_semitones is not None
                else persona.speech_pitch_semitones
            ),
            voice_fx_preset=req.voice_fx_preset or persona.voice_fx_preset,
        )
        processed = apply_audio_dsp(raw_pcm, sr, dsp_cfg)
        wav_bytes = pcm16_to_wav_bytes(processed, sample_rate=sr)
        return Response(content=wav_bytes, media_type="audio/wav")

    return voice_catalog
