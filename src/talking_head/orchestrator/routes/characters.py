"""Character records, versions, preset links, import and export."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response

from talking_head.clients.heylook import HeylookHTTPStatusError
from talking_head.clients.tts import (
    TTS_OVERRIDE_KEYS,
    sanitize_prosody_weights,
    sanitize_tts_overrides,
)
from talking_head.db import ConflictError, NotFoundError
from talking_head.db.cleanup import delete_remote_voices
from talking_head.db.bundles import (
    MAX_IMPORT_ZIP_BYTES,
    BundleError,
    safe_extract_zip,
    zip_directory_bytes,
)
from talking_head.orchestrator.app_presets import is_app_system_preset_name
from talking_head.orchestrator.routes.schemas import (
    ActivateVersionRequest,
    CharacterCreateRequest,
    CharacterPatchRequest,
    CharacterPresetCreateRequest,
    CharacterPresetLinkRequest,
    CharacterPresetSyncRequest,
)
from talking_head.orchestrator.services import AppServices
from talking_head.orchestrator.uploads import _decode_data_url, _ext_for_mime

logger = logging.getLogger(__name__)


def register(app: FastAPI, s: AppServices) -> None:
    config = s.config
    repo = s.repo
    blobs = s.blobs
    llm = s.llm
    app_presets = s.app_presets
    resolved_data_dir = s.resolved_data_dir
    _request_profile = s.access._request_profile
    _resolve_voice_fields = s.voices._resolve_voice_fields
    _require_admin = s.access._require_admin
    _sync_live_sessions_for_character = s.live_sessions._sync_live_sessions_for_character
    _sync_persona_voice = s.voices._sync_persona_voice
    _is_admin_profile = s.access._is_admin_profile
    _inspect_linked_preset_for_character = s.presets._inspect_linked_preset_for_character
    _public_preset_sync = s.presets._public_preset_sync
    _normalize_prompt_for_sync = s.presets._normalize_prompt_for_sync
    _prompt_sha256 = s.presets._prompt_sha256
    _apply_preset_sync = s.presets._apply_preset_sync
    _prune_character_versions = s.characters._prune_character_versions
    calls = s.calls

    @app.get("/api/characters")
    async def list_characters(include_archived: bool = False) -> dict[str, Any]:
        return {"characters": repo.list_characters(include_archived=include_archived)}

    @app.post("/api/characters")
    async def create_character(request: Request, req: CharacterCreateRequest) -> dict[str, Any]:
        caller = _request_profile(request)
        if req.heylook_preset_id or req.heylook_preset_name:
            if app_presets.is_reserved_preset(
                preset_id=req.heylook_preset_id,
                name=req.heylook_preset_name,
            ):
                raise HTTPException(
                    status_code=400,
                    detail="System presets cannot be linked to characters.",
                )
        char_id = uuid.uuid4().hex[:12]
        provisional_slug = re.sub(r"[^a-z0-9_-]+", "-", (req.slug or req.name).lower()).strip("-_") or "character"
        requested_voice: dict[str, Any] = {"voice_mode": req.voice_mode, "voice_id": req.voice_id}
        if req.voice_ref_sha256:
            requested_voice["voice_ref_sha256"] = req.voice_ref_sha256
        voice_fields, voice_notice = await _resolve_voice_fields(
            {"id": char_id, "slug": provisional_slug},
            current={},
            requested=requested_voice,
            caller=caller,
        )
        portrait_sha: str | None = (req.primary_portrait_sha256 or "").strip() or None
        if req.portrait_b64:
            try:
                raw, mime = _decode_data_url(req.portrait_b64)
            except ValueError as exc:
                status = 413 if "exceeds maximum" in str(exc) else 400
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            portrait_sha = blobs.put_bytes(
                raw, kind="portrait", mime_type=mime, ext=_ext_for_mime(mime)
            )
        elif portrait_sha and blobs.get_metadata(portrait_sha) is None:
            raise HTTPException(status_code=400, detail=f"Unknown portrait blob: {portrait_sha}")
        full_frame_sha: str | None = (req.full_frame_sha256 or "").strip() or None
        if full_frame_sha and blobs.get_metadata(full_frame_sha) is None:
            raise HTTPException(status_code=400, detail=f"Unknown full-frame blob: {full_frame_sha}")
        init_extras: dict[str, Any] = {}
        if req.dumb_mode:
            init_extras["dumb_mode"] = True
        if req.appearance_summary.strip():
            init_extras["appearance_summary"] = req.appearance_summary.strip()
        if not req.show_own_portrait:
            init_extras["show_own_portrait"] = False
        if req.voice_design_description.strip():
            init_extras["voice_design_description"] = req.voice_design_description.strip()
        if req.dynamic_emotion_instruct is not None:
            init_extras["dynamic_emotion_instruct"] = bool(req.dynamic_emotion_instruct)
        init_engine_overrides: dict[str, Any] = {}
        if req.tts_prosody:
            clean_p = sanitize_prosody_weights(req.tts_prosody)
            if clean_p:
                init_engine_overrides["tts_prosody"] = clean_p
        if req.tts_overrides:
            try:
                clean_qtts = sanitize_tts_overrides(req.tts_overrides)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if clean_qtts:
                init_engine_overrides["qwen3_tts"] = clean_qtts
        if req.llm_temperature is not None and math.isfinite(float(req.llm_temperature)):
            init_engine_overrides["llm"] = {
                "temperature": round(max(0.0, min(2.0, float(req.llm_temperature))), 2)
            }
        merged_input_extras = dict(req.input_extras or {})
        if req.guided_session_id and req.guided_session_id.strip():
            merged_input_extras["guided_session_id"] = req.guided_session_id.strip()
        eff_input_kind = (
            req.input_kind
            if req.input_kind in ("manual", "text", "photo", "video", "audio", "mixed", "toml_import")
            else "manual"
        )
        created = repo.create_character(
            name=req.name,
            system_prompt=req.system_prompt,
            tagline=req.tagline,
            badge=req.badge,
            greeting=req.greeting,
            slug=req.slug,
            tags=req.tags,
            memory_enabled=req.memory_enabled,
            voice_mode=voice_fields["voice_mode"],
            voice_id=voice_fields["voice_id"],
            tts_instruct=req.tts_instruct,
            voice_ref_sha256=voice_fields["voice_ref_sha256"],
            voice_ref_text=req.voice_ref_text,
            primary_portrait_sha256=portrait_sha,
            portrait_crop=req.portrait_crop,
            full_frame_sha256=full_frame_sha,
            speech_speed=req.speech_speed,
            speech_pitch_semitones=req.speech_pitch_semitones,
            voice_fx_preset=req.voice_fx_preset,
            engine_overrides=init_engine_overrides,
            starter_hooks=req.starter_hooks,
            extras=init_extras,
            input_kind=eff_input_kind,
            input_extras=merged_input_extras,
            raw_idea_text=req.raw_idea_text,
            change_note=req.change_note,
            character_id=char_id,
            heylook_preset_id=req.heylook_preset_id,
            heylook_preset_name=req.heylook_preset_name,
        )
        if req.guided_session_id and req.guided_session_id.strip():
            gsid = req.guided_session_id.strip()
            gsess = repo.get_guided_session(gsid)
            if gsess is not None and (
                config.auth.mode != "trusted_proxy"
                or _is_admin_profile(caller)
                or str(gsess.get("profile_id") or "") == str(caller["id"])
            ):
                repo.update_guided_session(
                    gsid,
                    status="completed",
                    target_character_id=created["id"],
                )
        out = repo.get_character(created["id"], profile_id=str(caller["id"])) or created
        out["voice_notice"] = voice_notice
        return out

    @app.get("/api/characters/export-all.zip")
    async def export_all_characters_zip(
        request: Request,
        include_builtins: bool = True,
        include_memories: bool = True,
    ) -> Response:
        _require_admin(request, "Exporting character bundles requires admin role")
        caller_pid = str(_request_profile(request)["id"])
        def _build_all_zip() -> bytes:
            with tempfile.TemporaryDirectory(prefix="th_export_all_") as tmpdir:
                repo.export_all_characters_bundle(
                    tmpdir,
                    include_builtins=include_builtins,
                    include_memories=include_memories,
                    profile_id=caller_pid,
                    all_profiles=True,
                )
                return zip_directory_bytes(Path(tmpdir))

        payload = await asyncio.to_thread(_build_all_zip)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="talking-head-characters.zip"'},
        )

    @app.post("/api/characters/import")
    async def import_characters_archive(
        request: Request,
        on_conflict: str = "update",
        include_memories: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        _require_admin(request, "Importing character bundles requires admin role")
        mode = on_conflict.strip().lower()
        if mode not in ("update", "create", "skip"):
            raise HTTPException(
                status_code=400, detail="on_conflict must be 'update', 'create', or 'skip'"
            )
        caller_pid = str(_request_profile(request)["id"])

        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > MAX_IMPORT_ZIP_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Bundle exceeds maximum size ({MAX_IMPORT_ZIP_BYTES // (1024 * 1024)} MiB)",
                )
            chunks.append(chunk)
        raw_zip = b"".join(chunks)
        if not raw_zip:
            raise HTTPException(status_code=400, detail="Empty bundle upload")

        reserved_ids = app_presets.reserved_preset_ids()

        def _extract_and_import() -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="th_import_") as tmpdir:
                bundle_root = safe_extract_zip(raw_zip, Path(tmpdir))
                if dry_run:
                    return repo.preview_characters_bundle(
                        bundle_root,
                        on_conflict=mode,
                        allow_builtin_overwrite=True,
                    )
                return repo.import_characters_bundle(
                    bundle_root,
                    on_conflict=mode,
                    profile_id=caller_pid,
                    include_memories=include_memories,
                    allow_builtin_overwrite=True,
                    reserved_preset_ids=reserved_ids,
                )

        try:
            summary = await asyncio.to_thread(_extract_and_import)
        except BundleError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if dry_run:
            return summary

        for item in summary.get("characters") or []:
            if item.get("action") in ("created", "updated"):
                char_id = str(item["id"])
                char_row = repo.get_character(char_id)
                active_ver = (char_row or {}).get("active_version") or {}
                if active_ver.get("voice_mode") == "cloned_voice" and active_ver.get("voice_ref_sha256"):
                    try:
                        persona = repo.to_persona(char_id)
                        if persona is not None:
                            await _sync_persona_voice(persona)
                    except Exception as exc:
                        logger.warning("Post-import voice registration failed for %s: %s", char_id, exc)
                await _prune_character_versions(char_id)
                await _sync_live_sessions_for_character(char_id)
        return summary

    @app.get("/api/heylook/presets")
    async def list_heylook_presets() -> dict[str, Any]:
        if not llm.supports_presets:
            return {"available": False, "presets": [], "reason": "heylook backend is not active."}
        try:
            presets = await llm.list_presets(timeout_seconds=5.0)
            reserved_ids = app_presets.reserved_preset_ids()
            visible = [
                p
                for p in presets
                if not app_presets.is_reserved_preset(
                    preset_id=p.get("id"),
                    name=p.get("name"),
                    external_key=p.get("external_key"),
                    reserved_ids=reserved_ids,
                )
            ]
            return {"available": True, "presets": visible, "reason": None}
        except Exception as exc:
            return {"available": False, "presets": [], "reason": str(exc)}

    @app.get("/api/heylook/system-presets")
    async def get_system_presets(request: Request) -> dict[str, Any]:
        return {
            "available": bool(app_presets.available),
            "can_reload": _is_admin_profile(_request_profile(request)),
            "presets": app_presets.status_list(),
            "last_error": app_presets.last_error,
        }

    @app.post("/api/heylook/system-presets/reload")
    async def reload_system_presets(request: Request) -> dict[str, Any]:
        _require_admin(request, "Admin role required to reload system presets")
        allow_write = config.orchestrator.sync_system_presets is not False
        await app_presets.sync_all(
            llm,
            seed_missing=allow_write,
            allow_seed_updates=allow_write,
            timeout_seconds=5.0,
        )
        return {
            "available": bool(app_presets.available),
            "can_reload": True,
            "presets": app_presets.status_list(),
            "last_error": app_presets.last_error,
        }

    @app.get("/api/characters/{character_id}")
    async def get_character(
        character_id: str,
        request: Request,
        check_preset: bool = False,
    ) -> dict[str, Any]:
        caller_prof = _request_profile(request)
        caller_pid = str(caller_prof["id"])
        char = repo.get_character(character_id, profile_id=caller_pid)
        if char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if check_preset:
            can_sync = (not char.get("is_builtin")) or _is_admin_profile(caller_prof)
            if char.get("heylook_preset_id") or char.get("heylook_preset_name"):
                _, sync_info = await _inspect_linked_preset_for_character(
                    char["id"], timeout_seconds=3.0
                )
                pub_info = _public_preset_sync(sync_info)
            else:
                pub_info = {"status": "unlinked", "synced": False, "changed": False}
            pub_info["can_sync"] = can_sync
            char["preset_sync"] = pub_info
        return char

    @app.post("/api/characters/{character_id}/preset/link")
    async def link_character_preset(
        character_id: str, request: Request, req: CharacterPresetLinkRequest
    ) -> dict[str, Any]:
        existing = repo.get_character(character_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if existing.get("is_builtin"):
            _require_admin(request, "Built-in characters can only be edited by admins")
        caller = _request_profile(request)
        pid = (req.preset_id or "").strip() or None
        if pid is None:
            try:
                updated = repo.patch_character(
                    existing["id"],
                    row_version=req.row_version,
                    updates={
                        "heylook_preset_id": None,
                        "heylook_preset_name": None,
                        "heylook_preset_synced_sha256": None,
                    },
                    change_note="Unlinked heylook preset",
                )
            except ConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            out = repo.get_character(updated["id"], profile_id=str(caller["id"])) or updated
            out["preset_name"] = None
            await _sync_live_sessions_for_character(updated["id"])
            return out

        if not llm.supports_presets:
            raise HTTPException(status_code=503, detail="heylook backend is not active.")
        try:
            presets = await llm.list_presets(timeout_seconds=5.0)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach heylook presets: {exc}") from exc
        preset = next((p for p in presets if str(p.get("id") or "") == pid), None)
        if preset is None:
            raise HTTPException(status_code=404, detail=f"heylook preset not found: {pid}")
        preset_name = str(preset.get("name") or pid)
        if app_presets.is_reserved_preset(
            preset_id=pid,
            name=preset_name,
            external_key=preset.get("external_key"),
        ):
            raise HTTPException(status_code=400, detail="System presets cannot be linked to characters.")
        cur_prompt = str((existing.get("active_version") or {}).get("system_prompt") or "")
        remote_prompt = preset.get("system_prompt")
        has_remote_prompt = isinstance(remote_prompt, str) and remote_prompt.strip() != ""

        updates: dict[str, Any] = {
            "heylook_preset_id": pid,
            "heylook_preset_name": preset_name,
        }
        if req.pull and has_remote_prompt:
            updates["system_prompt"] = remote_prompt
            updates["heylook_preset_synced_sha256"] = _prompt_sha256(remote_prompt)
        elif (not has_remote_prompt) or (
            _normalize_prompt_for_sync(remote_prompt) == _normalize_prompt_for_sync(cur_prompt)
        ):
            updates["heylook_preset_synced_sha256"] = _prompt_sha256(cur_prompt)
        else:
            # Linked without pulling while texts differ: leave baseline empty so it registers as conflict.
            updates["heylook_preset_synced_sha256"] = None
        try:
            updated = repo.patch_character(
                existing["id"],
                row_version=req.row_version,
                updates=updates,
                change_note=f"Linked heylook preset ({preset_name})",
            )
            await _prune_character_versions(updated["id"])
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        out = repo.get_character(updated["id"], profile_id=str(caller["id"])) or updated
        out["preset_name"] = preset_name
        await _sync_live_sessions_for_character(updated["id"])
        return out

    @app.post("/api/characters/{character_id}/preset/create")
    async def create_character_preset(
        character_id: str, request: Request, req: CharacterPresetCreateRequest
    ) -> dict[str, Any]:
        existing = repo.get_character(character_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if existing.get("is_builtin"):
            _require_admin(request, "Built-in characters can only be edited by admins")
        if int(existing["row_version"]) != int(req.row_version):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Character {existing['id']} modified concurrently "
                    f"(expected row_version={req.row_version})"
                ),
            )
        if not llm.supports_presets:
            raise HTTPException(status_code=503, detail="heylook backend is not active.")
        caller = _request_profile(request)
        cur_prompt = str((existing.get("active_version") or {}).get("system_prompt") or "")
        preset_name = req.name.strip() or f"Talking Head: {existing['display_name']}"
        if is_app_system_preset_name(preset_name):
            raise HTTPException(
                status_code=400,
                detail="Preset names starting with 'Talking Head System: ' are reserved for app prompts.",
            )
        prompt_to_save = req.system_prompt if req.system_prompt is not None else cur_prompt
        try:
            created = await llm.create_preset(
                name=preset_name,
                system_prompt=prompt_to_save,
                params={},
                timeout_seconds=5.0,
            )
        except HeylookHTTPStatusError as exc:
            if exc.status_code == 409:
                raise HTTPException(
                    status_code=409, detail="A heylook preset with that name already exists."
                ) from exc
            if exc.status_code == 400:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            raise HTTPException(status_code=502, detail=f"Failed to create heylook preset: {exc}") from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach heylook presets: {exc}") from exc

        created_id = str(created.get("id") or "").strip()
        if not created_id:
            raise HTTPException(status_code=502, detail="heylook did not return a preset ID.")
        created_name = str(created.get("name") or preset_name).strip()
        updates: dict[str, Any] = {
            "heylook_preset_id": created_id,
            "heylook_preset_name": created_name,
            "heylook_preset_synced_sha256": _prompt_sha256(prompt_to_save),
        }
        if _normalize_prompt_for_sync(prompt_to_save) != _normalize_prompt_for_sync(cur_prompt):
            updates["system_prompt"] = prompt_to_save
        try:
            updated = repo.patch_character(
                existing["id"],
                row_version=req.row_version,
                updates=updates,
                change_note=f"Saved & linked heylook preset ({created.get('name') or preset_name})",
            )
            await _prune_character_versions(updated["id"])
        except Exception as exc:
            # Best-effort cleanup of newly created remote preset so no orphan remains on local failure.
            try:
                await llm.delete_preset(created_id, timeout_seconds=5.0)
            except Exception as cleanup_exc:
                logger.warning("Orphan preset cleanup failed for %s: %s", created_id, cleanup_exc)
            if isinstance(exc, ConflictError):
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            raise
        out = repo.get_character(updated["id"], profile_id=str(caller["id"])) or updated
        out["preset"] = created
        await _sync_live_sessions_for_character(updated["id"])
        return out

    @app.post("/api/characters/{character_id}/preset/sync")
    async def sync_character_preset(
        character_id: str,
        request: Request,
        req: CharacterPresetSyncRequest | None = None,
    ) -> dict[str, Any]:
        direction = (req.direction if req is not None else "auto").strip().lower()
        if direction not in ("auto", "pull", "push"):
            raise HTTPException(status_code=400, detail="direction must be 'auto', 'pull', or 'push'")
        existing = repo.get_character(character_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if existing.get("is_builtin"):
            _require_admin(request, "Built-in characters can only be edited by admins")
        if (
            req is not None
            and req.row_version is not None
            and int(existing["row_version"]) != int(req.row_version)
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Character {existing['id']} modified concurrently "
                    f"(expected row_version={req.row_version})"
                ),
            )
        caller_pid = str(_request_profile(request)["id"])
        synced_char, sync_info = await _apply_preset_sync(
            existing["id"],
            direction=direction,
            timeout_seconds=5.0,
            notify_sessions=True,
        )
        if synced_char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        out = repo.get_character(synced_char["id"], profile_id=caller_pid) or synced_char
        out["preset_sync"] = sync_info
        return out

    @app.patch("/api/characters/{character_id}")
    async def patch_character(
        character_id: str, request: Request, req: CharacterPatchRequest
    ) -> dict[str, Any]:
        existing = repo.get_character(character_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if existing.get("is_builtin"):
            _require_admin(request, "Built-in characters can only be edited by admins")
        caller = _request_profile(request)
        updates = req.model_dump(
            exclude_none=True,
            exclude={
                "row_version",
                "change_note",
                "portrait_b64",
                "full_frame_sha256",
                "portrait_crop",
                "dumb_mode",
                "appearance_summary",
                "show_own_portrait",
                "voice_design_description",
                "tts_prosody",
                "tts_overrides",
                "llm_temperature",
                "dynamic_emotion_instruct",
                "guided_session_id",
            },
        )
        extras_patch: dict[str, Any] = {}
        if req.dumb_mode is not None:
            extras_patch["dumb_mode"] = bool(req.dumb_mode)
        if req.appearance_summary is not None:
            extras_patch["appearance_summary"] = req.appearance_summary.strip()
        if req.show_own_portrait is not None:
            extras_patch["show_own_portrait"] = bool(req.show_own_portrait)
        if req.voice_design_description is not None:
            extras_patch["voice_design_description"] = req.voice_design_description.strip()
        if req.dynamic_emotion_instruct is not None:
            extras_patch["dynamic_emotion_instruct"] = bool(req.dynamic_emotion_instruct)
        elif "dynamic_emotion_instruct" in req.model_fields_set:
            updates["dynamic_mood_enabled"] = None
        if extras_patch:
            updates["extras"] = extras_patch
        existing_ver = existing.get("active_version") or {}
        engine_ov_patch: dict[str, Any] = {}
        if req.tts_prosody is not None:
            engine_ov_patch["tts_prosody"] = sanitize_prosody_weights(req.tts_prosody)
        if "tts_overrides" in req.model_fields_set:
            prev_qtts = dict((existing_ver.get("engine_overrides") or {}).get("qwen3_tts") or {})
            if not req.tts_overrides:
                for k in TTS_OVERRIDE_KEYS:
                    prev_qtts.pop(k, None)
            else:
                try:
                    clean_qtts = sanitize_tts_overrides(req.tts_overrides)
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                for k, v in req.tts_overrides.items():
                    if v is None:
                        prev_qtts.pop(str(k), None)
                prev_qtts.update(clean_qtts)
            engine_ov_patch["qwen3_tts"] = prev_qtts if prev_qtts else None
        if req.llm_temperature is not None and math.isfinite(float(req.llm_temperature)):
            prev_llm_ov = dict((existing_ver.get("engine_overrides") or {}).get("llm") or {})
            prev_llm_ov["temperature"] = round(max(0.0, min(2.0, float(req.llm_temperature))), 2)
            engine_ov_patch["llm"] = prev_llm_ov
        elif "llm_temperature" in req.model_fields_set:
            prev_llm_ov = dict((existing_ver.get("engine_overrides") or {}).get("llm") or {})
            if "temperature" in prev_llm_ov:
                prev_llm_ov.pop("temperature", None)
                engine_ov_patch["llm"] = prev_llm_ov if prev_llm_ov else None
        if engine_ov_patch:
            updates["engine_overrides"] = engine_ov_patch
        prev_prompt = str(existing_ver.get("system_prompt") or "")
        prev_synced_sha = str(existing.get("heylook_preset_synced_sha256") or "").strip()
        # Resolve the voice on every save, including saves that do not mention it: a
        # consistent stored voice comes back unchanged, an inconsistent one is repaired.
        requested_voice = {
            k: updates[k] for k in ("voice_mode", "voice_id", "voice_ref_sha256") if k in updates
        }
        voice_fields, voice_notice = await _resolve_voice_fields(
            existing, current=existing_ver, requested=requested_voice, caller=caller
        )
        updates.update(voice_fields)
        if req.portrait_b64:
            try:
                raw, mime = _decode_data_url(req.portrait_b64)
            except ValueError as exc:
                status = 413 if "exceeds maximum" in str(exc) else 400
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            updates["primary_portrait_sha256"] = blobs.put_bytes(
                raw, kind="portrait", mime_type=mime, ext=_ext_for_mime(mime)
            )
        elif req.primary_portrait_sha256 and blobs.get_metadata(req.primary_portrait_sha256) is None:
            raise HTTPException(
                status_code=400, detail=f"Unknown portrait blob: {req.primary_portrait_sha256}"
            )
        if req.full_frame_sha256 and blobs.get_metadata(req.full_frame_sha256) is None:
            raise HTTPException(
                status_code=400, detail=f"Unknown full-frame blob: {req.full_frame_sha256}"
            )
        try:
            prev_ver_id = existing.get("active_version_id")
            prev_row_ver = int(existing["row_version"])
            updated = repo.patch_character(
                character_id,
                row_version=req.row_version,
                updates=updates,
                change_note=req.change_note,
                portrait_crop=req.portrait_crop,
                full_frame_sha256=req.full_frame_sha256,
            )
            version_created = updated.get("active_version_id") != prev_ver_id
            no_changes = (not version_created) and int(updated["row_version"]) == prev_row_ver
            prune_res: dict[str, Any] = {"pruned_version_ids": []}
            if version_created:
                prune_res = await _prune_character_versions(updated["id"])
            if req.guided_session_id and req.guided_session_id.strip():
                gsid = req.guided_session_id.strip()
                gsess = repo.get_guided_session(gsid)
                if gsess is not None and (
                    config.auth.mode != "trusted_proxy"
                    or _is_admin_profile(caller)
                    or str(gsess.get("profile_id") or "") == str(caller["id"])
                ):
                    repo.update_guided_session(
                        gsid,
                        status="completed",
                        target_character_id=updated["id"],
                    )
            out = repo.get_character(updated["id"], profile_id=str(caller["id"])) or updated
            out["voice_notice"] = voice_notice
            out["version_created"] = version_created
            out["no_changes"] = no_changes
            out["pruned_versions"] = len(prune_res.get("pruned_version_ids") or [])
            linked_preset_id = str(updated.get("heylook_preset_id") or "").strip()
            linked_preset_name = str(updated.get("heylook_preset_name") or "").strip()
            new_prompt = str((updated.get("active_version") or {}).get("system_prompt") or "")
            new_hash = _prompt_sha256(new_prompt)
            should_push = bool(
                (linked_preset_id or linked_preset_name)
                and req.system_prompt is not None
                and llm.supports_presets
                and (
                    _normalize_prompt_for_sync(new_prompt) != _normalize_prompt_for_sync(prev_prompt)
                    or (prev_synced_sha and new_hash != prev_synced_sha)
                )
            )
            if should_push:
                if not linked_preset_id:
                    try:
                        presets = await llm.list_presets(timeout_seconds=5.0)
                        cand = next(
                            (p for p in presets if linked_preset_name and str(p.get("name") or "") == linked_preset_name),
                            None,
                        )
                    except Exception:
                        cand = None
                    suggested = (
                        {"id": str(cand.get("id") or ""), "name": str(cand.get("name") or "")}
                        if cand is not None
                        else None
                    )
                    out["preset_missing"] = True
                    if suggested:
                        out["suggested_preset"] = suggested
                    out["preset_notice"] = (
                        "Saved locally, but the linked heylook preset was not found on heylook. "
                        "Use Relink, Unlink, or Save as new preset."
                    )
                else:
                    try:
                        presets = await llm.list_presets(timeout_seconds=5.0)
                        preset = next(
                            (p for p in presets if str(p.get("id") or "") == linked_preset_id),
                            None,
                        )
                        if preset is None:
                            cand = next(
                                (p for p in presets if linked_preset_name and str(p.get("name") or "") == linked_preset_name),
                                None,
                            )
                            suggested = (
                                {"id": str(cand.get("id") or ""), "name": str(cand.get("name") or "")}
                                if cand is not None
                                else None
                            )
                            out["preset_missing"] = True
                            if suggested:
                                out["suggested_preset"] = suggested
                            out["preset_notice"] = (
                                "Saved locally, but the linked heylook preset was not found on heylook. "
                                + (
                                    f'A preset named "{suggested["name"]}" exists if you want to relink it.'
                                    if suggested
                                    else "Unlink it or save as a new preset."
                                )
                            )
                        else:
                            remote_prompt = preset.get("system_prompt")
                            has_remote = isinstance(remote_prompt, str) and remote_prompt.strip() != ""
                            remote_changed = (
                                has_remote
                                and _normalize_prompt_for_sync(remote_prompt)
                                != _normalize_prompt_for_sync(prev_prompt)
                                and _normalize_prompt_for_sync(remote_prompt)
                                != _normalize_prompt_for_sync(new_prompt)
                                and (
                                    not prev_synced_sha
                                    or _prompt_sha256(remote_prompt) != prev_synced_sha
                                )
                            )
                            if remote_changed:
                                out["preset_conflict"] = True
                                out["preset_notice"] = (
                                    "Saved locally, but the heylook preset also changed since the last sync. "
                                    "Use Pull or Push in the preset box to choose which version to keep."
                                )
                            else:
                                await llm.update_preset(
                                    linked_preset_id,
                                    system_prompt=new_prompt,
                                    timeout_seconds=5.0,
                                )
                                target_name = str(preset.get("name") or linked_preset_name).strip()
                                healed = repo.update_character_preset_link(
                                    updated["id"],
                                    preset_name=target_name or None,
                                    synced_sha256=new_hash,
                                )
                                if healed is not None:
                                    out["heylook_preset_name"] = healed["heylook_preset_name"]
                                    out["heylook_preset_synced_sha256"] = healed["heylook_preset_synced_sha256"]
                                else:
                                    out["heylook_preset_synced_sha256"] = new_hash
                    except HeylookHTTPStatusError as exc:
                        if exc.status_code == 404:
                            out["preset_missing"] = True
                            out["preset_notice"] = (
                                "Saved locally, but the linked heylook preset was not found on heylook. "
                                "Unlink it or save as a new preset."
                            )
                        else:
                            out["preset_notice"] = (
                                f"Saved locally, but could not sync to heylook preset: {exc}"
                            )
                    except Exception as exc:
                        out["preset_notice"] = (
                            f"Saved locally, but could not sync to heylook preset: {exc}"
                        )
            if not no_changes:
                await _sync_live_sessions_for_character(updated["id"])
            return out
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/characters/{character_id}")
    async def archive_character(character_id: str, row_version: int, request: Request) -> dict[str, Any]:
        existing = repo.get_character(character_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if existing.get("is_builtin"):
            _require_admin(request, "Built-in characters can only be archived by admins")
        try:
            repo.archive_character(character_id, row_version=row_version)
            return {"archived": True, "character_id": character_id}
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/characters/{character_id}/versions")
    async def list_character_versions(character_id: str) -> dict[str, Any]:
        try:
            return {"versions": repo.list_versions(character_id)}
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/characters/{character_id}/versions/{version_id}/activate")
    async def activate_character_version(
        character_id: str, version_id: str, req: ActivateVersionRequest, request: Request
    ) -> dict[str, Any]:
        existing = repo.get_character(character_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if existing.get("is_builtin"):
            _require_admin(request, "Built-in character rollback requires admin role")
        prev_prompt = str((existing.get("active_version") or {}).get("system_prompt") or "")
        caller_pid = str(_request_profile(request)["id"])
        try:
            activated = repo.activate_version(character_id, version_id, row_version=req.row_version)
            # An old version can predate the voice checks. If its voice cannot speak,
            # repair it in a new version rather than leaving a broken one active.
            ver = activated.get("active_version") or {}
            try:
                voice_fields, voice_notice = await _resolve_voice_fields(
                    activated, current=ver, requested={}, caller=_request_profile(request)
                )
            except HTTPException as exc:
                # The restore is already committed. Failing now would leave the caller with a
                # stale row version and an active character that cannot speak, so the voice
                # is set back to the default and the reason is passed on.
                voice_fields = {
                    "voice_mode": "custom_voice",
                    "voice_id": "default",
                    "voice_ref_sha256": None,
                }
                voice_notice = (
                    f"The voice saved with version {ver.get('version_num')} can no longer be "
                    f"used ({exc.detail}), so the default voice was set."
                )
            stored = {
                "voice_mode": str(ver.get("voice_mode") or "custom_voice"),
                "voice_id": str(ver.get("voice_id") or "default"),
                "voice_ref_sha256": ver.get("voice_ref_sha256") or None,
            }
            if any(voice_fields.get(k) != stored[k] for k in stored):
                activated = repo.patch_character(
                    activated["id"],
                    row_version=activated["row_version"],
                    updates=voice_fields,
                    change_note=f"Voice repaired after restoring v{ver.get('version_num')}",
                    origin="voice_repair",
                )
                await _prune_character_versions(activated["id"])
            activated["voice_notice"] = voice_notice
            restored_prompt = str((activated.get("active_version") or {}).get("system_prompt") or "")
            prompt_changed = _normalize_prompt_for_sync(restored_prompt) != _normalize_prompt_for_sync(prev_prompt)
            if (
                activated.get("heylook_preset_id") or activated.get("heylook_preset_name")
            ) and llm.supports_presets:
                inspected_char, sync_info = await _inspect_linked_preset_for_character(
                    activated["id"], timeout_seconds=5.0
                )
                status = sync_info.get("status")
                if status == "local_ahead" and prompt_changed:
                    synced_char, push_info = await _apply_preset_sync(
                        activated["id"],
                        direction="push",
                        timeout_seconds=5.0,
                        notify_sessions=False,
                        preinspected=(inspected_char, sync_info),
                    )
                    if synced_char is not None:
                        activated = repo.get_character(
                            synced_char["id"], profile_id=caller_pid
                        ) or synced_char
                        activated["voice_notice"] = voice_notice
                    if push_info.get("warning"):
                        activated["preset_notice"] = push_info["warning"]
                    activated["preset_sync"] = push_info
                elif status == "in_sync":
                    cur_sha = str(activated.get("heylook_preset_synced_sha256") or "").strip()
                    if sync_info.get("name_changed") or cur_sha != str(sync_info.get("local_hash") or ""):
                        refreshed = repo.update_character_preset_link(
                            activated["id"],
                            preset_name=str(sync_info.get("preset_name") or ""),
                            synced_sha256=str(sync_info.get("local_hash") or ""),
                        )
                        if refreshed is not None:
                            activated = repo.get_character(
                                refreshed["id"], profile_id=caller_pid
                            ) or refreshed
                            activated["voice_notice"] = voice_notice
                    activated["preset_sync"] = _public_preset_sync(sync_info)
                else:
                    if sync_info.get("name_changed") and sync_info.get("preset_name"):
                        refreshed = repo.update_character_preset_link(
                            activated["id"],
                            preset_name=str(sync_info.get("preset_name") or ""),
                        )
                        if refreshed is not None:
                            activated = repo.get_character(
                                refreshed["id"], profile_id=caller_pid
                            ) or refreshed
                            activated["voice_notice"] = voice_notice
                    if sync_info.get("warning"):
                        activated["preset_notice"] = sync_info["warning"]
                    elif prompt_changed and status == "remote_ahead":
                        activated["preset_notice"] = (
                            "Restored locally; the linked heylook preset has different instructions. "
                            "Use Pull or Push in the preset box if you want to sync."
                        )
                    activated["preset_sync"] = _public_preset_sync(sync_info)
            await _sync_live_sessions_for_character(activated["id"])
            return activated
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/characters/{character_id}/versions/{version_id}")
    async def delete_character_version(
        character_id: str, version_id: str, request: Request
    ) -> dict[str, Any]:
        existing = repo.get_character(character_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if existing.get("is_builtin"):
            _require_admin(request, "Built-in character version deletion requires admin role")
        try:
            res = repo.delete_version(
                existing["id"],
                version_id,
                protected_version_ids=calls.active_character_version_ids(existing["id"]),
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        removed_remote = await delete_remote_voices(llm, res["orphaned_remote_voices"])
        return {
            "deleted": True,
            "version_id": version_id,
            "remaining_versions": res["remaining_versions"],
            "removed_remote_voices": removed_remote,
        }

    @app.get("/api/characters/{character_id}/export.zip")
    async def export_character_zip(
        character_id: str,
        request: Request,
        include_memories: bool = True,
    ) -> Response:
        _require_admin(request, "Exporting character bundles requires admin role")
        char = repo.get_character(character_id)
        if char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        caller_pid = str(_request_profile(request)["id"])
        safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(char["slug"])).strip("-") or "character"
        def _build_one_zip() -> bytes:
            with tempfile.TemporaryDirectory(prefix="th_export_one_") as tmpdir:
                repo.export_character_bundle(
                    character_id,
                    tmpdir,
                    profile_id=caller_pid,
                    all_profiles=True,
                    include_memories=include_memories,
                )
                return zip_directory_bytes(Path(tmpdir))

        payload = await asyncio.to_thread(_build_one_zip)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{safe_slug}.talking-head.zip"'},
        )
