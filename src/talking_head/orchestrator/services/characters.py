"""Loading a character: portrait, mirror description and voice."""

from __future__ import annotations

import base64
import logging
import uuid
from types import SimpleNamespace

from fastapi import HTTPException
from pydantic import BaseModel

from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.orchestrator.services import AppServices
from talking_head.orchestrator.uploads import _decode_data_url, _ext_for_mime
from talking_head.prompts import AVATAR_MIRROR_SYSTEM, build_avatar_mirror_prompt
from talking_head.protocol import DEFAULT_PERSONAS, Persona
from talking_head.vision_geometry import prepare_aligned_jpeg_b64

logger = logging.getLogger(__name__)


# Live controls a caller can tweak mid-call; kept as session overrides like prompt and voice.
# Each name is both the set_config key and the TurnManager attribute.


class LoadedCharacter(BaseModel):
    """Everything a call needs to show and voice one character, resolved in one place."""

    # Characters table id, or the built-in persona key for a character not in the database.
    char_id: str
    version_id: str | None = None
    persona: Persona
    tts_model: str | None = None
    voice: str = "default"
    portrait_sha256: str | None = None
    portrait_b64: str | None = None


def build(s: AppServices) -> SimpleNamespace:
    """The helpers, bound to one app's services."""
    config = s.config
    repo = s.repo
    blobs = s.blobs
    llm = s.llm
    _active_llm_model_id = s.model_info._active_llm_model_id
    _active_vision_geometry = s.model_info._active_vision_geometry
    _supports_vision_model = s.model_info._supports_vision_model
    _sync_persona_voice = s.voices._sync_persona_voice

    def _cached_mirror_summary(
        portrait_sha: str | None, *, model_id: str | None = None
    ) -> str:
        if not portrait_sha:
            return ""
        mid = _active_llm_model_id(model_id)
        row = repo.find_derived_cache_for_blob(
            portrait_sha,
            backend_id="heylook_mirror",
            preferred_version=mid or "default",
        )
        if row is None:
            return ""
        meta = row.get("meta") or {}
        text = str(meta.get("appearance_summary") or row.get("external_ref") or "").strip()
        return text

    def _resolve_portrait_bytes(
        portrait_b64: str | None,
        portrait_sha256: str | None,
    ) -> tuple[bytes, str] | None:
        if portrait_b64 and portrait_b64.strip():
            raw, mime = _decode_data_url(portrait_b64)
            sha = blobs.put_bytes(raw, kind="portrait", mime_type=mime, ext=_ext_for_mime(mime))
            return raw, sha
        clean_sha = (portrait_sha256 or "").strip()
        if clean_sha:
            raw = blobs.read_bytes(clean_sha)
            if raw is not None:
                return raw, clean_sha
        return None

    async def _get_or_compute_mirror_description(
        raw_bytes: bytes,
        portrait_sha: str,
        *,
        character_name: str = "",
        force: bool = False,
        model_id: str | None = None,
    ) -> tuple[str, bool, str]:
        mid = _active_llm_model_id(model_id) or ("mock-llm" if config.heylook.backend == "mock" else "default")
        cache_key = f"mirror:{portrait_sha}:{mid}"
        if not force:
            cached = repo.get_derived_cache(cache_key)
            if cached is not None and cached.get("status") == "ready":
                summary = str(
                    (cached.get("meta") or {}).get("appearance_summary")
                    or cached.get("external_ref")
                    or ""
                ).strip()
                if summary:
                    return summary, True, mid

        geom = _active_vision_geometry(mid)
        aligned_b64, w, h, est_tokens = prepare_aligned_jpeg_b64(
            raw_bytes,
            max_tokens=config.vision.avatar_portrait_max_tokens,
            patch_align_px=geom.patch_align_px,
            min_pixels=geom.min_pixels,
            max_pixels=geom.max_pixels,
            quality=85,
        )

        if config.heylook.backend == "mock":
            who = f" as {character_name.strip()}" if character_name.strip() else ""
            summary = (
                f"You appear{who} facing the camera in a studio video-call portrait ({w}x{h}). "
                "Your outfit and expression stay warm, composed, and ready for conversation."
            )
        else:
            if isinstance(llm, HeylookMessagesClient):
                if llm.get_cached_model_info(mid) is None:
                    try:
                        await llm.list_model_info()
                    except Exception:
                        pass
                if not _supports_vision_model(mid):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Active model {mid!r} does not advertise vision capability for Mirror Pass",
                    )
            chunks: list[str] = []
            async for ev in llm.stream_turn(
                system_prompt=AVATAR_MIRROR_SYSTEM,
                messages=[{"role": "user", "content": build_avatar_mirror_prompt(character_name)}],
                image_b64=aligned_b64,
                model=mid if mid != "default" else None,
                max_tokens=160,
                temperature=0.2,
                thinking_enabled=False,
                request_id=f"th-mirror-{uuid.uuid4().hex[:8]}",
            ):
                if ev.kind == "text" and ev.text:
                    chunks.append(ev.text)
            summary = " ".join("".join(chunks).split()).strip()
            if not summary:
                raise HTTPException(
                    status_code=502,
                    detail="Mirror Pass returned an empty appearance description",
                )

        repo.upsert_derived_cache(
            cache_key,
            source_blob_sha256=portrait_sha,
            backend_id="heylook_mirror",
            backend_version=mid,
            external_ref=summary,
            meta={
                "appearance_summary": summary,
                "width": w,
                "height": h,
                "est_tokens": est_tokens,
            },
        )
        return summary, False, mid

    async def _load_character(key: str, *, model_id: str | None = None) -> LoadedCharacter | None:
        """Resolve a character id, slug or built-in persona key into what a call needs.

        Every path that puts a character on a call (session start, switching, a Workshop save,
        banter) goes through here, so the voice, portrait, appearance summary and config-wide
        overrides are worked out the same way everywhere.
        """
        key = str(key or "").strip()
        if not key:
            return None
        char_row = repo.get_character(key)
        persona = repo.to_persona(key) if char_row is not None else None
        if persona is None:
            if key not in DEFAULT_PERSONAS:
                return None
            char_row = None
            persona = DEFAULT_PERSONAS[key].model_copy(deep=True)
        if config.tts.instruct.strip():
            # A configured instruct replaces every character's own cue, not only the first one's.
            persona = persona.model_copy(update={"tts_instruct": config.tts.instruct.strip()})
        tts_model, synced_voice = await _sync_persona_voice(persona)
        voice = (
            synced_voice
            if (persona.voice_mode == "cloned_voice" or synced_voice != "default")
            else (config.tts.voice or "default")
        )
        persona = persona.model_copy(update={"voice": voice})
        portrait_sha: str | None = None
        portrait_b64: str | None = None
        if char_row is not None:
            portrait_sha = (char_row.get("active_version") or {}).get("primary_portrait_sha256")
            if portrait_sha:
                raw_portrait = blobs.read_bytes(portrait_sha)
                if raw_portrait is not None:
                    portrait_b64 = base64.b64encode(raw_portrait).decode("ascii")
            if not persona.appearance_summary and portrait_sha:
                cached_app = _cached_mirror_summary(portrait_sha, model_id=model_id)
                if cached_app:
                    persona = persona.model_copy(update={"appearance_summary": cached_app})
        return LoadedCharacter(
            char_id=char_row["id"] if char_row is not None else key,
            version_id=char_row["active_version_id"] if char_row is not None else None,
            persona=persona,
            tts_model=tts_model,
            voice=voice,
            portrait_sha256=portrait_sha,
            portrait_b64=portrait_b64,
        )

    async def _align_portrait_for_vlm(
        portrait_b64: str | None,
        portrait_sha256: str | None,
        active_mid: str,
    ) -> tuple[str | None, str | None, bytes | None]:
        """Resolve portrait bytes into BlobStore and return `(aligned_b64, sha, raw_bytes)`."""
        try:
            resolved = _resolve_portrait_bytes(portrait_b64, portrait_sha256)
        except ValueError as exc:
            status = 413 if "exceeds maximum" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        if resolved is None:
            return None, None, None
        raw_bytes, sha = resolved
        if isinstance(llm, HeylookMessagesClient) and active_mid and llm.get_cached_model_info(active_mid) is None:
            try:
                await llm.list_model_info()
            except Exception:
                pass
        if not _supports_vision_model(active_mid):
            return None, sha, raw_bytes
        try:
            geom = _active_vision_geometry(active_mid)
            aligned_b64, _pw, _ph, _ptok = prepare_aligned_jpeg_b64(
                raw_bytes,
                max_tokens=config.vision.avatar_portrait_max_tokens,
                patch_align_px=geom.patch_align_px,
                min_pixels=geom.min_pixels,
                max_pixels=geom.max_pixels,
                quality=85,
            )
            return aligned_b64, sha, raw_bytes
        except Exception as exc:
            logger.debug("Guided creator portrait alignment skipped: %s", exc)
            return None, sha, raw_bytes

    return SimpleNamespace(
        _cached_mirror_summary=_cached_mirror_summary,
        _resolve_portrait_bytes=_resolve_portrait_bytes,
        _get_or_compute_mirror_description=_get_or_compute_mirror_description,
        _load_character=_load_character,
        _align_portrait_for_vlm=_align_portrait_for_vlm,
    )
