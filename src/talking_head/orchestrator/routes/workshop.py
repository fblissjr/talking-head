"""Media ingest, portrait mirror, character drafting and the guided creator."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request

from talking_head.audio_dsp import VALID_VOICE_FX
from talking_head.audio_utils import pcm16_to_wav_bytes
from talking_head.clients.heylook import HeylookHTTPStatusError
from talking_head.clients.tts import sanitize_prosody_weights
from talking_head.db import ConflictError
from talking_head.ingest import (
    AUDIO_UPLOAD_CLIP_MAX_S,
    AUDIO_UPLOAD_CLIP_MIN_S,
    AUDIO_UPLOAD_CLIP_TARGET_S,
    FRAMING_MODES,
    MAX_UPLOAD_BYTES,
    extract_audio_pcm16_with_stats,
    extract_portrait_candidates,
    parse_cocreator_tags,
    pick_clean_voice_clip,
    pick_clean_voice_clip_semantic,
    rerank_portrait_candidates,
)
from talking_head.orchestrator.app_presets import (
    resolve_xml_default_max_tokens,
    translate_preset_params_for_stream_turn,
)
from talking_head.orchestrator.guided_creator import (
    build_guided_question_messages,
    parse_axis_weights,
    parse_guided_question,
    parse_guided_synthesis,
)
from talking_head.orchestrator.routes.schemas import (
    CharacterMirrorRequest,
    GuidedAnswerRequest,
    GuidedStartRequest,
    GuidedSynthesizeRequest,
    WorkshopDraftRequest,
)
from talking_head.orchestrator.services import AppServices
from talking_head.prompts import (
    CHARACTER_DRAFT_MIN_TOKENS,
    CHARACTER_EDIT_MIN_TOKENS,
    CHARACTER_GUIDED_QUESTION_MIN_TOKENS,
    CHARACTER_GUIDED_SYNTHESIZE_MIN_TOKENS,
    build_character_draft_prompt,
    build_character_edit_prompt,
    build_guided_seed_message,
    build_guided_synthesize_prompt,
)

logger = logging.getLogger(__name__)


def register(app: FastAPI, s: AppServices) -> None:
    config = s.config
    repo = s.repo
    blobs = s.blobs
    llm = s.llm
    clients = s.clients
    app_presets = s.app_presets
    shared_vision_embedder = s.shared_vision_embedder
    _get_or_compute_mirror_description = s.characters._get_or_compute_mirror_description
    _require_admin = s.access._require_admin
    _resolve_portrait_bytes = s.characters._resolve_portrait_bytes
    _sync_live_sessions_for_character = s.live_sessions._sync_live_sessions_for_character
    _active_llm_model_id = s.model_info._active_llm_model_id
    _ensure_system_presets_synced = s.ensure_system_presets_synced
    _fallback_prompt_speakers = s.model_info._fallback_prompt_speakers
    _supports_vision_model = s.model_info._supports_vision_model
    _tts_prosody_policy = s.model_info._tts_prosody_policy
    _tts_voices_for_mode = s.voices._tts_voices_for_mode
    _is_admin_profile = s.access._is_admin_profile
    _request_profile = s.access._request_profile
    _align_portrait_for_vlm = s.characters._align_portrait_for_vlm
    voice_catalog = s.voice_catalog

    @app.post("/api/ingest/media")
    async def ingest_media(
        request: Request,
        filename: str = "upload.mp4",
        framing: str = "head_shoulders",
        transcribe: bool = True,
    ) -> dict[str, Any]:
        clean_framing = framing if framing in FRAMING_MODES else "head_shoulders"
        safe_ext = Path(filename).suffix.lower()
        if not re.match(r"^\.[a-z0-9]{1,8}$", safe_ext):
            safe_ext = ".mp4"
        t0 = time.perf_counter()
        fd, tmp_name = tempfile.mkstemp(prefix="th_ingest_", suffix=safe_ext)
        tmp_path = Path(tmp_name)
        total_bytes = 0
        try:
            with open(fd, "wb") as out_f:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upload exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MiB)",
                        )
                    out_f.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Empty media upload")

            src_kind = "video_mp4" if safe_ext in (".mp4", ".mov", ".webm", ".mkv", ".avi") else (
                "audio_raw"
                if safe_ext in (".wav", ".m4a", ".mp3", ".aac", ".flac", ".ogg", ".opus", ".oga", ".caf")
                else "portrait"
            )
            source_sha = blobs.put_file(
                tmp_path,
                kind=src_kind,
                mime_type="application/octet-stream",
                ext=safe_ext.lstrip("."),
                meta={"filename": Path(filename).name},
            )
            params_hash = hashlib.sha256(f"{clean_framing}:{transcribe}".encode("utf-8")).hexdigest()[:16]

            target_sr = int(config.tts.sample_rate or 24000)
            use_semantic_ingest = (
                bool(config.vision.workshop_semantic_ingest)
                and shared_vision_embedder is not None
                and config.vision.classifier_backend != "pixel_diff"
            )
            # Dedicated audio uploads get a wider clip window (up to 15 s / target 12 s)
            # so 10-15 s recordings aren't sliced below heylook's >8 s ECAPA-TDNN threshold.
            audio_clip_kwargs: dict[str, Any] = (
                {
                    "min_s": AUDIO_UPLOAD_CLIP_MIN_S,
                    "max_s": AUDIO_UPLOAD_CLIP_MAX_S,
                    "target_s": AUDIO_UPLOAD_CLIP_TARGET_S,
                }
                if src_kind == "audio_raw"
                else {}
            )

            def _extract_sync() -> tuple[list[dict[str, Any]], bytes, float]:
                cands = (
                    []
                    if src_kind == "audio_raw"
                    else extract_portrait_candidates(
                        tmp_path,
                        framing=clean_framing,
                        max_candidates=8 if use_semantic_ingest else 4,
                    )
                )
                pcm_audio, pre_gain = (
                    (b"", 1.0)
                    if src_kind == "portrait"
                    else extract_audio_pcm16_with_stats(tmp_path, target_sr=target_sr)
                )
                return cands, pcm_audio, pre_gain

            cands, pcm_audio, audio_pre_gain = await asyncio.to_thread(_extract_sync)
            clip_pcm: bytes = b""
            clip_meta: dict[str, Any] = {}
            if use_semantic_ingest:
                if cands:
                    cands = await rerank_portrait_candidates(
                        cands, shared_vision_embedder, max_keep=4
                    )
                if pcm_audio:
                    clip_pcm, clip_meta = await pick_clean_voice_clip_semantic(
                        pcm_audio,
                        shared_vision_embedder,
                        sample_rate=target_sr,
                        silero_path=config.vad.silero_onnx_path,
                        pre_gain=audio_pre_gain,
                        **audio_clip_kwargs,
                    )
            elif pcm_audio:
                clip_pcm, clip_meta = await asyncio.to_thread(
                    pick_clean_voice_clip,
                    pcm_audio,
                    sample_rate=target_sr,
                    silero_path=config.vad.silero_onnx_path,
                    pre_gain=audio_pre_gain,
                    **audio_clip_kwargs,
                )
            # The file had sound, but nobody talking in it: there is no voice to clone. That is an
            # answer about the file, not a failure to read it, so the browser can say so.
            no_speech = not clip_pcm and bool(pcm_audio) and bool(clip_meta.get("no_speech"))
            if not cands and not clip_pcm and not no_speech:
                raise HTTPException(
                    status_code=400,
                    detail="Could not extract any portrait frames or audio from uploaded file",
                )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            job_id = repo.record_ingest_job(
                source_blob_sha256=source_sha,
                stage="demux",
                params_hash=params_hash,
                status="succeeded",
                duration_ms=elapsed_ms,
            )

            portrait_rows: list[dict[str, Any]] = []
            for cand in cands:
                cropped_sha = blobs.put_bytes(
                    cand["cropped_jpeg"],
                    kind="portrait",
                    mime_type="image/jpeg",
                    ext="jpg",
                    meta=cand["crop_meta"],
                )
                full_sha = blobs.put_bytes(
                    cand["full_jpeg"],
                    kind="portrait",
                    mime_type="image/jpeg",
                    ext="jpg",
                    meta={"framing": "full_frame"},
                )
                row = {
                    "index": cand["index"],
                    "timestamp_s": cand["timestamp_s"],
                    "sharpness": cand["sharpness"],
                    "face_detected": cand["face_detected"],
                    "portrait_sha256": cropped_sha,
                    "portrait_url": f"/api/blobs/{cropped_sha}",
                    "full_frame_sha256": full_sha,
                    "full_frame_url": f"/api/blobs/{full_sha}",
                    "crop_meta": cand["crop_meta"],
                }
                if "anchor_score" in cand:
                    row["anchor_score"] = cand["anchor_score"]
                if "suggested_pose" in cand:
                    row["suggested_pose"] = cand["suggested_pose"]
                    row["pose_score"] = cand.get("pose_score")
                portrait_rows.append(row)
                repo.add_ingest_artifact(
                    job_id, f"portrait_{cand['index']}", blob_sha256=cropped_sha, payload=row
                )
                repo.add_ingest_artifact(
                    job_id, f"full_frame_{cand['index']}", blob_sha256=full_sha
                )

            voice_info: dict[str, Any] | None = None
            if clip_pcm:
                wav_bytes = pcm16_to_wav_bytes(clip_pcm, sample_rate=target_sr)
                voice_sha = blobs.put_bytes(
                    wav_bytes,
                    kind="audio_isolated",
                    mime_type="audio/wav",
                    ext="wav",
                    sample_rate=target_sr,
                    duration_ms=int(round(clip_meta.get("duration_s", 0.0) * 1000)),
                    meta=clip_meta,
                )
                transcript = ""
                if transcribe:
                    try:
                        stt_res = await clients["stt"].transcribe(
                            clip_pcm,
                            sample_rate=target_sr,
                            request_id=f"th-ing-{job_id[:8]}-stt",
                        )
                        transcript = stt_res.text
                    except Exception as exc:
                        logger.warning("Ingest STT failed (non-fatal): %s", exc)
                voice_info = {
                    "voice_ref_sha256": voice_sha,
                    "voice_url": f"/api/blobs/{voice_sha}",
                    "transcript": transcript,
                    **clip_meta,
                }
                repo.add_ingest_artifact(job_id, "voice_clip", blob_sha256=voice_sha, payload=voice_info)

            return {
                "job_id": job_id,
                "source_sha256": source_sha,
                "framing": clean_framing,
                "duration_ms": elapsed_ms,
                "portraits": portrait_rows,
                "voice_clip": voice_info,
                "no_speech": no_speech,
            }
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    @app.post("/api/characters/{character_id}/mirror")
    async def mirror_character_portrait(
        character_id: str,
        request: Request,
        req: CharacterMirrorRequest | None = None,
    ) -> dict[str, Any]:
        body = req or CharacterMirrorRequest()
        char = repo.get_character(character_id)
        if char is None:
            raise HTTPException(status_code=404, detail=f"Character not found: {character_id}")
        if body.save and char.get("is_builtin"):
            _require_admin(request, "Built-in characters can only be edited by admins")
        cur_ver = char.get("active_version") or {}
        try:
            resolved = _resolve_portrait_bytes(
                body.portrait_b64,
                body.portrait_sha256 or cur_ver.get("primary_portrait_sha256"),
            )
        except ValueError as exc:
            status = 413 if "exceeds maximum" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        if resolved is None:
            raise HTTPException(status_code=400, detail="Character has no portrait to inspect")
        raw_bytes, portrait_sha = resolved
        char_name = body.character_name.strip() or str(cur_ver.get("name") or char.get("display_name") or "")
        summary, was_cached, model_used = await _get_or_compute_mirror_description(
            raw_bytes,
            portrait_sha,
            character_name=char_name,
            force=body.force,
        )
        saved = False
        updated_char: dict[str, Any] | None = None
        if body.save:
            try:
                updated_char = repo.patch_character(
                    char["id"],
                    row_version=int(body.row_version if body.row_version is not None else char["row_version"]),
                    updates={"extras": {"appearance_summary": summary}},
                    change_note="Updated appearance summary via Mirror Pass",
                    origin="mirror_pass",
                )
                saved = True
                await s.characters._prune_character_versions(char["id"])
                await _sync_live_sessions_for_character(char["id"])
            except ConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "appearance_summary": summary,
            "cached": was_cached,
            "portrait_sha256": portrait_sha,
            "model": model_used,
            "saved": saved,
            "character": updated_char,
        }

    @app.post("/api/workshop/draft")
    async def draft_character(req: WorkshopDraftRequest) -> dict[str, Any]:
        idea = req.idea.strip()
        if not idea:
            raise HTTPException(status_code=400, detail="Character idea must not be empty")

        effective_mode: Literal["draft", "edit"] = (
            "edit" if (req.mode == "edit" and isinstance(req.current_character, dict)) else "draft"
        )
        tts_mid, live_speakers, _verified = await _tts_voices_for_mode("custom_voice")
        prompt_speakers = _fallback_prompt_speakers(live_speakers)

        active_mid = _active_llm_model_id()
        _p_ok, prosody_axes, p_lo, p_hi, p_cap = _tts_prosody_policy(tts_mid or config.tts.model or None)
        aligned_portrait_b64: str | None = None
        if req.portrait_b64 or req.portrait_sha256:
            try:
                aligned_portrait_b64, _psha, _pbytes = await _align_portrait_for_vlm(
                    req.portrait_b64, req.portrait_sha256, active_mid
                )
            except Exception as exc:
                logger.debug("Workshop draft portrait alignment skipped: %s", exc)
                aligned_portrait_b64 = None

        if effective_mode == "edit":
            draft_prompt = build_character_edit_prompt(
                idea,
                current_character=req.current_character or {},
                available_speakers=prompt_speakers,
                speech_sample=req.transcript,
                has_portrait=bool(aligned_portrait_b64),
                prosody_axes=prosody_axes,
            )
            preset_key = "character_edit"
            preset_label = "Talking Head System: Character Edit"
            min_tokens = CHARACTER_EDIT_MIN_TOKENS
        else:
            draft_prompt = build_character_draft_prompt(
                idea,
                name_hint=req.current_name,
                speech_sample=req.transcript,
                available_speakers=prompt_speakers,
                has_portrait=bool(aligned_portrait_b64),
                prosody_axes=prosody_axes,
            )
            preset_key = "character_draft"
            preset_label = "Talking Head System: Character Draft"
            min_tokens = CHARACTER_DRAFT_MIN_TOKENS

        try:
            await _ensure_system_presets_synced()
        except Exception as exc:
            logger.debug("Lazy system preset sync on draft failed: %s", exc)

        # Let heylook govern max_tokens unless config sets an explicit ceiling or model default is too low.
        draft_system, draft_params = app_presets.get_prompt_and_params(preset_key)
        draft_max_tokens = resolve_xml_default_max_tokens(
            llm,
            active_mid or config.heylook.model or None,
            config_max_tokens=config.heylook.max_tokens,
            min_tokens=min_tokens,
            preset_params=draft_params,
            default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
        )
        draft_stream_kwargs = translate_preset_params_for_stream_turn(
            draft_params,
            preset_label=preset_label,
            default_thinking_enabled=False,
            default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
            default_max_tokens=draft_max_tokens,
            min_max_tokens=min_tokens,
            default_temperature=config.heylook.temperature,
        )
        chunks: list[str] = []
        # Free-form generation (never send response_format)
        try:
            async for ev in llm.stream_turn(
                system_prompt=draft_system,
                messages=[{"role": "user", "content": draft_prompt}],
                image_b64=aligned_portrait_b64,
                model=active_mid or config.heylook.model or None,
                request_id=f"th-draft-{uuid.uuid4().hex[:8]}",
                **draft_stream_kwargs,
            ):
                if ev.kind == "text" and ev.text:
                    chunks.append(ev.text)
        except HeylookHTTPStatusError as exc:
            status = 503 if exc.status_code == 503 else 502
            raise HTTPException(status_code=status, detail=f"heylook draft error: {exc}") from exc
        except (httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=f"heylook draft failed: {exc}") from exc
        raw_text = "".join(chunks).strip()
        parsed = parse_cocreator_tags(raw_text, partial=(effective_mode == "edit"))

        cleaned: dict[str, Any] = {}
        for k in (
            "name",
            "tagline",
            "badge",
            "greeting",
            "tts_instruct",
            "system_prompt",
            "appearance_summary",
            "voice_design_description",
        ):
            val = str(parsed.get(k) or "").strip()
            if val:
                cleaned[k] = val

        raw_voice = str(parsed.get("voice") or "").strip()
        if raw_voice:
            allowed_map = {v.lower(): v for v in prompt_speakers}
            if raw_voice.lower() == "default":
                cleaned["voice"] = "default"
            elif raw_voice.lower() in allowed_map:
                cleaned["voice"] = allowed_map[raw_voice.lower()]
            else:
                logger.info("Ignoring unknown drafted TTS speaker %r", raw_voice)

        raw_spd = str(parsed.get("speech_speed") or "").strip()
        if raw_spd:
            try:
                spd_f = float(raw_spd)
                if math.isfinite(spd_f):
                    cleaned["speech_speed"] = round(max(0.75, min(1.35, spd_f)), 2)
            except ValueError:
                pass

        raw_pitch = str(parsed.get("speech_pitch_semitones") or "").strip()
        if raw_pitch:
            try:
                pitch_f = float(raw_pitch)
                if math.isfinite(pitch_f):
                    cleaned["speech_pitch_semitones"] = round(max(-6.0, min(6.0, pitch_f)), 1)
            except ValueError:
                pass

        raw_fx = str(parsed.get("voice_fx_preset") or "").strip().lower()
        if raw_fx in VALID_VOICE_FX:
            cleaned["voice_fx_preset"] = raw_fx

        raw_dumb = str(parsed.get("dumb_mode") or "").strip().lower()
        if raw_dumb in ("true", "yes", "1"):
            cleaned["dumb_mode"] = True
        elif raw_dumb in ("false", "no", "0"):
            cleaned["dumb_mode"] = False

        raw_show = str(parsed.get("show_own_portrait") or "").strip().lower()
        if raw_show in ("true", "yes", "1"):
            cleaned["show_own_portrait"] = True
        elif raw_show in ("false", "no", "0"):
            cleaned["show_own_portrait"] = False

        raw_dyn = str(parsed.get("dynamic_emotion_instruct") or "").strip().lower()
        if raw_dyn in ("true", "yes", "1"):
            cleaned["dynamic_emotion_instruct"] = True
        elif raw_dyn in ("false", "no", "0"):
            cleaned["dynamic_emotion_instruct"] = False

        raw_temp = str(parsed.get("llm_temperature") or "").strip()
        if raw_temp:
            try:
                temp_f = float(raw_temp)
                if math.isfinite(temp_f):
                    cleaned["llm_temperature"] = round(max(0.0, min(2.0, temp_f)), 2)
            except ValueError:
                pass

        if "tts_prosody" in parsed:
            raw_pros = parse_axis_weights(parsed["tts_prosody"])
            if prosody_axes:
                cleaned["tts_prosody"] = sanitize_prosody_weights(
                    raw_pros,
                    allowed_axes=prosody_axes,
                    weight_min=p_lo,
                    weight_max=p_hi,
                    max_axes=p_cap,
                )

        if "tags" in parsed:
            draft_tags: list[str] = []
            seen_tags: set[str] = set()
            for part in re.split(r"[,;\n]+", parsed["tags"]):
                slug_t = re.sub(r"[^a-z0-9_-]+", "-", part.strip().lower()).strip("-_")
                if slug_t and slug_t not in seen_tags:
                    seen_tags.add(slug_t)
                    draft_tags.append(slug_t[:24])
                    if len(draft_tags) >= 6:
                        break
            if draft_tags:
                cleaned["tags"] = draft_tags

        if "starter_hooks" in parsed:
            hooks_out: list[str] = []
            seen_h: set[str] = set()
            for line in parsed["starter_hooks"].splitlines():
                h_clean = re.sub(r"^\s*(?:[-*]|\d+[.)\]])\s*", "", line).strip().strip('"')
                if len(h_clean) >= 4 and h_clean.lower() not in seen_h:
                    seen_h.add(h_clean.lower())
                    hooks_out.append(h_clean[:140])
                    if len(hooks_out) >= 3:
                        break
            if hooks_out:
                cleaned["starter_hooks"] = hooks_out

        summary = str(parsed.get("summary") or "").strip()
        return {
            "draft": cleaned,
            "summary": summary,
            "changed_fields": list(cleaned.keys()),
            "mode": effective_mode,
            "used_portrait": bool(aligned_portrait_b64),
            "raw_text": raw_text,
        }

    def _require_guided_session_access(request: Request, session: dict[str, Any]) -> dict[str, Any]:
        caller = _request_profile(request)
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            if str(session.get("profile_id") or "") != str(caller["id"]):
                raise HTTPException(status_code=403, detail="Cannot access another caller's guided session")
        return caller

    async def _run_guided_question_turn(
        *,
        session: dict[str, Any],
        step: int,
        prompt_speakers: list[str],
        voice_design_available: bool,
        aligned_portrait_b64: str | None,
    ) -> dict[str, Any]:
        try:
            await _ensure_system_presets_synced()
        except Exception as exc:
            logger.debug("Lazy system preset sync on guided question failed: %s", exc)

        active_mid = _active_llm_model_id(session.get("model_id"))
        q_system, q_params = app_presets.get_prompt_and_params("character_guided_question")
        q_max_tokens = resolve_xml_default_max_tokens(
            llm,
            active_mid or config.heylook.model or None,
            config_max_tokens=config.heylook.max_tokens,
            min_tokens=CHARACTER_GUIDED_QUESTION_MIN_TOKENS,
            preset_params=q_params,
            default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
        )
        q_kwargs = translate_preset_params_for_stream_turn(
            q_params,
            preset_label="Talking Head System: Character Guided Question",
            default_thinking_enabled=False,
            default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
            default_max_tokens=q_max_tokens,
            min_max_tokens=CHARACTER_GUIDED_QUESTION_MIN_TOKENS,
            default_temperature=config.heylook.temperature,
        )
        seed_msg = build_guided_seed_message(
            idea=str(session.get("seed_idea") or ""),
            name_hint=str(session.get("name_hint") or ""),
            speech_sample=str(session.get("voice_transcript") or ""),
            has_portrait=bool(aligned_portrait_b64),
            has_voice_clip=bool(session.get("voice_ref_sha256")),
            use_voice_clip=bool(session.get("use_voice_clip")),
            available_speakers=prompt_speakers,
            voice_design_available=voice_design_available,
            max_questions=int(session.get("max_questions") or 4),
        )
        qa_list = list(session.get("qa") or [])
        messages = build_guided_question_messages(
            seed_message=seed_msg,
            qa_history=qa_list,
            aligned_portrait_b64=aligned_portrait_b64,
            max_questions=int(session.get("max_questions") or 4),
        )
        chunks: list[str] = []
        try:
            async for ev in llm.stream_turn(
                system_prompt=q_system,
                messages=messages,
                model=active_mid or config.heylook.model or None,
                request_id=f"th-guided-q-{uuid.uuid4().hex[:8]}",
                **q_kwargs,
            ):
                if ev.kind == "text" and ev.text:
                    chunks.append(ev.text)
        except HeylookHTTPStatusError as exc:
            status = 503 if exc.status_code == 503 else 502
            raise HTTPException(status_code=status, detail=f"heylook guided question error: {exc}") from exc
        except (httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=f"heylook guided question failed: {exc}") from exc
        raw_text = "".join(chunks).strip()
        covered = [
            str(q.get("dimension") or "")
            for q in qa_list
            if isinstance(q, dict) and str(q.get("answer") or "").strip()
        ]
        return parse_guided_question(
            raw_text,
            step=step,
            max_steps=int(session.get("max_questions") or 4),
            has_portrait=bool(aligned_portrait_b64),
            has_voice_clip=bool(session.get("voice_ref_sha256")),
            idea=str(session.get("seed_idea") or ""),
            name_hint=str(session.get("name_hint") or ""),
            covered_dimensions=covered,
        )

    @app.post("/api/workshop/guided/start")
    async def start_guided_character(
        request: Request, req: GuidedStartRequest
    ) -> dict[str, Any]:
        caller = _request_profile(request)
        resolved_target_id: str | None = None
        if req.target_character_id:
            target = repo.get_character(req.target_character_id)
            if target is None:
                raise HTTPException(status_code=404, detail=f"Character not found: {req.target_character_id}")
            if target.get("is_builtin"):
                _require_admin(request, "Built-in characters can only be edited by admins")
            resolved_target_id = str(target["id"])

        has_any_seed = bool(
            req.idea.strip()
            or req.name_hint.strip()
            or req.portrait_b64
            or req.portrait_sha256
            or req.voice_ref_sha256
            or req.voice_transcript.strip()
        )
        if not has_any_seed:
            raise HTTPException(
                status_code=400,
                detail="Enter an idea, name, portrait, or voice clip before starting guided creation.",
            )

        clean_full_sha = (req.full_frame_sha256 or "").strip() or None
        if clean_full_sha and blobs.get_metadata(clean_full_sha) is None:
            raise HTTPException(status_code=400, detail=f"Unknown full-frame blob: {clean_full_sha}")
        clean_voice_sha = (req.voice_ref_sha256 or "").strip() or None
        if clean_voice_sha and blobs.get_metadata(clean_voice_sha) is None:
            raise HTTPException(status_code=400, detail=f"Unknown voice reference blob: {clean_voice_sha}")

        active_mid = _active_llm_model_id()
        aligned_portrait_b64, portrait_sha, _raw_bytes = await _align_portrait_for_vlm(
            req.portrait_b64, req.portrait_sha256, active_mid
        )
        vc = await voice_catalog()
        live_speakers = list((vc.get("builtin") or {}).get("voices") or [])
        prompt_speakers = _fallback_prompt_speakers(live_speakers)
        voice_design_avail = bool((vc.get("design") or {}).get("available"))

        session = repo.create_guided_session(
            profile_id=str(caller["id"]),
            target_character_id=resolved_target_id,
            seed_idea=req.idea.strip(),
            name_hint=req.name_hint.strip(),
            portrait_sha256=portrait_sha,
            full_frame_sha256=clean_full_sha,
            portrait_crop=req.portrait_crop or {},
            voice_ref_sha256=clean_voice_sha,
            voice_transcript=req.voice_transcript.strip(),
            use_voice_clip=bool(req.use_voice_clip),
            max_questions=max(1, min(6, int(req.max_questions or 4))),
            model_id=active_mid or ("mock-mlx-qwen3-vl-8b" if config.heylook.backend == "mock" else None),
        )

        parsed_q = await _run_guided_question_turn(
            session=session,
            step=1,
            prompt_speakers=prompt_speakers,
            voice_design_available=voice_design_avail,
            aligned_portrait_b64=aligned_portrait_b64,
        )
        qa_list = [
            {
                "step": 1,
                "dimension": parsed_q["dimension"],
                "lead": parsed_q["lead"],
                "question": parsed_q["prompt"],
                "options": parsed_q["options"],
                "answer": "",
                "option_index": None,
            }
        ]
        updated = repo.update_guided_session(session["id"], qa=qa_list) or session
        return {
            "session_id": updated["id"],
            "step": 1,
            "max_questions": updated["max_questions"],
            "done": False,
            "used_portrait": bool(aligned_portrait_b64),
            "used_transcript": bool(updated["voice_transcript"]),
            "model": active_mid or config.heylook.backend,
            "question": parsed_q,
            "answers": [],
            "portrait_sha256": portrait_sha,
        }

    @app.post("/api/workshop/guided/{session_id}/answer")
    async def answer_guided_character(
        request: Request, session_id: str, req: GuidedAnswerRequest
    ) -> dict[str, Any]:
        session = repo.get_guided_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Guided session not found: {session_id}")
        _require_guided_session_access(request, session)
        clean_ans = req.answer.strip()
        if not clean_ans:
            raise HTTPException(status_code=400, detail="Answer must not be empty")

        qa_list = list(session.get("qa") or [])
        if qa_list and not str(qa_list[-1].get("answer") or "").strip():
            qa_list[-1]["answer"] = clean_ans
            qa_list[-1]["option_index"] = req.option_index
        else:
            qa_list.append(
                {
                    "step": len(qa_list) + 1,
                    "dimension": "custom",
                    "lead": "",
                    "question": "",
                    "options": [],
                    "answer": clean_ans,
                    "option_index": req.option_index,
                }
            )

        answered = [q for q in qa_list if str(q.get("answer") or "").strip()]
        max_q = int(session.get("max_questions") or 4)
        session = repo.update_guided_session(session_id, qa=qa_list) or session

        if len(answered) >= max_q:
            return {
                "session_id": session_id,
                "step": len(answered),
                "max_questions": max_q,
                "done": True,
                "question": None,
                "answers": answered,
            }

        active_mid = _active_llm_model_id(session.get("model_id"))
        aligned_portrait_b64, _sha, _raw = await _align_portrait_for_vlm(
            None, session.get("portrait_sha256"), active_mid
        )
        vc = await voice_catalog()
        live_speakers = list((vc.get("builtin") or {}).get("voices") or [])
        prompt_speakers = _fallback_prompt_speakers(live_speakers)
        voice_design_avail = bool((vc.get("design") or {}).get("available"))

        next_step = len(answered) + 1
        parsed_q = await _run_guided_question_turn(
            session=session,
            step=next_step,
            prompt_speakers=prompt_speakers,
            voice_design_available=voice_design_avail,
            aligned_portrait_b64=aligned_portrait_b64,
        )
        if parsed_q.get("ready"):
            return {
                "session_id": session_id,
                "step": len(answered),
                "max_questions": max_q,
                "done": True,
                "question": None,
                "answers": answered,
            }

        qa_list.append(
            {
                "step": next_step,
                "dimension": parsed_q["dimension"],
                "lead": parsed_q["lead"],
                "question": parsed_q["prompt"],
                "options": parsed_q["options"],
                "answer": "",
                "option_index": None,
            }
        )
        repo.update_guided_session(session_id, qa=qa_list)
        return {
            "session_id": session_id,
            "step": next_step,
            "max_questions": max_q,
            "done": False,
            "used_portrait": bool(aligned_portrait_b64),
            "used_transcript": bool(session.get("voice_transcript")),
            "question": parsed_q,
            "answers": answered,
        }

    @app.post("/api/workshop/guided/{session_id}/back")
    async def back_guided_character(request: Request, session_id: str) -> dict[str, Any]:
        session = repo.get_guided_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Guided session not found: {session_id}")
        _require_guided_session_access(request, session)
        qa_list = list(session.get("qa") or [])
        if qa_list and not str(qa_list[-1].get("answer") or "").strip():
            qa_list.pop()
        if not qa_list:
            return {
                "session_id": session_id,
                "at_seed": True,
                "step": 0,
                "max_questions": int(session.get("max_questions") or 4),
                "question": None,
                "answers": [],
            }
        prev = qa_list[-1]
        prev_answer = str(prev.get("answer") or "")
        prev["answer"] = ""
        prev["option_index"] = None
        repo.update_guided_session(session_id, qa=qa_list)
        answered = [q for q in qa_list if str(q.get("answer") or "").strip()]
        step_num = int(prev.get("step") or len(qa_list))
        max_q = int(session.get("max_questions") or 4)
        return {
            "session_id": session_id,
            "at_seed": False,
            "step": step_num,
            "max_questions": max_q,
            "previous_answer": prev_answer,
            "question": {
                "ready": False,
                "dimension": prev.get("dimension") or "persona_and_dynamic",
                "lead": prev.get("lead") or "",
                "prompt": prev.get("question") or "",
                "options": prev.get("options") or [],
                "step": step_num,
                "max_steps": max_q,
            },
            "answers": answered,
        }

    @app.post("/api/workshop/guided/synthesize")
    async def synthesize_guided_character(
        request: Request, req: GuidedSynthesizeRequest
    ) -> dict[str, Any]:
        caller = _request_profile(request)
        session: dict[str, Any] | None = None
        resolved_target_id: str | None = None
        if req.target_character_id:
            target = repo.get_character(req.target_character_id)
            if target is None:
                raise HTTPException(status_code=404, detail=f"Character not found: {req.target_character_id}")
            if target.get("is_builtin"):
                _require_admin(request, "Built-in characters can only be edited by admins")
            resolved_target_id = str(target["id"])

        if req.session_id and req.session_id.strip():
            session = repo.get_guided_session(req.session_id.strip())
            if session is None:
                raise HTTPException(status_code=404, detail=f"Guided session not found: {req.session_id}")
            _require_guided_session_access(request, session)
        else:
            has_any_seed = bool(
                req.idea.strip()
                or req.name_hint.strip()
                or req.portrait_b64
                or req.portrait_sha256
                or req.voice_ref_sha256
                or req.voice_transcript.strip()
            )
            if not has_any_seed:
                raise HTTPException(
                    status_code=400,
                    detail="Enter an idea, name, portrait, or voice clip to build a character.",
                )

        clean_full_sha = (req.full_frame_sha256 or "").strip() or None
        if clean_full_sha and blobs.get_metadata(clean_full_sha) is None:
            raise HTTPException(status_code=400, detail=f"Unknown full-frame blob: {clean_full_sha}")
        clean_voice_sha = (req.voice_ref_sha256 or "").strip() or None
        if clean_voice_sha and blobs.get_metadata(clean_voice_sha) is None:
            raise HTTPException(status_code=400, detail=f"Unknown voice reference blob: {clean_voice_sha}")

        active_mid = _active_llm_model_id(session.get("model_id") if session else None)
        eff_portrait_b64 = req.portrait_b64
        eff_portrait_sha = (
            req.portrait_sha256
            if (req.portrait_b64 or req.portrait_sha256)
            else (session.get("portrait_sha256") if session is not None else None)
        )
        aligned_portrait_b64, resolved_portrait_sha, raw_portrait_bytes = await _align_portrait_for_vlm(
            eff_portrait_b64, eff_portrait_sha, active_mid
        )

        if session is None:
            session = repo.create_guided_session(
                profile_id=str(caller["id"]),
                target_character_id=resolved_target_id,
                seed_idea=req.idea.strip(),
                name_hint=req.name_hint.strip(),
                portrait_sha256=resolved_portrait_sha,
                full_frame_sha256=clean_full_sha,
                portrait_crop=req.portrait_crop or {},
                voice_ref_sha256=clean_voice_sha,
                voice_transcript=req.voice_transcript.strip(),
                use_voice_clip=bool(req.use_voice_clip),
                model_id=active_mid or ("mock-mlx-qwen3-vl-8b" if config.heylook.backend == "mock" else None),
            )
        else:
            sess_patch: dict[str, Any] = {}
            if resolved_target_id is not None:
                sess_patch["target_character_id"] = resolved_target_id
            if req.portrait_b64 or req.portrait_sha256:
                sess_patch["portrait_sha256"] = resolved_portrait_sha
            if req.full_frame_sha256:
                sess_patch["full_frame_sha256"] = req.full_frame_sha256.strip()
            if req.portrait_crop:
                sess_patch["portrait_crop"] = req.portrait_crop
            if req.voice_ref_sha256:
                sess_patch["voice_ref_sha256"] = req.voice_ref_sha256.strip()
                sess_patch["use_voice_clip"] = bool(req.use_voice_clip)
            if req.voice_transcript.strip():
                sess_patch["voice_transcript"] = req.voice_transcript.strip()
            if sess_patch:
                session = repo.update_guided_session(session["id"], **sess_patch) or session

        vc = await voice_catalog()
        builtin_info = vc.get("builtin") or {}
        live_speakers = list(builtin_info.get("voices") or [])
        prompt_speakers = _fallback_prompt_speakers(live_speakers)
        voice_clone_avail = bool((vc.get("clone") or {}).get("available"))
        voice_design_avail = bool((vc.get("design") or {}).get("available"))
        tts_mid = str(builtin_info.get("model") or config.tts.model or "").strip() or None
        _p_ok, prosody_axes, p_lo, p_hi, p_cap = _tts_prosody_policy(tts_mid)

        try:
            await _ensure_system_presets_synced()
        except Exception as exc:
            logger.debug("Lazy system preset sync on guided synthesize failed: %s", exc)

        syn_system, syn_params = app_presets.get_prompt_and_params("character_guided_synthesize")
        syn_max_tokens = resolve_xml_default_max_tokens(
            llm,
            active_mid or config.heylook.model or None,
            config_max_tokens=config.heylook.max_tokens,
            min_tokens=CHARACTER_GUIDED_SYNTHESIZE_MIN_TOKENS,
            preset_params=syn_params,
            default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
        )
        syn_kwargs = translate_preset_params_for_stream_turn(
            syn_params,
            preset_label="Talking Head System: Character Guided Synthesize",
            default_thinking_enabled=False,
            default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
            default_max_tokens=syn_max_tokens,
            min_max_tokens=CHARACTER_GUIDED_SYNTHESIZE_MIN_TOKENS,
            default_temperature=config.heylook.temperature,
        )

        qa_history = list(session.get("qa") or [])
        syn_prompt = build_guided_synthesize_prompt(
            idea=str(session.get("seed_idea") or ""),
            name_hint=str(session.get("name_hint") or ""),
            speech_sample=str(session.get("voice_transcript") or ""),
            has_portrait=bool(aligned_portrait_b64),
            has_voice_clip=bool(session.get("voice_ref_sha256")),
            use_voice_clip=bool(session.get("use_voice_clip")),
            voice_clone_available=voice_clone_avail,
            voice_design_available=voice_design_avail,
            available_speakers=prompt_speakers,
            prosody_axes=prosody_axes,
            qa_history=qa_history,
            skipped_early=bool(req.skipped_early),
        )
        chunks: list[str] = []
        try:
            async for ev in llm.stream_turn(
                system_prompt=syn_system,
                messages=[{"role": "user", "content": syn_prompt}],
                image_b64=aligned_portrait_b64,
                model=active_mid or config.heylook.model or None,
                request_id=f"th-guided-syn-{uuid.uuid4().hex[:8]}",
                **syn_kwargs,
            ):
                if ev.kind == "text" and ev.text:
                    chunks.append(ev.text)
        except HeylookHTTPStatusError as exc:
            status = 503 if exc.status_code == 503 else 502
            raise HTTPException(status_code=status, detail=f"heylook guided synthesis error: {exc}") from exc
        except (httpx.HTTPError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=f"heylook guided synthesis failed: {exc}") from exc
        raw_text = "".join(chunks).strip()

        mirror_fallback = ""
        if (
            resolved_portrait_sha
            and raw_portrait_bytes is not None
            and "<appearance_summary>" not in raw_text.lower()
            and _supports_vision_model(active_mid)
        ):
            try:
                mirror_fallback, _cached, _m_used = await _get_or_compute_mirror_description(
                    raw_portrait_bytes,
                    resolved_portrait_sha,
                    character_name=str(session.get("name_hint") or ""),
                )
            except Exception as exc:
                logger.debug("Guided synthesize mirror fallback skipped: %s", exc)

        draft = parse_guided_synthesis(
            raw_text,
            idea=str(session.get("seed_idea") or ""),
            name_hint=str(session.get("name_hint") or ""),
            qa_history=qa_history,
            available_speakers=prompt_speakers,
            voice_clone_available=voice_clone_avail,
            voice_design_available=voice_design_avail,
            has_portrait=bool(resolved_portrait_sha),
            has_voice_clip=bool(session.get("voice_ref_sha256")),
            use_voice_clip=bool(session.get("use_voice_clip")),
            mirror_fallback_summary=mirror_fallback,
            prosody_axes=prosody_axes,
            prosody_bounds=(p_lo, p_hi, p_cap),
        )
        repo.update_guided_session(
            session["id"],
            draft=draft,
            status="synthesized",
            model_id=active_mid or ("mock-mlx-qwen3-vl-8b" if config.heylook.backend == "mock" else None),
        )
        p_sha = session.get("portrait_sha256")
        v_sha = session.get("voice_ref_sha256")
        return {
            "session_id": session["id"],
            "draft": draft,
            "media": {
                "portrait_sha256": p_sha,
                "portrait_url": f"/api/blobs/{p_sha}" if p_sha else None,
                "full_frame_sha256": session.get("full_frame_sha256"),
                "portrait_crop": session.get("portrait_crop") or {},
                "voice_ref_sha256": v_sha,
                "voice_url": f"/api/blobs/{v_sha}" if v_sha else None,
                "voice_transcript": session.get("voice_transcript") or "",
                "use_voice_clip": bool(session.get("use_voice_clip")),
            },
            "used_portrait": bool(aligned_portrait_b64),
            "used_transcript": bool(session.get("voice_transcript")),
            "skipped_early": bool(req.skipped_early),
            "model": active_mid or config.heylook.backend,
        }
