"""FastAPI + WebSocket orchestrator server (`talking-head`).

Run locally in zero-GPU demo mode (orchestrator + in-process mock renderer + X-Ray UI):
    uv run talking-head --mock

Run connected to your Mac heylookitsanllm + RTX 4090 renderer:
    uv run talking-head --config talking-head.toml
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from talking_head.audio_dsp import AudioDSPConfig, VALID_VOICE_FX, apply_audio_dsp
from talking_head.audio_utils import pcm16_to_wav_bytes, resample_pcm16_bytes
from talking_head.auth import AuthError, RequestAuthResolver
from talking_head.background import ThrottledWarning, spawn
from talking_head.clients.heylook import (
    UNSET,
    VOICE_NAME_RE,
    HeylookHTTPStatusError,
    HeylookMessagesClient,
    build_heylook_headers,
    create_llm_client,
)
from talking_head.clients.renderer_client import (
    InProcessRendererClient,
    RendererClient,
    WebSocketRendererClient,
)
from talking_head.clients.stt import create_stt_client
from talking_head.clients.tts import HTTPTTSClient, create_tts_client, sanitize_prosody_weights
from talking_head.config import AppConfig, StorageConfig, load_config
from talking_head.db import BlobStore, ConflictError, Database, NotFoundError, Repository
from talking_head.db.cleanup import cleanup_stored_media
from talking_head.version import code_version
from talking_head.db.bundles import (
    BundleError,
    MAX_IMPORT_ZIP_BYTES,
    safe_extract_zip,
    zip_directory_bytes,
)
from talking_head.ingest import (
    FRAMING_MODES,
    MAX_UPLOAD_BYTES,
    extract_audio_pcm16,
    extract_portrait_candidates,
    parse_cocreator_tags,
    pick_clean_voice_clip,
    pick_clean_voice_clip_semantic,
    rerank_portrait_candidates,
)
from talking_head.logging_setup import configure_logging, normalize_log_level, uvicorn_log_level
from talking_head.orchestrator.app_presets import (
    AppPresetRegistry,
    is_app_system_preset_name,
    translate_preset_params_for_stream_turn,
)
from talking_head.orchestrator.decisions_vision import (
    DecisionsVisionObserver,
    FailoverVisionEmbedder,
    HeylookAneEmbeddingAdapter,
    LocalCudaEmbeddingGemma2,
    VisionEmbedder,
    load_probe_catalog,
)
from talking_head.orchestrator.dreamer import DreamBusyError, MemoryDreamer
from talking_head.orchestrator.guided_creator import (
    build_guided_question_messages,
    parse_axis_weights,
    parse_guided_question,
    parse_guided_synthesis,
)
from talking_head.orchestrator.turn_manager import VOICE_ONLY_PERSONA_FIELDS, TurnManager
from talking_head.orchestrator.vision_observer import VISION_MODES
from talking_head.orchestrator.vad import (
    SileroVADOnnx,
    TurnEndpointDetector,
    calibrate_noise_floor,
    load_shared_vad_sessions,
)
from talking_head.prompts import (
    AVATAR_MIRROR_SYSTEM,
    CHARACTER_DRAFT_MIN_TOKENS,
    CHARACTER_EDIT_MIN_TOKENS,
    CHARACTER_GUIDED_QUESTION_MIN_TOKENS,
    CHARACTER_GUIDED_SYNTHESIZE_MIN_TOKENS,
    KNOWN_TTS_SPEAKER_HINTS,
    MAX_MEMORY_FACTS,
    build_avatar_mirror_prompt,
    build_banter_cue,
    build_character_draft_prompt,
    build_character_edit_prompt,
    build_guided_seed_message,
    build_guided_synthesize_prompt,
    build_sfx_cue,
)
from talking_head.orchestrator.call_settings import (
    LIVE_OVERRIDE_FIELDS,
    CallModes,
    CallOverrides,
    ResolvedSettings,
    resolve_call_settings,
    settings_keys,
)
from talking_head.protocol import DEFAULT_PERSONAS, Persona
from talking_head.vision_geometry import VisionGeometry, prepare_aligned_jpeg_b64
from talking_head.renderer.base import create_renderer_backend
from talking_head.transport.webrtc import MediaSyncBridge, WebRTCManager
from talking_head.tuner import (
    RuntimeProfile,
    apply_runtime_profile,
    apply_tuned_sections_live,
    discard_tuned_overlay,
    format_report_lines,
    overlay_stale_reasons,
    render_tuned_toml,
    resolve_runtime_profile,
    run_empirical_tune,
)

logger = logging.getLogger(__name__)

_AUDIO_ENV_PRESETS: dict[str, dict[str, Any]] = {
    "headphones": {
        "barge_in_rms_multiplier": 1.0,
        "barge_in_min_speech_ms": 100,
        "barge_in_grace_ms": 50,
        "silero_barge_in_threshold": 0.55,
        "silence_ms": 600,
        "barge_in_adaptive": True,
    },
    "speakers": {
        "barge_in_rms_multiplier": 2.4,
        "barge_in_min_speech_ms": 280,
        "barge_in_grace_ms": 750,
        "silero_barge_in_threshold": 0.85,
        "silence_ms": 650,
        "barge_in_adaptive": True,
    },
    "noisy": {
        "barge_in_rms_multiplier": 3.2,
        "barge_in_min_speech_ms": 380,
        "barge_in_grace_ms": 900,
        "silero_barge_in_threshold": 0.90,
        "silence_ms": 950,
        "barge_in_adaptive": True,
    },
    "ptt": {
        "barge_in_rms_multiplier": 99.0,
        "barge_in_min_speech_ms": 1000,
        "barge_in_grace_ms": 750,
        "silero_barge_in_threshold": 0.99,
        "silence_ms": 650,
        "barge_in_adaptive": False,
    },
}


class ProfileCreateRequest(BaseModel):
    display_name: str
    role: str = "member"


class CharacterCreateRequest(BaseModel):
    name: str
    system_prompt: str
    tagline: str = ""
    badge: str = "CUSTOM · LIVE"
    greeting: str = ""
    slug: str | None = None
    tags: list[str] = Field(default_factory=list)
    memory_enabled: bool = True
    voice_mode: str = "custom_voice"
    voice_id: str = "default"
    tts_instruct: str = ""
    voice_design_description: str = ""
    portrait_b64: str | None = None
    primary_portrait_sha256: str | None = None
    full_frame_sha256: str | None = None
    portrait_crop: dict[str, Any] | None = None
    voice_ref_sha256: str | None = None
    voice_ref_text: str = ""
    speech_speed: float = 1.0
    speech_pitch_semitones: float = 0.0
    voice_fx_preset: str = "none"
    tts_prosody: dict[str, float] | None = None
    llm_temperature: float | None = None
    dynamic_emotion_instruct: bool | None = None
    starter_hooks: list[str] = Field(default_factory=list)
    raw_idea_text: str = ""
    input_kind: str = "manual"
    input_extras: dict[str, Any] | None = None
    guided_session_id: str | None = None
    change_note: str = "Created in Workshop"
    dumb_mode: bool = False
    appearance_summary: str = ""
    show_own_portrait: bool = True
    heylook_preset_id: str | None = None
    heylook_preset_name: str | None = None


class CharacterPresetLinkRequest(BaseModel):
    row_version: int
    preset_id: str | None = None
    pull: bool = True


class CharacterPresetCreateRequest(BaseModel):
    row_version: int
    name: str = ""
    system_prompt: str | None = None


class CharacterPresetSyncRequest(BaseModel):
    direction: str = "auto"
    row_version: int | None = None


class CharacterPatchRequest(BaseModel):
    row_version: int
    name: str | None = None
    tagline: str | None = None
    badge: str | None = None
    greeting: str | None = None
    system_prompt: str | None = None
    voice_mode: str | None = None
    voice_id: str | None = None
    tts_instruct: str | None = None
    voice_design_description: str | None = None
    portrait_b64: str | None = None
    primary_portrait_sha256: str | None = None
    full_frame_sha256: str | None = None
    portrait_crop: dict[str, Any] | None = None
    voice_ref_sha256: str | None = None
    voice_ref_text: str | None = None
    speech_speed: float | None = None
    speech_pitch_semitones: float | None = None
    voice_fx_preset: str | None = None
    tts_prosody: dict[str, float] | None = None
    llm_temperature: float | None = None
    dynamic_emotion_instruct: bool | None = None
    tags: list[str] | None = None
    starter_hooks: list[str] | None = None
    memory_enabled: bool | None = None
    dumb_mode: bool | None = None
    appearance_summary: str | None = None
    show_own_portrait: bool | None = None
    change_note: str = "Updated in Workshop"


class CharacterVoiceRequest(BaseModel):
    row_version: int
    voice_name: str = ""
    voice_ref_sha256: str | None = None
    wav_b64: str | None = None
    ref_text: str = ""
    register_on_heylook: bool = True


class VoiceDesignRequest(BaseModel):
    instruct: str
    sample_text: str = ""
    lock_to_base: bool = False
    row_version: int = 1
    voice_name: str = ""
    # Id of a preview this server just generated (X-Voice-Sample-Id header). When it is
    # still held, locking registers that exact audio instead of synthesizing a new take.
    sample_id: str = ""
    # When True (Studio UI previews), short greetings are extended into an ~8-10 s lively
    # conversational sample so Base voice cloning inherits rich prosody instead of stiff pacing.
    expand_short_sample: bool = False


class WorkshopDraftRequest(BaseModel):
    idea: str
    transcript: str = ""
    current_name: str = ""
    mode: Literal["draft", "edit"] = "draft"
    current_character: dict[str, Any] | None = None
    portrait_b64: str | None = None
    portrait_sha256: str | None = None


class GuidedStartRequest(BaseModel):
    idea: str = ""
    name_hint: str = ""
    portrait_b64: str | None = None
    portrait_sha256: str | None = None
    full_frame_sha256: str | None = None
    portrait_crop: dict[str, Any] | None = None
    voice_ref_sha256: str | None = None
    voice_transcript: str = ""
    use_voice_clip: bool = False
    target_character_id: str | None = None
    max_questions: int = 4


class GuidedAnswerRequest(BaseModel):
    answer: str
    option_index: int | None = None


class GuidedSynthesizeRequest(BaseModel):
    session_id: str | None = None
    skipped_early: bool = False
    idea: str = ""
    name_hint: str = ""
    portrait_b64: str | None = None
    portrait_sha256: str | None = None
    full_frame_sha256: str | None = None
    portrait_crop: dict[str, Any] | None = None
    voice_ref_sha256: str | None = None
    voice_transcript: str = ""
    use_voice_clip: bool = False
    target_character_id: str | None = None


class CharacterMirrorRequest(BaseModel):
    portrait_b64: str | None = None
    portrait_sha256: str | None = None
    character_name: str = ""
    force: bool = False
    save: bool = False
    row_version: int | None = None


class AuditionRequest(BaseModel):
    text: str = ""
    voice_mode: str | None = None
    voice_id: str | None = None
    tts_instruct: str | None = None
    tts_prosody: dict[str, float] | None = None
    speech_speed: float | None = None
    speech_pitch_semitones: float | None = None
    voice_fx_preset: str | None = None


class ActivateVersionRequest(BaseModel):
    row_version: int


class MemoryCreateRequest(BaseModel):
    fact_text: str
    profile_id: str = "family"
    category: str = "fact"
    pinned: bool = False


class MemoryPatchRequest(BaseModel):
    row_version: int
    fact_text: str | None = None
    pinned: bool | None = None
    active: bool | None = None


class DreamRequest(BaseModel):
    profile_id: str = "family"


class WebRTCOfferRequest(BaseModel):
    session_id: str
    sdp: str
    type: str = "offer"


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


class TuneRequest(BaseModel):
    model: str | None = None
    # None probes vision whenever the model supports it; False skips the webcam-frame turns.
    probe_vision: bool | None = None
    probe_tts: bool = True
    dry_run: bool = False


def _parse_opt_float(
    val: Any, *, lo: float | None = None, hi: float | None = None
) -> float | None:
    if val is None or val == "":
        return None
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric value: {val!r}")
    if lo is not None:
        num = max(lo, num)
    if hi is not None:
        num = min(hi, num)
    return round(num, 4)


def _parse_opt_int(val: Any, *, lo: int | None = None, hi: int | None = None) -> int | None:
    if val is None or val == "":
        return None
    num_f = float(val)
    if not math.isfinite(num_f):
        raise ValueError(f"Non-finite integer value: {val!r}")
    num = int(round(num_f))
    if lo is not None:
        num = max(lo, num)
    if hi is not None:
        num = min(hi, num)
    return num


def _find_web_dir() -> Path:
    here = Path(__file__).resolve()
    for candidate in (
        here.parents[3] / "web",  # editable checkout: repo/web
        Path.cwd() / "web",
    ):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Could not locate web/ directory")


MAX_PORTRAIT_BYTES = 12 * 1024 * 1024
MAX_WAV_B64_BYTES = 25 * 1024 * 1024


def _decode_data_url(raw_b64: str, *, max_bytes: int = MAX_PORTRAIT_BYTES) -> tuple[bytes, str]:
    payload = raw_b64.strip()
    if "," in payload and payload.startswith("data:"):
        _, payload = payload.split(",", 1)
    compact = "".join(payload.split())
    if not compact:
        raise ValueError("Empty image payload")
    max_b64_chars = ((max_bytes + 2) // 3) * 4 + 16
    if len(compact) > max_b64_chars:
        raise ValueError(f"Image payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    if not raw:
        raise ValueError("Empty decoded image payload")
    if len(raw) > max_bytes:
        raise ValueError(f"Image payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    if raw.startswith(b"\xff\xd8\xff"):
        return raw, "image/jpeg"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return raw, "image/png"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return raw, "image/webp"
    raise ValueError("Unsupported image format (expected JPEG, PNG, or WebP)")


def _decode_wav_b64(raw_b64: str, *, max_bytes: int = MAX_WAV_B64_BYTES) -> bytes:
    payload = raw_b64.strip()
    if "," in payload and payload.startswith("data:"):
        _, payload = payload.split(",", 1)
    compact = "".join(payload.split())
    if not compact:
        raise ValueError("Empty audio payload")
    max_b64_chars = ((max_bytes + 2) // 3) * 4 + 16
    if len(compact) > max_b64_chars:
        raise ValueError(f"Audio payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 WAV payload: {exc}") from exc
    if len(raw) > max_bytes:
        raise ValueError(f"Audio payload exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)")
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Unsupported audio format (expected RIFF WAVE)")
    return raw


def _ext_for_mime(mime: str) -> str:
    if "png" in mime:
        return "png"
    if "webp" in mime:
        return "webp"
    return "jpg"


def create_orchestrator_app(
    config: AppConfig,
    *,
    in_process_renderer: bool = False,
    data_dir: str | Path | None = None,
    vision_embedder: VisionEmbedder | None = None,
) -> FastAPI:
    web_dir = _find_web_dir()
    temp_data_dir: Path | None = None
    if data_dir is not None:
        resolved_data_dir = Path(data_dir)
    elif config.heylook.backend == "mock" and not config.is_explicit("storage", "data_dir"):
        temp_data_dir = Path(tempfile.mkdtemp(prefix="talking_head_mock_"))
        resolved_data_dir = temp_data_dir
    else:
        # TALKING_HEAD_DATA_DIR relocates the *default* data directory only: an explicit
        # [storage] data_dir key or a non-default value set in code still wins. The test
        # suite sets it so no test can open the real ./data database.
        env_data_dir = os.environ.get("TALKING_HEAD_DATA_DIR", "").strip()
        default_data_dir = StorageConfig.model_fields["data_dir"].default
        if (
            env_data_dir
            and config.storage.data_dir == default_data_dir
            and not config.is_explicit("storage", "data_dir")
        ):
            resolved_data_dir = Path(env_data_dir)
        else:
            resolved_data_dir = Path(config.storage.data_dir)

    # Say which database this process owns. Mock mode normally gets a throwaway one, but an
    # explicit [storage] data_dir wins, and then a "mock" run reads and writes real characters.
    if config.heylook.backend == "mock" and temp_data_dir is None and data_dir is None:
        logger.warning(
            "Mock mode is using the configured data directory %s (set by [storage] data_dir). "
            "Remove that key to get a throwaway one.",
            resolved_data_dir,
        )
    else:
        logger.info(
            "Data directory: %s%s", resolved_data_dir, " (throwaway)" if temp_data_dir else ""
        )

    db = Database(resolved_data_dir / "talking_head.db")
    blobs = BlobStore(resolved_data_dir, db)
    repo = Repository(db, blobs)
    auth_resolver = RequestAuthResolver(config.auth, repo)
    auth_resolver.validate_startup()

    llm = create_llm_client(config.heylook)

    def _shared_http_client(
        base_url: str, api_key: str, api_key_file: str, backend: str
    ) -> httpx.AsyncClient | None:
        if not isinstance(llm, HeylookMessagesClient):
            return None
        headers = build_heylook_headers(
            api_key,
            explicit_key_file=api_key_file,
            backend=backend,
            fallback_api_key=config.heylook.api_key,
            fallback_api_key_file=config.heylook.api_key_file,
        )
        return llm.shared_client_for(base_url, headers)

    clients: dict[str, Any] = {
        "stt": create_stt_client(
            config.stt,
            fallback_api_key=config.heylook.api_key,
            fallback_api_key_file=config.heylook.api_key_file,
            http_client=_shared_http_client(
                config.stt.base_url,
                config.stt.api_key,
                config.stt.api_key_file,
                config.stt.backend,
            ),
        ),
        "tts": create_tts_client(
            config.tts,
            fallback_api_key=config.heylook.api_key,
            fallback_api_key_file=config.heylook.api_key_file,
            http_client=_shared_http_client(
                config.tts.base_url,
                config.tts.api_key,
                config.tts.api_key_file,
                config.tts.backend,
            ),
        ),
    }
    webrtc = WebRTCManager()
    active_sessions: dict[str, dict[str, Any]] = {}
    runtime_state: dict[str, Any] = {
        "profile": None,
        "auto_applied": {},
        # Why the tuned overlay was ignored at startup (empty when it is in force).
        "tuned_overlay_ignored": [],
        "profile_error": None,
        "loading_model": None,
        "preload_task": None,
        "shutting_down": False,
    }
    dream_tasks: set[asyncio.Task[Any]] = set()
    shared_vad: dict[str, Any] = {"silero_session": None, "smart_turn": None}
    # Read once at startup: a bad catalog file stops the server here, not mid-call.
    probe_catalog = load_probe_catalog(config.vision.probe_catalog or None)
    # Pin the code version now: worked out on first use, a commit made after startup would be
    # reported as the running code.
    code_version()
    shared_vision_embedder: VisionEmbedder | None = vision_embedder
    if shared_vision_embedder is None:
        if config.vision.classifier_backend == "local_cuda":
            local_emb = LocalCudaEmbeddingGemma2(
                config.vision.embedding_model_path,
                device=config.vision.embedding_device,
                prompt_name=config.vision.embedding_prompt_name,
                dimensions=config.vision.embedding_dimensions,
                min_free_vram_mb=config.vision.classifier_min_free_vram_mb,
                enable_audio_tower=config.vision.embedding_enable_audio_tower,
            )
            if isinstance(llm, HeylookMessagesClient):
                ane_emb = HeylookAneEmbeddingAdapter(
                    llm,
                    prompt_name=config.vision.embedding_prompt_name,
                    dimensions=config.vision.embedding_dimensions,
                    preferred_vision_tokens=config.vision.embedding_vision_tokens,
                )
                shared_vision_embedder = FailoverVisionEmbedder(local_emb, ane_emb)
            else:
                shared_vision_embedder = local_emb
        elif config.vision.classifier_backend == "heylook_ane" and isinstance(
            llm, HeylookMessagesClient
        ):
            shared_vision_embedder = HeylookAneEmbeddingAdapter(
                llm,
                prompt_name=config.vision.embedding_prompt_name,
                dimensions=config.vision.embedding_dimensions,
                preferred_vision_tokens=config.vision.embedding_vision_tokens,
            )
    app_presets = AppPresetRegistry(repo=repo)

    def _want_system_presets_sync() -> bool:
        return (
            config.orchestrator.sync_system_presets
            if config.orchestrator.sync_system_presets is not None
            else config.orchestrator.auto_tune_runtime
        )

    async def _ensure_system_presets_synced() -> None:
        if (
            config.heylook.backend != "mock"
            and _want_system_presets_sync()
            and isinstance(llm, HeylookMessagesClient)
        ):
            await app_presets.ensure_synced(llm, seed_missing=True, timeout_seconds=3.0)

    dreamer = MemoryDreamer(
        repo=repo,
        llm=llm,
        model_getter=lambda: config.heylook.model or None,
        is_busy_fn=lambda: any(s["manager"].is_busy for s in active_sessions.values()),
        prompt_getter=lambda: app_presets.get_prompt_and_params("memory_dream"),
        before_dream_sync=_ensure_system_presets_synced,
        default_thinking_budget=int(config.heylook.thinking_budget_tokens or 0),
        embedder=shared_vision_embedder,
        semantic_dedup_enabled=config.orchestrator.memory_dedup_enabled,
        dedup_supersede_enabled=config.orchestrator.memory_dedup_supersede_enabled,
        dedup_skip_threshold=config.orchestrator.memory_dedup_skip_threshold,
        dedup_supersede_threshold=config.orchestrator.memory_dedup_supersede_threshold,
    )

    broadcast_failed = ThrottledWarning(logger, "Broadcast to a live session failed")

    async def _broadcast(event: dict[str, Any]) -> None:
        for sess in list(active_sessions.values()):
            emit_fn = sess.get("emit")
            if emit_fn is not None:
                try:
                    await emit_fn(event)
                except Exception as exc:
                    broadcast_failed(exc)

    async def _sync_live_sessions_for_character(character_id: str) -> int:
        """Refresh active call sessions currently talking to `character_id` after a Studio edit."""
        refreshed = 0
        for sid, sess in list(active_sessions.items()):
            refresh_fn = sess.get("apply_character_refresh")
            if refresh_fn is None:
                continue
            try:
                if await refresh_fn(character_id):
                    refreshed += 1
            except Exception as exc:
                logger.warning("Live session refresh failed session=%s char=%s: %s", sid, character_id, exc)
        return refreshed

    def _normalize_prompt_for_sync(text: str | None) -> str:
        return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    def _prompt_sha256(text: str | None) -> str:
        return hashlib.sha256(_normalize_prompt_for_sync(text).encode("utf-8")).hexdigest()

    def _public_preset_sync(info: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in info.items()
            if k not in ("remote_prompt", "local_prompt", "local_hash", "remote_hash", "name_changed")
        }

    async def _inspect_linked_preset_for_character(
        character_id: str,
        *,
        timeout_seconds: float = 3.0,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Read-only 3-way inspection of local vs linked heylook preset state (never writes DB)."""
        char = repo.get_character(character_id)
        if char is None:
            return None, {"status": "not_found", "synced": False, "changed": False}
        pid = str(char.get("heylook_preset_id") or "").strip()
        pname = str(char.get("heylook_preset_name") or "").strip()
        synced_sha = str(char.get("heylook_preset_synced_sha256") or "").strip()
        if not pid and not pname:
            return char, {"status": "unlinked", "synced": False, "changed": False}
        if not isinstance(llm, HeylookMessagesClient):
            return char, {
                "status": "unavailable",
                "synced": False,
                "changed": False,
                "preset_id": pid or None,
                "preset_name": pname or None,
                "warning": "heylook presets are not available in this backend mode.",
            }
        try:
            plist = await llm.list_presets(timeout_seconds=timeout_seconds)
        except Exception as exc:
            logger.warning("Failed to inspect heylook presets for %s: %s", char["id"], exc)
            return char, {
                "status": "offline",
                "synced": False,
                "changed": False,
                "preset_id": pid or None,
                "preset_name": pname or None,
                "warning": f"Could not reach heylook presets; using cached prompt ({exc})",
            }

        preset = next((p for p in plist if pid and str(p.get("id") or "") == pid), None)
        if preset is None:
            cand = next((p for p in plist if pname and str(p.get("name") or "") == pname), None)
            suggested = (
                {"id": str(cand.get("id") or ""), "name": str(cand.get("name") or "")}
                if cand is not None
                else None
            )
            return char, {
                "status": "missing",
                "synced": False,
                "changed": False,
                "preset_id": pid or None,
                "preset_name": pname or None,
                "suggested_preset": suggested,
                "warning": (
                    "Linked heylook preset was not found on heylook. "
                    + (
                        f'A preset named "{suggested["name"]}" exists if you want to relink it.'
                        if suggested
                        else "You can unlink it or save as a new preset."
                    )
                ),
            }

        resolved_name = str(preset.get("name") or pid).strip()
        remote_prompt = preset.get("system_prompt")
        local_prompt = str((char.get("active_version") or {}).get("system_prompt") or "")
        local_hash = _prompt_sha256(local_prompt)
        has_remote_prompt = isinstance(remote_prompt, str) and remote_prompt.strip() != ""
        remote_hash = _prompt_sha256(remote_prompt) if has_remote_prompt else local_hash

        # Follow heylook's override-box rule: null/empty remote system_prompt makes no claim.
        warning: str | None = None
        if not has_remote_prompt or _normalize_prompt_for_sync(remote_prompt) == _normalize_prompt_for_sync(local_prompt):
            status = "in_sync"
        elif not synced_sha:
            status = "conflict"
            warning = (
                "Local instructions differ from the heylook preset and no shared sync baseline is "
                "recorded. Choose Pull or Push."
            )
        elif local_hash == synced_sha and remote_hash != synced_sha:
            status = "remote_ahead"
        elif local_hash != synced_sha and remote_hash == synced_sha:
            status = "local_ahead"
        else:
            status = "conflict"
            warning = (
                "Both local instructions and the heylook preset changed since the last sync. "
                "Choose Pull or Push."
            )

        info: dict[str, Any] = {
            "status": status,
            "synced": status == "in_sync",
            "changed": False,
            "preset_id": pid,
            "preset_name": resolved_name,
            "remote_prompt": remote_prompt,
            "local_prompt": local_prompt,
            "local_hash": local_hash,
            "remote_hash": remote_hash,
            "name_changed": resolved_name != pname,
        }
        if warning:
            info["warning"] = warning
        return char, info

    async def _apply_preset_sync(
        character_id: str,
        *,
        direction: str = "auto",
        timeout_seconds: float = 5.0,
        notify_sessions: bool = True,
        preinspected: tuple[dict[str, Any] | None, dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if preinspected is not None:
            char, info = preinspected
        else:
            char, info = await _inspect_linked_preset_for_character(
                character_id, timeout_seconds=timeout_seconds
            )
        if char is None:
            return None, _public_preset_sync(info)
        status = info["status"]
        if status in ("not_found", "unlinked", "unavailable", "offline", "missing"):
            return char, _public_preset_sync(info)

        pid = str(info["preset_id"])
        resolved_name = str(info["preset_name"])
        if status == "in_sync":
            cur_sha = str(char.get("heylook_preset_synced_sha256") or "").strip()
            if info.get("name_changed") or cur_sha != str(info["local_hash"]):
                refreshed = repo.update_character_preset_link(
                    char["id"],
                    preset_name=resolved_name,
                    synced_sha256=info["local_hash"],
                )
                if refreshed is not None:
                    char = refreshed
            return char, _public_preset_sync(info)

        eff_dir = direction
        if eff_dir == "auto":
            if status == "remote_ahead":
                eff_dir = "pull"
            elif status == "local_ahead":
                eff_dir = "push"
            else:
                # Conflict on auto: never clobber either side silently.
                return char, _public_preset_sync(info)

        if eff_dir == "pull":
            remote_prompt = info.get("remote_prompt")
            if not (isinstance(remote_prompt, str) and remote_prompt.strip() != ""):
                return char, _public_preset_sync(info)
            try:
                updated = repo.patch_character(
                    char["id"],
                    row_version=int(char["row_version"]),
                    updates={
                        "system_prompt": remote_prompt,
                        "heylook_preset_name": resolved_name,
                        "heylook_preset_synced_sha256": info["remote_hash"],
                    },
                    change_note=f"Synced prompt from heylook preset ({resolved_name})",
                )
            except ConflictError:
                fresh = repo.get_character(char["id"]) or char
                return fresh, {
                    "status": "conflict",
                    "synced": False,
                    "changed": False,
                    "preset_id": pid,
                    "preset_name": resolved_name,
                    "warning": "Character changed locally while pulling; reload and try again.",
                }
            if notify_sessions:
                await _sync_live_sessions_for_character(char["id"])
            return updated, {
                "status": "in_sync",
                "synced": True,
                "changed": True,
                "action": "pulled",
                "preset_id": pid,
                "preset_name": resolved_name,
            }

        if eff_dir == "push":
            if not isinstance(llm, HeylookMessagesClient):
                return char, _public_preset_sync(info)
            local_prompt = str(info["local_prompt"])
            try:
                await llm.update_preset(
                    pid, system_prompt=local_prompt, timeout_seconds=timeout_seconds
                )
            except HeylookHTTPStatusError as exc:
                if exc.status_code == 404:
                    return char, {
                        "status": "missing",
                        "synced": False,
                        "changed": False,
                        "preset_id": pid,
                        "preset_name": resolved_name,
                        "warning": "Linked heylook preset was not found on heylook.",
                    }
                return char, {
                    "status": "offline",
                    "synced": False,
                    "changed": False,
                    "preset_id": pid,
                    "preset_name": resolved_name,
                    "warning": f"Could not push to heylook preset: {exc}",
                }
            except Exception as exc:
                return char, {
                    "status": "offline",
                    "synced": False,
                    "changed": False,
                    "preset_id": pid,
                    "preset_name": resolved_name,
                    "warning": f"Could not push to heylook preset: {exc}",
                }
            updated = (
                repo.update_character_preset_link(
                    char["id"],
                    preset_name=resolved_name,
                    synced_sha256=info["local_hash"],
                )
                or char
            )
            return updated, {
                "status": "in_sync",
                "synced": True,
                "changed": True,
                "action": "pushed",
                "preset_id": pid,
                "preset_name": resolved_name,
            }

        return char, _public_preset_sync(info)

    def _supports_vision_model(model_id: str) -> bool:
        if config.heylook.backend == "mock":
            return True
        if not isinstance(llm, HeylookMessagesClient):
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
        if isinstance(llm, HeylookMessagesClient) and mid:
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

    def _request_profile(request: Request) -> dict[str, Any]:
        return getattr(request.state, "profile", None) or auth_resolver.resolve_profile(request)

    def _is_admin_profile(prof: dict[str, Any]) -> bool:
        if config.auth.mode != "trusted_proxy":
            return True
        return str(prof.get("role") or "member") == "admin"

    def _scoped_profile_id(request: Request, requested: str | None) -> str:
        caller = _request_profile(request)
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            return str(caller["id"])
        clean = (requested or "").strip()
        return clean or str(caller["id"])

    def _require_admin(request: Request, detail: str = "Admin role required for this action") -> None:
        if config.auth.mode != "trusted_proxy":
            return
        prof = _request_profile(request)
        if str(prof.get("role") or "member") != "admin":
            raise HTTPException(status_code=403, detail=detail)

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

    def _decode_ws_pcm(raw_b64: Any, *, max_bytes: int) -> bytes | None:
        if not raw_b64:
            return b""
        if not isinstance(raw_b64, str):
            return None
        if len(raw_b64) > ((max_bytes * 4) // 3) + 8:
            return None
        try:
            decoded = base64.b64decode(raw_b64, validate=True)
        except (binascii.Error, ValueError):
            return None
        if len(decoded) > max_bytes:
            return None
        return decoded

    def _avoid_builtin_voice_collision(
        tts_model_id: str | None, name: str, fallback_sha: str
    ) -> str:
        """Suffix clone name if it collides with a built-in speaker (CustomVoice v2.0.351 rejects 422)."""
        if not isinstance(llm, HeylookMessagesClient) or not tts_model_id:
            return name
        info = llm.get_cached_model_info(tts_model_id)
        if info is None:
            return name
        builtin_lower = {v.lower() for v in info.audio_builtin_voices}
        if name.lower() in builtin_lower:
            return f"{name}_{str(fallback_sha)[:6]}"
        return name

    def _match_tts_model_from_cache(voice_mode: str) -> str | None:
        if not isinstance(llm, HeylookMessagesClient):
            return config.tts.model or None
        infos = [info for info in llm._model_meta.values() if info.supports_tts]
        if voice_mode == "cloned_voice":
            # Prefer dual-capable models (voice_cloning + tts_instruct, e.g. CustomVoice v2.0.351+)
            # so built-in and cloned characters run on one hot TTS model with live style steering.
            dual = [i for i in infos if i.supports_voice_cloning and i.supports_tts_instruct]
            if dual:
                custom_dual = [
                    i
                    for i in dual
                    if (i.tts_model_type or "").lower() in ("custom_voice", "customvoice")
                    or "customvoice" in i.id.lower()
                ]
                return (custom_dual or dual)[0].id
            base_models = [
                i
                for i in infos
                if (i.tts_model_type or "").lower() == "base"
                or "-base" in i.id.lower()
                or "base-" in i.id.lower()
            ]
            if base_models:
                return base_models[0].id
            cloners = [i for i in infos if i.supports_voice_cloning]
            return cloners[0].id if cloners else None
        for info in infos:
            mt = (info.tts_model_type or "").lower()
            low = info.id.lower()
            if voice_mode == "voice_design" and (
                mt in ("voice_design", "voicedesign") or "voicedesign" in low
            ):
                return info.id
            if voice_mode == "custom_voice" and (
                mt in ("custom_voice", "customvoice") or "customvoice" in low
            ):
                return info.id
        return None

    async def _resolve_tts_model_for_mode(voice_mode: str) -> str | None:
        if not isinstance(llm, HeylookMessagesClient):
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
        infos = [info for info in llm._model_meta.values() if info.supports_tts]
        return config.tts.model or (infos[0].id if infos else None)

    async def _sync_persona_voice(persona: Any) -> tuple[str | None, str]:
        voice_mode = str(getattr(persona, "voice_mode", "custom_voice") or "custom_voice")
        voice_name = str(getattr(persona, "voice", "default") or "default").strip() or "default"
        target_tts = await _resolve_tts_model_for_mode(voice_mode)

        if (
            voice_mode == "custom_voice"
            and voice_name != "default"
            and isinstance(llm, HeylookMessagesClient)
            and target_tts
        ):
            tts_info = llm.get_cached_model_info(target_tts)
            builtin_list = tts_info.audio_builtin_voices if tts_info is not None else []
            if builtin_list:
                by_lower = {v.lower(): v for v in builtin_list}
                matched = by_lower.get(voice_name.lower())
                if matched:
                    voice_name = matched
                else:
                    fallback = by_lower.get((config.tts.voice or "").lower()) or builtin_list[0]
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
            and isinstance(llm, HeylookMessagesClient)
            and target_tts
        ):
            tts_info = llm.get_cached_model_info(target_tts)
            if tts_info is None:
                try:
                    await llm.list_model_info()
                    tts_info = llm.get_cached_model_info(target_tts)
                except Exception:
                    tts_info = None
            audio_eng = (tts_info.audio_engine or {}) if tts_info is not None else {}
            if tts_info is not None and isinstance(audio_eng.get("registered_voices"), list):
                known_voices = set(tts_info.audio_registered_voices)
            else:
                known_voices = set(tts_info.audio_voices) if tts_info is not None else set()
            safe_name = (
                re.sub(r"[^a-zA-Z0-9._-]+", "_", voice_name)[:60].strip("._-")
                or f"v_{str(persona.voice_ref_sha256)[:8]}"
            )
            safe_name = _avoid_builtin_voice_collision(
                target_tts, safe_name, str(persona.voice_ref_sha256)
            )
            if safe_name in known_voices:
                voice_name = safe_name
            elif voice_name not in known_voices:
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
                        repo.upsert_derived_cache(
                            f"voice:{target_tts}:{safe_name}",
                            source_blob_sha256=str(persona.voice_ref_sha256),
                            backend_id="heylook_audio",
                            backend_version=target_tts,
                            external_ref=safe_name,
                            meta={"voice_name": safe_name, "auto_synced": True},
                        )
                        voice_name = safe_name
                    except Exception as exc:
                        logger.warning("Self-healing register_voice failed for %s: %s", safe_name, exc)
        return target_tts, voice_name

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

    def _tts_instruct_policy(tts_model_id: str | None) -> tuple[bool, int]:
        if config.tts.backend == "mock":
            return True, 512
        if config.tts.backend != "heylook_audio":
            return False, 512
        if isinstance(llm, HeylookMessagesClient):
            mid = tts_model_id or config.tts.model
            info = llm.get_cached_model_info(mid)
            if info is None:
                return False, 512
            return info.supports_tts_instruct, info.tts_max_instruct_chars
        return False, 512

    def _tts_prosody_policy(tts_model_id: str | None) -> tuple[bool, list[str], float, float, int]:
        if config.tts.backend != "heylook_audio":
            return False, [], -2.0, 2.0, 16
        if isinstance(llm, HeylookMessagesClient):
            mid = tts_model_id or config.tts.model
            info = llm.get_cached_model_info(mid)
            if info is None or not info.supports_tts_prosody or not info.tts_prosody_axes:
                return False, [], -2.0, 2.0, 16
            lo, hi, cap = info.tts_prosody_bounds
            return True, list(info.tts_prosody_axes), lo, hi, cap
        return False, [], -2.0, 2.0, 16

    async def _preload_model_bg(model_id: str) -> None:
        if not isinstance(llm, HeylookMessagesClient):
            return
        runtime_state["loading_model"] = model_id
        await _broadcast({"type": "model_loading", "model": model_id})
        try:
            _, loaded_now, elapsed_ms = await llm.ensure_model_loaded(
                model_id, warm=True, warm_vision=_supports_vision_model(model_id)
            )
            profile = await resolve_runtime_profile(config, llm=llm, model_override=model_id)
            applied = apply_runtime_profile(config, profile)
            runtime_state["profile"] = profile
            runtime_state["auto_applied"].update(applied)
            geom = _active_vision_geometry(model_id)
            for sess in list(active_sessions.values()):
                mgr = sess.get("manager")
                if mgr is not None and hasattr(mgr, "set_vision_geometry"):
                    mgr.set_vision_geometry(geom)
            await _broadcast(
                {
                    "type": "model_ready",
                    "model": model_id,
                    "loaded_now": loaded_now,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "vision_max_edge": config.orchestrator.vision_max_edge,
                    "vision_patch_align_px": geom.patch_align_px,
                    "vision_min_pixels": geom.min_pixels,
                    "supports_system_media": geom.supports_system_media,
                    "supports_video": geom.supports_video,
                    "reasoning_effort": config.heylook.reasoning_effort,
                }
            )
        except Exception as exc:
            runtime_state["profile_error"] = f"preload failed ({model_id}): {exc}"
            await _broadcast({"type": "error", "message": f"Model preload failed ({model_id}): {exc}"})
        finally:
            if runtime_state["loading_model"] == model_id:
                runtime_state["loading_model"] = None

    async def _preload_audio_models_bg(model_ids: list[str]) -> None:
        """Warm-load heylook STT/TTS models into the isolated non-evicting audio worker."""
        if not isinstance(llm, HeylookMessagesClient):
            return
        for mid in model_ids:
            try:
                await llm.ensure_model_loaded(mid, warm=True)
            except Exception as exc:
                await _broadcast(
                    {"type": "error", "message": f"Audio model preload failed ({mid}): {exc}"}
                )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.migrate()
        repo.seed_defaults()
        if config.storage.cleanup_on_start:
            try:
                await asyncio.to_thread(cleanup_stored_media, db, blobs.blobs_dir)
            except Exception:
                logger.exception("Stored media cleanup failed; startup continues")
        if config.vad.backend == "silero_smart_turn":
            sil_sess, st_runner = await asyncio.to_thread(load_shared_vad_sessions, config.vad)
            shared_vad["silero_session"] = sil_sess
            shared_vad["smart_turn"] = st_runner
        audio_preload_task: asyncio.Task[None] | None = None
        if config.heylook.backend != "mock" and config.orchestrator.auto_tune_runtime:
            try:
                hl_client = llm if isinstance(llm, HeylookMessagesClient) else None
                profile = await resolve_runtime_profile(config, llm=hl_client)

                # A tuned overlay describes one server build and one set of models. Once the
                # live server says otherwise, drop what the overlay supplied and let Layer 1
                # resolve from scratch. Until the server answers, the overlay stays in force.
                reverted: list[str] = []
                stale_reasons = overlay_stale_reasons(config, profile)
                if stale_reasons:
                    reverted = discard_tuned_overlay(config)
                    runtime_state["tuned_overlay_ignored"] = stale_reasons
                    logger.warning(
                        "Ignoring stale tuned overlay %s (%s): %d value(s) back to defaults "
                        "for this run [%s]. Re-run `talking-head-tune`.",
                        config.tuned_path,
                        "; ".join(stale_reasons),
                        len(reverted),
                        ", ".join(reverted) or "none differed",
                    )
                    profile = await resolve_runtime_profile(config, llm=hl_client)

                applied = apply_runtime_profile(config, profile)
                runtime_state["profile"] = profile
                runtime_state["auto_applied"] = applied
                runtime_state["profile_error"] = None

                # If native heylook /v1/audio/* settings were auto-resolved (or a stale overlay's
                # were dropped), rebuild STT/TTS clients: they bind their endpoint at construction.
                changed_keys = [*applied, *reverted]
                if any(k.startswith("stt.") for k in changed_keys):
                    await clients["stt"].aclose()
                    clients["stt"] = create_stt_client(
                        config.stt,
                        fallback_api_key=config.heylook.api_key,
                        fallback_api_key_file=config.heylook.api_key_file,
                        http_client=_shared_http_client(
                            config.stt.base_url,
                            config.stt.api_key,
                            config.stt.api_key_file,
                            config.stt.backend,
                        ),
                    )
                if any(k.startswith("tts.") for k in changed_keys):
                    await clients["tts"].aclose()
                    clients["tts"] = create_tts_client(
                        config.tts,
                        fallback_api_key=config.heylook.api_key,
                        fallback_api_key_file=config.heylook.api_key_file,
                        http_client=_shared_http_client(
                            config.tts.base_url,
                            config.tts.api_key,
                            config.tts.api_key_file,
                            config.tts.backend,
                        ),
                    )

                if config.heylook.preload_on_start and isinstance(llm, HeylookMessagesClient):
                    if (
                        profile.selected_model
                        and profile.selected_model not in profile.resident_models
                    ):
                        runtime_state["preload_task"] = asyncio.create_task(
                            _preload_model_bg(profile.selected_model)
                        )
                    # Non-evicting audio worker warm-load (heylook v2.0.311+)
                    cold_audio: list[str] = []
                    if (
                        config.stt.backend == "heylook_audio"
                        and config.stt.model
                        and config.stt.model in profile.audio_stt_models
                        and config.stt.model not in profile.resident_models
                    ):
                        cold_audio.append(config.stt.model)
                    if (
                        config.tts.backend == "heylook_audio"
                        and config.tts.model
                        and config.tts.model in profile.audio_tts_models
                        and config.tts.model not in profile.resident_models
                        and config.tts.model not in cold_audio
                    ):
                        cold_audio.append(config.tts.model)
                    if cold_audio:
                        audio_preload_task = asyncio.create_task(_preload_audio_models_bg(cold_audio))
            except Exception as exc:
                logger.warning("Runtime profile startup error: %s", exc)
                runtime_state["profile_error"] = str(exc)

        if (
            config.heylook.backend != "mock"
            and _want_system_presets_sync()
            and isinstance(llm, HeylookMessagesClient)
        ):
            try:
                await app_presets.sync_all(llm, seed_missing=True, timeout_seconds=5.0)
            except Exception as exc:
                logger.warning("System presets startup sync error: %s", exc)

        vision_warm_task: asyncio.Task[Any] | None = None
        if (
            shared_vision_embedder is not None
            and config.vision.classifier_backend != "pixel_diff"
            and hasattr(shared_vision_embedder, "warm")
        ):
            async def _warm_vision_bg() -> None:
                try:
                    await shared_vision_embedder.warm()
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    # Not fatal: the first frame warms it instead, at that frame's cost.
                    logger.warning("Background vision embedder warm failed: %s", exc)

            vision_warm_task = spawn(_warm_vision_bg(), name="vision-embedder-warm")

        yield

        runtime_state["shutting_down"] = True
        for task in (
            runtime_state.get("preload_task"),
            audio_preload_task,
            vision_warm_task,
            *list(dream_tasks),
        ):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        await webrtc.aclose()
        if shared_vision_embedder is not None:
            try:
                await shared_vision_embedder.aclose()
            except Exception as exc:
                logger.debug("shared_vision_embedder.aclose failed: %s", exc)
        await llm.aclose()
        await clients["stt"].aclose()
        await clients["tts"].aclose()
        db.close()
        if temp_data_dir is not None and temp_data_dir.exists():
            shutil.rmtree(temp_data_dir, ignore_errors=True)

    app = FastAPI(title="talking-head", lifespan=lifespan)

    def _apply_security_headers(response: Response, path: str) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; "
            "connect-src 'self' ws: wss:; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'self'",
        )
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.middleware("http")
    async def _security_and_auth_middleware(request: Request, call_next):
        if config.auth.mode == "trusted_proxy":
            try:
                request.state.profile = auth_resolver.resolve_profile(request)
            except AuthError as exc:
                return _apply_security_headers(
                    JSONResponse({"detail": str(exc)}, status_code=401),
                    request.url.path,
                )
        response = await call_next(request)
        return _apply_security_headers(response, request.url.path)

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        prof: RuntimeProfile | None = runtime_state.get("profile")
        return {
            "status": "ok",
            "code_version": code_version(),
            "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
            "webrtc_video_encoder": webrtc.video_encoder_name,
            "backends": {
                "llm": {
                    "backend": config.heylook.backend,
                    "base_url": config.heylook.base_url,
                    "model": config.heylook.model or (prof.selected_model if prof else "(auto)"),
                    "reasoning_effort": config.heylook.reasoning_effort,
                },
                "stt": {"backend": config.stt.backend, "base_url": config.stt.base_url, "model": config.stt.model},
                "tts": {
                    "backend": config.tts.backend,
                    "base_url": config.tts.base_url,
                    "model": config.tts.model,
                    "voice": config.tts.voice,
                },
                "vad": {"backend": config.vad.backend, "silence_ms": config.vad.silence_ms},
                "renderer": {
                    "mode": "in_process" if in_process_renderer else "remote_ws",
                    "backend": config.renderer.backend,
                    "ws_url": config.renderer.ws_url,
                },
            },
            "thinking_enabled": config.heylook.thinking_enabled,
            "vision_max_edge": config.orchestrator.vision_max_edge,
            "vision": {
                "classifier_backend": (
                    shared_vision_embedder.backend_name
                    if shared_vision_embedder is not None
                    else "pixel_diff"
                ),
                "avatar_awareness_mode": config.vision.avatar_awareness_mode,
                "geometry": _active_vision_geometry().to_dict(),
            },
            "loading_model": runtime_state.get("loading_model"),
            "drift_reasons": prof.drift_reasons if prof is not None else [],
            "profile_error": runtime_state.get("profile_error"),
            "system_presets": app_presets.status_list(),
        }

    @app.get("/api/models")
    async def models() -> dict[str, Any]:
        resident: list[str] = []
        if hasattr(llm, "get_resident_models"):
            try:
                resident = await llm.get_resident_models()
            except Exception:
                resident = []
        chat_rows: list[dict[str, Any]] = []
        tts_rows: list[dict[str, Any]] = []
        stt_rows: list[dict[str, Any]] = []
        embedding_rows: list[dict[str, Any]] = []
        if hasattr(llm, "list_model_info"):
            infos = await llm.list_model_info()
            for m in infos:
                if m.supports_chat:
                    chat_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "capabilities": sorted(m.capabilities),
                            "supports_vision": m.supports_vision,
                            "supports_system_media": m.supports_system_media,
                            "supports_video": m.supports_video,
                            "vision_patch_align_px": m.vision_patch_align_px,
                            "vision_min_pixels": m.vision_min_pixels,
                            "vision_native_grid_px": m.vision_native_grid_px,
                            "vision_temporal_patch_size": m.vision_temporal_patch_size,
                            "supports_thinking": m.supports_thinking,
                            "supports_thinking_budget": m.supports_thinking_budget,
                            "supports_reasoning_effort": m.supports_reasoning_effort,
                            "supports_layer_contrast": m.supports_layer_contrast,
                            "thinking_depth_values": m.thinking_depth_values,
                            "thinking_depth_default": m.thinking_depth_default,
                            "thinking_depth_off": m.thinking_depth_off,
                            "off_rejects_depth": m.thinking_depth_off_rejects_depth,
                            "sampler_defaults": m.sampler_defaults,
                            "decoding_mode": m.decoding_mode,
                            "speculative_drafter": m.speculative_drafter,
                            "resident": m.id in resident,
                        }
                    )
                if m.supports_tts:
                    p_lo, p_hi, p_max = m.tts_prosody_bounds
                    tts_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "voices": m.audio_voices,
                            "builtin_voices": m.audio_builtin_voices,
                            "registered_voices": m.audio_registered_voices,
                            "sample_rate": m.audio_sample_rate,
                            "tts_model_type": m.tts_model_type,
                            "supports_streaming": m.supports_tts_streaming,
                            "supports_voice_cloning": m.supports_voice_cloning,
                            "supports_ref_audio": bool(
                                (m.audio_engine or {}).get("supports_ref_audio")
                            ),
                            "supports_instruct": m.supports_tts_instruct,
                            "max_instruct_chars": m.tts_max_instruct_chars,
                            "supports_prosody": m.supports_tts_prosody,
                            "prosody_axes": m.tts_prosody_axes,
                            "prosody_weight_min": p_lo,
                            "prosody_weight_max": p_hi,
                            "max_prosody_axes": p_max,
                            "resident": m.id in resident,
                        }
                    )
                if m.supports_stt:
                    stt_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "sample_rate": m.audio_sample_rate,
                            "resident": m.id in resident,
                        }
                    )
                if m.supports_embedding:
                    embedding_rows.append(
                        {
                            "id": m.id,
                            "provider": m.provider,
                            "runtime": m.engine_runtime,
                            "compute": m.embedding_compute,
                            "is_ane_embedding": m.is_ane_embedding,
                            "modalities": sorted(m.embedding_modalities),
                            "prompts": sorted(m.embedding_prompts),
                            "resident": m.id in resident,
                        }
                    )
        else:
            chat_rows = [{"id": mid, "resident": mid in resident} for mid in await llm.list_models()]
        return {
            "active_model": config.heylook.model,
            "active_tts_model": config.tts.model,
            "active_tts_voice": config.tts.voice,
            "active_stt_model": config.stt.model,
            "resident": resident,
            "models": chat_rows,
            "tts_models": tts_rows,
            "stt_models": stt_rows,
            "embedding_models": embedding_rows,
        }

    @app.get("/api/profile")
    async def get_profile(refresh: bool = False) -> dict[str, Any]:
        prof: RuntimeProfile | None = runtime_state.get("profile")
        if prof is None or refresh:
            hl_client = llm if isinstance(llm, HeylookMessagesClient) else None
            prof = await resolve_runtime_profile(config, llm=hl_client)
            runtime_state["profile"] = prof
            runtime_state["profile_error"] = None
        return {
            "profile": prof.to_dict(),
            "auto_applied": runtime_state.get("auto_applied", {}),
            "tuned_path": str(config.tuned_path) if config.tuned_path else None,
            "tune_meta": config.tune_meta,
            "tuned_fields": {sec: sorted(keys) for sec, keys in config.tuned_fields().items()},
            "tuned_overlay_ignored": runtime_state.get("tuned_overlay_ignored", []),
        }

    @app.post("/api/tune")
    async def trigger_tune(request: Request, req: TuneRequest) -> dict[str, Any]:
        _require_admin(request, "Only admins may re-tune live server models")
        # Probes run on the same single generation slot as live turns: they would stall the
        # caller's reply, and the contention would be measured as if it were the server's speed.
        if any(s["manager"].is_busy for s in active_sessions.values()):
            raise HTTPException(
                status_code=409,
                detail="A live turn is in progress; re-tune when the call is idle",
            )
        report = await run_empirical_tune(
            config,
            model_override=req.model,
            probe_vision=req.probe_vision,
            probe_tts=req.probe_tts,
            dry_run=req.dry_run,
        )
        runtime_state["profile"] = report.profile
        runtime_state["profile_error"] = None
        payload = report.to_dict()
        payload["report_lines"] = format_report_lines(report)
        payload["rendered_toml"] = render_tuned_toml(report)

        # `written_path` is unset for a dry run and in mock mode, where nothing was measured.
        if report.written_path:
            # Knobs each open session copied from the config when it started.
            session_knobs: dict[str, str] = {
                "first_chunk_min_chars": "orchestrator",
                "chunk_min_chars": "orchestrator",
                "chunk_max_chars": "orchestrator",
                "reasoning_effort": "heylook",
                "thinking_max_wait_seconds": "heylook",
            }
            before = {k: getattr(getattr(config, sec), k) for k, sec in session_knobs.items()}

            # Make the running config match what a restart would load (new overlay + Layer 1).
            # `live_apply` tells the caller which changes are in force now, which reach only
            # new sessions, and which need a restart.
            payload["live_apply"] = apply_tuned_sections_live(
                config, report.tuned_sections, report.profile
            )
            runtime_state["tuned_overlay_ignored"] = []

            for sess in list(active_sessions.values()):
                mgr: TurnManager = sess["manager"]
                for knob, sec in session_knobs.items():
                    now_val = getattr(getattr(config, sec), knob)
                    # Follow the config only where the session never diverged from it, so
                    # a value the user set live in X-Ray survives a re-tune.
                    if now_val != before[knob] and getattr(mgr, knob) == before[knob]:
                        setattr(mgr, knob, now_val)
                sync_fn = sess.get("emit_config")
                if sync_fn is not None:
                    try:
                        await sync_fn()
                    except Exception:
                        pass

        return payload

    @app.post("/api/webrtc/offer")
    async def webrtc_offer(request: Request, req: WebRTCOfferRequest) -> dict[str, str]:
        sess = active_sessions.get(req.session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Unknown session_id: {req.session_id}")
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if not _is_admin_profile(caller) and sess.get("profile_id") != str(caller["id"]):
                raise HTTPException(status_code=403, detail="Cannot access another caller's WebRTC session")
        if not (config.orchestrator.prefer_webrtc and webrtc.available):
            raise HTTPException(
                status_code=503,
                detail="WebRTC unavailable on server (install with `uv sync --extra webrtc`)",
            )

        bridge: MediaSyncBridge = sess["bridge"]
        manager: TurnManager = sess["manager"]
        on_mic_pcm16 = sess["on_mic_pcm16"]
        # Seed the idle frame immediately so the first WebRTC video frame shows the avatar,
        # but keep WS frames flowing until ICE actually reaches `connected` (critical for iOS Safari).
        manager.set_media_bridge(None)
        if manager._last_idle_frame is not None:
            bridge.push_frame(manager._last_idle_frame)

        def _on_connected() -> None:
            if active_sessions.get(req.session_id) is sess:
                manager.set_media_bridge(bridge)
                sess["session_state"]["transport_mode"] = "webrtc"
                if sess["session_state"].get("db_session_created"):
                    repo.update_session(sess["session_state"]["db_session_id"], transport_mode="webrtc")

        def _on_disconnected() -> None:
            if active_sessions.get(req.session_id) is sess:
                manager.set_media_bridge(None)
                sess["session_state"]["transport_mode"] = "ws_pts"
                if sess["session_state"].get("db_session_created"):
                    repo.update_session(sess["session_state"]["db_session_id"], transport_mode="ws_pts")

        answer = await webrtc.handle_offer(
            session_id=req.session_id,
            sdp=req.sdp,
            offer_type=req.type,
            bridge=bridge,
            on_mic_pcm16=on_mic_pcm16,
            ice_servers=config.orchestrator.ice_servers,
            on_connected=_on_connected,
            on_disconnected=_on_disconnected,
        )
        return answer

    @app.delete("/api/webrtc/{session_id}")
    async def webrtc_close(session_id: str, request: Request) -> dict[str, str]:
        sess = active_sessions.get(session_id)
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if sess is not None and not _is_admin_profile(caller) and sess.get("profile_id") != str(caller["id"]):
                raise HTTPException(status_code=403, detail="Cannot close another caller's WebRTC session")
            if sess is None and not _is_admin_profile(caller):
                return {"status": "not_active", "session_id": session_id}
        if sess is not None:
            sess["manager"].set_media_bridge(None)
        await webrtc.close_session(session_id)
        return {"status": "closed", "session_id": session_id}

    @app.get("/api/personas")
    async def personas() -> list[dict[str, Any]]:
        chars = repo.list_characters()
        if not chars:
            return [p.model_dump() for p in DEFAULT_PERSONAS.values()]
        out: list[dict[str, Any]] = []
        for c in chars:
            v = c.get("active_version") or {}
            out.append(
                {
                    "id": c["slug"],
                    "character_id": c["id"],
                    "name": v.get("name", c["display_name"]),
                    "tagline": v.get("tagline", ""),
                    "system_prompt": v.get("system_prompt", ""),
                    "voice": v.get("voice_id", "default"),
                    "tts_instruct": v.get("tts_instruct", ""),
                    "badge": v.get("badge", "LIVE"),
                    "portrait_url": c.get("portrait_url"),
                    "is_builtin": c.get("is_builtin", False),
                }
            )
        return out

    @app.get("/api/me")
    async def get_me(request: Request) -> dict[str, Any]:
        profile = getattr(request.state, "profile", None) or auth_resolver.resolve_profile(request)
        return {"profile": profile, "auth_mode": config.auth.mode}

    @app.get("/api/profiles")
    async def list_profiles(request: Request) -> dict[str, Any]:
        rows = repo.list_profiles()
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if not _is_admin_profile(caller):
                caller_id = str(caller["id"])
                rows = [
                    row
                    if str(row["id"]) == caller_id
                    else {k: v for k, v in row.items() if k not in ("email", "external_sub")}
                    for row in rows
                ]
        return {"profiles": rows, "auth_mode": config.auth.mode}

    @app.post("/api/profiles")
    async def create_profile(request: Request, req: ProfileCreateRequest) -> dict[str, Any]:
        _require_admin(request, "Creating caller profiles requires admin role")
        role = req.role if req.role in ("admin", "member", "kid") else "member"
        return repo.create_profile(display_name=req.display_name, role=role)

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
        if not isinstance(llm, HeylookMessagesClient):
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
            by_lower = {s.lower(): s for s in speakers}
            if vid.lower() in by_lower:
                out["voice_id"] = by_lower[vid.lower()]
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

    @app.get("/api/voices")
    async def voice_catalog() -> dict[str, Any]:
        """Which voice sources the Workshop can offer right now, and the built-in speakers."""
        default_voice = (config.tts.voice or "default").strip() or "default"
        heylook_backed = isinstance(llm, HeylookMessagesClient)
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
            reachable = any(info.supports_tts for info in llm._model_meta.values())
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
            repo.update_guided_session(
                req.guided_session_id.strip(),
                status="completed",
                target_character_id=created["id"],
            )
        ver_id = created.get("active_version_id")
        if ver_id:
            if portrait_sha and req.portrait_crop:
                repo.upsert_character_pose(ver_id, "default", portrait_sha, crop=req.portrait_crop, sort_order=0)
            if full_frame_sha:
                repo.upsert_character_pose(ver_id, "full_frame", full_frame_sha, sort_order=1)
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
                await _sync_live_sessions_for_character(char_id)
        return summary

    @app.get("/api/heylook/presets")
    async def list_heylook_presets() -> dict[str, Any]:
        if not isinstance(llm, HeylookMessagesClient):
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

        if not isinstance(llm, HeylookMessagesClient):
            raise HTTPException(status_code=503, detail="heylook backend is not active.")
        try:
            presets = await llm.list_presets(timeout_seconds=5.0)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach heylook presets: {exc}") from exc
        preset = next((p for p in presets if str(p.get("id") or "") == pid), None)
        if preset is None:
            raise HTTPException(status_code=404, detail=f"heylook preset not found: {pid}")
        preset_name = str(preset.get("name") or pid)
        if app_presets.is_reserved_preset(preset_id=pid, name=preset_name):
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
        if not isinstance(llm, HeylookMessagesClient):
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
                "llm_temperature",
                "dynamic_emotion_instruct",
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
        if extras_patch:
            updates["extras"] = extras_patch
        existing_ver = existing.get("active_version") or {}
        engine_ov_patch: dict[str, Any] = {}
        if req.tts_prosody is not None:
            engine_ov_patch["tts_prosody"] = sanitize_prosody_weights(req.tts_prosody)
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
            updated = repo.patch_character(
                character_id,
                row_version=req.row_version,
                updates=updates,
                change_note=req.change_note,
            )
            ver_id = updated.get("active_version_id")
            if ver_id:
                p_sha = (updated.get("active_version") or {}).get("primary_portrait_sha256")
                if p_sha and req.portrait_crop:
                    repo.upsert_character_pose(ver_id, "default", p_sha, crop=req.portrait_crop, sort_order=0)
                if req.full_frame_sha256:
                    repo.upsert_character_pose(ver_id, "full_frame", req.full_frame_sha256, sort_order=1)
            out = repo.get_character(updated["id"], profile_id=str(caller["id"])) or updated
            out["voice_notice"] = voice_notice
            linked_preset_id = str(updated.get("heylook_preset_id") or "").strip()
            linked_preset_name = str(updated.get("heylook_preset_name") or "").strip()
            new_prompt = str((updated.get("active_version") or {}).get("system_prompt") or "")
            new_hash = _prompt_sha256(new_prompt)
            should_push = bool(
                (linked_preset_id or linked_preset_name)
                and req.system_prompt is not None
                and isinstance(llm, HeylookMessagesClient)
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
                )
            activated["voice_notice"] = voice_notice
            restored_prompt = str((activated.get("active_version") or {}).get("system_prompt") or "")
            prompt_changed = _normalize_prompt_for_sync(restored_prompt) != _normalize_prompt_for_sync(prev_prompt)
            if (
                activated.get("heylook_preset_id") or activated.get("heylook_preset_name")
            ) and isinstance(llm, HeylookMessagesClient):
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
                "audio_raw" if safe_ext in (".wav", ".m4a", ".mp3", ".aac", ".flac") else "portrait"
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

            def _extract_sync() -> tuple[list[dict[str, Any]], bytes]:
                cands = extract_portrait_candidates(
                    tmp_path,
                    framing=clean_framing,
                    max_candidates=8 if use_semantic_ingest else 4,
                )
                pcm_audio = extract_audio_pcm16(tmp_path, target_sr=target_sr)
                return cands, pcm_audio

            cands, pcm_audio = await asyncio.to_thread(_extract_sync)
            if use_semantic_ingest:
                if cands:
                    cands = await rerank_portrait_candidates(
                        cands, shared_vision_embedder, max_keep=4
                    )
                clip_pcm, clip_meta = await pick_clean_voice_clip_semantic(
                    pcm_audio, shared_vision_embedder, sample_rate=target_sr
                )
            else:
                clip_pcm, clip_meta = await asyncio.to_thread(
                    pick_clean_voice_clip, pcm_audio, sample_rate=target_sr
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

            if not portrait_rows and voice_info is None:
                raise HTTPException(
                    status_code=400,
                    detail="Could not extract any portrait frames or audio from uploaded file",
                )

            return {
                "job_id": job_id,
                "source_sha256": source_sha,
                "framing": clean_framing,
                "duration_ms": elapsed_ms,
                "portraits": portrait_rows,
                "voice_clip": voice_info,
            }
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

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
                wav_bytes = _decode_wav_b64(req.wav_b64)
            except ValueError as exc:
                status = 413 if "exceeds maximum" in str(exc) else 400
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            voice_sha = blobs.put_bytes(
                wav_bytes, kind="audio_isolated", mime_type="audio/wav", ext="wav"
            )
        elif voice_sha:
            wav_bytes = blobs.read_bytes(voice_sha)
        if not voice_sha or not wav_bytes:
            raise HTTPException(status_code=400, detail="Provide voice_ref_sha256 or wav_b64")

        caller = _request_profile(request)
        raw_name = req.voice_name.strip() or f"{char['slug']}_{voice_sha[:6]}"
        safe_name = _scope_voice_name(char, raw_name, voice_sha, caller)

        reg_model: str | None = None
        if req.register_on_heylook and isinstance(llm, HeylookMessagesClient):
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

        try:
            updated = repo.patch_character(
                char["id"],
                row_version=req.row_version,
                updates={
                    "voice_mode": "cloned_voice",
                    "voice_id": safe_name,
                    "voice_ref_sha256": voice_sha,
                    "voice_ref_text": req.ref_text.strip(),
                    "extras": {"voice_source": "recording"},
                },
                change_note=f"Voice cloned from a recording ({safe_name})",
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        updated["registered_model"] = reg_model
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
        if isinstance(llm, HeylookMessagesClient) and not design_model:
            raise HTTPException(
                status_code=503,
                detail="No VoiceDesign TTS model available on heylook",
            )
        if (
            isinstance(llm, HeylookMessagesClient)
            and design_model
            and llm.get_cached_model_info(design_model) is None
        ):
            try:
                await llm.list_model_info()
            except Exception:
                pass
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
        if isinstance(llm, HeylookMessagesClient):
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
            if char.get("is_builtin"):
                _require_admin(request, "Built-in characters can only be edited by admins")
            try:
                updated_char = repo.patch_character(
                    char["id"],
                    row_version=int(body.row_version if body.row_version is not None else char["row_version"]),
                    updates={"extras": {"appearance_summary": summary}},
                    change_note="Updated appearance summary via Mirror Pass",
                )
                saved = True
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

    @app.post("/api/workshop/mirror")
    async def mirror_workshop_portrait(req: CharacterMirrorRequest) -> dict[str, Any]:
        try:
            resolved = _resolve_portrait_bytes(req.portrait_b64, req.portrait_sha256)
        except ValueError as exc:
            status = 413 if "exceeds maximum" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        if resolved is None:
            raise HTTPException(status_code=400, detail="Provide portrait_b64 or portrait_sha256 to describe")
        raw_bytes, portrait_sha = resolved
        summary, was_cached, model_used = await _get_or_compute_mirror_description(
            raw_bytes,
            portrait_sha,
            character_name=req.character_name,
            force=req.force,
        )
        return {
            "appearance_summary": summary,
            "cached": was_cached,
            "portrait_sha256": portrait_sha,
            "model": model_used,
            "saved": False,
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
        if (req.portrait_b64 or req.portrait_sha256) and _supports_vision_model(active_mid):
            try:
                resolved_p = _resolve_portrait_bytes(req.portrait_b64, req.portrait_sha256)
                if resolved_p is not None:
                    geom = _active_vision_geometry(active_mid)
                    aligned_portrait_b64, _pw, _ph, _ptok = prepare_aligned_jpeg_b64(
                        resolved_p[0],
                        max_tokens=config.vision.avatar_portrait_max_tokens,
                        patch_align_px=geom.patch_align_px,
                        min_pixels=geom.min_pixels,
                        max_pixels=geom.max_pixels,
                        quality=85,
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

        # Both drafting and surgical edits need room beyond the short live-call token cap.
        draft_max_tokens = max(min_tokens, int(config.heylook.max_tokens or 0))
        draft_system, draft_params = app_presets.get_prompt_and_params(preset_key)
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

        q_max_tokens = max(CHARACTER_GUIDED_QUESTION_MIN_TOKENS, int(config.heylook.max_tokens or 0))
        q_system, q_params = app_presets.get_prompt_and_params("character_guided_question")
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
        active_mid = _active_llm_model_id(session.get("model_id"))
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
            full_frame_sha256=(req.full_frame_sha256 or "").strip() or None,
            portrait_crop=req.portrait_crop or {},
            voice_ref_sha256=(req.voice_ref_sha256 or "").strip() or None,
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
                full_frame_sha256=(req.full_frame_sha256 or "").strip() or None,
                portrait_crop=req.portrait_crop or {},
                voice_ref_sha256=(req.voice_ref_sha256 or "").strip() or None,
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

        syn_max_tokens = max(
            CHARACTER_GUIDED_SYNTHESIZE_MIN_TOKENS, int(config.heylook.max_tokens or 0)
        )
        syn_system, syn_params = app_presets.get_prompt_and_params("character_guided_synthesize")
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

    @app.get("/api/workshop/guided/{session_id}")
    async def get_guided_character(request: Request, session_id: str) -> dict[str, Any]:
        session = repo.get_guided_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Guided session not found: {session_id}")
        _require_guided_session_access(request, session)
        return session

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
        if (
            isinstance(llm, HeylookMessagesClient)
            and eff_tts_model
            and llm.get_cached_model_info(eff_tts_model) is None
        ):
            try:
                await llm.list_model_info()
            except Exception:
                pass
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
        for k in ("language", "temperature", "top_p", "repetition_penalty", "streaming_interval"):
            if k in persona.tts_overrides and persona.tts_overrides[k] is not None:
                tts_kwargs[k] = persona.tts_overrides[k]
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

    @app.post("/api/characters/{character_id}/export")
    async def export_character(character_id: str, request: Request) -> dict[str, Any]:
        _require_admin(request, "Exporting character bundles requires admin role")
        try:
            char = repo.get_character(character_id)
            if char is None:
                raise NotFoundError(character_id)
            caller_pid = str(_request_profile(request)["id"])
            dest = resolved_data_dir / "exports" / char["slug"]
            out_dir = repo.export_character_bundle(character_id, dest, profile_id=caller_pid)
            exported_ref = (
                f"exports/{char['slug']}" if config.auth.mode == "trusted_proxy" else str(out_dir)
            )
            return {"exported_dir": exported_ref, "slug": char["slug"]}
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/characters/{character_id}/memories")
    async def list_character_memories(
        character_id: str, request: Request, profile_id: str = "family"
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        return {"memories": repo.list_memories(character_id, profile_id=target_profile)}

    @app.post("/api/characters/{character_id}/memories")
    async def create_character_memory(
        character_id: str, request: Request, req: MemoryCreateRequest
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, req.profile_id)
        if repo.get_profile(target_profile) is None:
            raise HTTPException(status_code=404, detail=f"Profile not found: {target_profile}")
        try:
            return repo.add_memory(
                character_id,
                fact_text=req.fact_text,
                profile_id=target_profile,
                category=req.category,
                pinned=req.pinned,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/memories/{memory_id}")
    async def patch_memory(
        memory_id: str, request: Request, req: MemoryPatchRequest
    ) -> dict[str, Any]:
        existing_mem = repo.get_memory(memory_id)
        if existing_mem is None:
            raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        if config.auth.mode == "trusted_proxy":
            caller = _request_profile(request)
            if not _is_admin_profile(caller) and str(existing_mem["profile_id"]) != str(caller["id"]):
                raise HTTPException(status_code=403, detail="Cannot edit another caller's memory")
        try:
            return repo.update_memory(
                memory_id,
                row_version=req.row_version,
                fact_text=req.fact_text,
                pinned=req.pinned,
                active=req.active,
            )
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/memories/{memory_id}")
    async def delete_memory(memory_id: str, request: Request) -> dict[str, Any]:
        existing_mem = repo.get_memory(memory_id)
        if existing_mem is None:
            raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        caller = _request_profile(request)
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            if str(existing_mem["profile_id"]) != str(caller["id"]):
                raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        deleted = repo.delete_memory(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Memory not found: {memory_id}")
        return {"deleted": True, "id": memory_id}

    @app.post("/api/characters/{character_id}/dream")
    async def dream_character_memories(
        character_id: str, request: Request, req: DreamRequest | None = None
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, req.profile_id if req else None)
        if repo.get_profile(target_profile) is None:
            raise HTTPException(status_code=404, detail=f"Profile not found: {target_profile}")
        try:
            char = repo.get_character(character_id)
            if char is None:
                raise NotFoundError(character_id)
            res = await dreamer.dream(char["id"], profile_id=target_profile, job_type="manual")
            if res.get("skipped") and res.get("reason") == "no_new_turns":
                ephemeral_turns: list[dict[str, Any]] = []
                mark_callbacks: list[tuple[Any, list[str]]] = []
                for sess in list(active_sessions.values()):
                    if str(sess.get("profile_id") or "") != target_profile:
                        continue
                    peeker = sess.get("peek_ephemeral_turns")
                    marker = sess.get("mark_ephemeral_turns_dreamed")
                    if callable(peeker):
                        picked = peeker(str(char["id"]))
                        if picked:
                            ephemeral_turns.extend(picked)
                            if callable(marker):
                                mark_callbacks.append((marker, [str(t["id"]) for t in picked]))
                if ephemeral_turns:
                    res = await dreamer.dream(
                        char["id"],
                        profile_id=target_profile,
                        job_type="manual",
                        turns_override=ephemeral_turns,
                    )
                    if not res.get("error") and not res.get("deferred") and not res.get("skipped"):
                        for marker, ids in mark_callbacks:
                            marker(ids)
            return res
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DreamBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/characters/{character_id}/dream-jobs")
    async def list_character_dream_jobs(
        character_id: str, request: Request, profile_id: str = "family"
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        return {"jobs": repo.list_dream_jobs(character_id, target_profile)}

    async def _rotate_deleted_live_sessions(target_ids: set[str]) -> None:
        if not target_ids:
            return
        for sess in list(active_sessions.values()):
            rotator = sess.get("rotate_if_deleted")
            if callable(rotator):
                try:
                    await rotator(target_ids)
                except Exception as exc:
                    logger.warning("Failed to rotate live session after delete: %s", exc)

    def _unlink_purged_blobs(rel_paths: list[str]) -> None:
        for rel in rel_paths:
            try:
                (resolved_data_dir / rel).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to unlink purged snapshot %s: %s", rel, exc)

    @app.get("/api/sessions")
    async def list_saved_sessions(
        request: Request,
        profile_id: str | None = None,
        character_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        rows = repo.list_sessions(
            profile_id=target_profile,
            character_id=character_id,
            include_empty=False,
            limit=limit,
        )
        return {"sessions": rows, "profile_id": target_profile}

    @app.delete("/api/sessions/{target_session_id}")
    async def delete_saved_session(target_session_id: str, request: Request) -> dict[str, Any]:
        existing_sess = repo.get_session(target_session_id)
        if existing_sess is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {target_session_id}")
        caller = _request_profile(request)
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            if str(existing_sess["profile_id"]) != str(caller["id"]):
                raise HTTPException(status_code=404, detail=f"Session not found: {target_session_id}")
        await _rotate_deleted_live_sessions({target_session_id})
        res = repo.delete_sessions(session_ids=[target_session_id])
        _unlink_purged_blobs(res.pop("purged_blob_paths", []))
        return res

    @app.delete("/api/sessions")
    async def delete_saved_sessions(
        request: Request,
        profile_id: str | None = None,
        character_id: str | None = None,
    ) -> dict[str, Any]:
        target_profile = _scoped_profile_id(request, profile_id)
        rows = repo.list_sessions(
            profile_id=target_profile,
            character_id=character_id,
            include_empty=True,
            limit=200,
        )
        target_ids = {str(r["id"]) for r in rows}
        # Also catch active live sessions in case there are >200 historical rows.
        char_resolved = None
        if character_id:
            ch = repo.get_character(character_id)
            char_resolved = str(ch["id"]) if ch is not None else str(character_id)
        for sess in list(active_sessions.values()):
            if str(sess.get("profile_id") or "") != target_profile:
                continue
            st = sess.get("session_state") or {}
            if char_resolved is not None and str(st.get("character_id") or "") != char_resolved:
                continue
            if st.get("db_session_created") and st.get("db_session_id"):
                target_ids.add(str(st["db_session_id"]))
        await _rotate_deleted_live_sessions(target_ids)
        res = repo.delete_sessions(profile_id=target_profile, character_id=character_id)
        _unlink_purged_blobs(res.pop("purged_blob_paths", []))
        return res

    @app.get("/api/telemetry/turns")
    async def list_telemetry_turns(
        request: Request,
        limit: int = 50,
        session_id: str | None = None,
        q: str | None = None,
        trigger_kind: str | None = None,
    ) -> dict[str, Any]:
        capped = max(1, min(200, limit))
        caller = _request_profile(request)
        scoped_profile = None if _is_admin_profile(caller) else str(caller["id"])
        rows = repo.list_recent_turns(
            limit=capped,
            session_id=session_id,
            profile_id=scoped_profile,
            query=q,
            trigger_kind=trigger_kind,
        )
        return {"turns": rows, "summary": repo.summarize_turns(rows)}

    @app.get("/api/blobs/{sha256}")
    async def get_blob(sha256: str) -> Response:
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise HTTPException(status_code=400, detail="Invalid blob hash")
        meta = blobs.get_metadata(sha256)
        path = blobs.get_path(sha256)
        if meta is None or path is None:
            raise HTTPException(status_code=404, detail="Blob not found")
        mime_type = str(meta["mime_type"])
        headers = (
            {"Content-Disposition": f'attachment; filename="{sha256}"'}
            if mime_type == "application/octet-stream"
            else None
        )
        return FileResponse(path, media_type=mime_type, headers=headers)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
        try:
            profile = auth_resolver.resolve_profile(ws)
        except AuthError as exc:
            logger.warning("Rejected unauthenticated WebSocket session: %s", exc)
            await ws.close(code=4401)
            return

        await ws.accept()
        session_id = uuid.uuid4().hex[:12]
        send_lock = asyncio.Lock()
        disconnected = False

        async def emit(event: dict[str, Any]) -> None:
            nonlocal disconnected
            if disconnected:
                return
            async with send_lock:
                if disconnected:
                    return
                try:
                    await ws.send_text(json.dumps(event))
                except (WebSocketDisconnect, RuntimeError):
                    disconnected = True

        renderer: RendererClient
        if in_process_renderer:
            renderer = InProcessRendererClient(create_renderer_backend(config.renderer))
        else:
            renderer = WebSocketRendererClient(config.renderer.ws_url)

        if (
            isinstance(llm, HeylookMessagesClient)
            and config.tts.backend == "heylook_audio"
            and llm.get_cached_model_info(config.tts.model) is None
        ):
            try:
                await llm.list_model_info()
            except Exception:
                pass

        # The browser names the character it last had (`?character_id=`), so a reload or
        # reconnect starts as that character. Starting as the configured default and switching
        # once the client caught up showed the default's portrait at the start of every call.
        start_load: LoadedCharacter | None = None
        for start_key in (
            str(ws.query_params.get("character_id") or ""),
            config.orchestrator.default_persona,
            "teacher",
        ):
            start_load = await _load_character(start_key)
            if start_load is not None:
                break
        assert start_load is not None, "the built-in teacher persona always resolves"
        default_persona = start_load.persona

        session_state: dict[str, Any] = {
            "character_id": start_load.char_id,
            "character_version_id": start_load.version_id,
            "portrait_sha256": start_load.portrait_sha256,
            "custom_portrait_b64": None,
            "audio_env": "speakers",
            # The database session row for the current conversation. A new character or
            # "New conversation" starts a new row; `session_id` stays the connection's id.
            "db_session_id": session_id,
            "transport_mode": "ws_pts",
        }
        initial_portrait_b64 = start_load.portrait_b64
        initial_tts_model: str | None = start_load.tts_model or config.tts.model or None
        initial_tts_voice: str | None = start_load.voice
        # Counted per conversation (database session row), not per connection.
        session_completed_turns = 0
        session_recorded_turns = 0
        # Conversations stay ephemeral in RAM unless explicitly opted in.
        session_state["save_conversations"] = bool(config.storage.save_conversations)
        session_state["db_session_created"] = False
        ephemeral_records: list[dict[str, Any]] = []
        dreamed_ephemeral_ids: set[str] = set()

        def _ensure_db_session_created() -> None:
            if session_state.get("db_session_created"):
                return
            repo.create_session(
                session_id=str(session_state["db_session_id"]),
                profile_id=str(profile["id"]),
                character_id=session_state.get("character_id"),
                character_version_id=session_state.get("character_version_id"),
                audio_env_preset=str(session_state.get("audio_env") or "speakers"),
                vision_mode=manager.vision_mode,
                transport_mode=str(session_state.get("transport_mode") or "ws_pts"),
                active_llm_model=manager.model or config.heylook.model or "",
                active_tts_model=manager.tts_model or initial_tts_model or "",
                active_renderer=config.renderer.backend,
            )
            session_state["db_session_created"] = True

        def _update_db_session(**fields: Any) -> None:
            if session_state.get("db_session_created"):
                repo.update_session(str(session_state["db_session_id"]), **fields)

        def _persist_record_to_db(record: dict[str, Any]) -> None:
            # Privacy invariant: webcam images, audio, and video are never saved to disk.
            repo.record_turn(
                turn_id=record["turn_id"],
                session_id=str(session_state["db_session_id"]),
                seq_num=record["seq_num"],
                character_version_id=record.get("character_version_id")
                or session_state.get("character_version_id"),
                trigger_kind=record["trigger_kind"],
                user_text=record["user_text"],
                assistant_text=record["assistant_text"],
                thinking_text=record["thinking_text"],
                status=record["status"],
                abort_reason=record["abort_reason"],
                metrics=record["metrics"],
                vision_blob_sha256=None,
                vocal_cues=record.get("vocal_cues"),
            )

        def _flush_ephemeral_to_db() -> None:
            _ensure_db_session_created()
            if ephemeral_records:
                for rec in ephemeral_records:
                    _persist_record_to_db(rec)
                ephemeral_records.clear()

        async def _persist_turn(record: dict[str, Any]) -> None:
            nonlocal session_completed_turns, session_recorded_turns
            session_recorded_turns += 1
            if record.get("status") == "completed" and record.get("trigger_kind") in (
                "voice",
                "text",
                "ptt",
            ):
                session_completed_turns += 1
            rec = dict(record)
            rec["character_version_id"] = session_state.get("character_version_id")
            if session_state.get("save_conversations"):
                _ensure_db_session_created()
                _persist_record_to_db(rec)
            else:
                ephemeral_records.append(rec)
                if len(ephemeral_records) > 60:
                    del ephemeral_records[:-60]

        def _on_turn_metrics_late(turn_id: str, values: dict[str, float]) -> None:
            if session_state.get("db_session_created"):
                repo.update_turn_delivery(turn_id, values)

        def _memories_for_turn() -> list[str]:
            char_id = session_state.get("character_id")
            if not char_id:
                return []
            char = repo.get_character(str(char_id))
            if char is None or not char.get("memory_enabled", True):
                return []
            rows = repo.list_memories(str(char_id), profile_id=str(profile["id"]), active_only=True)
            facts = [str(r["fact_text"]) for r in rows if str(r.get("fact_text") or "").strip()]
            return facts[:MAX_MEMORY_FACTS]

        vision_observer = DecisionsVisionObserver(
            shared_vision_embedder,
            catalog=probe_catalog,
            video_burst_max_frames=config.vision.video_burst_max_frames,
            video_burst_max_tokens=config.vision.video_burst_max_tokens,
            video_burst_max_edge=config.vision.video_burst_max_edge,
        )
        init_geom = _active_vision_geometry()
        manager = TurnManager(
            llm=llm,
            stt=clients["stt"],
            tts=clients["tts"],
            renderer=renderer,
            emit=emit,
            persona=default_persona,
            thinking_enabled=config.heylook.thinking_enabled,
            thinking_budget_tokens=config.heylook.thinking_budget_tokens,
            reasoning_effort=config.heylook.reasoning_effort,
            thinking_max_wait_seconds=config.heylook.thinking_max_wait_seconds,
            vision_enabled=False,
            vision_mode="off",
            vision_observer=vision_observer,
            chunking_enabled=config.orchestrator.chunking_enabled,
            first_chunk_min_chars=config.orchestrator.first_chunk_min_chars,
            chunk_min_chars=config.orchestrator.chunk_min_chars,
            chunk_max_chars=config.orchestrator.chunk_max_chars,
            show_inpaint_box=config.renderer.show_inpaint_box,
            model=config.heylook.model or None,
            tts_model=initial_tts_model,
            tts_voice=initial_tts_voice,
            tts_instruct_policy=_tts_instruct_policy,
            tts_prosody_policy=_tts_prosody_policy,
            max_tokens=config.heylook.max_tokens,
            temperature=config.heylook.temperature,
            top_p=config.heylook.top_p,
            top_k=config.heylook.top_k,
            min_p=config.heylook.min_p,
            presence_penalty=config.heylook.presence_penalty,
            layer_contrast=config.heylook.layer_contrast,
            max_spoken_chars=config.orchestrator.max_spoken_chars,
            dumb_mode=bool(default_persona.dumb_mode),
            dynamic_emotion_instruct=config.tts.dynamic_emotion_instruct,
            fallback_tts_model=config.tts.model or None,
            fallback_tts_voice=config.tts.voice or None,
            on_turn_finished=_persist_turn,
            on_turn_metrics_late=_on_turn_metrics_late,
            memories_provider=_memories_for_turn,
            on_before_turn_start=dreamer.abort_active,
            avatar_portrait_b64=initial_portrait_b64,
            avatar_awareness_mode=config.vision.avatar_awareness_mode,
            vision_geometry=init_geom,
            ambient_vision_max_tokens=config.vision.ambient_max_tokens,
            detail_vision_max_tokens=config.vision.detail_max_tokens,
            avatar_portrait_max_tokens=config.vision.avatar_portrait_max_tokens,
            speculative_warm_on_stt=config.vision.speculative_warm_on_stt,
            allow_video_bursts=config.vision.allow_video_bursts,
            video_burst_fps=config.vision.video_burst_fps,
            video_burst_max_frames=config.vision.video_burst_max_frames,
            video_burst_max_tokens=config.vision.video_burst_max_tokens,
            video_burst_max_edge=config.vision.video_burst_max_edge,
            max_retained_media_turns=config.vision.max_retained_media_turns,
        )
        session_vision_max_edge = config.orchestrator.vision_max_edge
        session_pause_classifier_during_speech = bool(config.vision.pause_classifier_during_speech)
        # In-call settings (orchestrator/call_settings.py): the caller's tweaks, the call-wide
        # modes, and the character on the call as loaded, before any tweak. Every change
        # re-resolves from that base, so no setting depends on the order of earlier changes.
        call_overrides = CallOverrides()
        call_modes = CallModes()
        session_state["base_load"] = start_load

        def _resolve_settings(load: LoadedCharacter, *, with_overrides: bool) -> ResolvedSettings:
            return resolve_call_settings(
                persona=load.persona,
                tts_model=load.tts_model,
                voice=load.voice,
                overrides=call_overrides if with_overrides else None,
                modes=call_modes,
                prosody_policy=_tts_prosody_policy,
                strict_caps=isinstance(llm, HeylookMessagesClient),
                default_tts_model=config.tts.model or None,
                default_temperature=config.heylook.temperature,
                default_dynamic_emotion=bool(config.tts.dynamic_emotion_instruct),
            )

        def _apply_resolved(
            res: ResolvedSettings,
            *,
            explicit_keys: Iterable[str] = (),
            persona: Literal["always", "if_changed"] = "always",
        ) -> bool:
            """Hand resolved settings to the TurnManager; True when the persona changed.

            `explicit_keys` are settings the current message already set on the manager, which
            the resolved values must not overwrite before they are recorded as overrides.
            """
            keys = set(explicit_keys)
            manager.tts_model = res.tts_model
            manager.tts_voice = res.voice
            persona_changed = res.persona != manager.persona
            if persona == "always" or persona_changed:
                manager.set_persona(res.persona)
            if "dumb_mode" not in keys:
                manager.dumb_mode = res.dumb_mode
            if "tts_prosody" not in keys:
                manager.tts_prosody = dict(res.tts_prosody)
            if "temperature" not in keys:
                manager.temperature = res.temperature
                manager.temperature_from_caller = res.temperature_from_caller
            if "dynamic_emotion_instruct" not in keys:
                manager.dynamic_emotion_instruct = res.dynamic_emotion_instruct
            return persona_changed

        def _prompt_inputs() -> tuple[Any, ...]:
            return (
                manager.persona.model_dump(exclude=set(VOICE_ONLY_PERSONA_FIELDS)),
                manager.dumb_mode,
                manager.supports_dynamic_emotion(),
            )

        def _refresh_settings(prompt_before: tuple[Any, ...]) -> None:
            """Re-resolve the character on the call after the caller changed a setting.

            `prompt_before` is `_prompt_inputs()` from before the change. Before the first
            turn, a change to anything that shapes the system prompt restarts the prewarm, so
            the first turn hits a cache warmed with the prompt it will send.
            """
            _apply_resolved(
                _resolve_settings(session_state["base_load"], with_overrides=True),
                persona="if_changed",
            )
            if not manager.history and _prompt_inputs() != prompt_before:
                manager.schedule_system_prewarm()

        _apply_resolved(_resolve_settings(start_load, with_overrides=True), persona="if_changed")

        def _session_config_fields() -> dict[str, Any]:
            prof_now: RuntimeProfile | None = runtime_state.get("profile")
            return {
                "profile": profile,
                "persona": manager.persona.model_dump(),
                "character_id": session_state.get("character_id"),
                "character_version_id": session_state.get("character_version_id"),
                "audio_env": session_state.get("audio_env", "speakers"),
                "save_conversations": bool(session_state.get("save_conversations")),
                "dumb_mode": manager.dumb_mode,
                "model": manager.model or (prof_now.selected_model if prof_now else ""),
                "tts_model": manager.tts_model or config.tts.model,
                "tts_voice": manager.effective_voice(),
                "tts_instruct": manager.persona.tts_instruct,
                "tts_prosody": dict(manager.tts_prosody),
                "dynamic_emotion_instruct": manager.dynamic_emotion_instruct,
                "thinking_enabled": manager.thinking_enabled,
                "thinking_budget_tokens": manager.thinking_budget_tokens,
                "reasoning_effort": manager.reasoning_effort,
                "thinking_max_wait_seconds": manager.thinking_max_wait_seconds,
                "max_tokens": None if manager.max_tokens is UNSET else manager.max_tokens,
                "temperature": None if manager.temperature is UNSET else manager.temperature,
                "top_p": None if manager.top_p is UNSET else manager.top_p,
                "top_k": None if manager.top_k is UNSET else manager.top_k,
                "min_p": None if manager.min_p is UNSET else manager.min_p,
                "presence_penalty": (
                    None if manager.presence_penalty is UNSET else manager.presence_penalty
                ),
                "layer_contrast": (
                    None if manager.layer_contrast is UNSET else manager.layer_contrast
                ),
                "vision_enabled": manager.vision_enabled,
                "vision_mode": manager.vision_mode,
                "vision_max_edge": session_vision_max_edge,
                "vision_patch_align_px": manager.vision_geometry.patch_align_px,
                "vision_min_pixels": manager.vision_geometry.min_pixels,
                "vision_ambient_max_tokens": manager.ambient_vision_max_tokens,
                "vision_detail_max_tokens": manager.detail_vision_max_tokens,
                "supports_system_media": manager.vision_geometry.supports_system_media,
                "supports_video": manager.vision_geometry.supports_video,
                "classifier_backend": vision_observer.active_backend,
                "classifier_poll_ms": config.vision.classifier_poll_ms,
                "classifier_max_edge": config.vision.classifier_max_edge,
                "pause_classifier_during_speech": session_pause_classifier_during_speech,
                "avatar_awareness_mode": manager.avatar_awareness_mode,
                "chunking_enabled": manager.chunking_enabled,
                "first_chunk_min_chars": manager.first_chunk_min_chars,
                "chunk_min_chars": manager.chunk_min_chars,
                "chunk_max_chars": manager.chunk_max_chars,
                "show_inpaint_box": manager.show_inpaint_box,
            }

        async def _emit_config_updated() -> None:
            await emit({"type": "config_updated", **_session_config_fields()})

        async def _show_portrait(
            persona_id: str, portrait_b64: str | None, portrait_sha: str | None
        ) -> None:
            await renderer.configure(persona_id=persona_id, portrait_b64=portrait_b64)
            manager.set_avatar_portrait(portrait_b64)
            session_state["portrait_sha256"] = portrait_sha

        def _set_character_state(
            load: LoadedCharacter,
            *,
            keep_overrides: bool = False,
            explicit_keys: Iterable[str] = (),
            temporary: bool = False,
        ) -> None:
            """Synchronous half of `_apply_character`: everything except the portrait.

            `temporary` (banter) leaves the database row alone and does not make `load` the
            base that later setting changes re-resolve from.
            """
            _apply_resolved(
                _resolve_settings(load, with_overrides=keep_overrides),
                explicit_keys=explicit_keys,
            )
            if not temporary:
                session_state["base_load"] = load
            session_state["character_id"] = load.char_id
            session_state["character_version_id"] = load.version_id
            if not temporary:
                _update_db_session(
                    character_id=load.char_id,
                    character_version_id=load.version_id,
                    active_tts_model=manager.tts_model or "",
                )

        async def _apply_character(
            load: LoadedCharacter,
            *,
            keep_overrides: bool = False,
            explicit_keys: Iterable[str] = (),
            portrait: Literal["always", "if_changed"] = "always",
            temporary: bool = False,
        ) -> None:
            """Put a loaded character on this call: voice, persona, live controls and portrait.

            `keep_overrides` re-applies the caller's session tweaks (a Workshop save of the
            character already on the call). `explicit_keys` are settings the same message set
            explicitly, which the character's saved values must not overwrite. `temporary`
            (banter) leaves the database row and the prompt prewarm alone.
            """
            _set_character_state(
                load,
                keep_overrides=keep_overrides,
                explicit_keys=explicit_keys,
                temporary=temporary,
            )
            if portrait == "always" or (
                not session_state.get("custom_portrait_b64")
                and load.portrait_sha256 != session_state.get("portrait_sha256")
            ):
                await _show_portrait(manager.persona.id, load.portrait_b64, load.portrait_sha256)
            if not temporary and not manager.history:
                manager.schedule_system_prewarm()

        def _peek_ephemeral_turns(char_id: str) -> list[dict[str, Any]]:
            if str(session_state.get("character_id") or "") != char_id:
                return []
            picked: list[dict[str, Any]] = []
            for rec in ephemeral_records:
                tid = str(rec.get("turn_id") or "")
                if tid in dreamed_ephemeral_ids:
                    continue
                if (
                    rec.get("status") == "completed"
                    and rec.get("trigger_kind") in ("voice", "text", "ptt")
                    and str(rec.get("user_text") or "").strip()
                ):
                    picked.append(
                        {
                            "id": tid,
                            "session_id": str(session_state["db_session_id"]),
                            "user_text": str(rec.get("user_text") or ""),
                            "assistant_text": str(rec.get("assistant_text") or ""),
                        }
                    )
            return picked

        def _mark_ephemeral_turns_dreamed(turn_ids: list[str]) -> None:
            dreamed_ephemeral_ids.update(str(t) for t in turn_ids if t)

        def _dream_on_conversation_end(
            *, turns_override: list[dict[str, Any]] | None = None
        ) -> None:
            """Extract memories for the character of the conversation that just ended."""
            if (
                runtime_state.get("shutting_down")
                or not config.orchestrator.auto_dream_on_close
                or session_completed_turns <= 0
                or not session_state.get("character_id")
                or config.heylook.backend == "mock"
            ):
                return
            if turns_override is not None and not turns_override:
                return
            dream_char_id = str(session_state["character_id"])
            dream_pid = str(profile["id"])

            async def _bg_dream() -> None:
                try:
                    await dreamer.dream(
                        dream_char_id,
                        profile_id=dream_pid,
                        job_type="session_close",
                        skip_if_busy=True,
                        turns_override=turns_override,
                    )
                except Exception:
                    logger.exception(
                        "Memory pass at conversation end failed char=%s", dream_char_id
                    )

            t = spawn(_bg_dream(), name=f"memory-pass-{dream_char_id}")
            dream_tasks.add(t)
            t.add_done_callback(dream_tasks.discard)

        def _end_conversation(*, skip_dream: bool = False) -> None:
            ram_turns: list[dict[str, Any]] | None = None
            was_saved = bool(session_state.get("db_session_created"))
            if not was_saved and session_state.get("character_id"):
                ram_turns = _peek_ephemeral_turns(str(session_state["character_id"]))
            ephemeral_records.clear()
            dreamed_ephemeral_ids.clear()
            if was_saved:
                repo.end_session(str(session_state["db_session_id"]))
                session_state["db_session_created"] = False
            if not skip_dream:
                if was_saved:
                    _dream_on_conversation_end()
                elif ram_turns:
                    _dream_on_conversation_end(turns_override=ram_turns)

        def _begin_conversation() -> None:
            nonlocal session_completed_turns, session_recorded_turns
            new_id = uuid.uuid4().hex[:12]
            session_state["db_session_id"] = new_id
            session_state["db_session_created"] = False
            ephemeral_records.clear()
            dreamed_ephemeral_ids.clear()
            session_completed_turns = 0
            session_recorded_turns = 0
            # Turn numbers count within one conversation row (B8). Only here, where a new row
            # exists, so a reused row can never see a number twice (UNIQUE(session_id, seq_num)).
            manager.restart_turn_numbering()
            if session_state.get("save_conversations"):
                _ensure_db_session_created()

        async def _rotate_if_deleted(deleted_ids: set[str]) -> None:
            if disconnected or str(session_state.get("db_session_id") or "") not in deleted_ids:
                return
            await _cancel_banter()
            await manager.abort_active_turn(reason="conversation_deleted")
            manager.clear_history()
            session_state["db_session_created"] = False
            ephemeral_records.clear()
            dreamed_ephemeral_ids.clear()
            _begin_conversation()
            await emit({"type": "history_cleared", "reason": "conversation_deleted"})

        async def _start_new_conversation(
            reason: str,
            *,
            next_character: LoadedCharacter | None = None,
            explicit_keys: Iterable[str] = (),
        ) -> None:
            """End the current conversation and start a fresh one, optionally as another character.

            The old conversation's database row is closed and its character gets its memory
            pass, as at the end of a call; the LLM history is cleared so nothing carries over.
            The connection (`session_id`, WebRTC) is untouched.
            """
            await manager.abort_active_turn(reason=reason)
            manager.clear_history()
            if session_recorded_turns > 0:
                _end_conversation()
                _begin_conversation()
            if next_character is not None:
                await _apply_character(next_character, explicit_keys=explicit_keys)
            await emit({"type": "history_cleared", "reason": reason})

        async def _apply_character_refresh(char_id: str) -> bool:
            """Re-apply the character on the call after a Workshop save, keeping the conversation."""
            if disconnected or session_state.get("character_id") != char_id:
                return False
            if banter_task is not None and not banter_task.done():
                return False
            load = await _load_character(char_id, model_id=manager.model)
            if load is None:
                return False
            await _apply_character(load, keep_overrides=True, portrait="if_changed")
            await _emit_config_updated()
            return True

        vad_cfg = config.vad.model_copy(deep=True)
        sil_sess = shared_vad.get("silero_session")
        sil_runner = SileroVADOnnx(sil_sess, sample_rate=16000) if sil_sess is not None else None
        st_runner = shared_vad.get("smart_turn")
        vad = TurnEndpointDetector(vad_cfg, silero_runner=sil_runner, smart_turn_runner=st_runner)
        bridge = MediaSyncBridge(
            target_fps=config.renderer.target_fps,
            default_sample_rate=config.tts.sample_rate,
        )
        ptt_active = False
        ptt_buf = bytearray()
        max_ptt_bytes = 16000 * 2 * 60
        cal_active = False
        cal_target_bytes = 48000
        cal_buf = bytearray()
        banter_task: asyncio.Task[None] | None = None
        reflex_revert_task: asyncio.Task[None] | None = None
        vision_inbox: dict[str, Any] = {"b64": None}
        vision_wakeup = asyncio.Event()
        vision_worker_task: asyncio.Task[None] | None = None

        def _cancel_reflex_revert() -> None:
            nonlocal reflex_revert_task
            if reflex_revert_task is not None and not reflex_revert_task.done():
                reflex_revert_task.cancel()
            reflex_revert_task = None

        vision_frame_failed = ThrottledWarning(logger, "Background vision classification failed")
        vision_step_failed = ThrottledWarning(logger, "Acting on a vision observation failed")

        async def _vision_worker() -> None:
            """1-slot latest-frame-wins background worker so Tier-1 never blocks WS audio/abort."""
            while not disconnected:
                await vision_wakeup.wait()
                vision_wakeup.clear()
                b64_next = vision_inbox["b64"]
                vision_inbox["b64"] = None
                if not b64_next or disconnected:
                    continue
                if not manager.vision_enabled or manager.vision_mode == "off":
                    continue
                if session_pause_classifier_during_speech and manager.is_audio_playing(grace_ms=0):
                    continue
                try:
                    obs = await vision_observer.process_frame(
                        b64_next,
                        mode=manager.vision_mode,
                        allow_video=bool(
                            manager.allow_video_bursts
                            and manager.vision_geometry.supports_video
                        ),
                        push_to_ring=False,
                    )
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    vision_frame_failed(exc)
                    continue
                if disconnected:
                    return
                # A failure acting on one observation (emit, pose swap, proactive turn) skips
                # that frame; it used to end the worker until the next frame restarted it.
                try:
                    await _act_on_vision(obs)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    vision_step_failed(exc)

        async def _act_on_vision(obs: Any) -> None:
            nonlocal reflex_revert_task
            vad.set_pause_scale(obs.vad_pause_scale)
            if obs.snapshot:
                await emit({"type": "vision_cues", **obs.snapshot})
            if (
                obs.reflex_pose_hint
                and not manager.is_busy
                and not manager.is_speaking_playback()
                and (banter_task is None or banter_task.done())
                and session_state.get("character_id")
                and not session_state.get("custom_portrait_b64")
            ):
                cur_char = repo.get_character(str(session_state["character_id"]))
                poses = (cur_char or {}).get("poses") or []
                match_pose = next(
                    (
                        p
                        for p in poses
                        if str(p.get("pose_key") or "").lower()
                        == obs.reflex_pose_hint.lower()
                        and str(p.get("pose_key") or "").lower()
                        not in ("default", "full_frame")
                    ),
                    None,
                )
                if match_pose and match_pose.get("blob_sha256"):
                    pose_bytes = blobs.read_bytes(str(match_pose["blob_sha256"]))
                    if pose_bytes is not None:
                        _cancel_reflex_revert()
                        expected_char_id = session_state.get("character_id")
                        default_p_sha = session_state.get("portrait_sha256")
                        await renderer.configure(
                            persona_id=manager.persona.id,
                            portrait_b64=base64.b64encode(pose_bytes).decode("ascii"),
                        )

                        async def _revert_reflex_pose(
                            char_id_snap: Any = expected_char_id,
                            sha_snap: Any = default_p_sha,
                        ) -> None:
                            try:
                                await asyncio.sleep(2.5)
                                if (
                                    disconnected
                                    or session_state.get("character_id") != char_id_snap
                                    or session_state.get("custom_portrait_b64")
                                ):
                                    return
                                def_b64 = None
                                if sha_snap:
                                    raw_def = blobs.read_bytes(str(sha_snap))
                                    if raw_def is not None:
                                        def_b64 = base64.b64encode(raw_def).decode("ascii")
                                await renderer.configure(
                                    persona_id=manager.persona.id,
                                    portrait_b64=def_b64,
                                )
                            except asyncio.CancelledError:
                                return
                            except Exception as exc:
                                # The reflex pose would stay up until the next pose change.
                                logger.warning("Reflex pose revert failed: %s", exc)

                        reflex_revert_task = spawn(
                            _revert_reflex_pose(), name="reflex-pose-revert"
                        )
            if (
                obs.should_trigger_proactive
                and not manager.is_busy
                and not manager.is_speaking_playback()
                and (banter_task is None or banter_task.done())
            ):
                await manager.start_proactive_vision_turn(
                    reason=obs.proactive_reason,
                    cues=obs.proactive_cues,
                    escalate_media=obs.escalate_media,
                )

        async def _cancel_banter() -> None:
            nonlocal banter_task
            if banter_task is not None and not banter_task.done():
                banter_task.cancel()
                try:
                    await banter_task
                except asyncio.CancelledError:
                    pass
            banter_task = None

        async def process_mic_pcm16(pcm: bytes) -> None:
            nonlocal cal_active, ptt_active
            if cal_active:
                cal_buf.extend(pcm)
                if pcm:
                    samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32) / 32768.0
                    if len(samples):
                        await emit({"type": "vad_rms", "rms": round(float(np.sqrt(np.mean(samples * samples))), 5), "speaking": False})
                if len(cal_buf) >= cal_target_bytes:
                    cal_active = False
                    raw_cal = bytes(cal_buf)
                    cal_buf.clear()
                    cal = calibrate_noise_floor(raw_cal, sample_rate=16000)
                    vad_cfg.rms_threshold = cal["rms_threshold"]
                    vad_cfg.barge_in_rms_multiplier = cal["barge_in_rms_multiplier"]
                    vad_cfg.silero_barge_in_threshold = cal["silero_barge_in_threshold"]
                    # A freshly measured room starts without the old room's speaker leak.
                    vad.forget_echo_level()
                    await emit({"type": "room_calibrated", **cal})
                return
            if ptt_active:
                if len(ptt_buf) < max_ptt_bytes:
                    ptt_buf.extend(pcm[: max(0, max_ptt_bytes - len(ptt_buf))])
                if pcm:
                    samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32) / 32768.0
                    if len(samples):
                        await emit({"type": "vad_rms", "rms": round(float(np.sqrt(np.mean(samples * samples))), 5), "speaking": True})
                return
            if session_state.get("audio_env") == "ptt":
                return

            # Stricter thresholds apply only while avatar audio is actually audible. While a
            # reply is still being transcribed or generated there is no echo to guard against,
            # and a caller who keeps talking must be heard at normal sensitivity.
            audible = manager.is_audio_playing(grace_ms=vad_cfg.barge_in_grace_ms)
            for vad_ev in vad.push_pcm16(pcm, speaking_playback=audible):
                if vad_ev.kind == "rms":
                    await emit({"type": "vad_rms", "rms": vad_ev.rms, "speaking": vad.is_speaking})
                elif vad_ev.kind == "soft_duck":
                    bridge.set_duck_gain(0.22)
                    await emit({"type": "soft_duck", "gain": 0.22, "rms": vad_ev.rms})
                elif vad_ev.kind == "soft_duck_release":
                    bridge.set_duck_gain(1.0)
                    await emit({"type": "soft_duck_release", "rms": vad_ev.rms})
                elif vad_ev.kind == "speech_start":
                    bridge.set_duck_gain(1.0)
                    await emit({"type": "vad_speech_start", "rms": vad_ev.rms})
                    if manager.is_audio_playing(grace_ms=0):
                        # Speech over audible playback has already cleared the sustained
                        # barge-in gate: stop talking now.
                        await _cancel_banter()
                        await manager.abort_active_turn(reason="vad_barge_in")
                elif vad_ev.kind == "speech_confirmed":
                    # Speech that starts while a reply is still being prepared interrupts it
                    # only once it has lasted long enough to be speech. A cough or a click in
                    # the thinking gap no longer throws the pending reply away.
                    await _cancel_banter()
                    if manager.is_busy or manager.is_audio_playing(grace_ms=0):
                        await manager.abort_active_turn(reason="vad_barge_in")
                elif vad_ev.kind == "speech_discarded":
                    await emit({"type": "vad_speech_discarded", "duration_ms": vad_ev.duration_ms})
                elif vad_ev.kind == "turn_incomplete":
                    await emit(
                        {
                            "type": "vad_turn_incomplete",
                            "duration_ms": vad_ev.duration_ms,
                            "smart_turn_prob": vad_ev.smart_turn_prob,
                        }
                    )
                elif vad_ev.kind == "utterance_ready":
                    await _cancel_banter()
                    await emit(
                        {
                            "type": "vad_utterance_ready",
                            "duration_ms": vad_ev.duration_ms,
                            "smart_turn_prob": vad_ev.smart_turn_prob,
                        }
                    )
                    await manager.start_audio_turn(
                        vad_ev.pcm16,
                        sample_rate=16000,
                        vad_endpoint_ms=vad_ev.trailing_silence_ms,
                    )

        active_sessions[session_id] = {
            "profile_id": str(profile["id"]),
            "manager": manager,
            "bridge": bridge,
            "on_mic_pcm16": process_mic_pcm16,
            "emit": emit,
            "emit_config": _emit_config_updated,
            "apply_character_refresh": _apply_character_refresh,
            "rotate_if_deleted": _rotate_if_deleted,
            "peek_ephemeral_turns": _peek_ephemeral_turns,
            "mark_ephemeral_turns_dreamed": _mark_ephemeral_turns_dreamed,
            "session_state": session_state,
        }

        try:
            await renderer.connect(
                manager.on_renderer_frame,
                on_idle_clip=manager.on_renderer_idle_clip,
            )
        except Exception as exc:
            active_sessions.pop(session_id, None)
            await emit({"type": "error", "message": f"Renderer connection failed: {exc}"})
            await ws.close()
            return

        # Only persist a session row when the user has opted into saving conversations.
        if session_state.get("save_conversations"):
            _ensure_db_session_created()

        prof: RuntimeProfile | None = runtime_state.get("profile")
        await emit(
            {
                "type": "session_ready",
                "session_id": session_id,
                "webrtc_available": bool(config.orchestrator.prefer_webrtc and webrtc.available),
                "webrtc_video_encoder": webrtc.video_encoder_name,
                **_session_config_fields(),
                "loading_model": runtime_state.get("loading_model"),
                "drift_reasons": prof.drift_reasons if prof is not None else [],
                "backends": {
                    "llm": config.heylook.backend,
                    "stt": config.stt.backend,
                    "tts": config.tts.backend,
                    "vad": config.vad.backend,
                    "renderer": config.renderer.backend,
                },
            }
        )
        try:
            # Inside the try: a renderer that fails here must still get the cleanup below,
            # or the session is never closed and its renderer connection is left open.
            try:
                await renderer.configure(
                    persona_id=manager.persona.id,
                    portrait_b64=initial_portrait_b64,
                    show_inpaint_box=manager.show_inpaint_box,
                )
                manager.schedule_system_prewarm()
            except Exception as exc:
                await emit({"type": "error", "message": f"Renderer setup failed: {exc}"})
                await ws.close()
                return
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type")

                if mtype == "text_turn":
                    text = (msg.get("text") or "").strip()
                    if text:
                        await _cancel_banter()
                        await manager.start_text_turn(text)

                elif mtype == "banter_turn":
                    partner_id = str(msg.get("partner_character_id") or "").strip()
                    topic = str(msg.get("topic") or "").strip()
                    rounds = max(1, min(4, int(msg.get("rounds") or 2)))
                    partner_char = repo.get_character(partner_id) if partner_id else None
                    partner_persona = repo.to_persona(partner_char["id"]) if partner_char else None
                    host_id = session_state.get("character_id") or manager.persona.id
                    if partner_char is None or partner_persona is None:
                        await emit({"type": "error", "message": f"Banter partner not found: {partner_id}"})
                        continue
                    if partner_char["id"] == host_id or partner_char["slug"] == manager.persona.id:
                        await emit({"type": "error", "message": "Pick a different co-host character for banter"})
                        continue

                    await _cancel_banter()
                    partner_load = await _load_character(partner_char["id"], model_id=manager.model)
                    if partner_load is None:
                        await emit({"type": "error", "message": f"Banter partner not found: {partner_id}"})
                        continue
                    host_ver_id = session_state.get("character_version_id")
                    host_portrait_sha = session_state.get("portrait_sha256")
                    host_custom_portrait_b64 = session_state.get("custom_portrait_b64")
                    host_portrait_b64: str | None = host_custom_portrait_b64
                    if host_portrait_b64 is None and host_portrait_sha:
                        raw_hp = blobs.read_bytes(str(host_portrait_sha))
                        if raw_hp is not None:
                            host_portrait_b64 = base64.b64encode(raw_hp).decode("ascii")
                    # The host as saved, with the portrait it shows now. Its rounds and the
                    # restore afterwards re-apply the caller's tweaks on top, like any reload.
                    host_base: LoadedCharacter = session_state["base_load"]
                    host_snapshot = host_base.model_copy(
                        update={"portrait_sha256": host_portrait_sha, "portrait_b64": host_portrait_b64}
                    )
                    host_persona = host_snapshot.persona
                    partner_persona = partner_load.persona

                    async def _activate_banter_speaker(
                        load: LoadedCharacter,
                        role_label: str,
                        round_idx: int,
                    ) -> None:
                        # The host keeps the caller's session tweaks; the guest uses its own.
                        await _apply_character(
                            load, keep_overrides=role_label == "host", temporary=True
                        )
                        await emit(
                            {
                                "type": "banter_speaker",
                                "character_id": load.char_id,
                                "slug": load.persona.id,
                                "name": load.persona.name,
                                "role": role_label,
                                "round": round_idx + 1,
                                "rounds": rounds,
                            }
                        )

                    async def _wait_for_playback_drain(
                        mgr: TurnManager, *, max_wait_s: float = 15.0
                    ) -> None:
                        deadline = time.monotonic() + max_wait_s
                        while (
                            not disconnected
                            and mgr.is_speaking_playback(grace_ms=100)
                            and time.monotonic() < deadline
                        ):
                            await asyncio.sleep(0.05)

                    async def _run_banter_relay() -> None:
                        banter_cancelled = False
                        try:
                            for idx in range(rounds):
                                if idx % 2 == 0:
                                    await _activate_banter_speaker(partner_load, "partner", idx)
                                    prev = manager.last_assistant_reply.strip()
                                    cue = build_banter_cue(
                                        other_name=host_persona.name,
                                        previous_line="" if (idx == 0 and topic) else prev,
                                        topic=topic if idx == 0 else "",
                                    )
                                    await manager.start_banter_turn(
                                        cue,
                                        assistant_history_prefix=f"[{partner_persona.name}] ",
                                    )
                                else:
                                    await _activate_banter_speaker(host_snapshot, "host", idx)
                                    prev = manager.last_assistant_reply.strip()
                                    cue = build_banter_cue(
                                        other_name=partner_persona.name, previous_line=prev
                                    )
                                    await manager.start_banter_turn(
                                        cue,
                                        assistant_history_prefix=f"[{host_persona.name}] ",
                                    )
                                turn_metrics = await manager.wait_active_turn()
                                if turn_metrics is not None and turn_metrics.aborted:
                                    banter_cancelled = True
                                    break
                                await _wait_for_playback_drain(manager)
                        except asyncio.CancelledError:
                            banter_cancelled = True
                            await manager.abort_active_turn(reason="banter_cancelled")
                            raise
                        except Exception as exc:
                            # Nobody awaits this task: say so in the log and in the call,
                            # then fall through to restore the host.
                            banter_cancelled = True
                            logger.exception("Banter stopped by an error")
                            if not disconnected:
                                await emit({"type": "error", "message": f"Banter stopped: {exc}"})
                        finally:
                            # Restore in-memory host state synchronously first so a DB/TTS error
                            # never leaves the session stuck on the banter guest character.
                            session_state["custom_portrait_b64"] = host_custom_portrait_b64
                            _set_character_state(host_snapshot, keep_overrides=True, temporary=True)
                            restored: LoadedCharacter = host_snapshot

                            if not disconnected and not banter_cancelled:
                                try:
                                    await _wait_for_playback_drain(manager, max_wait_s=5.0)
                                except Exception as exc:
                                    logger.debug("Banter playback drain error: %s", exc)

                            if host_id:
                                try:
                                    refreshed_host = repo.get_character(str(host_id))
                                    if (
                                        refreshed_host is not None
                                        and refreshed_host["active_version_id"] != host_ver_id
                                    ):
                                        # The host was saved in the Workshop during the banter.
                                        fresh = await _load_character(str(host_id), model_id=manager.model)
                                        if fresh is not None:
                                            _set_character_state(fresh, keep_overrides=True)
                                            restored = fresh
                                except Exception as exc:
                                    logger.warning(
                                        "Failed to refresh edited host after banter char=%s: %s",
                                        host_id,
                                        exc,
                                    )

                            if not disconnected:
                                try:
                                    if host_custom_portrait_b64:
                                        await _show_portrait(
                                            manager.persona.id, host_custom_portrait_b64, host_portrait_sha
                                        )
                                    else:
                                        await _show_portrait(
                                            manager.persona.id, restored.portrait_b64, restored.portrait_sha256
                                        )
                                except Exception as exc:
                                    logger.warning(
                                        "Failed to restore host renderer pose after banter: %s",
                                        exc,
                                    )
                                await emit(
                                    {
                                        "type": "banter_complete",
                                        "restored_character_id": host_id,
                                        "restored_persona": manager.persona.id,
                                    }
                                )
                                await _emit_config_updated()

                    banter_task = spawn(_run_banter_relay(), name="banter-relay")

                elif mtype == "soundboard_sfx":
                    clean_sfx = str(msg.get("sfx") or "").strip().lower()[:32]
                    if clean_sfx:
                        await emit({"type": "soundboard_played", "sfx": clean_sfx})
                        if bool(msg.get("react")) and not manager.is_busy:
                            await manager.start_text_turn(
                                build_sfx_cue(clean_sfx)
                            )

                elif mtype == "audio_pcm":
                    pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=256 * 1024)
                    if pcm is None:
                        await emit({"type": "error", "message": "Invalid or oversized audio_pcm frame"})
                        continue
                    await process_mic_pcm16(pcm)

                elif mtype == "ptt_audio":
                    pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=max_ptt_bytes)
                    if pcm is None:
                        await emit({"type": "error", "message": "Invalid or oversized ptt_audio payload"})
                        continue
                    sr = int(msg.get("sample_rate") or 16000)
                    if pcm:
                        if sr != 16000:
                            pcm = resample_pcm16_bytes(pcm, sr, 16000)
                            sr = 16000
                        await manager.start_audio_turn(pcm, sample_rate=sr, trigger_kind="ptt")

                elif mtype == "ptt_start":
                    await _cancel_banter()
                    cal_active = False
                    cal_buf.clear()
                    ptt_active = True
                    ptt_buf.clear()
                    vad.reset()
                    if manager.is_busy or manager.is_speaking_playback(grace_ms=0):
                        await manager.abort_active_turn(reason="ptt_barge_in")

                elif mtype == "ptt_end":
                    ptt_active = False
                    pcm = bytes(ptt_buf)
                    ptt_buf.clear()
                    if len(pcm) >= 3200:
                        await manager.start_audio_turn(pcm, sample_rate=16000, trigger_kind="ptt")

                elif mtype == "start_calibrate_room":
                    dur_ms = max(400, min(5000, int(msg.get("duration_ms") or 1500)))
                    cal_target_bytes = int(16000 * 2 * (dur_ms / 1000.0))
                    cal_buf.clear()
                    cal_active = True
                    await emit({"type": "calibration_started", "duration_ms": dur_ms})

                elif mtype == "cancel_calibrate_room":
                    cal_active = False
                    cal_buf.clear()

                elif mtype == "calibrate_room":
                    pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=512 * 1024)
                    if pcm is None:
                        await emit({"type": "error", "message": "Invalid or oversized calibrate_room payload"})
                        continue
                    sr = int(msg.get("sample_rate") or 16000)
                    if pcm and sr != 16000:
                        pcm = resample_pcm16_bytes(pcm, sr, 16000)
                    cal = calibrate_noise_floor(pcm, sample_rate=16000)
                    vad_cfg.rms_threshold = cal["rms_threshold"]
                    vad_cfg.barge_in_rms_multiplier = cal["barge_in_rms_multiplier"]
                    vad_cfg.silero_barge_in_threshold = cal["silero_barge_in_threshold"]
                    # A freshly measured room starts without the old room's speaker leak.
                    vad.forget_echo_level()
                    logger.info(
                        "Room calibrated session=%s ambient_db=%.1f rms_threshold=%.5f mult=%.2f",
                        session_id,
                        cal["ambient_db"],
                        cal["rms_threshold"],
                        cal["barge_in_rms_multiplier"],
                    )
                    await emit({"type": "room_calibrated", **cal})

                elif mtype == "webcam_frame":
                    b64 = msg.get("jpeg_b64") or ""
                    manager.update_webcam_frame(b64, is_detail=bool(msg.get("detail")))
                    vision_observer.push_frame(b64)
                    if (
                        b64
                        and manager.vision_enabled
                        and manager.vision_mode != "off"
                        and not (
                            session_pause_classifier_during_speech
                            and manager.is_audio_playing(grace_ms=0)
                        )
                    ):
                        vision_inbox["b64"] = b64
                        vision_wakeup.set()
                        if vision_worker_task is None or vision_worker_task.done():
                            vision_worker_task = spawn(_vision_worker(), name="vision-worker")

                elif mtype == "show_and_tell":
                    b64 = msg.get("jpeg_b64") or ""
                    prompt_text = str(msg.get("text") or "").strip()
                    vision_changed = False
                    if not manager.vision_enabled:
                        manager.vision_enabled = True
                        vision_changed = True
                        if manager.vision_mode == "off":
                            manager.vision_mode = "smart_kv"
                    if vision_changed:
                        _update_db_session(vision_mode=manager.vision_mode)
                        await _emit_config_updated()
                    await _cancel_banter()
                    await manager.start_show_and_tell_turn(
                        jpeg_b64=b64 or None,
                        prompt_text=prompt_text,
                    )

                elif mtype == "abort":
                    await _cancel_banter()
                    await manager.abort_active_turn(reason="manual_interrupt")

                elif mtype == "client_turn_timing":
                    # The browser's own view of a reply: when its first spoken frame was shown
                    # and when its audio ended (WS-PTS), counted from its receipt of turn_start,
                    # and the receiver's jitter-buffer delay (WebRTC).
                    timing_turn = str(msg.get("turn_id") or "")
                    for key, field in (
                        ("first_frame_ms", "client_first_frame_ms"),
                        ("playback_end_ms", "client_playback_end_ms"),
                    ):
                        val = msg.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val < 600_000:
                            manager.record_client_timing(timing_turn, field, float(val))
                    for key, field in (
                        ("rtc_audio_jitter_ms", "client_rtc_audio_jitter_ms"),
                        ("rtc_video_jitter_ms", "client_rtc_video_jitter_ms"),
                    ):
                        val = msg.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val < 60_000:
                            manager.record_turn_value(timing_turn, field, float(val))

                elif mtype == "reset_history":
                    await _cancel_banter()
                    await _start_new_conversation("reset")

                elif mtype == "set_config":
                    config_error = False
                    prompt_before = _prompt_inputs()
                    try:
                        if "reset_samplers" in msg:
                            mode = msg["reset_samplers"]
                            if mode == "config":
                                manager.thinking_enabled = config.heylook.thinking_enabled
                                manager.thinking_budget_tokens = config.heylook.thinking_budget_tokens
                                manager.reasoning_effort = config.heylook.reasoning_effort
                                manager.thinking_max_wait_seconds = (
                                    config.heylook.thinking_max_wait_seconds
                                )
                                manager.max_tokens = config.heylook.max_tokens
                                manager.temperature = config.heylook.temperature
                                manager.top_p = config.heylook.top_p
                                manager.top_k = config.heylook.top_k
                                manager.min_p = config.heylook.min_p
                                manager.presence_penalty = config.heylook.presence_penalty
                                manager.layer_contrast = config.heylook.layer_contrast
                                manager.first_chunk_min_chars = (
                                    config.orchestrator.first_chunk_min_chars
                                )
                                manager.chunk_min_chars = config.orchestrator.chunk_min_chars
                                manager.chunk_max_chars = config.orchestrator.chunk_max_chars
                                session_vision_max_edge = config.orchestrator.vision_max_edge
                            elif mode:
                                # Clear optional sampler overrides -> let heylook's 4-layer cascade decide
                                manager.temperature = None
                                manager.top_p = None
                                manager.top_k = None
                                manager.min_p = None
                                manager.presence_penalty = None
                                manager.layer_contrast = None

                        if "thinking_enabled" in msg:
                            manager.thinking_enabled = bool(msg["thinking_enabled"])
                        if "thinking_budget_tokens" in msg:
                            val = _parse_opt_int(msg["thinking_budget_tokens"], lo=0, hi=8192)
                            if val is not None:
                                manager.thinking_budget_tokens = val
                        if "reasoning_effort" in msg:
                            val = msg["reasoning_effort"]
                            manager.reasoning_effort = str(val).strip() if val else None
                        if "thinking_max_wait_seconds" in msg:
                            manager.thinking_max_wait_seconds = _parse_opt_float(
                                msg["thinking_max_wait_seconds"], lo=0.1, hi=120.0
                            )
                        if "max_tokens" in msg:
                            manager.max_tokens = _parse_opt_int(msg["max_tokens"], lo=16, hi=8192)
                        if "temperature" in msg:
                            manager.temperature = _parse_opt_float(
                                msg["temperature"], lo=0.0, hi=2.0
                            )
                        if "top_p" in msg:
                            manager.top_p = _parse_opt_float(msg["top_p"], lo=0.0, hi=1.0)
                        if "top_k" in msg:
                            manager.top_k = _parse_opt_int(msg["top_k"], lo=0, hi=1000)
                        if "min_p" in msg:
                            manager.min_p = _parse_opt_float(msg["min_p"], lo=0.0, hi=1.0)
                        if "presence_penalty" in msg:
                            manager.presence_penalty = _parse_opt_float(
                                msg["presence_penalty"], lo=0.0, hi=2.0
                            )
                        if "layer_contrast" in msg:
                            manager.layer_contrast = _parse_opt_float(
                                msg["layer_contrast"], lo=0.0, hi=2.0
                            )
                        if "tts_prosody" in msg:
                            raw_p = msg["tts_prosody"]
                            if raw_p is None:
                                manager.tts_prosody = {}
                            elif isinstance(raw_p, dict):
                                _p_ok, p_axes, p_lo, p_hi, p_cap = _tts_prosody_policy(
                                    manager.tts_model
                                )
                                manager.tts_prosody = sanitize_prosody_weights(
                                    raw_p,
                                    allowed_axes=p_axes if p_axes else None,
                                    weight_min=p_lo,
                                    weight_max=p_hi,
                                    max_axes=p_cap,
                                )
                            else:
                                raise ValueError("tts_prosody must be an object or null")
                        if "vision_mode" in msg:
                            req_vm = str(msg["vision_mode"] or "off").strip().lower()
                            if req_vm == "smart":
                                req_vm = "smart_kv"
                            if req_vm not in VISION_MODES:
                                raise ValueError(f"Unsupported vision_mode: {req_vm}")
                            manager.vision_mode = req_vm
                            if "vision_enabled" not in msg:
                                manager.vision_enabled = req_vm != "off"
                            _update_db_session(vision_mode=req_vm)
                        if "vision_enabled" in msg:
                            manager.vision_enabled = bool(msg["vision_enabled"])
                            if manager.vision_enabled and manager.vision_mode == "off":
                                manager.vision_mode = "smart_kv"
                            elif not manager.vision_enabled and "vision_mode" not in msg:
                                manager.vision_mode = "off"
                            if not manager.vision_enabled:
                                vad.set_pause_scale(1.0)
                            _update_db_session(vision_mode=manager.vision_mode)
                        if "avatar_awareness_mode" in msg:
                            req_aa = str(msg["avatar_awareness_mode"] or "auto").strip().lower()
                            if req_aa not in ("auto", "system_media", "turn0_prefill", "mirror_pass", "off"):
                                raise ValueError(f"Unsupported avatar_awareness_mode: {req_aa}")
                            manager.avatar_awareness_mode = req_aa
                        if "pause_classifier_during_speech" in msg:
                            session_pause_classifier_during_speech = bool(
                                msg["pause_classifier_during_speech"]
                            )
                        if "vision_max_edge" in msg:
                            edge = _parse_opt_int(msg["vision_max_edge"], lo=128, hi=2048)
                            if edge is not None:
                                session_vision_max_edge = edge
                        if "chunking_enabled" in msg:
                            manager.chunking_enabled = bool(msg["chunking_enabled"])
                        if "first_chunk_min_chars" in msg:
                            val = _parse_opt_int(msg["first_chunk_min_chars"], lo=4, hi=400)
                            if val is not None:
                                manager.first_chunk_min_chars = val
                        if "chunk_min_chars" in msg:
                            val = _parse_opt_int(msg["chunk_min_chars"], lo=4, hi=600)
                            if val is not None:
                                manager.chunk_min_chars = val
                        if "chunk_max_chars" in msg:
                            val = _parse_opt_int(msg["chunk_max_chars"], lo=16, hi=1000)
                            if val is not None:
                                manager.chunk_max_chars = val
                        if manager.chunk_max_chars < max(
                            manager.first_chunk_min_chars, manager.chunk_min_chars
                        ):
                            manager.chunk_max_chars = max(
                                manager.first_chunk_min_chars, manager.chunk_min_chars
                            )
                        if "show_inpaint_box" in msg:
                            manager.show_inpaint_box = bool(msg["show_inpaint_box"])
                            await renderer.configure(show_inpaint_box=manager.show_inpaint_box)
                        if "audio_env" in msg and str(msg["audio_env"]) in _AUDIO_ENV_PRESETS:
                            env_name = str(msg["audio_env"])
                            session_state["audio_env"] = env_name
                            for k, v in _AUDIO_ENV_PRESETS[env_name].items():
                                if env_name == "speakers" and config.is_explicit("vad", k):
                                    setattr(vad_cfg, k, getattr(config.vad, k))
                                else:
                                    setattr(vad_cfg, k, v)
                            # What the mic picked up from the speakers belongs to the old setup.
                            vad.forget_echo_level()
                            _update_db_session(audio_env_preset=env_name)
                            logger.info("Updated audio_env=%s session=%s", env_name, session_id)
                        if "save_conversations" in msg:
                            want_save = bool(msg["save_conversations"])
                            prev_save = bool(session_state.get("save_conversations"))
                            session_state["save_conversations"] = want_save
                            if want_save and not prev_save:
                                _flush_ephemeral_to_db()
                        if "dumb_mode" in msg:
                            # Call-wide: it stays through character switches until changed.
                            call_modes.dumb_mode = bool(msg["dumb_mode"])
                            manager.dumb_mode = call_modes.dumb_mode
                        if "dynamic_emotion_instruct" in msg:
                            manager.dynamic_emotion_instruct = bool(msg["dynamic_emotion_instruct"])
                        char_lookup = msg.get("character_id") or msg.get("persona_id")
                        if char_lookup:
                            _cancel_reflex_revert()
                            await _cancel_banter()
                            next_load = await _load_character(str(char_lookup), model_id=manager.model)
                            if next_load is not None:
                                if next_load.char_id != session_state.get("character_id"):
                                    # A different character starts a new conversation from its
                                    # own saved settings. Keeping the history let the new
                                    # character answer the old one's last question.
                                    call_overrides.clear()
                                    session_state["custom_portrait_b64"] = None
                                    await _start_new_conversation(
                                        "character_switch",
                                        next_character=next_load,
                                        explicit_keys=msg.keys(),
                                    )
                                else:
                                    # Re-selecting the character already on the call ("Call
                                    # now", a save that activates) picks up its saved version
                                    # and keeps the conversation and the caller's tweaks,
                                    # like any other reload of the same character.
                                    await _apply_character(
                                        next_load,
                                        keep_overrides=True,
                                        explicit_keys=msg.keys(),
                                        portrait="if_changed",
                                    )
                        if "system_prompt" in msg and isinstance(msg["system_prompt"], str):
                            call_overrides.set("system_prompt", msg["system_prompt"])
                            updated = manager.persona.model_copy(
                                update={"system_prompt": msg["system_prompt"]}
                            )
                            manager.set_persona(updated)
                        if "tts_instruct" in msg:
                            val = msg["tts_instruct"]
                            clean_inst = str(val).strip() if val is not None else ""
                            call_overrides.set("tts_instruct", clean_inst)
                            updated = manager.persona.model_copy(
                                update={"tts_instruct": clean_inst}
                            )
                            manager.set_persona(updated)
                        if "tts_voice" in msg:
                            val = msg["tts_voice"]
                            clean_v = str(val).strip() if val else ""
                            manager.tts_voice = clean_v or None
                            if clean_v:
                                call_overrides.set("tts_voice", clean_v)
                            else:
                                # Back to the character's own voice, as checked when loaded.
                                call_overrides.unset("tts_voice")
                        if "speech_speed" in msg:
                            val = _parse_opt_float(msg["speech_speed"], lo=0.75, hi=1.35)
                            if val is not None:
                                call_overrides.set("speech_speed", val)
                                manager.set_persona(manager.persona.model_copy(update={"speech_speed": val}))
                        if "speech_pitch_semitones" in msg:
                            val = _parse_opt_float(msg["speech_pitch_semitones"], lo=-6.0, hi=6.0)
                            if val is not None:
                                call_overrides.set("speech_pitch_semitones", val)
                                manager.set_persona(
                                    manager.persona.model_copy(update={"speech_pitch_semitones": val})
                                )
                        if "voice_fx_preset" in msg:
                            fx_val = str(msg["voice_fx_preset"] or "none").strip().lower()
                            call_overrides.set("voice_fx_preset", fx_val)
                            manager.set_persona(
                                manager.persona.model_copy(update={"voice_fx_preset": fx_val})
                            )
                        if (
                            "tts_model" in msg
                            and isinstance(msg["tts_model"], str)
                            and msg["tts_model"].strip()
                        ):
                            if not _is_admin_profile(profile):
                                await emit(
                                    {
                                        "type": "error",
                                        "message": "Switching TTS models requires admin role",
                                    }
                                )
                            else:
                                new_tts = msg["tts_model"].strip()
                                manager.tts_model = new_tts
                                call_overrides.set("tts_model", new_tts)
                                _update_db_session(active_tts_model=new_tts)
                                if (
                                    isinstance(llm, HeylookMessagesClient)
                                    and config.tts.backend == "heylook_audio"
                                ):
                                    await emit(
                                        {"type": "model_loading", "model": new_tts, "kind": "tts"}
                                    )
                                    try:
                                        _, loaded_now, elapsed_ms = await llm.ensure_model_loaded(
                                            new_tts, warm=True
                                        )
                                        await emit(
                                            {
                                                "type": "model_ready",
                                                "model": new_tts,
                                                "kind": "tts",
                                                "loaded_now": loaded_now,
                                                "elapsed_ms": round(elapsed_ms, 1),
                                            }
                                        )
                                    except Exception as exc:
                                        await emit(
                                            {
                                                "type": "error",
                                                "message": f"Failed to load TTS model {new_tts}: {exc}",
                                            }
                                        )
                                    tts_info = llm.get_cached_model_info(new_tts)
                                    if tts_info is None:
                                        try:
                                            await llm.list_model_info()
                                            tts_info = llm.get_cached_model_info(new_tts)
                                        except Exception:
                                            tts_info = None
                                    if (
                                        tts_info is not None
                                        and manager.tts_voice
                                        and manager.tts_voice != "default"
                                        and manager.tts_voice not in tts_info.audio_voices
                                    ):
                                        # The new model lacks this voice; keep the
                                        # fallback for as long as the model override lasts.
                                        manager.tts_voice = "default"
                                        call_overrides.set("tts_voice", "default")
                        if "portrait_b64" in msg and isinstance(msg["portrait_b64"], str) and msg["portrait_b64"].strip():
                            _cancel_reflex_revert()
                            raw_p, _ = _decode_data_url(msg["portrait_b64"])
                            custom_b64 = base64.b64encode(raw_p).decode("ascii")
                            await renderer.configure(portrait_b64=custom_b64)
                            manager.set_avatar_portrait(custom_b64)
                            session_state["custom_portrait_b64"] = custom_b64
                        if (
                            "model" in msg
                            and isinstance(msg["model"], str)
                            and msg["model"].strip()
                        ):
                            if not _is_admin_profile(profile):
                                await emit(
                                    {
                                        "type": "error",
                                        "message": "Switching LLM models requires admin role",
                                    }
                                )
                            else:
                                new_model = msg["model"].strip()
                                manager.model = new_model
                                _update_db_session(active_llm_model=new_model)
                                if isinstance(llm, HeylookMessagesClient):
                                    await emit(
                                        {"type": "model_loading", "model": new_model, "kind": "llm"}
                                    )
                                    try:
                                        _, loaded_now, elapsed_ms = await llm.ensure_model_loaded(
                                            new_model, warm=True, warm_vision=_supports_vision_model(new_model)
                                        )
                                        sw_prof = await resolve_runtime_profile(
                                            config, llm=llm, model_override=new_model
                                        )
                                        runtime_state["profile"] = sw_prof
                                        if not config.is_explicit("heylook", "reasoning_effort"):
                                            manager.reasoning_effort = (
                                                sw_prof.recommended_reasoning_effort
                                            )
                                        if not config.is_explicit("orchestrator", "vision_max_edge"):
                                            session_vision_max_edge = (
                                                sw_prof.recommended_vision_max_edge
                                            )
                                        sw_geom = _active_vision_geometry(new_model)
                                        manager.set_vision_geometry(sw_geom)
                                        manager.schedule_system_prewarm()
                                        await emit(
                                            {
                                                "type": "model_ready",
                                                "model": new_model,
                                                "kind": "llm",
                                                "loaded_now": loaded_now,
                                                "elapsed_ms": round(elapsed_ms, 1),
                                                "vision_max_edge": session_vision_max_edge,
                                                "vision_patch_align_px": sw_geom.patch_align_px,
                                                "vision_min_pixels": sw_geom.min_pixels,
                                                "supports_system_media": sw_geom.supports_system_media,
                                                "supports_video": sw_geom.supports_video,
                                                "reasoning_effort": manager.reasoning_effort,
                                            }
                                        )
                                    except Exception as exc:
                                        await emit(
                                            {
                                                "type": "error",
                                                "message": f"Failed to load model {new_model}: {exc}",
                                            }
                                        )
                    except (TypeError, ValueError) as exc:
                        config_error = True
                        await emit({"type": "error", "message": f"Invalid config value: {exc}"})
                    # Remember live tweaks as overrides (after any character switch in the same
                    # message cleared the old ones), so reloading the same character (Workshop
                    # save, banter) keeps them instead of resetting to saved values.
                    # A message that failed validation records nothing: its values may not have
                    # reached the manager, and the old value must not become a "choice".
                    if not config_error:
                        reset_keys = ["temperature"] if msg.get("reset_samplers") else []
                        for live_key in reset_keys:
                            # A reset value is the caller's setting but not a number they picked,
                            # so dumb mode's temperature floor still applies to it.
                            call_overrides.set(live_key, getattr(manager, live_key), chosen=False)
                        for live_key in LIVE_OVERRIDE_FIELDS:
                            if live_key in msg:
                                call_overrides.set(live_key, getattr(manager, live_key))
                    # Re-resolve once from the base character so every rule (dumb mode, voice
                    # fallback, prosody re-checked against the TTS model that will speak) holds
                    # after any change, a switch in the same message included. During banter
                    # the guest is speaking, and the host restore picks the changes up.
                    if settings_keys(msg.keys()) and (banter_task is None or banter_task.done()):
                        _refresh_settings(prompt_before)
                    await _emit_config_updated()
        except WebSocketDisconnect:
            pass
        finally:
            disconnected = True
            _cancel_reflex_revert()
            if vision_worker_task is not None and not vision_worker_task.done():
                vision_worker_task.cancel()
                try:
                    await vision_worker_task
                except asyncio.CancelledError:
                    pass
            active_sessions.pop(session_id, None)
            manager.set_media_bridge(None)
            # Each step runs even if an earlier one fails, and the conversation is closed
            # (row ended, memory pass) even if this cleanup is cancelled part-way, as happens
            # at server shutdown. One chain of awaits used to skip everything after the
            # first failure or cancellation, including the memory pass.
            try:
                for step_name, step in (
                    ("banter", _cancel_banter),
                    ("webrtc", lambda: webrtc.close_session(session_id)),
                    ("turn abort", lambda: manager.abort_active_turn(reason="disconnect", notify=False)),
                    ("renderer", renderer.aclose),
                ):
                    try:
                        await step()
                    except Exception:
                        logger.exception("Call cleanup step %r failed session=%s", step_name, session_id)
            finally:
                _end_conversation()

    return app


# Caddy's default reverse_proxy upstream keepalive idle timeout is 2m (120s); stay above
# it so uvicorn does not race Caddy closing an idle socket first.
UVICORN_TIMEOUT_KEEP_ALIVE = 130


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="talking-head Mac orchestrator + X-Ray UI")
    parser.add_argument("--config", type=str, default=None, help="Path to talking-head.toml")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fully offline with zero-GPU mock LLM, STT, TTS, and in-process mock renderer",
    )
    parser.add_argument(
        "--in-process-renderer",
        action="store_true",
        help="Host the configured renderer backend in-process instead of connecting over WS",
    )
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", type=str, default=None, help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument("--log-file", type=str, default=None, help="Optional rotating log file path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, mock=args.mock)
    lvl = normalize_log_level(args.log_level or getattr(cfg.logging, "level", None))
    log_file = args.log_file or getattr(cfg.logging, "log_file", None)
    configure_logging(level=lvl, log_file=log_file or None, component="orchestrator")

    if args.host:
        cfg.orchestrator.host = args.host
    if args.port:
        cfg.orchestrator.port = args.port

    # No explicit data_dir: create_orchestrator_app then gives `--mock` a throwaway directory
    # (unless [storage] data_dir is set in the config) instead of the real database. Passing
    # the configured value here made every mock run read and write the real one.
    app = create_orchestrator_app(
        cfg,
        in_process_renderer=(args.mock or args.in_process_renderer),
    )
    uvicorn.run(
        app,
        host=cfg.orchestrator.host,
        port=cfg.orchestrator.port,
        log_level=uvicorn_log_level(lvl),
        proxy_headers=False,
        timeout_keep_alive=UVICORN_TIMEOUT_KEEP_ALIVE,
    )


if __name__ == "__main__":
    main()
