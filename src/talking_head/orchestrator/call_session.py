"""One live WebSocket call (`CallSession`): media, VAD, vision worker, banter, and config dispatch.

Extracted from `orchestrator/app.py::ws_session` so one call's state and message handlers live
in one cohesive class backed by `Conversation` (persistence & dreaming) and `CallRegistry`.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import math
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from talking_head.audio_utils import resample_pcm16_bytes
from talking_head.background import ThrottledWarning, spawn
from talking_head.clients.heylook import UNSET
from talking_head.clients.renderer_client import (
    InProcessRendererClient,
    RendererClient,
    WebSocketRendererClient,
)
from talking_head.clients.tts import sanitize_prosody_weights
from talking_head.config import VADConfig
from talking_head.orchestrator.call_settings import (
    LIVE_OVERRIDE_FIELDS,
    CallModes,
    CallOverrides,
    ResolvedSettings,
    resolve_call_settings,
    settings_keys,
)
from talking_head.orchestrator.conversation import Conversation, SessionSnapshot
from talking_head.orchestrator.decisions_vision import DecisionsVisionObserver
from talking_head.orchestrator.services import AppServices
from talking_head.orchestrator.services.characters import LoadedCharacter
from talking_head.orchestrator.turn_manager import VOICE_ONLY_PERSONA_FIELDS, TurnManager
from talking_head.orchestrator.uploads import _decode_data_url
from talking_head.orchestrator.vad import (
    SileroVADOnnx,
    TurnEndpointDetector,
    calibrate_noise_floor,
)
from talking_head.orchestrator.vision_observer import VISION_MODES
from talking_head.prompts import build_banter_cue, build_sfx_cue
from talking_head.renderer.base import create_renderer_backend
from talking_head.transport.webrtc import MediaSyncBridge
from talking_head.tuner import RuntimeProfile, resolve_runtime_profile

logger = logging.getLogger(__name__)

_DEFAULT_VAD = VADConfig()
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
        "barge_in_rms_multiplier": _DEFAULT_VAD.barge_in_rms_multiplier,
        "barge_in_min_speech_ms": _DEFAULT_VAD.barge_in_min_speech_ms,
        "barge_in_grace_ms": _DEFAULT_VAD.barge_in_grace_ms,
        "silero_barge_in_threshold": _DEFAULT_VAD.silero_barge_in_threshold,
        "silence_ms": _DEFAULT_VAD.silence_ms,
        "barge_in_adaptive": _DEFAULT_VAD.barge_in_adaptive,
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

_MAX_PTT_BYTES = 16000 * 2 * 60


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


class CallSession:
    """Owns one live WebSocket call from connect to guaranteed teardown."""

    def __init__(
        self,
        ws: WebSocket,
        profile: dict[str, Any],
        services: AppServices,
    ) -> None:
        self._ws = ws
        self.profile = profile
        self.profile_id: str = str(profile["id"])
        self._s = services
        self.session_id: str = uuid.uuid4().hex[:12]

        self._send_lock = asyncio.Lock()
        self.disconnected: bool = False
        self._was_resumed: bool = False
        self._resumed_turns: int = 0

        cfg = services.config
        self.renderer: RendererClient = (
            InProcessRendererClient(create_renderer_backend(cfg.renderer))
            if services.in_process_renderer
            else WebSocketRendererClient(cfg.renderer.ws_url)
        )

        # Populated during async `run()` before registering in `CallRegistry`.
        self.character_id: str | None = None
        self.character_version_id: str | None = None
        self.portrait_sha256: str | None = None
        self.custom_portrait_b64: str | None = None
        self.audio_env: str = "speakers"
        self.transport_mode: str = "ws_pts"
        self._base_load: LoadedCharacter | None = None
        self._initial_portrait_b64: str | None = None
        self._initial_tts_model: str | None = None
        self._initial_tts_voice: str | None = None

        self._session_vision_max_edge: int = cfg.orchestrator.vision_max_edge
        self._session_pause_classifier_during_speech: bool = bool(
            cfg.vision.pause_classifier_during_speech
        )
        self._call_overrides = CallOverrides()
        self._call_modes = CallModes()
        self._memories_cache: tuple[str, int, tuple[str, ...]] | None = None

        self.vision_observer = DecisionsVisionObserver(
            services.shared_vision_embedder,
            catalog=services.probe_catalog,
            video_burst_max_frames=cfg.vision.video_burst_max_frames,
            video_burst_max_tokens=cfg.vision.video_burst_max_tokens,
            video_burst_max_edge=cfg.vision.video_burst_max_edge,
        )
        self.conversation = Conversation(
            db_session_id=self.session_id,
            profile_id=self.profile_id,
            save_conversations=bool(cfg.storage.save_conversations),
            repo=services.repo,
            config=cfg,
            dreamer=services.dreamer,
            runtime_state=services.runtime_state,
            dream_tasks=services.dream_tasks,
            snapshot_provider=self._snapshot,
            on_new_row=self._on_new_conversation_row,
            on_memories_added=lambda cid: services.calls.on_memories_changed(cid),
            dreamed_ephemeral_ids=services.calls.dreamed_ephemeral_turn_ids,
        )
        self.manager: TurnManager | None = None  # initialized in `_init_runtime()`

        self._vad_cfg = cfg.vad.model_copy(deep=True)
        sil_sess = services.shared_vad.get("silero_session")
        sil_runner = SileroVADOnnx(sil_sess, sample_rate=16000) if sil_sess is not None else None
        st_runner = services.shared_vad.get("smart_turn")
        self.vad = TurnEndpointDetector(
            self._vad_cfg, silero_runner=sil_runner, smart_turn_runner=st_runner
        )
        self.bridge = MediaSyncBridge(
            target_fps=cfg.renderer.target_fps,
            default_sample_rate=cfg.tts.sample_rate,
        )

        self._ptt_active: bool = False
        self._ptt_buf = bytearray()
        self._cal_active: bool = False
        self._cal_target_bytes: int = 48000
        self._cal_buf = bytearray()
        self._banter_task: asyncio.Task[None] | None = None
        self._reflex_revert_task: asyncio.Task[None] | None = None
        self._vision_inbox: dict[str, Any] = {"b64": None}
        self._vision_wakeup = asyncio.Event()
        self._vision_worker_task: asyncio.Task[None] | None = None
        self._vision_frame_failed = ThrottledWarning(
            logger, "Background vision classification failed"
        )
        self._vision_step_failed = ThrottledWarning(
            logger, "Acting on a vision observation failed"
        )

    @property
    def db_session_id(self) -> str:
        return self.conversation.db_session_id

    @property
    def on_mic_pcm16(self) -> Any:
        return self.process_mic_pcm16

    def _on_new_conversation_row(self) -> None:
        if self.manager is not None:
            self.manager.restart_turn_numbering()

    def _snapshot(self) -> SessionSnapshot:
        cfg = self._s.config
        mgr = self.manager
        return SessionSnapshot(
            character_id=self.character_id,
            character_version_id=self.character_version_id,
            audio_env=self.audio_env,
            vision_mode=mgr.vision_mode if mgr is not None else "off",
            transport_mode=self.transport_mode,
            active_llm_model=(mgr.model if mgr is not None else None) or cfg.heylook.model or "",
            active_tts_model=(mgr.tts_model if mgr is not None else None)
            or self._initial_tts_model
            or "",
        )

    async def emit(self, event: dict[str, Any]) -> None:
        if self.disconnected:
            return
        async with self._send_lock:
            if self.disconnected:
                return
            try:
                await self._ws.send_text(json.dumps(event))
            except (WebSocketDisconnect, RuntimeError):
                self.disconnected = True

    async def close_ws(self, *, code: int = 1012, reason: str = "server_shutdown") -> None:
        """Close the client WebSocket cleanly (used during graceful server shutdown)."""
        self.disconnected = True
        try:
            async with asyncio.timeout(1.0):
                async with self._send_lock:
                    await self._ws.close(code=code, reason=reason)
        except Exception:
            pass

    def on_webrtc_connected(self) -> None:
        assert self.manager is not None
        self.manager.set_media_bridge(self.bridge)
        self.transport_mode = "webrtc"
        self.conversation.update_db_session(transport_mode="webrtc")

    def on_webrtc_disconnected(self) -> None:
        assert self.manager is not None
        self.manager.set_media_bridge(None)
        self.transport_mode = "ws_pts"
        self.conversation.update_db_session(transport_mode="ws_pts")

    def on_memories_changed(self, char_id: str | None = None) -> None:
        """Invalidate cached memories and re-warm prompt prefix if idle on that character."""
        if self.disconnected or self.manager is None:
            return
        if char_id is not None and str(self.character_id or "") != str(char_id):
            return
        self._memories_cache = None
        if not self.manager.is_busy and (self._banter_task is None or self._banter_task.done()):
            self.manager.schedule_system_prewarm()

    def _memories_for_turn(self) -> list[str]:
        char_id = self.character_id
        if not char_id:
            return []
        repo = self._s.repo
        rev = repo.memories_revision
        if (
            self._memories_cache is not None
            and self._memories_cache[0] == char_id
            and self._memories_cache[1] == rev
        ):
            return list(self._memories_cache[2])
        char = repo.get_character(str(char_id))
        if char is None or not char.get("memory_enabled", True):
            self._memories_cache = (char_id, rev, ())
            return []
        rows = repo.list_memories(str(char_id), profile_id=self.profile_id, active_only=True)
        facts = tuple(
            str(r["fact_text"]) for r in rows if str(r.get("fact_text") or "").strip()
        )
        self._memories_cache = (char_id, rev, facts)
        return list(facts)

    def _resolve_settings(
        self, load: LoadedCharacter, *, with_overrides: bool
    ) -> ResolvedSettings:
        cfg = self._s.config
        return resolve_call_settings(
            persona=load.persona,
            tts_model=load.tts_model,
            voice=load.voice,
            overrides=self._call_overrides if with_overrides else None,
            modes=self._call_modes,
            prosody_policy=self._s.model_info._tts_prosody_policy,
            strict_caps=self._s.llm.supports_model_catalog,
            default_tts_model=cfg.tts.model or None,
            default_temperature=cfg.heylook.temperature,
            default_dynamic_emotion=bool(cfg.tts.dynamic_emotion_instruct),
        )

    def _apply_resolved(
        self,
        res: ResolvedSettings,
        *,
        explicit_keys: Iterable[str] = (),
        persona: Literal["always", "if_changed"] = "always",
    ) -> bool:
        """Hand resolved settings to the TurnManager; True when the persona changed."""
        assert self.manager is not None
        mgr = self.manager
        keys = set(explicit_keys)
        mgr.tts_model = res.tts_model
        mgr.tts_voice = res.voice
        persona_changed = res.persona != mgr.persona
        if persona == "always" or persona_changed:
            mgr.set_persona(res.persona)
        if "dumb_mode" not in keys:
            mgr.dumb_mode = res.dumb_mode
        if "tts_prosody" not in keys:
            mgr.tts_prosody = dict(res.tts_prosody)
        if "temperature" not in keys:
            mgr.temperature = res.temperature
            mgr.temperature_from_caller = res.temperature_from_caller
        if "dynamic_emotion_instruct" not in keys:
            mgr.dynamic_emotion_instruct = res.dynamic_emotion_instruct
        return persona_changed

    def _prompt_inputs(self) -> tuple[Any, ...]:
        assert self.manager is not None
        mgr = self.manager
        return (
            mgr.persona.model_dump(exclude=set(VOICE_ONLY_PERSONA_FIELDS)),
            mgr.dumb_mode,
            mgr.supports_dynamic_emotion(),
            bool(mgr.vision_enabled and mgr.vision_mode != "off"),
            mgr.avatar_awareness_mode,
            self.portrait_sha256,
            self.custom_portrait_b64,
            mgr.thinking_enabled,
            mgr.thinking_budget_tokens,
            mgr.reasoning_effort,
            mgr.model,
        )

    def session_config_fields(self) -> dict[str, Any]:
        assert self.manager is not None
        mgr = self.manager
        cfg = self._s.config
        prof_now: RuntimeProfile | None = self._s.runtime_state.get("profile")
        return {
            "profile": self.profile,
            "persona": mgr.persona.model_dump(),
            "character_id": self.character_id,
            "character_version_id": self.character_version_id,
            "audio_env": self.audio_env,
            "conversation_id": self.conversation.db_session_id,
            "save_conversations": self.conversation.save_conversations,
            "dumb_mode": mgr.dumb_mode,
            "model": mgr.model or (prof_now.selected_model if prof_now else ""),
            "tts_model": mgr.tts_model or cfg.tts.model,
            "tts_voice": mgr.effective_voice(),
            "tts_instruct": mgr.persona.tts_instruct,
            "tts_prosody": dict(mgr.tts_prosody),
            "dynamic_emotion_instruct": mgr.dynamic_emotion_instruct,
            "thinking_enabled": mgr.thinking_enabled,
            "thinking_budget_tokens": mgr.thinking_budget_tokens,
            "reasoning_effort": mgr.reasoning_effort,
            "thinking_max_wait_seconds": mgr.thinking_max_wait_seconds,
            "max_tokens": None if mgr.max_tokens is UNSET else mgr.max_tokens,
            "temperature": None if mgr.temperature is UNSET else mgr.temperature,
            "top_p": None if mgr.top_p is UNSET else mgr.top_p,
            "top_k": None if mgr.top_k is UNSET else mgr.top_k,
            "min_p": None if mgr.min_p is UNSET else mgr.min_p,
            "presence_penalty": None if mgr.presence_penalty is UNSET else mgr.presence_penalty,
            "layer_contrast": None if mgr.layer_contrast is UNSET else mgr.layer_contrast,
            "vision_enabled": mgr.vision_enabled,
            "vision_mode": mgr.vision_mode,
            "vision_max_edge": self._session_vision_max_edge,
            "vision_patch_align_px": mgr.vision_geometry.patch_align_px,
            "vision_min_pixels": mgr.vision_geometry.min_pixels,
            "vision_ambient_max_tokens": mgr.ambient_vision_max_tokens,
            "vision_detail_max_tokens": mgr.detail_vision_max_tokens,
            "supports_system_media": mgr.vision_geometry.supports_system_media,
            "supports_video": mgr.vision_geometry.supports_video,
            "classifier_backend": self.vision_observer.active_backend,
            "classifier_poll_ms": cfg.vision.classifier_poll_ms,
            "classifier_max_edge": cfg.vision.classifier_max_edge,
            "pause_classifier_during_speech": self._session_pause_classifier_during_speech,
            "avatar_awareness_mode": mgr.avatar_awareness_mode,
            "chunking_enabled": mgr.chunking_enabled,
            "first_chunk_min_chars": mgr.first_chunk_min_chars,
            "chunk_min_chars": mgr.chunk_min_chars,
            "chunk_max_chars": mgr.chunk_max_chars,
            "show_inpaint_box": mgr.show_inpaint_box,
        }

    async def emit_config(self) -> None:
        await self.emit({"type": "config_updated", **self.session_config_fields()})

    async def _show_portrait(
        self, persona_id: str, portrait_b64: str | None, portrait_sha: str | None
    ) -> None:
        assert self.manager is not None
        await self.renderer.configure(persona_id=persona_id, portrait_b64=portrait_b64)
        self.manager.set_avatar_portrait(portrait_b64)
        self.portrait_sha256 = portrait_sha

    def _set_character_state(
        self,
        load: LoadedCharacter,
        *,
        keep_overrides: bool = False,
        explicit_keys: Iterable[str] = (),
        temporary: bool = False,
    ) -> None:
        """Synchronous half of `_apply_character`: everything except the portrait."""
        assert self.manager is not None
        self._apply_resolved(
            self._resolve_settings(load, with_overrides=keep_overrides),
            explicit_keys=explicit_keys,
        )
        if not temporary:
            self._base_load = load
        self.character_id = load.char_id
        self.character_version_id = load.version_id
        self._memories_cache = None
        if not temporary:
            self.conversation.update_db_session(
                character_id=load.char_id,
                character_version_id=load.version_id,
                active_tts_model=self.manager.tts_model or "",
            )

    async def _apply_character(
        self,
        load: LoadedCharacter,
        *,
        keep_overrides: bool = False,
        explicit_keys: Iterable[str] = (),
        portrait: Literal["always", "if_changed"] = "always",
        temporary: bool = False,
    ) -> None:
        """Put a loaded character on this call: voice, persona, live controls and portrait."""
        assert self.manager is not None
        prompt_before = self._prompt_inputs()
        self._set_character_state(
            load,
            keep_overrides=keep_overrides,
            explicit_keys=explicit_keys,
            temporary=temporary,
        )
        if portrait == "always" or (
            not self.custom_portrait_b64 and load.portrait_sha256 != self.portrait_sha256
        ):
            await self._show_portrait(
                self.manager.persona.id, load.portrait_b64, load.portrait_sha256
            )
        if not temporary and (not self.manager.history or self._prompt_inputs() != prompt_before):
            self.manager.schedule_system_prewarm()

    def peek_ephemeral_turns(self, char_id: str) -> list[dict[str, Any]]:
        return self.conversation.peek_ephemeral_turns(char_id)

    def mark_ephemeral_turns_dreamed(self, turn_ids: list[str]) -> None:
        self.conversation.mark_ephemeral_dreamed(turn_ids)

    async def rotate_if_deleted(self, deleted_ids: set[str]) -> None:
        assert self.manager is not None
        if self.disconnected or self.conversation.db_session_id not in deleted_ids:
            return
        await self._cancel_banter()
        await self.manager.abort_active_turn(reason="conversation_deleted")
        self.manager.clear_history()
        self.conversation.mark_deleted_in_db()
        self.conversation.begin()
        await self.emit(
            {
                "type": "history_cleared",
                "reason": "conversation_deleted",
                "conversation_id": self.conversation.db_session_id,
            }
        )

    async def _start_new_conversation(
        self,
        reason: str,
        *,
        next_character: LoadedCharacter | None = None,
        explicit_keys: Iterable[str] = (),
    ) -> None:
        """End the current conversation and start a fresh one, optionally as another character."""
        assert self.manager is not None
        await self.manager.abort_active_turn(reason=reason)
        self.manager.clear_history()
        if self.conversation.recorded_turns > 0:
            old_ephemeral = not self.conversation.save_conversations
            old_sid = self.conversation.db_session_id
            self.conversation.end(mark_ephemeral=not old_ephemeral)
            self.conversation.begin()
            if old_ephemeral and old_sid:
                try:
                    removed_tids = self._s.repo.delete_ephemeral_session(old_sid)
                    self._s.calls.prune_dreamed_ephemeral_ids(removed_tids)
                except Exception as exc:
                    logger.debug("Immediate ephemeral cleanup failed sid=%s: %s", old_sid, exc)
        if next_character is not None:
            await self._apply_character(next_character, explicit_keys=explicit_keys)
        await self.emit(
            {
                "type": "history_cleared",
                "reason": reason,
                "conversation_id": self.conversation.db_session_id,
            }
        )

    async def apply_character_refresh(self, char_id: str) -> bool:
        """Re-apply the character on the call after a Workshop save, keeping the conversation."""
        assert self.manager is not None
        if self.disconnected or self.character_id != char_id:
            return False
        if self._banter_task is not None and not self._banter_task.done():
            return False
        self._cancel_reflex_revert()
        load = await self._s.characters._load_character(char_id, model_id=self.manager.model)
        if load is None:
            return False
        await self._apply_character(load, keep_overrides=True, portrait="if_changed")
        await self.emit_config()
        return True

    def _cancel_reflex_revert(self) -> None:
        if self._reflex_revert_task is not None and not self._reflex_revert_task.done():
            self._reflex_revert_task.cancel()
        self._reflex_revert_task = None

    async def _cancel_banter(self) -> None:
        if self._banter_task is not None and not self._banter_task.done():
            self._banter_task.cancel()
            try:
                await self._banter_task
            except asyncio.CancelledError:
                pass
        self._banter_task = None

    async def _vision_worker(self) -> None:
        """1-slot latest-frame-wins background worker so Tier-1 never blocks WS audio/abort."""
        assert self.manager is not None
        while not self.disconnected:
            await self._vision_wakeup.wait()
            self._vision_wakeup.clear()
            b64_next = self._vision_inbox["b64"]
            self._vision_inbox["b64"] = None
            if not b64_next or self.disconnected:
                continue
            if not self.manager.vision_enabled or self.manager.vision_mode == "off":
                continue
            if self._session_pause_classifier_during_speech and self.manager.is_audio_playing(
                grace_ms=0
            ):
                continue
            try:
                obs = await self.vision_observer.process_frame(
                    b64_next,
                    mode=self.manager.vision_mode,
                    allow_video=bool(
                        self.manager.allow_video_bursts
                        and self.manager.vision_geometry.supports_video
                    ),
                    push_to_ring=False,
                )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                self._vision_frame_failed(exc)
                continue
            if self.disconnected:
                return
            try:
                await self._act_on_vision(obs)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                self._vision_step_failed(exc)

    async def _act_on_vision(self, obs: Any) -> None:
        assert self.manager is not None
        self.vad.set_pause_scale(obs.vad_pause_scale)
        if obs.snapshot:
            await self.emit({"type": "vision_cues", **obs.snapshot})
        if (
            obs.reflex_pose_hint
            and not self.manager.is_busy
            and not self.manager.is_speaking_playback()
            and (self._banter_task is None or self._banter_task.done())
            and self.character_id
            and not self.custom_portrait_b64
        ):
            cur_char = self._s.repo.get_character(str(self.character_id))
            poses = (cur_char or {}).get("poses") or []
            match_pose = next(
                (
                    p
                    for p in poses
                    if str(p.get("pose_key") or "").lower() == obs.reflex_pose_hint.lower()
                    and str(p.get("pose_key") or "").lower() not in ("default", "full_frame")
                ),
                None,
            )
            if match_pose and match_pose.get("blob_sha256"):
                pose_bytes = self._s.blobs.read_bytes(str(match_pose["blob_sha256"]))
                if pose_bytes is not None:
                    self._cancel_reflex_revert()
                    expected_char_id = self.character_id
                    default_p_sha = self.portrait_sha256
                    await self.renderer.configure(
                        persona_id=self.manager.persona.id,
                        portrait_b64=base64.b64encode(pose_bytes).decode("ascii"),
                    )

                    async def _revert_reflex_pose(
                        char_id_snap: Any = expected_char_id,
                        sha_snap: Any = default_p_sha,
                    ) -> None:
                        assert self.manager is not None
                        try:
                            await asyncio.sleep(2.5)
                            if (
                                self.disconnected
                                or self.character_id != char_id_snap
                                or self.portrait_sha256 != sha_snap
                                or self.custom_portrait_b64
                            ):
                                return
                            def_b64 = None
                            if sha_snap:
                                raw_def = self._s.blobs.read_bytes(str(sha_snap))
                                if raw_def is not None:
                                    def_b64 = base64.b64encode(raw_def).decode("ascii")
                            await self.renderer.configure(
                                persona_id=self.manager.persona.id,
                                portrait_b64=def_b64,
                            )
                        except asyncio.CancelledError:
                            return
                        except Exception as exc:
                            logger.warning("Reflex pose revert failed: %s", exc)

                    self._reflex_revert_task = spawn(
                        _revert_reflex_pose(), name="reflex-pose-revert"
                    )
        if (
            obs.should_trigger_proactive
            and not self.manager.is_busy
            and not self.manager.is_speaking_playback()
            and (self._banter_task is None or self._banter_task.done())
        ):
            await self.manager.start_proactive_vision_turn(
                reason=obs.proactive_reason,
                cues=obs.proactive_cues,
                escalate_media=obs.escalate_media,
            )

    async def process_mic_pcm16(self, pcm: bytes) -> None:
        assert self.manager is not None
        if self._cal_active:
            self._cal_buf.extend(pcm)
            if pcm:
                samples = (
                    np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32)
                    / 32768.0
                )
                if len(samples):
                    await self.emit(
                        {
                            "type": "vad_rms",
                            "rms": round(float(np.sqrt(np.mean(samples * samples))), 5),
                            "speaking": False,
                        }
                    )
            if len(self._cal_buf) >= self._cal_target_bytes:
                self._cal_active = False
                raw_cal = bytes(self._cal_buf)
                self._cal_buf.clear()
                cal = calibrate_noise_floor(raw_cal, sample_rate=16000)
                self._vad_cfg.rms_threshold = cal["rms_threshold"]
                self._vad_cfg.barge_in_rms_multiplier = cal["barge_in_rms_multiplier"]
                self._vad_cfg.silero_barge_in_threshold = cal["silero_barge_in_threshold"]
                self.vad.forget_echo_level()
                await self.emit({"type": "room_calibrated", **cal})
            return

        if self._ptt_active:
            if len(self._ptt_buf) < _MAX_PTT_BYTES:
                self._ptt_buf.extend(pcm[: max(0, _MAX_PTT_BYTES - len(self._ptt_buf))])
            if pcm:
                samples = (
                    np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2").astype(np.float32)
                    / 32768.0
                )
                if len(samples):
                    await self.emit(
                        {
                            "type": "vad_rms",
                            "rms": round(float(np.sqrt(np.mean(samples * samples))), 5),
                            "speaking": True,
                        }
                    )
            return

        if self.audio_env == "ptt":
            return

        audible = self.manager.is_audio_playing(grace_ms=self._vad_cfg.barge_in_grace_ms)
        for vad_ev in self.vad.push_pcm16(pcm, speaking_playback=audible):
            if vad_ev.kind == "rms":
                await self.emit(
                    {"type": "vad_rms", "rms": vad_ev.rms, "speaking": self.vad.is_speaking}
                )
            elif vad_ev.kind == "soft_duck":
                self.bridge.set_duck_gain(0.22)
                await self.emit({"type": "soft_duck", "gain": 0.22, "rms": vad_ev.rms})
            elif vad_ev.kind == "soft_duck_release":
                self.bridge.set_duck_gain(1.0)
                await self.emit({"type": "soft_duck_release", "rms": vad_ev.rms})
            elif vad_ev.kind == "speech_start":
                self.bridge.set_duck_gain(1.0)
                await self.emit({"type": "vad_speech_start", "rms": vad_ev.rms})
                if self.manager.is_audio_playing(grace_ms=0):
                    await self._cancel_banter()
                    await self.manager.abort_active_turn(reason="vad_barge_in")
            elif vad_ev.kind == "speech_confirmed":
                await self._cancel_banter()
                if self.manager.is_busy or self.manager.is_audio_playing(grace_ms=0):
                    await self.manager.abort_active_turn(reason="vad_barge_in")
            elif vad_ev.kind == "speech_discarded":
                await self.emit({"type": "vad_speech_discarded", "duration_ms": vad_ev.duration_ms})
            elif vad_ev.kind == "turn_incomplete":
                await self.emit(
                    {
                        "type": "vad_turn_incomplete",
                        "duration_ms": vad_ev.duration_ms,
                        "smart_turn_prob": vad_ev.smart_turn_prob,
                    }
                )
            elif vad_ev.kind == "utterance_ready":
                await self._cancel_banter()
                await self.emit(
                    {
                        "type": "vad_utterance_ready",
                        "duration_ms": vad_ev.duration_ms,
                        "smart_turn_prob": vad_ev.smart_turn_prob,
                    }
                )
                await self.manager.start_audio_turn(
                    vad_ev.pcm16,
                    sample_rate=16000,
                    vad_endpoint_ms=vad_ev.trailing_silence_ms,
                )

    async def _init_runtime(self) -> None:
        """Warm heylook model cache if needed, load starting character, and construct TurnManager."""
        s = self._s
        cfg = s.config
        if cfg.tts.backend == "heylook_audio":
            await s.model_info._ensure_model_info(cfg.tts.model)

        start_load: LoadedCharacter | None = None
        for start_key in (
            str(self._ws.query_params.get("character_id") or ""),
            cfg.orchestrator.default_persona,
            "teacher",
        ):
            start_load = await s.characters._load_character(start_key)
            if start_load is not None:
                break
        assert start_load is not None, "the built-in teacher persona always resolves"

        self.character_id = start_load.char_id
        self.character_version_id = start_load.version_id
        self.portrait_sha256 = start_load.portrait_sha256
        self._base_load = start_load
        self._initial_portrait_b64 = start_load.portrait_b64
        self._initial_tts_model = start_load.tts_model or cfg.tts.model or None
        self._initial_tts_voice = start_load.voice

        init_geom = s.model_info._active_vision_geometry()
        self.manager = TurnManager(
            llm=s.llm,
            stt=s.clients["stt"],
            tts=s.clients["tts"],
            renderer=self.renderer,
            emit=self.emit,
            persona=start_load.persona,
            thinking_enabled=cfg.heylook.thinking_enabled,
            thinking_budget_tokens=cfg.heylook.thinking_budget_tokens,
            reasoning_effort=cfg.heylook.reasoning_effort,
            thinking_max_wait_seconds=cfg.heylook.thinking_max_wait_seconds,
            vision_enabled=False,
            vision_mode="off",
            vision_observer=self.vision_observer,
            audio_observer=s.shared_audio_observer,
            chunking_enabled=cfg.orchestrator.chunking_enabled,
            first_chunk_min_chars=cfg.orchestrator.first_chunk_min_chars,
            chunk_min_chars=cfg.orchestrator.chunk_min_chars,
            chunk_max_chars=cfg.orchestrator.chunk_max_chars,
            show_inpaint_box=cfg.renderer.show_inpaint_box,
            model=cfg.heylook.model or None,
            tts_model=self._initial_tts_model,
            tts_voice=self._initial_tts_voice,
            tts_instruct_policy=s.model_info._tts_instruct_policy,
            tts_prosody_policy=s.model_info._tts_prosody_policy,
            tts_decoupled_sampling_policy=s.model_info._tts_decoupled_sampling_policy,
            tts_strip_decoupled_overrides_policy=s.model_info._tts_strip_decoupled_overrides,
            config_tts_subtalker_temperature=cfg.tts.subtalker_temperature,
            max_tokens=cfg.heylook.max_tokens,
            temperature=cfg.heylook.temperature,
            top_p=cfg.heylook.top_p,
            top_k=cfg.heylook.top_k,
            min_p=cfg.heylook.min_p,
            presence_penalty=cfg.heylook.presence_penalty,
            layer_contrast=cfg.heylook.layer_contrast,
            max_spoken_chars=cfg.orchestrator.max_spoken_chars,
            dumb_mode=bool(start_load.persona.dumb_mode),
            dynamic_emotion_instruct=cfg.tts.dynamic_emotion_instruct,
            fallback_tts_model=cfg.tts.model or None,
            fallback_tts_voice=cfg.tts.voice or None,
            on_turn_finished=self.conversation.record_turn,
            on_turn_metrics_late=self.conversation.record_late_metrics,
            memories_provider=self._memories_for_turn,
            on_before_turn_start=s.dreamer.abort_active,
            avatar_portrait_b64=self._initial_portrait_b64,
            avatar_awareness_mode=cfg.vision.avatar_awareness_mode,
            vision_geometry=init_geom,
            ambient_vision_max_tokens=cfg.vision.ambient_max_tokens,
            detail_vision_max_tokens=cfg.vision.detail_max_tokens,
            avatar_portrait_max_tokens=cfg.vision.avatar_portrait_max_tokens,
            speculative_warm_on_stt=cfg.vision.speculative_warm_on_stt,
            allow_video_bursts=cfg.vision.allow_video_bursts,
            video_burst_fps=cfg.vision.video_burst_fps,
            video_burst_max_frames=cfg.vision.video_burst_max_frames,
            video_burst_max_tokens=cfg.vision.video_burst_max_tokens,
            video_burst_max_edge=cfg.vision.video_burst_max_edge,
            max_retained_media_turns=cfg.vision.max_retained_media_turns,
        )
        self._apply_resolved(
            self._resolve_settings(start_load, with_overrides=True), persona="if_changed"
        )
        try:
            stale_cutoff = (datetime.now(timezone.utc) - timedelta(minutes=35)).isoformat()
            s.repo.purge_ephemeral_sessions(
                exclude_session_ids=s.calls.active_and_closing_db_session_ids(),
                older_than_iso=stale_cutoff,
            )
        except Exception as exc:
            logger.debug("Lazy stale ephemeral purge skipped: %s", exc)
        await self._try_resume_conversation()

    async def _try_resume_conversation(self) -> None:
        """If the client passed `resume_session_id` after a drop, rehydrate SQLite turn history."""
        assert self.manager is not None
        s = self._s
        cfg = s.config
        resume_id = str(self._ws.query_params.get("resume_session_id") or "").strip()
        if not resume_id:
            return
        await s.calls.wait_db_session_closed(resume_id, timeout=2.0)
        if s.calls.has_active_db_session(resume_id):
            return
        prior = s.repo.get_session(resume_id)
        if prior is None:
            return
        if str(prior.get("profile_id") or "") != self.profile_id:
            return
        if str(prior.get("character_id") or "") != str(self.character_id or ""):
            return
        raw_ended = prior.get("ended_at")
        if not raw_ended:
            return
        try:
            ended_dt = datetime.fromisoformat(str(raw_ended))
            if ended_dt.tzinfo is None:
                ended_dt = ended_dt.replace(tzinfo=timezone.utc)
            age_s = (datetime.now(timezone.utc) - ended_dt).total_seconds()
            if age_s > 1800.0:
                return
        except ValueError:
            return
        if not s.repo.reopen_session(resume_id):
            return
        prior_turns = s.repo.list_session_turns(resume_id)
        restored = self.manager.restore_history(prior_turns)
        completed_cnt = sum(
            1
            for t in prior_turns
            if t.get("status") == "completed"
            and t.get("trigger_kind") in ("voice", "text", "ptt")
            and str(t.get("user_text") or "").strip()
        )
        self.conversation.attach_resumed(
            db_session_id=resume_id,
            ephemeral=bool(prior.get("ephemeral", 1)),
            recorded_turns=len(prior_turns),
            completed_turns=completed_cnt,
        )
        self._was_resumed = True
        self._resumed_turns = restored
        self.conversation.update_db_session(
            transport_mode="ws_pts",
            active_llm_model=self.manager.model or cfg.heylook.model or "",
            active_tts_model=self.manager.tts_model or self._initial_tts_model or "",
        )

    async def run(self) -> None:
        """Execute the full WebSocket session lifecycle with guaranteed cleanup."""
        s = self._s
        cfg = s.config
        await self._init_runtime()
        assert self.manager is not None

        s.calls.register(self.session_id, self)
        try:
            await self.renderer.connect(
                self.manager.on_renderer_frame,
                on_idle_clip=self.manager.on_renderer_idle_clip,
            )
        except Exception as exc:
            s.calls.unregister(self.session_id)
            if self.conversation.db_session_created:
                self.conversation.end(skip_dream=True)
            await self.emit({"type": "error", "message": f"Renderer connection failed: {exc}"})
            await self._ws.close()
            return

        if self.conversation.save_conversations:
            self.conversation.ensure_db_session()

        prof: RuntimeProfile | None = s.runtime_state.get("profile")
        await self.emit(
            {
                "type": "session_ready",
                "session_id": self.session_id,
                "resumed": self._was_resumed,
                "resumed_turns": self._resumed_turns,
                "webrtc_available": bool(cfg.orchestrator.prefer_webrtc and s.webrtc.available),
                "webrtc_video_encoder": s.webrtc.video_encoder_name,
                **self.session_config_fields(),
                "loading_model": s.runtime_state.get("loading_model"),
                "drift_reasons": prof.drift_reasons if prof is not None else [],
                "backends": {
                    "llm": cfg.heylook.backend,
                    "stt": cfg.stt.backend,
                    "tts": cfg.tts.backend,
                    "vad": cfg.vad.backend,
                    "renderer": cfg.renderer.backend,
                },
            }
        )
        skip_dream_on_exit = False
        try:
            try:
                await self.renderer.configure(
                    persona_id=self.manager.persona.id,
                    portrait_b64=self._initial_portrait_b64,
                    show_inpaint_box=self.manager.show_inpaint_box,
                )
                self.manager.schedule_system_prewarm()
            except Exception as exc:
                await self.emit({"type": "error", "message": f"Renderer setup failed: {exc}"})
                await self._ws.close()
                return

            while True:
                raw = await self._ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await self.emit({"type": "error", "message": "Invalid JSON WebSocket message"})
                    continue
                if not isinstance(msg, dict):
                    await self.emit({"type": "error", "message": "WebSocket payload must be a JSON object"})
                    continue
                await self._handle_message(msg)
        except WebSocketDisconnect as exc:
            if exc.code == 1012:
                skip_dream_on_exit = True
        except asyncio.CancelledError:
            skip_dream_on_exit = True
            raise
        finally:
            await self._cleanup(skip_dream=skip_dream_on_exit)

    async def _cleanup(self, *, skip_dream: bool = False) -> None:
        self.disconnected = True
        self._cancel_reflex_revert()
        if self._vision_worker_task is not None and not self._vision_worker_task.done():
            self._vision_worker_task.cancel()
            try:
                await self._vision_worker_task
            except asyncio.CancelledError:
                pass
        closing_db_sid = self.conversation.db_session_id if self.conversation.db_session_created else ""
        self._s.calls.mark_db_session_closing(closing_db_sid)
        self._s.calls.unregister(self.session_id)
        if self.manager is not None:
            self.manager.set_media_bridge(None)
        # Each step runs even if an earlier one fails, and the conversation is closed
        # (row ended, memory pass) even if cleanup is cancelled partway at shutdown.
        try:
            for step_name, step in (
                ("banter", self._cancel_banter),
                ("webrtc", lambda: self._s.webrtc.close_session(self.session_id)),
                (
                    "turn abort",
                    lambda: self.manager.abort_active_turn(reason="disconnect", notify=False)
                    if self.manager is not None
                    else asyncio.sleep(0),
                ),
                ("renderer", self.renderer.aclose),
            ):
                try:
                    await step()
                except Exception:
                    logger.exception(
                        "Call cleanup step %r failed session=%s", step_name, self.session_id
                    )
        finally:
            try:
                self.conversation.end(
                    skip_dream=bool(skip_dream or self._s.runtime_state.get("shutting_down"))
                )
            finally:
                self._s.calls.unmark_db_session_closing(closing_db_sid)

    # ── WebSocket message dispatch ────────────────────────────────────────

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        mtype = msg.get("type")
        if mtype == "text_turn":
            await self._handle_text_turn(msg)
        elif mtype == "banter_turn":
            await self._handle_banter_turn(msg)
        elif mtype == "soundboard_sfx":
            await self._handle_soundboard_sfx(msg)
        elif mtype == "audio_pcm":
            await self._handle_audio_pcm(msg)
        elif mtype == "ptt_start":
            await self._handle_ptt_start()
        elif mtype == "ptt_end":
            await self._handle_ptt_end()
        elif mtype == "start_calibrate_room":
            await self._handle_start_calibrate_room(msg)
        elif mtype == "cancel_calibrate_room":
            self._cal_active = False
            self._cal_buf.clear()
        elif mtype == "calibrate_room":
            await self._handle_calibrate_room(msg)
        elif mtype == "webcam_frame":
            self._handle_webcam_frame(msg)
        elif mtype == "show_and_tell":
            await self._handle_show_and_tell(msg)
        elif mtype == "abort":
            await self._cancel_banter()
            assert self.manager is not None
            await self.manager.abort_active_turn(reason="manual_interrupt")
        elif mtype == "client_turn_timing":
            self._handle_client_turn_timing(msg)
        elif mtype == "reset_history":
            await self._cancel_banter()
            await self._start_new_conversation("reset")
        elif mtype == "set_config":
            await self._handle_set_config(msg)

    async def _handle_text_turn(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        text = (msg.get("text") or "").strip()
        if text:
            await self._cancel_banter()
            await self.manager.start_text_turn(text)

    async def _handle_soundboard_sfx(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        clean_sfx = str(msg.get("sfx") or "").strip().lower()[:32]
        if clean_sfx:
            await self.emit({"type": "soundboard_played", "sfx": clean_sfx})
            if bool(msg.get("react")) and not self.manager.is_busy:
                await self.manager.start_text_turn(build_sfx_cue(clean_sfx))

    async def _handle_audio_pcm(self, msg: dict[str, Any]) -> None:
        pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=256 * 1024)
        if pcm is None:
            await self.emit({"type": "error", "message": "Invalid or oversized audio_pcm frame"})
            return
        await self.process_mic_pcm16(pcm)

    async def _handle_ptt_start(self) -> None:
        assert self.manager is not None
        await self._cancel_banter()
        self._cal_active = False
        self._cal_buf.clear()
        self._ptt_active = True
        self._ptt_buf.clear()
        self.vad.reset()
        if self.manager.is_busy or self.manager.is_speaking_playback(grace_ms=0):
            await self.manager.abort_active_turn(reason="ptt_barge_in")

    async def _handle_ptt_end(self) -> None:
        assert self.manager is not None
        self._ptt_active = False
        pcm = bytes(self._ptt_buf)
        self._ptt_buf.clear()
        if len(pcm) >= 3200:
            await self.manager.start_audio_turn(pcm, sample_rate=16000, trigger_kind="ptt")

    async def _handle_start_calibrate_room(self, msg: dict[str, Any]) -> None:
        try:
            raw_dur = int(msg.get("duration_ms") or 1500)
        except (TypeError, ValueError):
            raw_dur = 1500
        dur_ms = max(400, min(5000, raw_dur))
        self._cal_target_bytes = int(16000 * 2 * (dur_ms / 1000.0))
        self._cal_buf.clear()
        self._cal_active = True
        await self.emit({"type": "calibration_started", "duration_ms": dur_ms})

    async def _handle_calibrate_room(self, msg: dict[str, Any]) -> None:
        pcm = _decode_ws_pcm(msg.get("pcm16_b64"), max_bytes=512 * 1024)
        if pcm is None:
            await self.emit(
                {"type": "error", "message": "Invalid or oversized calibrate_room payload"}
            )
            return
        try:
            sr = int(msg.get("sample_rate") or 16000)
        except (TypeError, ValueError):
            await self.emit({"type": "error", "message": "Invalid calibrate_room sample_rate"})
            return
        if sr <= 0:
            sr = 16000
        if pcm and sr != 16000:
            pcm = resample_pcm16_bytes(pcm, sr, 16000)
        cal = calibrate_noise_floor(pcm, sample_rate=16000)
        self._vad_cfg.rms_threshold = cal["rms_threshold"]
        self._vad_cfg.barge_in_rms_multiplier = cal["barge_in_rms_multiplier"]
        self._vad_cfg.silero_barge_in_threshold = cal["silero_barge_in_threshold"]
        self.vad.forget_echo_level()
        logger.info(
            "Room calibrated session=%s ambient_db=%.1f rms_threshold=%.5f mult=%.2f",
            self.session_id,
            cal["ambient_db"],
            cal["rms_threshold"],
            cal["barge_in_rms_multiplier"],
        )
        await self.emit({"type": "room_calibrated", **cal})

    def _handle_webcam_frame(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        b64 = msg.get("jpeg_b64") or ""
        self.manager.update_webcam_frame(b64, is_detail=bool(msg.get("detail")))
        self.vision_observer.push_frame(b64)
        if (
            b64
            and self.manager.vision_enabled
            and self.manager.vision_mode != "off"
            and not (
                self._session_pause_classifier_during_speech
                and self.manager.is_audio_playing(grace_ms=0)
            )
        ):
            self._vision_inbox["b64"] = b64
            self._vision_wakeup.set()
            if self._vision_worker_task is None or self._vision_worker_task.done():
                self._vision_worker_task = spawn(self._vision_worker(), name="vision-worker")

    async def _handle_show_and_tell(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        b64 = msg.get("jpeg_b64") or ""
        prompt_text = str(msg.get("text") or "").strip()
        vision_changed = False
        if not self.manager.vision_enabled:
            self.manager.vision_enabled = True
            vision_changed = True
            if self.manager.vision_mode == "off":
                self.manager.vision_mode = "smart_kv"
        if vision_changed:
            self.conversation.update_db_session(vision_mode=self.manager.vision_mode)
            await self.emit_config()
        await self._cancel_banter()
        await self.manager.start_show_and_tell_turn(
            jpeg_b64=b64 or None,
            prompt_text=prompt_text,
        )

    def _handle_client_turn_timing(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        timing_turn = str(msg.get("turn_id") or "")
        for key, field in (
            ("first_frame_ms", "client_first_frame_ms"),
            ("playback_end_ms", "client_playback_end_ms"),
        ):
            val = msg.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val < 600_000:
                self.manager.record_client_timing(timing_turn, field, float(val))
        for key, field in (
            ("rtc_audio_jitter_ms", "client_rtc_audio_jitter_ms"),
            ("rtc_video_jitter_ms", "client_rtc_video_jitter_ms"),
        ):
            val = msg.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val < 60_000:
                self.manager.record_turn_value(timing_turn, field, float(val))

    async def _handle_banter_turn(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None and self._base_load is not None
        s = self._s
        mgr = self.manager
        partner_id = str(msg.get("partner_character_id") or "").strip()
        topic = str(msg.get("topic") or "").strip()
        try:
            raw_rounds = int(msg.get("rounds") or 2)
        except (TypeError, ValueError):
            raw_rounds = 2
        rounds = max(1, min(4, raw_rounds))
        partner_char = s.repo.get_character(partner_id) if partner_id else None
        partner_persona = s.repo.to_persona(partner_char["id"]) if partner_char else None
        host_id = self.character_id or mgr.persona.id
        if partner_char is None or partner_persona is None:
            await self.emit({"type": "error", "message": f"Banter partner not found: {partner_id}"})
            return
        if partner_char["id"] == host_id:
            await self.emit({"type": "error", "message": "Pick a different co-host character for banter"})
            return

        self._cancel_reflex_revert()
        await self._cancel_banter()
        partner_load = await s.characters._load_character(partner_char["id"], model_id=mgr.model)
        if partner_load is None:
            await self.emit({"type": "error", "message": f"Banter partner not found: {partner_id}"})
            return

        host_ver_id = self.character_version_id
        host_portrait_sha = self.portrait_sha256
        host_custom_portrait_b64 = self.custom_portrait_b64
        host_portrait_b64: str | None = host_custom_portrait_b64
        if host_portrait_b64 is None and host_portrait_sha:
            raw_hp = s.blobs.read_bytes(str(host_portrait_sha))
            if raw_hp is not None:
                host_portrait_b64 = base64.b64encode(raw_hp).decode("ascii")
        host_snapshot = self._base_load.model_copy(
            update={"portrait_sha256": host_portrait_sha, "portrait_b64": host_portrait_b64}
        )
        host_persona = host_snapshot.persona
        partner_persona = partner_load.persona

        async def _activate_banter_speaker(
            load: LoadedCharacter, role_label: str, round_idx: int
        ) -> None:
            await self._apply_character(
                load, keep_overrides=(role_label == "host"), temporary=True
            )
            await self.emit(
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

        async def _wait_for_playback_drain(*, max_wait_s: float = 15.0) -> None:
            deadline = time.monotonic() + max_wait_s
            while (
                not self.disconnected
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
                        prev = mgr.last_assistant_reply.strip()
                        cue = build_banter_cue(
                            other_name=host_persona.name,
                            previous_line="" if (idx == 0 and topic) else prev,
                            topic=topic if idx == 0 else "",
                        )
                        await mgr.start_banter_turn(
                            cue, assistant_history_prefix=f"[{partner_persona.name}] "
                        )
                    else:
                        await _activate_banter_speaker(host_snapshot, "host", idx)
                        prev = mgr.last_assistant_reply.strip()
                        cue = build_banter_cue(
                            other_name=partner_persona.name, previous_line=prev
                        )
                        await mgr.start_banter_turn(
                            cue, assistant_history_prefix=f"[{host_persona.name}] "
                        )
                    turn_metrics = await mgr.wait_active_turn()
                    if turn_metrics is not None and turn_metrics.aborted:
                        banter_cancelled = True
                        break
                    await _wait_for_playback_drain()
            except asyncio.CancelledError:
                banter_cancelled = True
                await mgr.abort_active_turn(reason="banter_cancelled")
                raise
            except Exception as exc:
                banter_cancelled = True
                logger.exception("Banter stopped by an error")
                if not self.disconnected:
                    await self.emit({"type": "error", "message": f"Banter stopped: {exc}"})
            finally:
                self.custom_portrait_b64 = host_custom_portrait_b64
                self._set_character_state(host_snapshot, keep_overrides=True, temporary=True)
                restored: LoadedCharacter = host_snapshot

                if not self.disconnected and not banter_cancelled:
                    try:
                        await _wait_for_playback_drain(max_wait_s=5.0)
                    except Exception as exc:
                        logger.debug("Banter playback drain error: %s", exc)

                if host_id:
                    try:
                        refreshed_host = s.repo.get_character(str(host_id))
                        if (
                            refreshed_host is not None
                            and refreshed_host["active_version_id"] != host_ver_id
                        ):
                            fresh = await s.characters._load_character(
                                str(host_id), model_id=mgr.model
                            )
                            if fresh is not None:
                                self._set_character_state(fresh, keep_overrides=True)
                                restored = fresh
                    except Exception as exc:
                        logger.warning(
                            "Failed to refresh edited host after banter char=%s: %s",
                            host_id,
                            exc,
                        )

                if not self.disconnected:
                    try:
                        if host_custom_portrait_b64:
                            await self._show_portrait(
                                mgr.persona.id, host_custom_portrait_b64, host_portrait_sha
                            )
                        else:
                            await self._show_portrait(
                                mgr.persona.id, restored.portrait_b64, restored.portrait_sha256
                            )
                    except Exception as exc:
                        logger.warning(
                            "Failed to restore host renderer pose after banter: %s", exc
                        )
                    await self.emit(
                        {
                            "type": "banter_complete",
                            "restored_character_id": host_id,
                            "restored_persona": mgr.persona.id,
                        }
                    )
                    await self.emit_config()

        self._banter_task = spawn(_run_banter_relay(), name="banter-relay")

    async def _handle_set_config(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None and self._base_load is not None
        s = self._s
        cfg = s.config
        mgr = self.manager
        config_error = False
        prompt_baseline = self._prompt_inputs()
        try:
            self._apply_sampler_and_thinking_config(msg)
            self._apply_vision_and_chunking_config(msg)
            if "show_inpaint_box" in msg:
                mgr.show_inpaint_box = bool(msg["show_inpaint_box"])
                await self.renderer.configure(show_inpaint_box=mgr.show_inpaint_box)
            if "audio_env" in msg and str(msg["audio_env"]) in _AUDIO_ENV_PRESETS:
                env_name = str(msg["audio_env"])
                self.audio_env = env_name
                for k, v in _AUDIO_ENV_PRESETS[env_name].items():
                    if env_name == "speakers" and cfg.is_explicit("vad", k):
                        setattr(self._vad_cfg, k, getattr(cfg.vad, k))
                    else:
                        setattr(self._vad_cfg, k, v)
                self.vad.forget_echo_level()
                self.conversation.update_db_session(audio_env_preset=env_name)
                logger.info("Updated audio_env=%s session=%s", env_name, self.session_id)
            if "save_conversations" in msg:
                self.conversation.set_save_conversations(bool(msg["save_conversations"]))
            if "dumb_mode" in msg:
                self._call_modes.dumb_mode = bool(msg["dumb_mode"])
                mgr.dumb_mode = self._call_modes.dumb_mode
            if "dynamic_emotion_instruct" in msg:
                mgr.dynamic_emotion_instruct = bool(msg["dynamic_emotion_instruct"])

            # Character switch clears overrides BEFORE persona/voice fields in the same message.
            char_lookup = msg.get("character_id") or msg.get("persona_id")
            if char_lookup:
                self._cancel_reflex_revert()
                await self._cancel_banter()
                next_load = await s.characters._load_character(str(char_lookup), model_id=mgr.model)
                if next_load is not None:
                    if next_load.char_id != self.character_id:
                        self._call_overrides.clear()
                        self.custom_portrait_b64 = None
                        await self._start_new_conversation(
                            "character_switch",
                            next_character=next_load,
                            explicit_keys=msg.keys(),
                        )
                    else:
                        await self._apply_character(
                            next_load,
                            keep_overrides=True,
                            explicit_keys=msg.keys(),
                            portrait="if_changed",
                        )
                    prompt_baseline = self._prompt_inputs()

            self._apply_persona_and_voice_fields(msg)
            await self._apply_tts_model_switch(msg)

            if (
                "portrait_b64" in msg
                and isinstance(msg["portrait_b64"], str)
                and msg["portrait_b64"].strip()
            ):
                self._cancel_reflex_revert()
                raw_p, _ = _decode_data_url(msg["portrait_b64"])
                custom_b64 = base64.b64encode(raw_p).decode("ascii")
                await self.renderer.configure(portrait_b64=custom_b64)
                mgr.set_avatar_portrait(custom_b64)
                self.custom_portrait_b64 = custom_b64

            await self._apply_llm_model_switch(msg)
        except (TypeError, ValueError) as exc:
            config_error = True
            await self.emit({"type": "error", "message": f"Invalid config value: {exc}"})

        if not config_error:
            reset_keys = ["temperature"] if msg.get("reset_samplers") else []
            for live_key in reset_keys:
                self._call_overrides.set(live_key, getattr(mgr, live_key), chosen=False)
            for live_key in LIVE_OVERRIDE_FIELDS:
                if live_key in msg:
                    self._call_overrides.set(live_key, getattr(mgr, live_key))

        banter_active = self._banter_task is not None and not self._banter_task.done()
        if not banter_active:
            if settings_keys(msg.keys()):
                self._apply_resolved(
                    self._resolve_settings(self._base_load, with_overrides=True),
                    persona="if_changed",
                )
            if not config_error and self._prompt_inputs() != prompt_baseline:
                mgr.schedule_system_prewarm()
        await self.emit_config()

    def _apply_sampler_and_thinking_config(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        cfg = self._s.config
        mgr = self.manager
        if "reset_samplers" in msg:
            mode = msg["reset_samplers"]
            if mode == "config":
                mgr.thinking_enabled = cfg.heylook.thinking_enabled
                mgr.thinking_budget_tokens = cfg.heylook.thinking_budget_tokens
                mgr.reasoning_effort = cfg.heylook.reasoning_effort
                mgr.thinking_max_wait_seconds = cfg.heylook.thinking_max_wait_seconds
                mgr.max_tokens = cfg.heylook.max_tokens
                mgr.temperature = cfg.heylook.temperature
                mgr.top_p = cfg.heylook.top_p
                mgr.top_k = cfg.heylook.top_k
                mgr.min_p = cfg.heylook.min_p
                mgr.presence_penalty = cfg.heylook.presence_penalty
                mgr.layer_contrast = cfg.heylook.layer_contrast
                mgr.first_chunk_min_chars = cfg.orchestrator.first_chunk_min_chars
                mgr.chunk_min_chars = cfg.orchestrator.chunk_min_chars
                mgr.chunk_max_chars = cfg.orchestrator.chunk_max_chars
                self._session_vision_max_edge = cfg.orchestrator.vision_max_edge
            elif mode:
                mgr.temperature = None
                mgr.top_p = None
                mgr.top_k = None
                mgr.min_p = None
                mgr.presence_penalty = None
                mgr.layer_contrast = None
                mgr.max_tokens = None

        if "thinking_enabled" in msg:
            mgr.thinking_enabled = bool(msg["thinking_enabled"])
        if "thinking_budget_tokens" in msg:
            val = _parse_opt_int(msg["thinking_budget_tokens"], lo=0, hi=8192)
            if val is not None:
                mgr.thinking_budget_tokens = val
        if "reasoning_effort" in msg:
            val = msg["reasoning_effort"]
            mgr.reasoning_effort = str(val).strip() if val else None
        if "thinking_max_wait_seconds" in msg:
            mgr.thinking_max_wait_seconds = _parse_opt_float(
                msg["thinking_max_wait_seconds"], lo=0.1, hi=120.0
            )
        if "max_tokens" in msg:
            mgr.max_tokens = _parse_opt_int(msg["max_tokens"], lo=16, hi=8192)
        if "temperature" in msg:
            mgr.temperature = _parse_opt_float(msg["temperature"], lo=0.0, hi=2.0)
        if "top_p" in msg:
            mgr.top_p = _parse_opt_float(msg["top_p"], lo=0.0, hi=1.0)
        if "top_k" in msg:
            mgr.top_k = _parse_opt_int(msg["top_k"], lo=0, hi=1000)
        if "min_p" in msg:
            mgr.min_p = _parse_opt_float(msg["min_p"], lo=0.0, hi=1.0)
        if "presence_penalty" in msg:
            mgr.presence_penalty = _parse_opt_float(msg["presence_penalty"], lo=0.0, hi=2.0)
        if "layer_contrast" in msg:
            mgr.layer_contrast = _parse_opt_float(msg["layer_contrast"], lo=0.0, hi=2.0)
        if "tts_prosody" in msg:
            raw_p = msg["tts_prosody"]
            if raw_p is None:
                mgr.tts_prosody = {}
            elif isinstance(raw_p, dict):
                _p_ok, p_axes, p_lo, p_hi, p_cap = self._s.model_info._tts_prosody_policy(
                    mgr.tts_model
                )
                mgr.tts_prosody = sanitize_prosody_weights(
                    raw_p,
                    allowed_axes=p_axes if p_axes else None,
                    weight_min=p_lo,
                    weight_max=p_hi,
                    max_axes=p_cap,
                )
            else:
                raise ValueError("tts_prosody must be an object or null")

    def _apply_vision_and_chunking_config(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        mgr = self.manager
        if "vision_mode" in msg:
            req_vm = str(msg["vision_mode"] or "off").strip().lower()
            if req_vm == "smart":
                req_vm = "smart_kv"
            if req_vm not in VISION_MODES:
                raise ValueError(f"Unsupported vision_mode: {req_vm}")
            mgr.vision_mode = req_vm
            if "vision_enabled" not in msg:
                mgr.vision_enabled = req_vm != "off"
            self.conversation.update_db_session(vision_mode=req_vm)
        if "vision_enabled" in msg:
            mgr.vision_enabled = bool(msg["vision_enabled"])
            if mgr.vision_enabled and mgr.vision_mode == "off":
                mgr.vision_mode = "smart_kv"
            elif not mgr.vision_enabled and "vision_mode" not in msg:
                mgr.vision_mode = "off"
            if not mgr.vision_enabled:
                self.vad.set_pause_scale(1.0)
            self.conversation.update_db_session(vision_mode=mgr.vision_mode)
        if "avatar_awareness_mode" in msg:
            req_aa = str(msg["avatar_awareness_mode"] or "auto").strip().lower()
            if req_aa not in ("auto", "system_media", "turn0_prefill", "mirror_pass", "off"):
                raise ValueError(f"Unsupported avatar_awareness_mode: {req_aa}")
            mgr.avatar_awareness_mode = req_aa
        if "pause_classifier_during_speech" in msg:
            self._session_pause_classifier_during_speech = bool(
                msg["pause_classifier_during_speech"]
            )
        if "vision_max_edge" in msg:
            edge = _parse_opt_int(msg["vision_max_edge"], lo=128, hi=2048)
            if edge is not None:
                self._session_vision_max_edge = edge
        if "chunking_enabled" in msg:
            mgr.chunking_enabled = bool(msg["chunking_enabled"])
        if "first_chunk_min_chars" in msg:
            val = _parse_opt_int(msg["first_chunk_min_chars"], lo=4, hi=400)
            if val is not None:
                mgr.first_chunk_min_chars = val
        if "chunk_min_chars" in msg:
            val = _parse_opt_int(msg["chunk_min_chars"], lo=4, hi=600)
            if val is not None:
                mgr.chunk_min_chars = val
        if "chunk_max_chars" in msg:
            val = _parse_opt_int(msg["chunk_max_chars"], lo=16, hi=1000)
            if val is not None:
                mgr.chunk_max_chars = val
        if mgr.chunk_max_chars < max(mgr.first_chunk_min_chars, mgr.chunk_min_chars):
            mgr.chunk_max_chars = max(mgr.first_chunk_min_chars, mgr.chunk_min_chars)

    def _apply_persona_and_voice_fields(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        mgr = self.manager
        if "system_prompt" in msg and isinstance(msg["system_prompt"], str):
            self._call_overrides.set("system_prompt", msg["system_prompt"])
            mgr.set_persona(mgr.persona.model_copy(update={"system_prompt": msg["system_prompt"]}))
        if "tts_instruct" in msg:
            val = msg["tts_instruct"]
            clean_inst = str(val).strip() if val is not None else ""
            self._call_overrides.set("tts_instruct", clean_inst)
            mgr.set_persona(mgr.persona.model_copy(update={"tts_instruct": clean_inst}))
        if "tts_voice" in msg:
            val = msg["tts_voice"]
            clean_v = str(val).strip() if val else ""
            mgr.tts_voice = clean_v or None
            if clean_v:
                self._call_overrides.set("tts_voice", clean_v)
            else:
                self._call_overrides.unset("tts_voice")
        if "speech_speed" in msg:
            val = _parse_opt_float(msg["speech_speed"], lo=0.75, hi=1.35)
            if val is not None:
                self._call_overrides.set("speech_speed", val)
                mgr.set_persona(mgr.persona.model_copy(update={"speech_speed": val}))
        if "speech_pitch_semitones" in msg:
            val = _parse_opt_float(msg["speech_pitch_semitones"], lo=-6.0, hi=6.0)
            if val is not None:
                self._call_overrides.set("speech_pitch_semitones", val)
                mgr.set_persona(mgr.persona.model_copy(update={"speech_pitch_semitones": val}))
        if "voice_fx_preset" in msg:
            fx_val = str(msg["voice_fx_preset"] or "none").strip().lower()
            self._call_overrides.set("voice_fx_preset", fx_val)
            mgr.set_persona(mgr.persona.model_copy(update={"voice_fx_preset": fx_val}))

    async def _apply_tts_model_switch(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        if not (
            "tts_model" in msg
            and isinstance(msg["tts_model"], str)
            and msg["tts_model"].strip()
        ):
            return
        s = self._s
        mgr = self.manager
        if not s.access._is_admin_profile(self.profile):
            await self.emit(
                {"type": "error", "message": "Switching TTS models requires admin role"}
            )
            return
        new_tts = msg["tts_model"].strip()
        mgr.tts_model = new_tts
        self._call_overrides.set("tts_model", new_tts)
        self.conversation.update_db_session(active_tts_model=new_tts)
        if s.llm.supports_model_preload and s.config.tts.backend == "heylook_audio":
            await self.emit({"type": "model_loading", "model": new_tts, "kind": "tts"})
            try:
                _, loaded_now, elapsed_ms = await s.llm.ensure_model_loaded(new_tts, warm=True)
                await self.emit(
                    {
                        "type": "model_ready",
                        "model": new_tts,
                        "kind": "tts",
                        "loaded_now": loaded_now,
                        "elapsed_ms": round(elapsed_ms, 1),
                    }
                )
            except Exception as exc:
                await self.emit(
                    {"type": "error", "message": f"Failed to load TTS model {new_tts}: {exc}"}
                )
            tts_info = await s.model_info._ensure_model_info(new_tts)
            if tts_info is not None and mgr.tts_voice and mgr.tts_voice != "default":
                if tts_info.audio_voices:
                    by_lower = {v.lower(): v for v in tts_info.audio_voices}
                    matched_voice = by_lower.get(mgr.tts_voice.lower())
                    if matched_voice is not None:
                        mgr.tts_voice = matched_voice
                        if self._call_overrides.is_set("tts_voice"):
                            self._call_overrides.set("tts_voice", matched_voice)
                    else:
                        mgr.tts_voice = "default"
                        self._call_overrides.set("tts_voice", "default")
                else:
                    mgr.tts_voice = "default"
                    self._call_overrides.set("tts_voice", "default")

    async def _apply_llm_model_switch(self, msg: dict[str, Any]) -> None:
        assert self.manager is not None
        if not ("model" in msg and isinstance(msg["model"], str) and msg["model"].strip()):
            return
        s = self._s
        cfg = s.config
        mgr = self.manager
        if not s.access._is_admin_profile(self.profile):
            await self.emit(
                {"type": "error", "message": "Switching LLM models requires admin role"}
            )
            return
        new_model = msg["model"].strip()
        mgr.model = new_model
        self.conversation.update_db_session(active_llm_model=new_model)
        if s.llm.supports_model_preload:
            await self.emit({"type": "model_loading", "model": new_model, "kind": "llm"})
            try:
                _, loaded_now, elapsed_ms = await s.llm.ensure_model_loaded(
                    new_model,
                    warm=True,
                    warm_vision=s.model_info._supports_vision_model(new_model),
                )
                sw_prof = await resolve_runtime_profile(
                    cfg, llm=s.llm, model_override=new_model
                )
                s.runtime_state["profile"] = sw_prof
                if not cfg.is_explicit("heylook", "reasoning_effort"):
                    mgr.reasoning_effort = sw_prof.recommended_reasoning_effort
                if not cfg.is_explicit("orchestrator", "vision_max_edge"):
                    self._session_vision_max_edge = sw_prof.recommended_vision_max_edge
                sw_geom = s.model_info._active_vision_geometry(new_model)
                mgr.set_vision_geometry(sw_geom)
                await self.emit(
                    {
                        "type": "model_ready",
                        "model": new_model,
                        "kind": "llm",
                        "loaded_now": loaded_now,
                        "elapsed_ms": round(elapsed_ms, 1),
                        "vision_max_edge": self._session_vision_max_edge,
                        "vision_patch_align_px": sw_geom.patch_align_px,
                        "vision_min_pixels": sw_geom.min_pixels,
                        "supports_system_media": sw_geom.supports_system_media,
                        "supports_video": sw_geom.supports_video,
                        "reasoning_effort": mgr.reasoning_effort,
                    }
                )
            except Exception as exc:
                await self.emit(
                    {"type": "error", "message": f"Failed to load model {new_model}: {exc}"}
                )
