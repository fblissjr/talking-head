"""Core pipelined turn orchestrator: STT -> streaming LLM -> chunked TTS -> 4090 renderer.

Key properties:
- Overlapped streaming: TTS + 4090 rendering fire on the first speakable clause while
  the LLM is still generating, minimizing dead air.
- Instant barge-in abort: cancels in-flight LLM generation (including server-side
  DELETE /v1/requests/{id} to heylookitsanllm), flushes TTS queue, and aborts the
  4090 renderer for that turn_id.
- Full X-Ray observability: emits structured events + exact TurnMetrics timestamps
  at every boundary so the UI can show the entire pipeline live.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import OrderedDict
from typing import Any, Awaitable, Callable

from talking_head.audio_dsp import AudioDSPConfig, AudioDSPProcessor
from talking_head.background import ThrottledWarning
from talking_head.chunking import SpeechChunker, clean_for_speech, ends_sentence
from talking_head.clients.heylook import UNSET, LLMClient
from talking_head.clients.renderer_client import RendererClient
from talking_head.clients.stt import STTClient
from talking_head.clients.tts import (
    DECOUPLED_TTS_SAMPLING_KEYS,
    TTS_OVERRIDE_KEYS,
    HTTPTTSClient,
    TTSClient,
    sanitize_prosody_weights,
)
from talking_head.interfaces import VisionDecision, VisionObserver
from talking_head.orchestrator.decisions_audio import (
    AudioCueObservation,
    DecisionsAudioObserver,
    merge_caller_voice_cues,
    pcm16_active_rms,
)
from talking_head.orchestrator.decisions_vision import (
    DecisionsVisionObserver,
    DeixisDecision,
)
from talking_head.orchestrator.paralinguistic_voice import (
    ParalinguisticVoiceObserver,
    VoiceCueObservation,
)
from talking_head.orchestrator.tts_delivery import (
    TTSDelivery,
    resolve_tts_delivery as resolve_tts_delivery_plan,
)
from talking_head.orchestrator.vision_observer import VISION_MODES, SmartVisionObserver
from talking_head.prompts import (
    DUMB_VOICE_SPEED_FLOOR,
    DUMB_VOICE_SPEED_MULTIPLIER,
    PROACTIVE_PASS_TOKEN,
    MoodPrefixParser,
    build_avatar_portrait_label,
    build_proactive_cue,
    build_system_prompt,
    text_after_mood_tag,
)
from talking_head.protocol import (
    DEFAULT_PERSONAS,
    Persona,
    RenderedFrameEvent,
    RenderedIdleClipEvent,
    TurnMetrics,
)
from talking_head.vision_geometry import (
    VisionGeometry,
    prepare_aligned_jpeg_b64,
    strip_data_url_prefix,
)

EventSink = Callable[[dict[str, Any]], Awaitable[None]]
TurnFinishedCallback = Callable[[dict[str, Any]], Awaitable[None]]
# (turn_id, {metric field: value}) for timings that arrive after the turn was saved.
LateMetricsCallback = Callable[[str, dict[str, float]], None]

# Timings measured after the turn's text is done: delivery to the browser and what the browser
# reports. They may arrive before or after the turn is saved.
DELIVERY_METRIC_FIELDS: frozenset[str] = frozenset(
    {
        "delivery_first_frame_ms",
        "delivery_playback_end_ms",
        "client_first_frame_ms",
        "client_playback_end_ms",
        "client_rtc_audio_jitter_ms",
        "client_rtc_video_jitter_ms",
    }
)
# How many recent turns keep their clock for late timings. Reasoned: a reply plays out within a
# few turns, and a report about an older turn is too stale to trust.
_TURN_CLOCKS_KEPT = 16


class _TurnClock:
    """When a turn started (`_turn_t0`), when `turn_start` went to the browser, and whether
    its metrics row has been written."""

    __slots__ = ("t0", "turn_start_at", "saved")

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.turn_start_at: float | None = None
        self.saved = False

# Persona fields that only shape the voice. Changing them leaves the LLM's system prompt, and so
# a prewarmed prompt cache, untouched.
VOICE_ONLY_PERSONA_FIELDS: frozenset[str] = frozenset(
    {
        "voice",
        "voice_mode",
        "voice_ref_text",
        "tts_instruct",
        "tts_overrides",
        "tts_prosody",
        "speech_speed",
        "speech_pitch_semitones",
        "voice_fx_preset",
    }
)

logger = logging.getLogger(__name__)

# A reply is cut at the first sentence end past `max_spoken_chars`. Past this multiple of it,
# the reply is cut at the next clause even without a sentence end.
SPOKEN_HARD_CAP_FACTOR = 1.5
# How long an utterance interrupted before its reply began stays eligible to be merged with
# the caller's next utterance, and the silence inserted between the two when re-transcribing.
CARRY_MAX_AGE_S = 20.0

_DECODED_IDLE_CLIP_MAX_CACHE = 8
# Shared process-wide LRU cache of decoded WebRTC idle clips: pose_key -> (ping_pong, rgb_frames).
_DECODED_IDLE_CLIP_CACHE: OrderedDict[str, tuple[bool, list[Any]]] = OrderedDict()
_DECODED_IDLE_CLIP_INFLIGHT: dict[str, asyncio.Task[list[Any]]] = {}


def clear_decoded_idle_clip_cache() -> None:
    """Clear process-wide decoded WebRTC idle clip cache (primarily for tests)."""
    _DECODED_IDLE_CLIP_CACHE.clear()


async def _get_or_decode_idle_clip(clip: RenderedIdleClipEvent) -> list[Any]:
    """Decode `clip` off the event loop once and share the RGB frames across WebRTC bridges."""
    from talking_head.transport.webrtc import MediaSyncBridge

    key = clip.pose_key or ""
    if key and key in _DECODED_IDLE_CLIP_CACHE:
        _DECODED_IDLE_CLIP_CACHE.move_to_end(key)
        return _DECODED_IDLE_CLIP_CACHE[key][1]

    if not key:
        return await asyncio.to_thread(MediaSyncBridge.decode_idle_clip_frames, clip)

    inflight = _DECODED_IDLE_CLIP_INFLIGHT.get(key)
    if inflight is None:
        async def _decode_and_store() -> list[Any]:
            try:
                frames = await asyncio.to_thread(MediaSyncBridge.decode_idle_clip_frames, clip)
                _DECODED_IDLE_CLIP_CACHE[key] = (bool(clip.ping_pong), frames)
                _DECODED_IDLE_CLIP_CACHE.move_to_end(key)
                while len(_DECODED_IDLE_CLIP_CACHE) > _DECODED_IDLE_CLIP_MAX_CACHE:
                    _DECODED_IDLE_CLIP_CACHE.popitem(last=False)
                return frames
            finally:
                _DECODED_IDLE_CLIP_INFLIGHT.pop(key, None)

        inflight = asyncio.create_task(_decode_and_store())
        _DECODED_IDLE_CLIP_INFLIGHT[key] = inflight

    return await asyncio.shield(inflight)
CARRY_GAP_MS = 250
# Abort reasons that mean "the caller is still talking" (voice) or "still typing" (text).
_CARRY_ABORT_REASONS = frozenset({"vad_barge_in", "new_utterance"})
_CARRY_TEXT_ABORT_REASONS = frozenset({"new_text_turn"})
# A voice that fails is retried on the next turn: one failed request is usually a busy or
# restarting speech server, not a broken voice. After this many turns in a row it is left
# alone until the character is switched or saved again.
TTS_FAILED_VOICE_MAX_TURNS = 2
# WebRTC caption clock: poll interval, how long to wait for frames that never came once
# playback has drained, and how long the last caption stays up after the audio ends.
CAPTION_CLOCK_TICK_S = 0.04
CAPTION_CLOCK_SETTLE_S = 2.0
CAPTION_LINGER_S = 0.6


class TTSFailure(RuntimeError):
    """The character's voice could not be synthesised (after any fallback was tried)."""


# After an abort, heylook stops within a few tokens and still sends its usage and cache
# result; this bounds the wait for them (reasoned, not measured) so a stalled stream can't
# hold the turn.
LLM_TAIL_DRAIN_S = 2.0


def _record_llm_accounting(metrics: TurnMetrics, ev: Any) -> None:
    """Token counts and heylook's performance block (cache outcome, speed) for a turn."""
    if ev.kind == "usage":
        metrics.llm_prompt_tokens = int(ev.usage.get("input_tokens") or 0)
        metrics.llm_output_tokens = int(ev.usage.get("output_tokens") or 0)
        cache_read = ev.usage.get("cache_read_input_tokens")
        if cache_read is not None:
            metrics.llm_cache_read_tokens = int(cache_read)
    elif ev.kind == "performance":
        metrics.heylook_perf = ev.performance
        tps = ev.performance.get("generation_tps")
        if tps is None:
            tps = ev.performance.get("tokens_per_second")
        if tps is not None:
            metrics.llm_tok_per_sec = round(float(tps), 1)
        cache_info = ev.performance.get("cache")
        if isinstance(cache_info, dict):
            if cache_info.get("outcome") is not None:
                metrics.llm_cache_outcome = str(cache_info["outcome"])
            if cache_info.get("cause") is not None:
                metrics.llm_cache_cause = str(cache_info["cause"])
            if (
                metrics.llm_cache_read_tokens is None
                and cache_info.get("cached_tokens") is not None
            ):
                metrics.llm_cache_read_tokens = int(cache_info["cached_tokens"])
            v_cached = cache_info.get("vision_cached_images")
            if v_cached is None:
                v_cached = cache_info.get("vision_cached")
            if v_cached is not None:
                metrics.vision_cached = int(v_cached)
            v_total = cache_info.get("vision_total_images")
            if v_total is None:
                v_total = cache_info.get("vision_total")
            if v_total is not None:
                metrics.vision_total = int(v_total)


class TurnManager:
    def __init__(
        self,
        *,
        llm: LLMClient,
        stt: STTClient,
        tts: TTSClient,
        renderer: RendererClient,
        emit: EventSink,
        persona: Persona | None = None,
        thinking_enabled: bool = False,
        thinking_budget_tokens: int = 128,
        reasoning_effort: str | None = None,
        thinking_max_wait_seconds: float | None = None,
        vision_enabled: bool = False,
        vision_mode: str | None = None,
        vision_observer: VisionObserver | None = None,
        audio_observer: DecisionsAudioObserver | None = None,
        audio_probe_max_wait_s: float = 0.25,
        non_speech_reaction_cooldown_s: float = 12.0,
        non_speech_reaction_min_rms: float = 0.018,
        chunking_enabled: bool = True,
        first_chunk_min_chars: int = 24,
        chunk_min_chars: int = 40,
        chunk_max_chars: int = 160,
        show_inpaint_box: bool = False,
        model: str | None = None,
        tts_model: str | None = None,
        tts_voice: str | None = None,
        tts_instruct_policy: Callable[[str | None], tuple[bool, int]] | None = None,
        tts_prosody_policy: Callable[[str | None], tuple[bool, list[str], float, float, int]] | None = None,
        tts_decoupled_sampling_policy: Callable[[], bool] | None = None,
        tts_strip_decoupled_overrides_policy: Callable[[], bool] | None = None,
        config_tts_subtalker_temperature: float | None = None,
        tts_prosody: dict[str, float] | None = None,
        max_tokens: int | None = UNSET,
        temperature: float | None = UNSET,
        top_p: float | None = UNSET,
        top_k: int | None = UNSET,
        min_p: float | None = UNSET,
        presence_penalty: float | None = UNSET,
        layer_contrast: float | None = UNSET,
        max_spoken_chars: int = 0,
        dumb_mode: bool = False,
        dynamic_emotion_instruct: bool = False,
        fallback_tts_model: str | None = None,
        fallback_tts_voice: str | None = None,
        on_turn_finished: TurnFinishedCallback | None = None,
        on_turn_metrics_late: LateMetricsCallback | None = None,
        memories_provider: Callable[[], list[str]] | None = None,
        on_before_turn_start: Callable[[], Awaitable[Any]] | None = None,
        avatar_portrait_b64: str | None = None,
        avatar_awareness_mode: str = "auto",
        vision_geometry: VisionGeometry | None = None,
        ambient_vision_max_tokens: int = 128,
        detail_vision_max_tokens: int = 260,
        avatar_portrait_max_tokens: int = 144,
        speculative_warm_on_stt: bool = False,
        allow_video_bursts: bool = True,
        video_burst_fps: float = 2.0,
        video_burst_max_frames: int = 4,
        video_burst_max_tokens: int = 108,
        video_burst_max_edge: int = 384,
        max_retained_media_turns: int = 2,
    ) -> None:
        self._llm = llm
        self._stt = stt
        self._tts = tts
        self._renderer = renderer
        self._emit = emit

        self.persona: Persona = persona or DEFAULT_PERSONAS["dirk"].model_copy(deep=True)
        self.dumb_mode = dumb_mode
        self.dynamic_emotion_instruct = dynamic_emotion_instruct
        self.thinking_enabled = thinking_enabled
        self.thinking_budget_tokens = thinking_budget_tokens
        self.reasoning_effort = reasoning_effort
        self.thinking_max_wait_seconds = thinking_max_wait_seconds
        self.vision_enabled = vision_enabled
        if vision_mode is not None and vision_mode in VISION_MODES:
            self.vision_mode = vision_mode
        else:
            # `smart_kv` sends a frame only when the scene changes, which keeps the LLM's
            # prefix cache valid between frames. `show_and_tell` sends one every turn and
            # reprocesses the whole conversation each time, so it has to be asked for.
            self.vision_mode = "smart_kv" if vision_enabled else "off"
        self.vision_observer: VisionObserver = vision_observer or SmartVisionObserver()
        self.voice_observer: ParalinguisticVoiceObserver = ParalinguisticVoiceObserver()
        self.audio_observer: DecisionsAudioObserver | None = audio_observer
        self.audio_probe_max_wait_s: float = max(0.05, float(audio_probe_max_wait_s))
        self.non_speech_reaction_cooldown_s: float = max(0.0, float(non_speech_reaction_cooldown_s))
        self.non_speech_reaction_min_rms: float = max(0.0, float(non_speech_reaction_min_rms))
        self._last_non_speech_reaction_at: float | None = None
        self._audio_probe_last_injected: dict[str, float] = {}
        self.chunking_enabled = chunking_enabled
        self.first_chunk_min_chars = first_chunk_min_chars
        self.chunk_min_chars = chunk_min_chars
        self.chunk_max_chars = chunk_max_chars
        self.show_inpaint_box = show_inpaint_box
        self.model = model
        self.tts_model = tts_model
        self.tts_voice = tts_voice
        self._tts_instruct_policy = tts_instruct_policy
        self._tts_prosody_policy = tts_prosody_policy
        self._tts_decoupled_sampling_policy = tts_decoupled_sampling_policy
        self._tts_strip_decoupled_overrides_policy = tts_strip_decoupled_overrides_policy
        self._config_tts_subtalker_temperature = config_tts_subtalker_temperature
        self.tts_prosody: dict[str, float] = sanitize_prosody_weights(tts_prosody) if tts_prosody else {}
        self.max_tokens = max_tokens
        self.temperature = temperature
        # True when the caller set `temperature` during the call. Dumb mode raises a
        # temperature that came from config or the character to its floor, never the caller's.
        self.temperature_from_caller = False
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.layer_contrast = layer_contrast
        # Soft ceiling on characters spoken per reply (0 disables); see SPOKEN_HARD_CAP_FACTOR.
        self.max_spoken_chars = max_spoken_chars
        # Voice to fall back to when the character's own voice cannot be synthesised.
        self.fallback_tts_model = fallback_tts_model
        self.fallback_tts_voice = fallback_tts_voice
        self._on_turn_finished = on_turn_finished
        self._on_turn_metrics_late = on_turn_metrics_late
        self._turn_clocks: OrderedDict[str, _TurnClock] = OrderedDict()
        self._memories_provider = memories_provider
        self._memory_read_failed = ThrottledWarning(
            logger, "Reading memories failed; the reply goes without them"
        )
        self._on_before_turn_start = on_before_turn_start
        self.avatar_awareness_mode: str = (avatar_awareness_mode or "auto").strip().lower()
        self.vision_geometry: VisionGeometry = vision_geometry or VisionGeometry()
        self.ambient_vision_max_tokens: int = max(64, int(ambient_vision_max_tokens))
        self.detail_vision_max_tokens: int = max(64, int(detail_vision_max_tokens))
        self.avatar_portrait_max_tokens: int = max(64, int(avatar_portrait_max_tokens))
        self.speculative_warm_on_stt: bool = bool(speculative_warm_on_stt)
        self.allow_video_bursts: bool = bool(allow_video_bursts)
        self.video_burst_fps: float = max(0.5, min(8.0, float(video_burst_fps)))
        self.video_burst_max_frames: int = max(2, min(8, int(video_burst_max_frames)))
        self.video_burst_max_tokens: int = max(32, int(video_burst_max_tokens))
        self.video_burst_max_edge: int = max(128, int(video_burst_max_edge))
        self.max_retained_media_turns: int = max(1, int(max_retained_media_turns))
        self._avatar_portrait_raw_b64: str | None = None
        self._avatar_portrait_aligned_b64: str | None = None
        if avatar_portrait_b64:
            self.set_avatar_portrait(avatar_portrait_b64)

        self.history: list[dict[str, Any]] = []
        self.last_assistant_reply: str = ""
        self._active_task: asyncio.Task[None] | None = None
        self._active_turn_id: str | None = None
        self._last_turn_id: str | None = None
        self._active_stt_req_id: str | None = None
        self._active_heylook_req_id: str | None = None
        self._active_warm_req_id: str | None = None
        self._active_warm_task: asyncio.Task[Any] | None = None
        self._active_audio_probe_req_id: str | None = None
        self._active_audio_probe_task: asyncio.Task[Any] | None = None
        self._prewarm_req_id: str | None = None
        self._prewarm_task: asyncio.Task[Any] | None = None
        self._prewarmed_signature: tuple[Any, ...] | None = None
        self._prewarm_inflight_sig: tuple[Any, ...] | None = None
        self._last_cached_prefix_sig: tuple[Any, ...] | None = None
        self._active_metrics: TurnMetrics | None = None
        self._turn_seq: int = 0
        self._turn_t0: float = 0.0
        self._frame_times_ms: list[float] = []
        self._last_webcam_b64: str | None = None
        self._last_detail_webcam_b64: str | None = None
        self._last_detail_webcam_ts: float = 0.0
        self._media_bridge: Any = None
        self._last_idle_frame: RenderedFrameEvent | None = None
        self._last_idle_clip: RenderedIdleClipEvent | None = None
        self._idle_clip_decode_task: asyncio.Task[None] | None = None
        self._idle_clip_gen: int = 0
        self._last_spoken_frame_s: float = 0.0
        self._last_spoken_turn_id: str | None = None
        self._ws_playback_end_s: float = 0.0
        self._aborted_turn_ids: OrderedDict[str, None] = OrderedDict()
        self._persona_dump_cache: dict[str, Any] = self.persona.model_dump()
        self._abort_reason: str | None = None
        self._abort_heard: list[str] = []
        self._tts_failed_key: tuple[str | None, str] | None = None
        self._tts_failures: dict[tuple[str | None, str], int] = {}
        self._carry_text: str = ""
        self._carry_kind: str = "voice"
        self._carry_pcm: bytes = b""
        self._carry_sample_rate: int = 16000
        self._carry_ts: float = 0.0
        # Monotonic time the active turn's first spoken frame was forwarded, and the
        # `(start_ms, text)` of every clause handed to the renderer so far.
        self._turn_audio_start_s: float = 0.0
        self._turn_cues: list[tuple[float, str]] = []
        self._last_reply_entry: dict[str, Any] | None = None
        self._last_reply_prefix: str = ""
        self._caption_task: asyncio.Task[None] | None = None
        self._caption_turn_id: str | None = None

    async def _install_idle_clip_async(
        self, clip: RenderedIdleClipEvent, gen: int
    ) -> None:
        try:
            frames = await _get_or_decode_idle_clip(clip)
        except Exception as exc:
            logger.warning("Failed to decode idle clip key=%s: %s", clip.pose_key, exc)
            return
        if gen != self._idle_clip_gen:
            return
        bridge = self._media_bridge
        if bridge is None:
            return
        if hasattr(bridge, "set_idle_clip_decoded"):
            bridge.set_idle_clip_decoded(
                pose_key=clip.pose_key,
                ping_pong=bool(clip.ping_pong),
                frames=frames,
            )

    def _set_turn_metric(self, turn_id: str, field: str, value: float) -> None:
        """Set a delivery timing once, on the live metrics or, once saved, on the stored row."""
        clock = self._turn_clocks.get(turn_id)
        if clock is None or field not in DELIVERY_METRIC_FIELDS:
            return
        value = round(float(value), 1)
        metrics = self._active_metrics
        if not clock.saved:
            if metrics is not None and metrics.turn_id == turn_id and getattr(metrics, field) is None:
                setattr(metrics, field, value)
            return
        if self._on_turn_metrics_late is None:
            return
        try:
            # Off the caller's stack: this can be called from the WebRTC media pull, which must
            # not wait on a database write.
            asyncio.get_running_loop().call_soon(self._save_late_metric, turn_id, field, value)
        except RuntimeError:
            self._save_late_metric(turn_id, field, value)

    def _save_late_metric(self, turn_id: str, field: str, value: float) -> None:
        if self._on_turn_metrics_late is None:
            return
        try:
            self._on_turn_metrics_late(turn_id, {field: value})
        except Exception:
            logger.exception("Saving a late %s for turn %s failed", field, turn_id)

    def record_turn_timing(self, turn_id: str, field: str, at: float) -> None:
        """Record when (a `time.perf_counter()` reading) something happened to a turn's media,
        as milliseconds since the turn started, like the other `TurnMetrics` timings."""
        clock = self._turn_clocks.get(turn_id)
        if clock is not None:
            self._set_turn_metric(turn_id, field, (at - clock.t0) * 1000.0)

    def record_client_timing(self, turn_id: str, field: str, after_turn_start_ms: float) -> None:
        """Record a browser-measured time, given as milliseconds after the browser received
        `turn_start`. One-way LAN delay between the two clocks is not included."""
        # B11: On WS-PTS, the browser's `playback_end_ms` marks the true end of speaker audio
        # so the echo-tail gate uses real playback end instead of a drifting server estimate.
        if (
            field == "client_playback_end_ms"
            and self._media_bridge is None
            and turn_id
            and turn_id == self._last_spoken_turn_id
            and (turn_id != self._active_turn_id or not self.is_busy)
        ):
            now = time.monotonic()
            self._ws_playback_end_s = now
            self._last_spoken_frame_s = now
        clock = self._turn_clocks.get(turn_id)
        if clock is None or clock.turn_start_at is None:
            return
        start_ms = (clock.turn_start_at - clock.t0) * 1000.0
        self._set_turn_metric(turn_id, field, start_ms + float(after_turn_start_ms))

    def record_turn_value(self, turn_id: str, field: str, value: float) -> None:
        """Record a per-turn measurement that is not a time since the turn started."""
        self._set_turn_metric(turn_id, field, value)

    def set_media_bridge(self, bridge: Any | None) -> None:
        """Attach or detach a WebRTC MediaSyncBridge (suppresses redundant WS frame payloads)."""
        self._media_bridge = bridge
        if bridge is not None and hasattr(bridge, "on_turn_event"):
            bridge.on_turn_event = self.record_turn_timing
        if bridge is None:
            task = self._idle_clip_decode_task
            self._idle_clip_decode_task = None
            if task is not None and not task.done():
                task.cancel()
            return
        if bridge is not None:
            clip = self._last_idle_clip
            if clip is not None and clip.frames_b64:
                cached = _DECODED_IDLE_CLIP_CACHE.get(clip.pose_key) if clip.pose_key else None
                if cached is not None and hasattr(bridge, "set_idle_clip_decoded"):
                    _DECODED_IDLE_CLIP_CACHE.move_to_end(clip.pose_key)
                    bridge.set_idle_clip_decoded(
                        pose_key=clip.pose_key,
                        ping_pong=cached[0],
                        frames=cached[1],
                    )
                else:
                    old_task = self._idle_clip_decode_task
                    if old_task is not None and not old_task.done():
                        old_task.cancel()
                    try:
                        loop = asyncio.get_running_loop()
                        self._idle_clip_decode_task = loop.create_task(
                            self._install_idle_clip_async(clip, self._idle_clip_gen)
                        )
                    except RuntimeError:
                        pass
            if self._last_idle_frame is not None:
                bridge.push_frame(self._last_idle_frame)

    async def on_renderer_idle_clip(self, clip: RenderedIdleClipEvent) -> None:
        """Install pre-baked idle clip lazily off the event loop when a WebRTC bridge is attached."""
        self._idle_clip_gen += 1
        gen = self._idle_clip_gen
        if not clip.frames_b64:
            self._last_idle_clip = None
            bridge = self._media_bridge
            if bridge is not None:
                if hasattr(bridge, "set_idle_clip_decoded"):
                    bridge.set_idle_clip_decoded(pose_key="", ping_pong=True, frames=[])
                elif hasattr(bridge, "set_idle_clip"):
                    bridge.set_idle_clip(clip)
            return

        self._last_idle_clip = clip
        if self._media_bridge is None:
            # WS-only callers never render the pre-baked WebRTC clip; skip decoding until needed.
            return
        await self._install_idle_clip_async(clip, gen)

    def is_audio_playing(self, *, grace_ms: int = 750) -> bool:
        """True only while avatar audio is audible, or within `grace_ms` of its echo tail.

        False while a turn is still transcribing or generating: nothing is coming out of the
        speakers then, so there is no echo to guard against and the caller should be heard
        at normal sensitivity.
        """
        if self._media_bridge is not None:
            return bool(self._media_bridge.is_playing(grace_ms=grace_ms))
        now = time.monotonic()
        if self._ws_playback_end_s > 0.0:
            return now < self._ws_playback_end_s + (grace_ms / 1000.0)
        if self._last_spoken_frame_s <= 0.0:
            return False
        return (now - self._last_spoken_frame_s) * 1000.0 < grace_ms

    def is_speaking_playback(self, *, grace_ms: int = 750) -> bool:
        """True while a turn is active or speaker audio is playing / within `grace_ms` echo tail."""
        return self.is_busy or self.is_audio_playing(grace_ms=grace_ms)

    @property
    def is_busy(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    def update_webcam_frame(self, jpeg_b64: str, *, is_detail: bool = False) -> None:
        clean = jpeg_b64.split(",", 1)[-1] if jpeg_b64 else None
        self._last_webcam_b64 = clean
        if is_detail and clean:
            self._last_detail_webcam_b64 = clean
            self._last_detail_webcam_ts = time.monotonic()
        elif not clean:
            self._last_detail_webcam_b64 = None
            self._last_detail_webcam_ts = 0.0

    def _fresh_detail_webcam_b64(self, *, max_age_s: float = 5.0) -> str | None:
        if (
            self._last_detail_webcam_b64
            and (time.monotonic() - self._last_detail_webcam_ts) <= max_age_s
        ):
            return self._last_detail_webcam_b64
        return self._last_webcam_b64

    def set_avatar_portrait(self, portrait_b64: str | None) -> None:
        """Store and patch-align the active avatar's own portrait for self-awareness turns."""
        clean = strip_data_url_prefix(portrait_b64 or "")
        if not clean:
            self._avatar_portrait_raw_b64 = None
            self._avatar_portrait_aligned_b64 = None
            return
        self._avatar_portrait_raw_b64 = clean
        try:
            aligned, _w, _h, _tok = prepare_aligned_jpeg_b64(
                clean,
                max_tokens=self.avatar_portrait_max_tokens,
                patch_align_px=self.vision_geometry.patch_align_px,
                min_pixels=self.vision_geometry.min_pixels,
                max_pixels=self.vision_geometry.max_pixels,
                quality=85,
            )
            self._avatar_portrait_aligned_b64 = aligned
        except Exception:
            self._avatar_portrait_aligned_b64 = clean

    def set_vision_geometry(self, geometry: VisionGeometry) -> None:
        """Update VLM patch geometry (e.g. after model discovery or model switch)."""
        prev_align = (self.vision_geometry.patch_align_px, self.vision_geometry.min_pixels)
        self.vision_geometry = geometry
        if self._avatar_portrait_raw_b64 and (
            geometry.patch_align_px,
            geometry.min_pixels,
        ) != prev_align:
            self.set_avatar_portrait(self._avatar_portrait_raw_b64)

    def _effective_avatar_awareness(self) -> tuple[str, str | None, str]:
        """Resolve `(system_appearance_text, portrait_b64, portrait_mode)` for the current turn."""
        mode = (self.avatar_awareness_mode or "auto").strip().lower()
        if mode == "off":
            return "", None, "off"
        summary = (self.persona.appearance_summary or "").strip()
        portrait = (
            self._avatar_portrait_aligned_b64
            if (self.persona.show_own_portrait and self._avatar_portrait_aligned_b64)
            else None
        )
        if mode == "mirror_pass":
            return summary, None, "mirror_pass"
        if mode == "system_media":
            if portrait:
                return "", portrait, "system_media"
            return summary, None, "mirror_pass"
        if mode == "turn0_prefill":
            if portrait:
                return "", portrait, "turn0_prefill"
            return summary, None, "mirror_pass"
        # "auto": prefer native system media when supported by heylook; otherwise use cached
        # Mirror Pass text summary (0 image tokens, 0 KV churn on current heylook).
        if portrait and self.vision_geometry.supports_system_media:
            return "", portrait, "system_media"
        if summary:
            return summary, None, "mirror_pass"
        return "", None, "off"

    async def _inspect_vision_turn(
        self,
        *,
        user_text: str = "",
        force_detail: bool = False,
        deixis: DeixisDecision | None = None,
    ) -> VisionDecision:
        if isinstance(self.vision_observer, DecisionsVisionObserver):
            return await self.vision_observer.inspect_turn(
                latest_jpeg_b64=self._last_webcam_b64,
                detail_jpeg_b64=self._fresh_detail_webcam_b64(),
                vision_enabled=self.vision_enabled,
                mode=self.vision_mode,
                user_text=user_text,
                allow_video=bool(self.allow_video_bursts and self.vision_geometry.supports_video),
                force_detail=force_detail,
                geometry=self.vision_geometry,
                ambient_max_tokens=self.ambient_vision_max_tokens,
                detail_max_tokens=self.detail_vision_max_tokens,
                video_burst_fps=self.video_burst_fps,
                deixis=deixis,
            )
        return await self.vision_observer.inspect_turn(
            latest_jpeg_b64=self._last_webcam_b64,
            vision_enabled=self.vision_enabled,
            mode="show_and_tell" if force_detail else self.vision_mode,
        )

    def schedule_system_prewarm(self) -> None:
        """Fire-and-forget cache warm ahead of the next turn (Turn 1 or mid-call prompt change).

        Runs `POST /v1/cache/warm` (`open_final_user_turn=False`) in the background with
        `[system + native avatar portrait]` (and current `history` when mid-call) so the next
        turn hits a hot KV prefix instead of paying a full prefill stall.
        """
        if (
            not self.speculative_warm_on_stt
            or self.is_busy
            or not hasattr(self._llm, "warm_cache")
        ):
            return
        self.cancel_system_prewarm()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._prewarm_task = loop.create_task(self._run_system_prewarm())

    def cancel_system_prewarm(self) -> None:
        """Cancel any pending background system-prefix warm task."""
        task = self._prewarm_task
        self._prewarm_task = None
        self._prewarmed_signature = None
        self._prewarm_inflight_sig = None
        if task is not None and not task.done():
            task.cancel()

    def _read_memories(self) -> list[str]:
        """The character's saved memories for the system prompt. A failed read is logged and
        the turn goes on without them: it is still answered, but without what it remembers."""
        if self._memories_provider is None:
            return []
        try:
            return list(self._memories_provider() or [])
        except Exception as exc:
            self._memory_read_failed(exc)
            return []

    def _build_prompt_bundle(
        self,
        *,
        use_mood_steering: bool | None = None,
        is_proactive: bool = False,
    ) -> tuple[str, str | None, str, str, bool, str | None, tuple[Any, ...]]:
        """Assemble the effective system prompt, avatar awareness, thinking flags, and prefix key."""
        raw_facts = self._read_memories()
        avatar_sys_text, avatar_portrait_b64, avatar_portrait_mode = (
            self._effective_avatar_awareness()
        )
        avatar_portrait_label = (
            build_avatar_portrait_label(self.persona.name) if avatar_portrait_b64 else ""
        )
        mood_on = (
            self.supports_dynamic_emotion()
            if use_mood_steering is None
            else bool(use_mood_steering)
        )
        effective_system = build_system_prompt(
            self.persona.system_prompt,
            memories=raw_facts,
            camera_on=self.vision_enabled and self.vision_mode != "off",
            dumb_mode=self.dumb_mode,
            expressive_voice=mood_on,
            avatar_appearance=avatar_sys_text,
        )
        eff_thinking = False if (is_proactive or self.dumb_mode) else self.thinking_enabled
        eff_reasoning = None if (is_proactive or self.dumb_mode) else self.reasoning_effort
        prefix_sig = (
            self.model,
            effective_system,
            avatar_portrait_b64,
            avatar_portrait_mode,
            eff_thinking,
            self.thinking_budget_tokens,
            eff_reasoning,
        )
        return (
            effective_system,
            avatar_portrait_b64,
            avatar_portrait_label,
            avatar_portrait_mode,
            eff_thinking,
            eff_reasoning,
            prefix_sig,
        )

    async def _run_system_prewarm(self) -> Any:
        (
            effective_system,
            avatar_portrait_b64,
            avatar_portrait_label,
            avatar_portrait_mode,
            eff_thinking,
            eff_reasoning,
            prefix_sig,
        ) = self._build_prompt_bundle()
        warm_messages = list(self.history) if self.history else []
        sig = (*prefix_sig, len(self.history))
        req_id = f"th-prewarm-{uuid.uuid4().hex[:8]}"
        self._prewarm_req_id = req_id
        self._prewarm_inflight_sig = sig
        try:
            res = await self._llm.warm_cache(
                system_prompt=effective_system,
                messages=warm_messages,
                model=self.model,
                thinking_enabled=eff_thinking,
                thinking_budget_tokens=self.thinking_budget_tokens,
                reasoning_effort=eff_reasoning,
                avatar_portrait_b64=avatar_portrait_b64,
                avatar_portrait_label=avatar_portrait_label,
                avatar_portrait_mode=avatar_portrait_mode,
                open_final_user_turn=False,
                request_id=req_id,
                timeout_seconds=12.0,
            )
            if res:
                self._prewarmed_signature = sig
                self._last_cached_prefix_sig = prefix_sig
            return res
        except asyncio.CancelledError:
            try:
                await self._llm.abort_request(req_id)
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.debug("Background system prewarm skipped: %s", exc)
            return None
        finally:
            if self._prewarm_req_id == req_id:
                self._prewarm_req_id = None
            if self._prewarm_inflight_sig == sig:
                self._prewarm_inflight_sig = None

    def set_persona(self, persona: Persona) -> None:
        # A voice-only change keeps the prewarm: its signature has no voice in it, and
        # cancelling it before the first turn would cost that turn its warm prompt cache.
        prompt_changed = persona.model_dump(exclude=set(VOICE_ONLY_PERSONA_FIELDS)) != (
            self.persona.model_dump(exclude=set(VOICE_ONLY_PERSONA_FIELDS))
        )
        if prompt_changed:
            self.cancel_system_prewarm()
        self.persona = persona.model_copy(deep=True)
        self._persona_dump_cache = self.persona.model_dump()
        # A new or re-saved character gets a fresh chance at its own voice.
        self._tts_failed_key = None
        self._tts_failures.clear()

    def effective_voice(self) -> str:
        """Return the active TTS voice (session/config override wins over generic 'default')."""
        if self.tts_voice:
            return self.tts_voice
        return self.persona.voice or "default"

    def supports_tts_prosody(self, tts_model: str | None = None) -> bool:
        """True when the active TTS model supports zero-prefix-miss `prosody` vector steering."""
        if self._tts_prosody_policy is None:
            return False
        supported, axes, _lo, _hi, _cap = self._tts_prosody_policy(tts_model or self.tts_model)
        return bool(supported and axes)

    def _active_voice_is_clone(self) -> bool:
        """True when the active voice is this character's cloned voice (not an X-Ray speaker override)."""
        if self.persona.voice_mode != "cloned_voice":
            return False
        return not self.tts_voice or self.tts_voice == self.persona.voice

    def effective_speech_speed(self) -> float:
        """Effective formant-preserving `atempo` speed for TTS playback.

        When `dumb_mode` is active, nudges speed slightly slower (`* 0.94`, floored at
        `0.92x` so FFmpeg `atempo` avoids metallic artifacts) without touching pitch.
        Characters already saved at or below `0.92x` keep their saved speed unchanged.
        """
        speed = float(self.persona.speech_speed)
        if self.dumb_mode and speed > DUMB_VOICE_SPEED_FLOOR:
            return round(
                min(speed, max(DUMB_VOICE_SPEED_FLOOR, speed * DUMB_VOICE_SPEED_MULTIPLIER)),
                4,
            )
        return speed

    def resolve_tts_delivery(
        self,
        tts_model: str | None = None,
        *,
        voice: str | None = None,
        is_clone: bool | None = None,
        mood: str | None = None,
    ) -> TTSDelivery:
        """Resolve effective `(instruct, prosody, sampling, receipt)` via the shared pure helper."""
        eff_model = tts_model or self.tts_model
        eff_voice = voice if voice is not None else self.effective_voice()
        eff_clone = self._active_voice_is_clone() if is_clone is None else bool(is_clone)
        if self._tts_instruct_policy is not None:
            supports_instruct, max_instruct_chars = self._tts_instruct_policy(eff_model)
        else:
            supports_instruct, max_instruct_chars = (True, 512)
        if self._tts_prosody_policy is not None:
            supports_prosody, axes, lo, hi, cap = self._tts_prosody_policy(eff_model)
        else:
            supports_prosody, axes, lo, hi, cap = (False, [], -2.0, 2.0, 16)
        decoupled_ok = (
            bool(self._tts_decoupled_sampling_policy())
            if self._tts_decoupled_sampling_policy is not None
            else False
        )
        strip_decoupled = (
            bool(self._tts_strip_decoupled_overrides_policy())
            if self._tts_strip_decoupled_overrides_policy is not None
            else False
        )
        return resolve_tts_delivery_plan(
            tts_model=eff_model,
            voice=eff_voice,
            is_clone=eff_clone,
            supports_instruct=bool(supports_instruct),
            max_instruct_chars=int(max_instruct_chars),
            supports_prosody=bool(supports_prosody and axes),
            prosody_axes=axes,
            prosody_bounds=(lo, hi),
            max_prosody_axes=int(cap),
            decoupled_sampling_ok=decoupled_ok,
            strip_decoupled_overrides=strip_decoupled,
            persona_tts_instruct=self.persona.tts_instruct or "",
            standing_prosody=self.tts_prosody,
            persona_tts_overrides=self.persona.tts_overrides,
            config_tts_subtalker_temperature=self._config_tts_subtalker_temperature,
            mood=mood,
            dynamic_emotion_enabled=bool(self.dynamic_emotion_instruct),
            dumb_mode=bool(self.dumb_mode),
        )

    def effective_tts_sampling_overrides(
        self,
        tts_model: str | None = None,
        *,
        voice: str | None = None,
        is_clone: bool | None = None,
    ) -> dict[str, Any]:
        """Per-clause TTS sampling kwargs merged onto `synthesize_stream`."""
        return self.resolve_tts_delivery(tts_model, voice=voice, is_clone=is_clone).sampling

    def effective_tts_prosody(
        self, tts_model: str | None = None, *, mood: str | None = None, is_clone: bool | None = None
    ) -> dict[str, float]:
        """Return sanitized `prosody` axis weights for the active TTS model (empty if unsupported)."""
        return self.resolve_tts_delivery(tts_model, is_clone=is_clone, mood=mood).prosody

    def supports_dynamic_emotion(self, tts_model: str | None = None) -> bool:
        """True when per-reply vocal mood steering is enabled and supported by the active TTS model."""
        if not self.dynamic_emotion_instruct:
            return False
        if self.supports_tts_prosody(tts_model):
            return True
        if self._tts_instruct_policy is not None:
            supported, _ = self._tts_instruct_policy(tts_model or self.tts_model)
            return bool(supported)
        return True

    def effective_tts_instruct(
        self, tts_model: str | None = None, *, mood: str | None = None, is_clone: bool | None = None
    ) -> str:
        """Return capability-gated, trimmed TTS style cue ('' when suppressed by prosody or unsupported)."""
        return self.resolve_tts_delivery(tts_model, is_clone=is_clone, mood=mood).instruct

    async def _drain_llm_tail(self, stream: Any, metrics: TurnMetrics) -> None:
        """Read what heylook sends after an abort: its usage and cache result, for the record.
        Without this a cut-off reply was saved with no cache outcome and no token counts."""
        try:
            async with asyncio.timeout(LLM_TAIL_DRAIN_S):
                async for ev in stream:
                    if self._abort_reason is not None or ev.kind == "done":
                        break
                    if ev.kind in ("usage", "performance"):
                        _record_llm_accounting(metrics, ev)
        except TimeoutError:
            logger.debug("No usage from heylook within %.1fs of an abort", LLM_TAIL_DRAIN_S)
        except Exception as exc:
            logger.debug("Reading the stream after an abort failed: %s", exc)
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass

    def restart_turn_numbering(self) -> None:
        """Number the next turn 1: called when a new conversation row begins."""
        self._turn_seq = 0

    def clear_history(self) -> None:
        self.cancel_system_prewarm()
        self._last_cached_prefix_sig = None
        self.history.clear()
        self._carry_text, self._carry_pcm = "", b""
        self._last_reply_entry = None
        if hasattr(self.vision_observer, "reset"):
            self.vision_observer.reset()
        self.voice_observer.reset()
        self._last_non_speech_reaction_at = None
        self._audio_probe_last_injected.clear()

    def _mark_turn_aborted(self, turn_id: str | None) -> None:
        if not turn_id:
            return
        self._aborted_turn_ids[turn_id] = None
        self._aborted_turn_ids.move_to_end(turn_id)
        while len(self._aborted_turn_ids) > 32:
            self._aborted_turn_ids.popitem(last=False)

    async def on_renderer_frame(self, frame: RenderedFrameEvent) -> None:
        """Forward rendered avatar frames (to WebRTC bridge or WS) and record telemetry."""
        # P7: drop any stale non-idle frame arriving from the renderer after turn_aborted was sent.
        if not frame.is_idle and frame.turn_id in self._aborted_turn_ids:
            return
        if frame.is_idle:
            self._last_idle_frame = frame
        elif not frame.is_settle:
            now = time.monotonic()
            self._last_spoken_frame_s = now
            self._last_spoken_turn_id = frame.turn_id
            dur_s = max(0.0, float(frame.duration_ms)) / 1000.0
            self._ws_playback_end_s = max(self._ws_playback_end_s, now) + dur_s
        if (
            not frame.is_idle
            and not frame.is_settle
            and self._active_metrics is not None
            and frame.turn_id == self._active_metrics.turn_id
        ):
            now_ms = (time.perf_counter() - self._turn_t0) * 1000.0
            if self._active_metrics.renderer_first_frame_ms is None:
                self._turn_audio_start_s = time.monotonic()
                self._active_metrics.renderer_first_frame_ms = round(now_ms, 1)
                self._active_metrics.e2e_first_frame_ms = round(now_ms, 1)
            self._frame_times_ms.append(frame.render_ms)
            self._active_metrics.renderer_avg_frame_ms = round(
                sum(self._frame_times_ms) / len(self._frame_times_ms), 2
            )
            self._active_metrics.renderer_fps = frame.fps
            self._active_metrics.renderer_vram_mb = frame.vram_mb

        if self._media_bridge is not None:
            self._media_bridge.push_frame(frame)
            await self._emit(
                {
                    "type": "frame_stats",
                    "turn_id": frame.turn_id,
                    "backend": frame.backend,
                    "render_ms": frame.render_ms,
                    "fps": frame.fps,
                    "vram_mb": frame.vram_mb,
                    "is_idle": frame.is_idle,
                }
            )
            return

        await self._emit(frame.model_dump())
        if not frame.is_idle and not frame.is_settle:
            self.record_turn_timing(frame.turn_id, "delivery_first_frame_ms", time.perf_counter())

    async def abort_active_turn(self, reason: str = "barge_in", *, notify: bool = True) -> None:
        """Immediately cancel any in-flight turn across STT, heylook, TTS, WebRTC, and the 4090 renderer."""
        turn_id = self._active_turn_id
        stt_req_id = self._active_stt_req_id
        req_id = self._active_heylook_req_id
        warm_req_id = self._active_warm_req_id
        warm_task = self._active_warm_task
        audio_probe_req_id = self._active_audio_probe_req_id
        audio_probe_task = self._active_audio_probe_task
        prewarm_req_id = self._prewarm_req_id
        self.cancel_system_prewarm()
        self._active_stt_req_id = None
        self._active_heylook_req_id = None
        self._active_warm_req_id = None
        self._active_warm_task = None
        self._active_audio_probe_req_id = None
        self._active_audio_probe_task = None
        self._prewarm_req_id = None
        task = self._active_task
        was_playing = (
            self._media_bridge is not None and bool(self._media_bridge.is_playing(grace_ms=0))
        ) or (self._ws_playback_end_s > time.monotonic())
        abort_target_id = turn_id or (self._last_turn_id if was_playing else None)
        # Judge what the caller heard before the playback clocks below are reset.
        heard = self._heard_clauses()
        self._stop_caption_clock()
        if turn_id:
            logger.info("Aborting turn=%s reason=%s req=%s", turn_id, reason, req_id)
            self._abort_reason = reason
            self._abort_heard = heard
        elif abort_target_id:
            logger.info("Flushing tail playback turn=%s reason=%s", abort_target_id, reason)
            self._rewrite_interrupted_tail(heard)

        if self._media_bridge is not None:
            self._media_bridge.abort(abort_target_id)
        self._ws_playback_end_s = 0.0
        self._last_spoken_frame_s = 0.0

        if self._active_metrics is not None and task is not None and not task.done():
            self._active_metrics.aborted = True

        # P7: Silence the caller and stop local rendering FIRST (before waiting on heylook
        # HTTP DELETEs, task teardown, or SQLite persistence). `_mark_turn_aborted` drops any
        # in-flight frames for `abort_target_id` so the browser queue cannot restart.
        known_tts_ids = (
            list(self._active_metrics.heylook_tts_req_ids)
            if (self._active_metrics is not None and self._active_metrics.turn_id == abort_target_id)
            else []
        )
        if abort_target_id:
            self._mark_turn_aborted(abort_target_id)
            async def _emit_aborted() -> None:
                if notify:
                    await self._emit(
                        {
                            "type": "turn_aborted",
                            "turn_id": abort_target_id,
                            "reason": reason,
                            "heylook_stt_req_id": stt_req_id,
                            "heylook_request_id": req_id,
                            "tts_aborted_ids": known_tts_ids,
                        }
                    )

            async def _abort_renderer() -> None:
                try:
                    await self._renderer.abort(abort_target_id)
                except Exception as exc:
                    logger.warning("Renderer abort failed turn=%s: %s", abort_target_id, exc)

            await asyncio.gather(_emit_aborted(), _abort_renderer())

        # Signal server-side aborts concurrently before task cancellation tears down streams.
        async def _abort_tts() -> list[str]:
            if not hasattr(self._tts, "abort_active"):
                return []
            try:
                if turn_id:
                    try:
                        return await self._tts.abort_active(prefix=f"th-{turn_id}-tts-")
                    except TypeError:
                        return await self._tts.abort_active()
                return await self._tts.abort_active()
            except Exception as exc:
                logger.warning("TTS abort_active failed turn=%s: %s", turn_id, exc)
                return []

        async def _abort_stt() -> None:
            if stt_req_id and hasattr(self._stt, "abort_request"):
                try:
                    await self._stt.abort_request(stt_req_id)
                except Exception as exc:
                    logger.warning("STT abort_request failed turn=%s: %s", turn_id, exc)

        async def _abort_llm() -> None:
            if req_id:
                try:
                    await self._llm.abort_request(req_id)
                except Exception as exc:
                    logger.warning("LLM abort_request failed turn=%s: %s", turn_id, exc)

        async def _abort_warm() -> None:
            for wid in (warm_req_id, prewarm_req_id):
                if wid:
                    try:
                        await self._llm.abort_request(wid)
                    except Exception as exc:
                        logger.debug("Warm abort_request failed turn=%s: %s", turn_id, exc)

        async def _abort_audio_probe() -> None:
            if audio_probe_req_id and self.audio_observer is not None:
                try:
                    await self.audio_observer.abort_request(audio_probe_req_id)
                except Exception as exc:
                    logger.debug("Audio probe abort_request failed turn=%s: %s", turn_id, exc)

        await asyncio.gather(
            _abort_tts(),
            _abort_stt(),
            _abort_llm(),
            _abort_warm(),
            _abort_audio_probe(),
        )
        for bg_task in (warm_task, audio_probe_task):
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()
                try:
                    await bg_task
                except (asyncio.CancelledError, Exception):
                    pass

        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass

        self._active_task = None
        self._active_turn_id = None
        self._active_stt_req_id = None
        self._active_heylook_req_id = None

    async def _notify_before_turn_start(self) -> None:
        if self._on_before_turn_start is None:
            return
        try:
            await self._on_before_turn_start()
        except Exception as exc:
            # This hook frees heylook from background work (a memory pass) before a live turn;
            # if it fails, the turn may queue behind that work.
            logger.warning("Freeing heylook before a turn failed: %s", exc)

    def _take_carry(self, sample_rate: int, *, kind: str = "voice") -> tuple[str, bytes]:
        """Pop the words (text and/or audio) left by a turn of this kind that got no reply.

        Spoken words are only joined to the next spoken turn and typed words to the next
        typed one; whatever was waiting is cleared either way.
        """
        text, pcm = self._carry_text, self._carry_pcm
        fresh = (time.monotonic() - self._carry_ts) <= CARRY_MAX_AGE_S
        same_rate = self._carry_sample_rate == sample_rate
        same_kind = self._carry_kind == kind
        self._carry_text, self._carry_pcm = "", b""
        if not fresh or not same_kind:
            return "", b""
        return text, (pcm if same_rate else b"")

    def _rewrite_interrupted_tail(self, heard: list[str]) -> None:
        """A finished reply was cut off while still playing: keep only the part that was heard."""
        entry = self._last_reply_entry
        if entry is None or not self.history or self.history[-1] is not entry:
            return
        if len(heard) >= len(self._turn_cues):
            return
        if not heard:
            # Caller cut in before hearing any clause: drop both reply and unanswered caller turn
            # rather than rewriting assistant content to "" or a bare mood prefix.
            self.history.pop()
            if self.history and self.history[-1].get("role") == "user":
                self._drop_unanswered(self.history[-1])
            self._last_reply_entry = None
            prev_reply = ""
            for msg in reversed(self.history):
                if msg.get("role") == "assistant":
                    c = msg.get("content")
                    if isinstance(c, list):
                        raw = "".join(
                            str(b.get("text") or "")
                            for b in c
                            if isinstance(b, dict) and b.get("type") == "text"
                        ).strip()
                    else:
                        raw = str(c or "").strip()
                    prev_reply = text_after_mood_tag(raw)[0].strip() if raw else ""
                    break
            self.last_assistant_reply = prev_reply
            return
        text = self._last_reply_prefix + self._interrupted_text(heard, complete=False)
        if isinstance(entry["content"], list):
            for block in entry["content"]:
                if isinstance(block, dict) and block.get("type") == "text":
                    block["text"] = text
        else:
            entry["content"] = text
        self.last_assistant_reply = text_after_mood_tag(text)[0].strip() if text else ""
        self._last_reply_entry = None

    def restore_history(self, turns: list[dict[str, Any]]) -> int:
        """Rehydrate uncapped multi-turn LLM context and sequence counter from SQLite `turns`."""
        self.history.clear()
        self._last_reply_entry = None
        max_seq = 0
        restored = 0
        last_reply = ""
        use_mood = self.supports_dynamic_emotion()
        for t in turns:
            seq = int(t.get("seq_num") or 0)
            if seq > max_seq:
                max_seq = seq
            status = str(t.get("status") or "").strip()
            reply = str(t.get("assistant_text") or "").strip()
            if status == "passed" or not reply:
                continue
            trig = str(t.get("trigger_kind") or "").strip()
            user_txt = str(t.get("user_text") or "").strip()
            if not user_txt and trig == "proactive_vision":
                user_txt = "[Camera view changed]"
            if not user_txt:
                continue

            hist_reply = reply
            if use_mood and trig != "banter":
                vc_raw = t.get("vocal_cues_json")
                vc: dict[str, Any] = {}
                if isinstance(vc_raw, str) and vc_raw.strip():
                    try:
                        parsed = json.loads(vc_raw)
                        if isinstance(parsed, dict):
                            vc = parsed
                    except Exception:
                        vc = {}
                elif isinstance(vc_raw, dict):
                    vc = vc_raw
                mood_val = str(vc.get("mood") or "neutral").strip().lower() or "neutral"
                if not hist_reply.startswith(f"[{mood_val}]"):
                    hist_reply = f"[{mood_val}] {hist_reply}"

            self.history.append({"role": "user", "content": user_txt})
            thinking = str(t.get("thinking_text") or "").strip()
            if thinking:
                reply_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": hist_reply},
                    ],
                }
            else:
                reply_entry = {"role": "assistant", "content": hist_reply}
            self.history.append(reply_entry)
            last_reply = reply
            restored += 1

        self._turn_seq = max_seq
        self.last_assistant_reply = last_reply
        return restored

    async def start_audio_turn(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16000,
        trigger_kind: str = "voice",
        vad_endpoint_ms: float | None = None,
    ) -> str:
        """Kick off a full STT -> LLM -> TTS -> Renderer turn from captured speech."""
        await self._notify_before_turn_start()
        if self.is_busy:
            await self.abort_active_turn(reason="new_utterance")

        carry_text, carry_pcm = self._take_carry(sample_rate)
        if carry_pcm:
            gap = b"\x00\x00" * int(sample_rate * CARRY_GAP_MS / 1000)
            pcm16 = carry_pcm + gap + pcm16

        turn_id = uuid.uuid4().hex[:10]
        self._active_turn_id = turn_id
        self._last_turn_id = turn_id
        clean_trigger = (trigger_kind or "voice").strip().lower() or "voice"
        self._active_task = asyncio.create_task(
            self._run_turn(
                turn_id=turn_id,
                pcm16=pcm16,
                sample_rate=sample_rate,
                user_text=None,
                trigger_kind_override=clean_trigger if clean_trigger != "voice" else None,
                carry_text=carry_text,
                vad_endpoint_ms=vad_endpoint_ms,
            )
        )
        return turn_id

    async def start_text_turn(self, text: str) -> str:
        """Kick off a turn directly from typed text (skips STT; ideal for testing/demos)."""
        await self._notify_before_turn_start()
        if self.is_busy:
            await self.abort_active_turn(reason="new_text_turn")
        # A typed message never inherits a half-spoken utterance, but one typed just before
        # it that got no reply is answered together with it.
        earlier, _ = self._take_carry(16000, kind="text")
        user_text = f"{earlier}\n{text.strip()}".strip() if earlier else text.strip()

        turn_id = uuid.uuid4().hex[:10]
        self._active_turn_id = turn_id
        self._last_turn_id = turn_id
        self._active_task = asyncio.create_task(
            self._run_turn(turn_id=turn_id, pcm16=None, sample_rate=16000, user_text=user_text)
        )
        return turn_id

    async def start_banter_turn(
        self,
        prompt_text: str,
        *,
        assistant_history_prefix: str = "",
    ) -> str:
        """Run a conversational banter turn tagged with trigger_kind='banter'."""
        await self._notify_before_turn_start()
        if self.is_busy:
            await self.abort_active_turn(reason="banter_next_beat")

        turn_id = uuid.uuid4().hex[:10]
        self._active_turn_id = turn_id
        self._last_turn_id = turn_id
        self._active_task = asyncio.create_task(
            self._run_turn(
                turn_id=turn_id,
                pcm16=None,
                sample_rate=16000,
                user_text=prompt_text.strip(),
                trigger_kind_override="banter",
                assistant_history_prefix=assistant_history_prefix,
            )
        )
        return turn_id

    async def start_proactive_vision_turn(
        self,
        *,
        reason: str = "scene_change",
        cues: list[str] | None = None,
        escalate_media: str | None = None,
    ) -> str | None:
        """Optionally speak on a visual scene change; drops silently if busy or [PASS]."""
        if (
            self.is_busy
            or self.is_speaking_playback()
            or not self.vision_enabled
            or self.vision_mode != "proactive"
            or not self._last_webcam_b64
        ):
            return None

        turn_id = uuid.uuid4().hex[:10]
        self._active_turn_id = turn_id
        self._last_turn_id = turn_id
        self._active_task = asyncio.create_task(
            self._run_turn(
                turn_id=turn_id,
                pcm16=None,
                sample_rate=16000,
                user_text=None,
                proactive_reason=reason,
                proactive_cues=list(cues or []),
                proactive_escalate_media=escalate_media,
            )
        )
        return turn_id

    async def start_show_and_tell_turn(
        self,
        *,
        jpeg_b64: str | None = None,
        prompt_text: str = "",
    ) -> str:
        """Explicit Show & Tell trigger: forces a detail still (or burst) and starts a turn."""
        await self._notify_before_turn_start()
        if self.is_busy:
            await self.abort_active_turn(reason="show_and_tell")
        if jpeg_b64:
            self.update_webcam_frame(jpeg_b64, is_detail=True)
            if isinstance(self.vision_observer, DecisionsVisionObserver):
                self.vision_observer.push_frame(jpeg_b64)
        text = (prompt_text or "").strip() or "Take a look at what I'm showing you on camera!"
        turn_id = uuid.uuid4().hex[:10]
        self._active_turn_id = turn_id
        self._last_turn_id = turn_id
        self._active_task = asyncio.create_task(
            self._run_turn(
                turn_id=turn_id,
                pcm16=None,
                sample_rate=16000,
                user_text=text,
                force_detail_vision=True,
            )
        )
        return turn_id

    async def wait_active_turn(self) -> TurnMetrics | None:
        if self._active_task is not None:
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
        return self._active_metrics

    async def _run_turn(
        self,
        *,
        turn_id: str,
        pcm16: bytes | None,
        sample_rate: int,
        user_text: str | None,
        proactive_reason: str | None = None,
        proactive_cues: list[str] | None = None,
        proactive_escalate_media: str | None = None,
        force_detail_vision: bool = False,
        trigger_kind_override: str | None = None,
        assistant_history_prefix: str = "",
        carry_text: str = "",
        vad_endpoint_ms: float | None = None,
    ) -> None:
        self._turn_t0 = time.perf_counter()
        self._turn_clocks[turn_id] = _TurnClock(self._turn_t0)
        while len(self._turn_clocks) > _TURN_CLOCKS_KEPT:
            self._turn_clocks.popitem(last=False)
        self._frame_times_ms = []
        self._active_heylook_req_id = None
        self._abort_reason = None
        self._abort_heard = []
        if (
            self._tts_failed_key is not None
            and self._tts_failures.get(self._tts_failed_key, 0) < TTS_FAILED_VOICE_MAX_TURNS
        ):
            self._tts_failed_key = None
        self._turn_audio_start_s = 0.0
        self._turn_cues = []
        self._last_reply_entry = None
        self._turn_seq += 1
        seq_num = self._turn_seq
        is_proactive = proactive_reason is not None
        trigger_kind = trigger_kind_override or (
            "proactive_vision"
            if is_proactive
            else ("text" if user_text is not None else "voice")
        )
        full_thinking = ""
        full_reply = ""
        final_status = "completed"
        vocal_cues: dict[str, Any] = {}
        use_mood_steering = self.supports_dynamic_emotion()
        turn_mood = "neutral"
        # The history entry this turn added for the caller's message, so an unanswered turn
        # can take it back out and leave the conversation alternating.
        user_entry: dict[str, Any] | None = None

        def _history_prefix() -> str:
            if use_mood_steering and not assistant_history_prefix:
                return f"[{turn_mood}] "
            return assistant_history_prefix

        if is_proactive:
            pro_video_frames: list[str] = []
            pro_img = self._fresh_detail_webcam_b64()
            pro_tier = "still_detail" if pro_img else "none"
            pro_meta: dict[str, Any] | None = None
            if (
                proactive_escalate_media == "video_burst"
                and self.allow_video_bursts
                and self.vision_geometry.supports_video
                and isinstance(self.vision_observer, DecisionsVisionObserver)
            ):
                aligned_burst, _, burst_meta = self.vision_observer.collect_aligned_video_burst_with_meta(
                    self.vision_geometry,
                    max_frames=self.video_burst_max_frames,
                    max_tokens=self.video_burst_max_tokens,
                    max_edge=self.video_burst_max_edge,
                )
                if aligned_burst:
                    pro_video_frames = aligned_burst
                    pro_img = None
                    pro_tier = "video_burst"
                    pro_meta = burst_meta
            elif pro_img and isinstance(self.vision_observer, DecisionsVisionObserver):
                pro_img, pro_meta = DecisionsVisionObserver._safe_align_jpeg_with_meta(
                    pro_img,
                    max_tokens=self.detail_vision_max_tokens,
                    geometry=self.vision_geometry,
                )
            if (pro_img or pro_video_frames) and hasattr(self.vision_observer, "mark_vlm_sent"):
                self.vision_observer.mark_vlm_sent(
                    jpeg_b64=pro_img or (pro_video_frames[-1] if pro_video_frames else None)
                )
            vision_decision = VisionDecision(
                attach_image_b64=pro_img,
                reason=proactive_reason or "proactive",
                attach_video_frames_b64=pro_video_frames,
                attach_video_fps=self.video_burst_fps,
                media_tier=pro_tier,
                cues=list(proactive_cues or []),
                media_meta=pro_meta,
            )
        else:
            vision_decision = await self._inspect_vision_turn(
                user_text=user_text or "",
                force_detail=force_detail_vision,
            )
        image_b64 = vision_decision.attach_image_b64
        video_frames_b64 = list(vision_decision.attach_video_frames_b64 or [])
        video_fps = float(vision_decision.attach_video_fps or self.video_burst_fps)
        use_chunking = self.chunking_enabled
        metrics = TurnMetrics(
            turn_id=turn_id,
            started_at_ms=round(time.time() * 1000.0, 1),
            vision_attached=bool(image_b64 or video_frames_b64),
            vision_media_tier=vision_decision.media_tier or ("still_ambient" if image_b64 else "none"),
            chunking_enabled=use_chunking,
            vad_endpoint_ms=vad_endpoint_ms,
        )
        self._active_metrics = metrics
        logger.info(
            "turn_start turn=%s persona=%s trigger=%s vision=%s tier=%s mode=%s reason=%s chunking=%s think=%s",
            turn_id,
            self.persona.id,
            trigger_kind,
            metrics.vision_attached,
            metrics.vision_media_tier,
            self.vision_mode,
            vision_decision.reason,
            use_chunking,
            self.thinking_enabled,
        )

        preview_b64 = image_b64 or (video_frames_b64[-1] if video_frames_b64 else "")
        if vision_decision.media_meta:
            metrics.notes["vision_media_meta"] = dict(vision_decision.media_meta)
        turn_clock = self._turn_clocks.get(turn_id)
        if turn_clock is not None:
            turn_clock.turn_start_at = time.perf_counter()
        turn_start_ev: dict[str, Any] = {
            "type": "turn_start",
            "turn_id": turn_id,
            "persona": dict(self._persona_dump_cache),
            "trigger_kind": trigger_kind,
            "thinking_enabled": self.thinking_enabled,
            "vision_attached": metrics.vision_attached,
            "vision_media_tier": metrics.vision_media_tier,
            "vision_mode": self.vision_mode,
            "vision_reason": vision_decision.reason,
            "vision_cues": list(vision_decision.cues or []),
            "chunking_enabled": use_chunking,
            "vision_preview_b64": preview_b64,
        }
        if vision_decision.media_meta:
            turn_start_ev["vision_media_meta"] = dict(vision_decision.media_meta)
        await self._emit(turn_start_ev)

        tts_queue: asyncio.Queue[tuple[int, str, str] | None] = asyncio.Queue()
        tts_worker_task: asyncio.Task[None] | None = None
        spoken_clauses: list[str] = []

        # Assemble system prompt, avatar awareness, and effective thinking flags once per turn
        # (shared by speculative warm during STT and the main LLM call so prefixes are identical).
        (
            effective_system,
            avatar_portrait_b64,
            avatar_portrait_label,
            avatar_portrait_mode,
            eff_thinking,
            eff_reasoning,
            cur_prefix_sig,
        ) = self._build_prompt_bundle(
            use_mood_steering=use_mood_steering,
            is_proactive=is_proactive,
        )

        try:
            # ── Stage 1: STT (+ optional parallel Mac Metal prefix/visual warm) ──
            proactive_cue = ""
            voice_obs = VoiceCueObservation()
            audio_obs: AudioCueObservation | None = None
            now_audio: float = 0.0
            caller_voice_cues: list[str] = []
            caller_voice_summary = ""
            if is_proactive:
                metrics.stt_ms = 0.0
                proactive_cue = build_proactive_cue(
                    proactive_reason or "scene change",
                    visual_cues=proactive_cues or vision_decision.cues,
                )
            elif user_text is None:
                assert pcm16 is not None
                stt_req_id = f"th-{turn_id}-stt"
                metrics.heylook_stt_req_id = stt_req_id
                await self._emit({"type": "stage", "turn_id": turn_id, "stage": "stt"})
                self._active_stt_req_id = stt_req_id

                # Launch speculative prefix/visual warm on Mac Metal in parallel with ANE STT
                # (capability-gated; silently auto-disables on 404/405 against current heylook).
                # - Pending webcam image/burst -> warm open user turn ending right after vision_end.
                # - Cold Turn 1 or mid-call prefix change -> warm [system + history] once.
                # - Warm Turn 2+ with unchanged prefix & no media -> already cached; skip.
                warm_task: asyncio.Task[Any] | None = None
                has_pending_media = bool(image_b64 or video_frames_b64)
                cur_sys_sig = (*cur_prefix_sig, len(self.history))
                prewarm_inflight = (
                    self._prewarm_task is not None
                    and not self._prewarm_task.done()
                    and self._prewarm_inflight_sig == cur_sys_sig
                )
                prefix_already_warm = (
                    self._prewarmed_signature == cur_sys_sig
                    or (len(self.history) > 0 and self._last_cached_prefix_sig == cur_prefix_sig)
                )
                should_warm = has_pending_media or (
                    not prewarm_inflight and not prefix_already_warm
                )
                if (
                    self.speculative_warm_on_stt
                    and not has_pending_media
                    and prewarm_inflight
                ):
                    warm_task = self._prewarm_task
                elif (
                    self.speculative_warm_on_stt
                    and should_warm
                    and hasattr(self._llm, "warm_cache")
                ):
                    warm_req_id = f"th-{turn_id}-warm"
                    self._active_warm_req_id = warm_req_id
                    if has_pending_media:
                        warm_messages: list[dict[str, Any]] = self._history_with_media_limit(
                            self._prior_media_budget()
                        )
                        warm_messages.append({"role": "user", "content": ""})
                        warm_open_user = True
                    else:
                        warm_messages = list(self.history) if self.history else []
                        warm_open_user = False

                    async def _do_warm() -> Any:
                        try:
                            res = await self._llm.warm_cache(
                                system_prompt=effective_system,
                                messages=warm_messages,
                                model=self.model,
                                thinking_enabled=eff_thinking,
                                thinking_budget_tokens=self.thinking_budget_tokens,
                                reasoning_effort=eff_reasoning,
                                image_b64=image_b64,
                                avatar_portrait_b64=avatar_portrait_b64,
                                avatar_portrait_label=avatar_portrait_label,
                                avatar_portrait_mode=avatar_portrait_mode,
                                video_frames_b64=video_frames_b64 or None,
                                video_fps=video_fps,
                                open_final_user_turn=warm_open_user,
                                request_id=warm_req_id,
                            )
                            if res:
                                self._last_cached_prefix_sig = cur_prefix_sig
                                if not has_pending_media:
                                    self._prewarmed_signature = cur_sys_sig
                            return res
                        except Exception as exc:
                            logger.debug("Speculative warm skipped turn=%s: %s", turn_id, exc)
                            return None
                        finally:
                            if self._active_warm_req_id == warm_req_id:
                                self._active_warm_req_id = None

                    warm_task = asyncio.create_task(_do_warm())
                    self._active_warm_task = warm_task

                audio_probe_task: asyncio.Task[AudioCueObservation] | None = None
                audio_probe_req_id: str | None = None
                if self.audio_observer is not None and self.audio_observer.supports_audio:
                    audio_probe_req_id = f"th-{turn_id}-aud"
                    self._active_audio_probe_req_id = audio_probe_req_id
                    audio_probe_task = asyncio.create_task(
                        self.audio_observer.observe_pcm16(
                            pcm16,
                            sample_rate=sample_rate,
                            request_id=audio_probe_req_id,
                        )
                    )
                    self._active_audio_probe_task = audio_probe_task

                try:
                    stt_res = await self._stt.transcribe(
                        pcm16, sample_rate=sample_rate, request_id=stt_req_id
                    )
                except BaseException as exc:
                    if warm_task is not None and not warm_task.done():
                        warm_task.cancel()
                    if audio_probe_task is not None:
                        if not audio_probe_task.done():
                            audio_probe_task.cancel()
                        if self._active_audio_probe_task is audio_probe_task:
                            self._active_audio_probe_task = None
                        if self._active_audio_probe_req_id == audio_probe_req_id:
                            self._active_audio_probe_req_id = None
                    if isinstance(exc, Exception) and self._abort_reason is not None:
                        raise asyncio.CancelledError() from exc
                    raise
                finally:
                    self._active_stt_req_id = None
                    if warm_task is not None:
                        if self._abort_reason is not None and not warm_task.done():
                            warm_task.cancel()
                        else:
                            try:
                                warm_res = await asyncio.wait_for(warm_task, timeout=1.5)
                                if warm_res:
                                    metrics.notes["speculative_warm"] = True
                            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                                pass
                        if self._active_warm_task is warm_task:
                            self._active_warm_task = None
                metrics.stt_ms = round(stt_res.latency_ms, 1)
                user_text = stt_res.text
                # Only transcribed speech may update the caller's voice baseline; a cough or
                # TV burst that STT returns as "" must not shift it.
                if user_text and stt_res.acoustics:
                    voice_obs = self.voice_observer.observe(
                        stt_res.acoustics,
                        duration_s=stt_res.duration_s,
                        text=user_text,
                    )
                    if voice_obs.acoustics:
                        metrics.notes["caller_acoustics"] = dict(voice_obs.acoustics)

                audio_obs: AudioCueObservation | None = None
                if audio_probe_task is not None:
                    try:
                        # Await audio probes even when STT returned empty text so X-Ray still
                        # logs calibration margins and wordless laughter/sighs/applause can
                        # trigger a natural reaction turn. Whisper turns stay acoustic-only.
                        if self._abort_reason is not None or voice_obs.is_whisper:
                            if not audio_probe_task.done():
                                audio_probe_task.cancel()
                                if audio_probe_req_id and self.audio_observer is not None:
                                    try:
                                        await self.audio_observer.abort_request(audio_probe_req_id)
                                    except Exception:
                                        pass
                            try:
                                await audio_probe_task
                            except (asyncio.CancelledError, Exception):
                                pass
                        else:
                            try:
                                audio_obs = await asyncio.wait_for(
                                    audio_probe_task,
                                    timeout=self.audio_probe_max_wait_s,
                                )
                            except asyncio.TimeoutError:
                                audio_probe_task.cancel()
                                if audio_probe_req_id and self.audio_observer is not None:
                                    try:
                                        await self.audio_observer.abort_request(audio_probe_req_id)
                                    except Exception:
                                        pass
                                try:
                                    await audio_probe_task
                                except (asyncio.CancelledError, Exception):
                                    pass
                                audio_obs = AudioCueObservation(skipped_reason="timeout")
                            except asyncio.CancelledError:
                                if self._abort_reason is not None:
                                    raise
                            except Exception as exc:
                                logger.debug("Live audio probe failed turn=%s: %s", turn_id, exc)
                    finally:
                        if self._active_audio_probe_task is audio_probe_task:
                            self._active_audio_probe_task = None
                        if self._active_audio_probe_req_id == audio_probe_req_id:
                            self._active_audio_probe_req_id = None

                now_audio = time.monotonic()
                suppressed_audio_probes: set[str] = set()
                if audio_obs is not None and audio_obs.probe_cooldowns_s:
                    for probe_name, cooldown_s in audio_obs.probe_cooldowns_s.items():
                        last_at = self._audio_probe_last_injected.get(probe_name)
                        if last_at is not None and (now_audio - last_at) < cooldown_s:
                            suppressed_audio_probes.add(probe_name)

                caller_voice_cues, caller_voice_summary = merge_caller_voice_cues(
                    voice_obs,
                    audio_obs,
                    suppressed_probes=suppressed_audio_probes,
                )
                if caller_voice_cues:
                    metrics.notes["caller_voice_cues"] = list(caller_voice_cues)
                if audio_obs is not None and (audio_obs.margins or audio_obs.skipped_reason):
                    metrics.notes["caller_audio_probes"] = audio_obs.snapshot
                is_non_speech_reaction = False
                if carry_text:
                    # The caller kept talking after an earlier pause had already started a
                    # reply. That reply was dropped; answer both halves as one message.
                    user_text = f"{carry_text} {user_text}".strip() if user_text else carry_text
                    metrics.notes["merged_interrupted_utterance"] = True
                elif not user_text and audio_obs is not None and audio_obs.non_speech_reaction:
                    # Wordless laughter, sighs, or applause: promote the reaction cue into
                    # the user turn so the avatar responds naturally instead of going silent,
                    # guarded by an active-RMS floor and per-session cooldown so quiet breaths
                    # or mic rustle cannot trigger repeated unprompted turns.
                    active_rms = pcm16_active_rms(pcm16 or b"", sample_rate=sample_rate)
                    if self.non_speech_reaction_min_rms > 0.0 and active_rms < self.non_speech_reaction_min_rms:
                        metrics.notes["non_speech_reaction_suppressed"] = "low_rms"
                        metrics.notes["non_speech_reaction_rms"] = round(active_rms, 4)
                    elif (
                        self._last_non_speech_reaction_at is not None
                        and self.non_speech_reaction_cooldown_s > 0.0
                        and (now_audio - self._last_non_speech_reaction_at)
                        < self.non_speech_reaction_cooldown_s
                    ):
                        metrics.notes["non_speech_reaction_suppressed"] = "cooldown"
                    else:
                        self._last_non_speech_reaction_at = now_audio
                        user_text = audio_obs.non_speech_reaction
                        is_non_speech_reaction = True
                        metrics.notes["non_speech_reaction"] = audio_obs.non_speech_reaction
                        # Avoid duplicating `[Caller voice: laughing or chuckling]\n[Caller laughed]`.
                        if len(caller_voice_cues) <= 1:
                            caller_voice_summary = ""
                if self._abort_reason is not None:
                    raise asyncio.CancelledError()
                # If the caller used visual or motion deixis ("does my hair look messy?",
                # "am I nodding?", "look at this") during speech, upgrade cues-only / ambient
                # attachment to a detail still or motion video burst via EmbeddingGemma 2.
                deixis_upgraded = False
                if (
                    user_text
                    and not is_non_speech_reaction
                    and self.vision_enabled
                    and self.vision_mode != "off"
                    and self._last_webcam_b64
                    and isinstance(self.vision_observer, DecisionsVisionObserver)
                    and (
                        vision_decision.media_tier in ("none", "cues_only", "still_ambient")
                        or (
                            vision_decision.media_tier == "still_detail"
                            and self.allow_video_bursts
                            and self.vision_geometry.supports_video
                        )
                    )
                ):
                    deixis = await self.vision_observer.classify_deixis(user_text)
                    if deixis.source == "semantic" or deixis.kind != "none":
                        metrics.notes["deixis_probe"] = {
                            "kind": deixis.kind,
                            "source": deixis.source,
                            "detail_margin": deixis.detail_margin,
                            "motion_margin": deixis.motion_margin,
                            "embed_ms": deixis.embed_ms,
                        }
                    should_upgrade = deixis.kind != "none" and (
                        vision_decision.media_tier != "still_detail" or deixis.kind == "motion"
                    )
                    if should_upgrade:
                        vision_decision = await self._inspect_vision_turn(
                            user_text=user_text,
                            deixis=deixis,
                        )
                        image_b64 = vision_decision.attach_image_b64
                        video_frames_b64 = list(vision_decision.attach_video_frames_b64 or [])
                        video_fps = float(vision_decision.attach_video_fps or self.video_burst_fps)
                        metrics.vision_attached = bool(image_b64 or video_frames_b64)
                        metrics.vision_media_tier = vision_decision.media_tier
                        if vision_decision.media_meta:
                            metrics.notes["vision_media_meta"] = dict(vision_decision.media_meta)
                        deixis_upgraded = True
                stt_ev: dict[str, Any] = {
                    "type": "stt_result",
                    "turn_id": turn_id,
                    "text": user_text,
                    "latency_ms": metrics.stt_ms,
                    "backend": stt_res.backend,
                    "model": stt_res.model,
                    "merged": bool(carry_text),
                }
                if deixis_upgraded:
                    upgraded_preview = image_b64 or (video_frames_b64[-1] if video_frames_b64 else "")
                    if upgraded_preview:
                        stt_ev["vision_preview_b64"] = upgraded_preview
                        stt_ev["vision_media_tier"] = metrics.vision_media_tier
                        if vision_decision.media_meta:
                            stt_ev["vision_media_meta"] = dict(vision_decision.media_meta)
                if voice_obs.acoustics:
                    stt_ev["acoustics"] = dict(voice_obs.acoustics)
                if caller_voice_cues:
                    stt_ev["voice_cues"] = list(caller_voice_cues)
                    stt_ev["voice_summary"] = caller_voice_summary
                if voice_obs.deltas:
                    stt_ev["voice_deltas"] = dict(voice_obs.deltas)
                if audio_obs is not None and (audio_obs.margins or audio_obs.skipped_reason):
                    stt_ev["audio_probes"] = audio_obs.snapshot
                await self._emit(stt_ev)
            else:
                metrics.stt_ms = 0.0
                await self._emit(
                    {
                        "type": "stt_result",
                        "turn_id": turn_id,
                        "text": user_text,
                        "latency_ms": 0.0,
                        "backend": "text_input",
                        "model": "direct",
                    }
                )

            if not is_proactive and not user_text:
                metrics.e2e_turn_ms = round((time.perf_counter() - self._turn_t0) * 1000.0, 1)
                await self._emit(
                    {
                        "type": "turn_complete",
                        "turn_id": turn_id,
                        "metrics": metrics.model_dump(),
                        # Speech-to-text found no words: no reply follows, and nothing is stored.
                        "heard_nothing": True,
                    }
                )
                return

            if is_proactive:
                # Retain the same bounded prior media window as live turns and warm_cache.
                has_new_media = bool(image_b64 or video_frames_b64)
                base = (
                    self._history_with_media_limit(self._prior_media_budget())
                    if has_new_media
                    else list(self.history)
                )
                llm_messages = base + [{"role": "user", "content": proactive_cue}]
            else:
                assert user_text is not None
                # Inject live Tier-1 camera and paralinguistic voice cues into the USER turn
                # (never system_prompt!) and store the exact string in history so Turn N+1
                # keeps 100% KV prefix cache reuse while persisted user_text stays clean.
                cue_lines: list[str] = []
                cue_prefix = (vision_decision.visual_summary or "").strip()
                if cue_prefix.startswith("[Live camera cues:"):
                    cue_lines.append(cue_prefix)
                if caller_voice_summary:
                    cue_lines.append(caller_voice_summary)
                    # Record per-session cooldowns only when the cue is actually sent to the LLM
                    # (never on heard_nothing early exits or reaction-only turns).
                    if audio_obs is not None and audio_obs.probe_cooldowns_s:
                        for probe_name in audio_obs.probe_cooldowns_s:
                            cue_text = audio_obs.probe_cues.get(probe_name, "")
                            if cue_text and cue_text in caller_voice_cues:
                                self._audio_probe_last_injected[probe_name] = now_audio
                llm_user_text = "\n".join([*cue_lines, user_text]) if cue_lines else user_text
                user_entry = {"role": "user", "content": llm_user_text}
                if image_b64:
                    self._attach_image(user_entry, image_b64)
                elif video_frames_b64:
                    self._attach_video(user_entry, video_frames_b64, video_fps)
                self.history.append(user_entry)
                llm_messages = list(self.history)

            # ── Stage 2+3+4 overlapped: LLM -> SpeechChunker -> TTS -> 4090 ──
            async def tts_and_render_worker() -> None:
                audio_chunk_seq = 0
                last_sample_rate = 24000
                audio_ms = 0.0  # audio handed to the renderer so far, on this turn's timeline
                clause_has_audio = False
                last_clause_idx = 0
                last_clause_text = ""
                # P12: build one AudioDSPProcessor per turn (reused across clauses) instead of
                # rebuilding and tearing down a PyAV filter graph on every single clause.
                turn_dsp_cfg = AudioDSPConfig(
                    speech_speed=self.effective_speech_speed(),
                    speech_pitch_semitones=self.persona.speech_pitch_semitones,
                    voice_fx_preset=self.persona.voice_fx_preset,
                )
                turn_dsp_needed = not turn_dsp_cfg.is_identity()
                turn_dsp: AudioDSPProcessor | None = None
                turn_dsp_sr = 0

                async def push_audio(
                    clause_idx: int, clause_text: str, pcm_out: bytes, sr: int
                ) -> None:
                    nonlocal audio_chunk_seq, audio_ms, clause_has_audio
                    if self._abort_reason is not None:
                        return
                    if not clause_has_audio:
                        clause_has_audio = True
                        await self._announce_clause(turn_id, clause_idx, clause_text, audio_ms)
                    if metrics.tts_first_audio_ms is None:
                        metrics.tts_first_audio_ms = round(
                            (time.perf_counter() - self._turn_t0) * 1000.0, 1
                        )
                    metrics.tts_chunks += 1
                    await self._renderer.send_audio_chunk(
                        turn_id=turn_id,
                        chunk_index=audio_chunk_seq,
                        pcm16=pcm_out,
                        sample_rate=sr,
                        text=clause_text,
                        is_final=False,
                    )
                    audio_chunk_seq += 1
                    audio_ms += (len(pcm_out) / 2.0 / max(1, sr)) * 1000.0

                async def speak(
                    clause_idx: int,
                    clause_text: str,
                    *,
                    delivery: TTSDelivery,
                    attempt: int,
                ) -> None:
                    nonlocal last_sample_rate, turn_dsp, turn_dsp_sr, last_clause_idx, last_clause_text
                    suffix = f"-r{attempt}" if attempt else ""
                    tts_req_id = f"th-{turn_id}-tts-c{clause_idx}{suffix}"
                    metrics.heylook_tts_req_ids.append(tts_req_id)
                    last_clause_idx = clause_idx
                    last_clause_text = clause_text
                    metrics.notes["tts_delivery"] = dict(delivery.receipt)
                    tts_kwargs: dict[str, Any] = {
                        "voice": delivery.voice,
                        "model": delivery.tts_model,
                        "instruct": delivery.instruct,
                        "request_id": tts_req_id,
                    }
                    if delivery.prosody:
                        tts_kwargs["prosody"] = delivery.prosody
                    if isinstance(self._tts, HTTPTTSClient):
                        if self._tts_instruct_policy is not None:
                            _inst_ok, max_inst_chars = self._tts_instruct_policy(
                                delivery.tts_model or self.tts_model
                            )
                            if _inst_ok:
                                tts_kwargs["max_instruct_chars"] = max_inst_chars
                        if self._tts_prosody_policy is not None:
                            _p_ok, _p_axes, p_lo, p_hi, p_cap = self._tts_prosody_policy(
                                delivery.tts_model or self.tts_model
                            )
                            if _p_ok:
                                tts_kwargs["prosody_bounds"] = (p_lo, p_hi)
                                tts_kwargs["max_prosody_axes"] = p_cap
                        if (
                            self._tts_strip_decoupled_overrides_policy is not None
                            and self._tts_strip_decoupled_overrides_policy()
                        ):
                            tts_kwargs["exclude_sampling_keys"] = DECOUPLED_TTS_SAMPLING_KEYS
                    tts_kwargs.update(delivery.sampling)
                    async for audio in self._tts.synthesize_stream(clause_text, **tts_kwargs):
                        last_sample_rate = audio.sample_rate
                        vc = getattr(audio, "voice_cache", None)
                        if vc:
                            if metrics.tts_voice_cache is None:
                                metrics.tts_voice_cache = vc
                            elif metrics.tts_voice_cache != vc:
                                seen = list(metrics.notes.get("tts_voice_caches") or [metrics.tts_voice_cache])
                                if vc not in seen:
                                    seen.append(vc)
                                    metrics.notes["tts_voice_caches"] = seen
                        if turn_dsp_needed:
                            if turn_dsp is None or turn_dsp_sr != audio.sample_rate:
                                if turn_dsp is not None:
                                    prev_tail = turn_dsp.flush()
                                    if prev_tail:
                                        await push_audio(clause_idx, clause_text, prev_tail, turn_dsp_sr)
                                turn_dsp = AudioDSPProcessor(audio.sample_rate, turn_dsp_cfg)
                                turn_dsp_sr = audio.sample_rate
                            pcm_out = turn_dsp.process(audio.pcm16)
                        else:
                            pcm_out = audio.pcm16
                        if pcm_out:
                            await push_audio(clause_idx, clause_text, pcm_out, audio.sample_rate)

                while True:
                    item = await tts_queue.get()
                    if item is None:
                        break
                    if self._abort_reason is not None:
                        raise asyncio.CancelledError()
                    clause_idx, clause_text, clause_mood = item
                    clause_has_audio = False
                    clause_ev: dict[str, Any] = {
                        "type": "tts_clause",
                        "turn_id": turn_id,
                        "clause_index": clause_idx,
                        "text": clause_text,
                    }
                    if use_mood_steering:
                        clause_ev["mood"] = clause_mood
                    await self._emit(clause_ev)
                    delivery = self._tts_target(
                        mood=clause_mood if use_mood_steering else None
                    )
                    voice, model = delivery.voice, delivery.tts_model
                    try:
                        await speak(
                            clause_idx,
                            clause_text,
                            delivery=delivery,
                            attempt=0,
                        )
                        self._tts_failures.pop((model, voice), None)  # this voice works
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if self._abort_reason is not None:
                            # The turn is being interrupted and its speech request was just
                            # cancelled on the server. That is not a voice failure.
                            raise asyncio.CancelledError() from exc
                        fallback = self._tts_fallback_target(model, voice)
                        if fallback is None or clause_has_audio:
                            # No other voice to try, or the clause was already partly spoken
                            # (retrying would repeat words): fail the turn now.
                            raise TTSFailure(
                                f"Voice synthesis failed (voice={voice!r}, model={model!r}): {exc}"
                            ) from exc
                        fb_model, fb_voice = fallback
                        logger.warning(
                            "TTS failed turn=%s voice=%s model=%s: %s; retrying with voice=%s model=%s",
                            turn_id, voice, model, exc, fb_voice, fb_model,
                        )
                        self._tts_failed_key = (model, voice)
                        self._tts_failures[(model, voice)] = self._tts_failures.get((model, voice), 0) + 1
                        metrics.notes["tts_fallback"] = {
                            "failed_voice": voice,
                            "failed_model": model,
                            "fallback_voice": fb_voice,
                            "fallback_model": fb_model,
                            "error": str(exc)[:300],
                        }
                        await self._emit(
                            {
                                "type": "tts_fallback",
                                "turn_id": turn_id,
                                "failed_voice": voice,
                                "failed_model": model,
                                "fallback_voice": fb_voice,
                                "fallback_model": fb_model,
                                "message": str(exc),
                            }
                        )
                        fb_delivery = self.resolve_tts_delivery(
                            fb_model,
                            voice=fb_voice,
                            is_clone=False,
                            mood=clause_mood if use_mood_steering else None,
                        )
                        try:
                            await speak(
                                clause_idx,
                                clause_text,
                                delivery=fb_delivery,
                                attempt=1,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc2:
                            if self._abort_reason is not None:
                                raise asyncio.CancelledError() from exc2
                            raise TTSFailure(
                                f"Voice synthesis failed (voice={voice!r}, model={model!r}): {exc}; "
                                f"fallback voice {fb_voice!r} also failed: {exc2}"
                            ) from exc2

                if turn_dsp is not None:
                    tail = turn_dsp.flush()
                    if tail:
                        await push_audio(last_clause_idx, last_clause_text, tail, turn_dsp_sr or last_sample_rate)

                # Always send explicit end-of-turn flush so buffered neural renderers
                # drain their tail frames and resume idle animation.
                if audio_chunk_seq > 0:
                    await self._renderer.send_audio_chunk(
                        turn_id=turn_id,
                        chunk_index=audio_chunk_seq,
                        pcm16=b"",
                        sample_rate=last_sample_rate,
                        text="",
                        is_final=True,
                    )
                    if self._media_bridge is None:
                        await self._emit(
                            {"type": "caption_end", "turn_id": turn_id, "end_ms": round(audio_ms, 1)}
                        )

            tts_worker_task = asyncio.create_task(tts_and_render_worker())

            await self._emit({"type": "stage", "turn_id": turn_id, "stage": "llm"})
            llm_t0 = time.perf_counter()
            chunker = SpeechChunker(
                first_chunk_min_chars=self.first_chunk_min_chars,
                min_chars=self.chunk_min_chars,
                max_chars=self.chunk_max_chars,
            )
            clause_idx = 0
            spoken_chars = 0
            raw_text_chars = 0
            reply_truncated = False
            assistant_thinking_chunks: list[str] = []
            assistant_chunks: list[str] = []
            reasoning_watchdog: asyncio.Task[None] | None = None
            got_text_delta = False

            async def _close_reasoning_after(delay_s: float, req_id: str) -> None:
                await asyncio.sleep(delay_s)
                if got_text_delta:
                    return
                ok = False
                if hasattr(self._llm, "end_reasoning"):
                    ok = await self._llm.end_reasoning(req_id)
                await self._emit(
                    {
                        "type": "llm_reasoning_ended",
                        "turn_id": turn_id,
                        "heylook_request_id": req_id,
                        "after_seconds": delay_s,
                        "ok": ok,
                    }
                )

            async def accept_clauses(ready_clauses: list[str]) -> bool:
                """Collect speakable clauses, enqueue immediately when chunking, and enforce max_spoken_chars."""
                nonlocal clause_idx, spoken_chars
                cap = self.max_spoken_chars
                for ready in ready_clauses:
                    if use_chunking:
                        await tts_queue.put((clause_idx, ready, turn_mood))
                        clause_idx += 1
                    spoken_clauses.append(ready)
                    spoken_chars += len(ready)
                    if cap > 0 and (
                        (spoken_chars >= cap and ends_sentence(ready))
                        or spoken_chars >= cap * SPOKEN_HARD_CAP_FACTOR
                    ):
                        return True
                return False

            eff_layer_contrast = None if self.dumb_mode else self.layer_contrast
            eff_temperature = self.temperature
            if self.dumb_mode:
                if eff_temperature is UNSET or eff_temperature is None:
                    eff_temperature = 1.05
                elif not self.temperature_from_caller:
                    eff_temperature = max(1.05, float(eff_temperature))

            llm_req_id = f"th-{turn_id}-llm"
            self._active_heylook_req_id = llm_req_id
            metrics.heylook_request_id = llm_req_id
            pass_gate_open = not is_proactive
            pass_prefix_buf = ""
            proactive_passed = False
            mood_parser = MoodPrefixParser()
            turn_mood_announced = False

            async def _handle_stream_text(raw_delta: str, *, flush_parser: bool = False) -> bool:
                nonlocal turn_mood, turn_mood_announced, raw_text_chars
                if self._abort_reason is not None:
                    return False
                raw_text_chars += len(raw_delta)
                clean_delta = mood_parser.flush() if flush_parser else mood_parser.push(raw_delta)
                if mood_parser.resolved and not turn_mood_announced:
                    turn_mood_announced = True
                    turn_mood = mood_parser.mood if use_mood_steering else "neutral"
                    cue_delivery = self._tts_target(
                        mood=turn_mood if use_mood_steering else None
                    )
                    mood_instruct = cue_delivery.instruct
                    mood_prosody = cue_delivery.prosody
                    use_prosody = self.supports_tts_prosody(cue_delivery.tts_model)
                    if use_mood_steering or mood_parser.tag_present or mood_prosody:
                        steered = bool(
                            (use_mood_steering and turn_mood != "neutral") or mood_prosody
                        )
                        cue_payload: dict[str, Any] = {
                            "mood": turn_mood,
                            "raw_tag": mood_parser.raw_tag,
                            "instruct": mood_instruct,
                            "steered": steered,
                        }
                        if mood_prosody:
                            cue_payload["prosody"] = mood_prosody
                        if steered:
                            cue_payload["steering_mode"] = "prosody" if use_prosody else "instruct"
                        vocal_cues.clear()
                        vocal_cues.update(cue_payload)
                        metrics.notes["vocal_mood"] = turn_mood
                        if mood_prosody:
                            metrics.notes["vocal_prosody"] = dict(mood_prosody)
                        await self._emit(
                            {
                                "type": "vocal_cue",
                                "turn_id": turn_id,
                                **cue_payload,
                            }
                        )
                runaway_cap = max(self.max_spoken_chars * 4, 1600) if self.max_spoken_chars > 0 else 0
                if not clean_delta:
                    if runaway_cap > 0 and raw_text_chars >= runaway_cap:
                        trailing = chunker.flush()
                        if trailing:
                            await accept_clauses([trailing])
                        return True
                    return False
                assistant_chunks.append(clean_delta)
                await self._emit(
                    {"type": "llm_text", "turn_id": turn_id, "delta": clean_delta}
                )
                if await accept_clauses(chunker.push(clean_delta)):
                    return True
                if runaway_cap > 0 and raw_text_chars >= runaway_cap:
                    trailing = chunker.flush()
                    if trailing:
                        await accept_clauses([trailing])
                    return True
                return False
            llm_stream = self._llm.stream_turn(
                system_prompt=effective_system,
                messages=llm_messages,
                model=self.model,
                thinking_enabled=eff_thinking,
                thinking_budget_tokens=self.thinking_budget_tokens,
                reasoning_effort=eff_reasoning,
                max_tokens=self.max_tokens,
                temperature=eff_temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
                presence_penalty=self.presence_penalty,
                layer_contrast=eff_layer_contrast,
                image_b64=image_b64,
                avatar_portrait_b64=avatar_portrait_b64,
                avatar_portrait_label=avatar_portrait_label,
                avatar_portrait_mode=avatar_portrait_mode,
                video_frames_b64=video_frames_b64 or None,
                video_fps=video_fps,
                request_id=llm_req_id,
            )
            try:
                async for ev in llm_stream:
                    if self._abort_reason is not None:
                        raise asyncio.CancelledError()
                    if tts_worker_task.done():
                        # Surfaces a voice failure now instead of after the whole reply has
                        # been generated for nobody to hear.
                        tts_worker_task.result()
                    if ev.kind == "request_id" and ev.request_id:
                        self._active_heylook_req_id = ev.request_id
                        metrics.heylook_request_id = ev.request_id
                    elif ev.kind == "prefill_progress":
                        await self._emit(
                            {
                                "type": "llm_prefill",
                                "turn_id": turn_id,
                                "prefill": ev.prefill,
                            }
                        )
                    elif ev.kind == "thinking":
                        if metrics.llm_ttft_ms is None:
                            metrics.llm_ttft_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
                        if (
                            reasoning_watchdog is None
                            and not got_text_delta
                            and self.thinking_max_wait_seconds is not None
                            and self.thinking_max_wait_seconds > 0
                            and self._active_heylook_req_id
                        ):
                            reasoning_watchdog = asyncio.create_task(
                                _close_reasoning_after(
                                    self.thinking_max_wait_seconds,
                                    self._active_heylook_req_id,
                                )
                            )
                        metrics.llm_thinking_tokens += max(1, len(ev.text.split()))
                        assistant_thinking_chunks.append(ev.text)
                        await self._emit(
                            {"type": "llm_thinking", "turn_id": turn_id, "delta": ev.text}
                        )
                    elif ev.kind == "text":
                        if not got_text_delta:
                            got_text_delta = True
                            metrics.notes["llm_first_text_ms"] = round(
                                (time.perf_counter() - llm_t0) * 1000.0, 1
                            )
                        if reasoning_watchdog is not None and not reasoning_watchdog.done():
                            reasoning_watchdog.cancel()
                        if metrics.llm_ttft_ms is None:
                            metrics.llm_ttft_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
                        if not pass_gate_open:
                            pass_prefix_buf += ev.text
                            stripped = pass_prefix_buf.lstrip()
                            if use_mood_steering:
                                # The rules ask for a mood tag on every reply, so the pass
                                # token may sit behind one: look past the tag.
                                stripped, tag_arriving = text_after_mood_tag(stripped)
                                if tag_arriving:
                                    continue
                            upper = stripped.upper()
                            if upper.startswith(PROACTIVE_PASS_TOKEN):
                                proactive_passed = True
                                break
                            if not stripped or PROACTIVE_PASS_TOKEN.startswith(upper):
                                continue
                            # Definitely not [PASS]; release buffered prefix into mood gate + TTS/UI
                            pass_gate_open = True
                            emit_delta = pass_prefix_buf
                            pass_prefix_buf = ""
                        else:
                            emit_delta = ev.text
                        if await _handle_stream_text(emit_delta):
                            reply_truncated = True
                            break
                    elif ev.kind in ("usage", "performance"):
                        _record_llm_accounting(metrics, ev)
                    elif ev.kind == "done":
                        self._active_heylook_req_id = None
                else:
                    self._active_heylook_req_id = None
                if (reply_truncated or proactive_passed) and self._active_heylook_req_id:
                    # The loop stopped early (spoken-length cap, or [PASS]): stop generation,
                    # then read heylook's usage and cache result before the stream closes.
                    # Only once heylook confirms the stop; otherwise the stream is closed at
                    # once, which also ends generation on heylook's side.
                    req_id, self._active_heylook_req_id = self._active_heylook_req_id, None
                    try:
                        stopped = await self._llm.abort_request(req_id)
                    except Exception as exc:
                        stopped = False
                        logger.debug("abort_request after an early stop failed: %s", exc)
                    if stopped:
                        await self._drain_llm_tail(llm_stream, metrics)
            except Exception as exc:
                if self._abort_reason is not None:
                    raise asyncio.CancelledError() from exc
                raise
            finally:
                if reasoning_watchdog is not None and not reasoning_watchdog.done():
                    reasoning_watchdog.cancel()
                    try:
                        await reasoning_watchdog
                    except asyncio.CancelledError:
                        pass
                closer = getattr(llm_stream, "aclose", None)
                if closer is not None:
                    try:
                        await closer()
                    except Exception as exc:
                        logger.debug("llm stream close failed turn=%s: %s", turn_id, exc)

            if self._abort_reason is not None:
                raise asyncio.CancelledError()

            if is_proactive and not pass_gate_open and not proactive_passed:
                leftover = pass_prefix_buf.strip()
                if use_mood_steering:
                    leftover = text_after_mood_tag(leftover)[0].strip()
                if not leftover or leftover.upper().startswith(PROACTIVE_PASS_TOKEN):
                    proactive_passed = True
                else:
                    pass_gate_open = True
                    if await _handle_stream_text(pass_prefix_buf):
                        reply_truncated = True

            if proactive_passed:
                final_status = "passed"
                if self._active_heylook_req_id:
                    try:
                        await self._llm.abort_request(self._active_heylook_req_id)
                    except Exception as exc:
                        logger.debug("proactive [PASS] abort_request failed: %s", exc)
                    self._active_heylook_req_id = None
                metrics.llm_total_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
                await tts_queue.put(None)
                await tts_worker_task
                metrics.e2e_turn_ms = round((time.perf_counter() - self._turn_t0) * 1000.0, 1)
                await self._emit(
                    {
                        "type": "vision_passed",
                        "turn_id": turn_id,
                        "reason": proactive_reason or "proactive",
                        "metrics": metrics.model_dump(),
                    }
                )
                return

            if not reply_truncated:
                if await _handle_stream_text("", flush_parser=True):
                    reply_truncated = True

            if reply_truncated:
                # The reply ran past the spoken-length cap. Stop generating; what was queued
                # ends on a sentence and is what the caller hears.
                metrics.notes["reply_truncated_at_chars"] = spoken_chars
                if self._active_heylook_req_id:
                    try:
                        await self._llm.abort_request(self._active_heylook_req_id)
                    except Exception as exc:
                        logger.debug("reply cap abort_request failed: %s", exc)
                    self._active_heylook_req_id = None
                await self._emit(
                    {"type": "reply_truncated", "turn_id": turn_id, "spoken_chars": spoken_chars}
                )
            else:
                self._active_heylook_req_id = None
                trailing = chunker.flush()
                if trailing:
                    await accept_clauses([trailing])
            if not use_chunking and spoken_clauses:
                await tts_queue.put((clause_idx, " ".join(spoken_clauses), turn_mood))
                clause_idx += 1
            self._active_heylook_req_id = None

            metrics.llm_total_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
            full_thinking = "".join(assistant_thinking_chunks).strip()
            full_reply = (
                " ".join(spoken_clauses) if reply_truncated else "".join(assistant_chunks).strip()
            )

            # Wait for every queued clause to be synthesised and handed to the renderer. A voice
            # failure raises here, before the reply is recorded as something the caller heard.
            await tts_queue.put(None)
            await tts_worker_task
            if self._abort_reason is not None:
                raise asyncio.CancelledError()

            if full_reply:
                self._last_cached_prefix_sig = cur_prefix_sig
                self.last_assistant_reply = full_reply
                hist_prefix = _history_prefix()
                history_text = (
                    f"{hist_prefix}{full_reply}"
                    if hist_prefix
                    else full_reply
                )
                if is_proactive:
                    observation: dict[str, Any] = {
                        "role": "user",
                        "content": f"[Camera view changed: {proactive_reason}]",
                    }
                    if image_b64:
                        self._attach_image(observation, image_b64)
                    elif video_frames_b64:
                        self._attach_video(observation, video_frames_b64, video_fps)
                    self.history.append(observation)
                if full_thinking:
                    # Replay thinking blocks in multi-turn history so heylook preserves KV prefixes
                    reply_entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": full_thinking},
                            {"type": "text", "text": history_text},
                        ],
                    }
                else:
                    reply_entry = {"role": "assistant", "content": history_text}
                self.history.append(reply_entry)
                self._last_reply_entry = reply_entry
                self._last_reply_prefix = hist_prefix
            else:
                self._drop_unanswered(user_entry)

            metrics.e2e_turn_ms = round((time.perf_counter() - self._turn_t0) * 1000.0, 1)
            logger.info(
                "turn_complete turn=%s stt_ms=%s ttft_ms=%s tts_ms=%s e2e_1st_ms=%s e2e_turn_ms=%s cache=%s",
                turn_id,
                metrics.stt_ms,
                metrics.llm_ttft_ms,
                metrics.tts_first_audio_ms,
                metrics.e2e_first_frame_ms,
                metrics.e2e_turn_ms,
                metrics.llm_cache_outcome,
            )

            complete_ev: dict[str, Any] = {
                "type": "turn_complete",
                "turn_id": turn_id,
                "reply": full_reply,
                "metrics": metrics.model_dump(),
            }
            if use_mood_steering:
                complete_ev["mood"] = turn_mood
            await self._emit(complete_ev)
        except asyncio.CancelledError:
            final_status = "aborted"
            metrics.aborted = True
            metrics.e2e_turn_ms = round((time.perf_counter() - self._turn_t0) * 1000.0, 1)
            if tts_worker_task is not None and not tts_worker_task.done():
                tts_worker_task.cancel()
                try:
                    await tts_worker_task
                except (asyncio.CancelledError, Exception):
                    pass
            heard = list(self._abort_heard)
            if self._last_reply_entry is not None:
                # Cancelled after the reply was recorded: trim that entry instead of adding one.
                self._rewrite_interrupted_tail(heard)
                if not heard:
                    full_reply = ""
                    full_thinking = ""
                elif len(heard) < len(self._turn_cues):
                    full_reply = self._interrupted_text(heard, complete=False)
            elif heard:
                # The caller interrupted mid-reply: remember only what they actually heard.
                full_reply = self._interrupted_text(heard, complete=False)
                self.last_assistant_reply = full_reply
                if is_proactive:
                    self.history.append(
                        {"role": "user", "content": f"[Camera view changed: {proactive_reason}]"}
                    )
                self.history.append(
                    {"role": "assistant", "content": f"{_history_prefix()}{full_reply}"}
                )
            else:
                full_reply = ""
                full_thinking = ""
                self._drop_unanswered(user_entry)
                if trigger_kind == "voice" and self._abort_reason in _CARRY_ABORT_REASONS:
                    # Nothing was said yet and the caller is still talking: keep their words
                    # so the next utterance is answered together with this one.
                    self._carry_ts = time.monotonic()
                    self._carry_sample_rate = sample_rate
                    self._carry_kind = "voice"
                    if user_text:
                        self._carry_text, self._carry_pcm = user_text, b""
                    elif pcm16:
                        self._carry_text, self._carry_pcm = carry_text, pcm16
                elif (
                    trigger_kind == "text"
                    and self._abort_reason in _CARRY_TEXT_ABORT_REASONS
                    and user_text
                ):
                    # A second typed message arrived before this one was answered.
                    self._carry_ts = time.monotonic()
                    self._carry_kind = "text"
                    self._carry_text, self._carry_pcm = user_text, b""
            raise
        except Exception as exc:
            err_msg = str(exc) or type(exc).__name__
            final_status = "error"
            metrics.e2e_turn_ms = round((time.perf_counter() - self._turn_t0) * 1000.0, 1)
            metrics.notes["error"] = err_msg[:400]
            logger.exception("turn_error turn=%s: %s", turn_id, err_msg)
            if tts_worker_task is not None:
                if not tts_worker_task.done():
                    tts_worker_task.cancel()
                try:
                    await tts_worker_task
                except (asyncio.CancelledError, Exception):
                    pass
            if hasattr(self._tts, "abort_active"):
                try:
                    await self._tts.abort_active(prefix=f"th-{turn_id}-tts-")
                except Exception as abort_exc:
                    logger.debug("turn_error tts abort_active failed: %s", abort_exc)
            if metrics.tts_chunks > 0:
                try:
                    await self._renderer.abort(turn_id)
                except Exception as abort_exc:
                    logger.debug("turn_error renderer abort failed: %s", abort_exc)
            if self._active_heylook_req_id:
                try:
                    await self._llm.abort_request(self._active_heylook_req_id)
                except Exception as abort_exc:
                    logger.debug("turn_error abort_request failed: %s", abort_exc)
            sent = [text for _, text in self._turn_cues]
            if self._last_reply_entry is not None:
                pass  # the reply was already recorded before the failure
            elif sent:
                full_reply = self._interrupted_text(sent, complete=False)
                if is_proactive:
                    self.history.append(
                        {"role": "user", "content": f"[Camera view changed: {proactive_reason}]"}
                    )
                self.history.append(
                    {"role": "assistant", "content": f"{_history_prefix()}{full_reply}"}
                )
            else:
                self._drop_unanswered(user_entry)
            await self._emit(
                {
                    "type": "error",
                    "turn_id": turn_id,
                    "message": err_msg,
                    "metrics": metrics.model_dump(),
                }
            )
        finally:
            if metrics.notes:
                metrics.heylook_perf = {**(metrics.heylook_perf or {}), "talking_head": dict(metrics.notes)}
            if self._on_turn_finished is not None and (user_text or is_proactive):
                # The row is written without yielding to the event loop, so a timing that
                # arrives from here on must update the saved row instead.
                if turn_id in self._turn_clocks:
                    self._turn_clocks[turn_id].saved = True
                try:
                    await self._on_turn_finished(
                        {
                            "turn_id": turn_id,
                            "seq_num": seq_num,
                            "trigger_kind": trigger_kind,
                            "user_text": user_text or "",
                            "assistant_text": full_reply,
                            "thinking_text": full_thinking,
                            "status": final_status,
                            "abort_reason": self._abort_reason,
                            "vocal_cues": dict(vocal_cues),
                            "metrics": metrics,
                        }
                    )
                except Exception as exc:
                    logger.warning("on_turn_finished hook failed turn=%s: %s", turn_id, exc)
            if self._active_turn_id == turn_id:
                self._active_turn_id = None
                self._active_heylook_req_id = None

    # ── History, captions and voice helpers ───────────────────────────────

    _MEDIA_KEYS: tuple[str, ...] = ("image_b64", "video_frames_b64", "video_fps")

    @staticmethod
    def _msg_has_media(msg: dict[str, Any]) -> bool:
        return bool(msg.get("image_b64") or msg.get("video_frames_b64"))

    def _prior_media_budget(self) -> int:
        """Number of historical media turns to retain when attaching one new media turn."""
        return max(0, int(self.max_retained_media_turns) - 1)

    def _history_with_media_limit(self, keep_media: int) -> list[dict[str, Any]]:
        """Non-mutating copy of `self.history` keeping only the latest `keep_media` media turns.

        Shared by speculative `warm_cache` and proactive turns so warmed prefixes match live
        `/v1/messages` turns token-for-token under prefix-scoped APC.
        """
        keep = max(0, int(keep_media))
        media_indices = [idx for idx, m in enumerate(self.history) if self._msg_has_media(m)]
        strip_indices = set(media_indices[:-keep]) if keep > 0 else set(media_indices)
        out: list[dict[str, Any]] = []
        for idx, m in enumerate(self.history):
            if idx in strip_indices:
                out.append({k: v for k, v in m.items() if k not in self._MEDIA_KEYS})
            else:
                out.append(dict(m))
        return out

    def _prune_history_media(self, keep_media: int) -> None:
        """Prune older media attachments in place so at most `keep_media` remain in `self.history`."""
        keep = max(0, int(keep_media))
        media_indices = [idx for idx, m in enumerate(self.history) if self._msg_has_media(m)]
        strip_indices = media_indices[:-keep] if keep > 0 else media_indices
        for idx in strip_indices:
            msg = self.history[idx]
            for k in self._MEDIA_KEYS:
                msg.pop(k, None)

    def _attach_image(self, entry: dict[str, Any], image_b64: str) -> None:
        """Attach a camera frame to `entry`, keeping up to `max_retained_media_turns` total media turns."""
        self._prune_history_media(self._prior_media_budget())
        entry["image_b64"] = image_b64

    def _attach_video(
        self, entry: dict[str, Any], video_frames_b64: list[str], video_fps: float
    ) -> None:
        """Attach a zero-MP4 video burst to `entry`, keeping up to `max_retained_media_turns` total media turns."""
        self._prune_history_media(self._prior_media_budget())
        entry["video_frames_b64"] = list(video_frames_b64)
        entry["video_fps"] = float(video_fps)

    def _drop_unanswered(self, user_entry: dict[str, Any] | None) -> None:
        """Remove this turn's caller message when no reply followed it."""
        if user_entry is not None and self.history and self.history[-1] is user_entry:
            dropped = self.history.pop()
            if (dropped.get("image_b64") or dropped.get("video_frames_b64")) and hasattr(
                self.vision_observer, "reset"
            ):
                # `_attach_image` / `_attach_video` moved the only camera media onto this message,
                # so it just left the conversation: have the next turn send a fresh one.
                self.vision_observer.reset()


    @staticmethod
    def _interrupted_text(clauses: list[str], *, complete: bool) -> str:
        text = " ".join(c.strip() for c in clauses if c.strip())
        if complete or not text:
            return text
        return text.rstrip(" .,;:!?—-") + "—"

    def _heard_clauses(self) -> list[str]:
        """Clauses whose audio has started playing, judged by time since the first frame."""
        if self._turn_audio_start_s <= 0.0:
            return []
        elapsed_ms = (time.monotonic() - self._turn_audio_start_s) * 1000.0
        return [text for start_ms, text in self._turn_cues if start_ms <= elapsed_ms]

    def _tts_fallback_target(
        self, model: str | None, voice: str
    ) -> tuple[str | None, str] | None:
        """A different (model, voice) to try when the character's own voice fails."""
        fb_voice = self.fallback_tts_voice or "default"
        fb_model = self.fallback_tts_model or model
        if (fb_model, fb_voice) == (model, voice):
            return None
        return fb_model, fb_voice

    def _tts_target(self, *, mood: str | None = None) -> TTSDelivery:
        """Resolved `TTSDelivery` for the next clause (falls back cleanly when primary voice failed)."""
        voice, model = self.effective_voice(), self.tts_model
        if self._tts_failed_key == (model, voice):
            fallback = self._tts_fallback_target(model, voice)
            if fallback is not None:
                # This voice already failed in this turn; do not pay for it again per clause.
                return self.resolve_tts_delivery(
                    fallback[0],
                    voice=fallback[1],
                    is_clone=False,
                    mood=mood,
                )
        return self.resolve_tts_delivery(model, voice=voice, mood=mood)

    async def _announce_clause(
        self, turn_id: str, clause_idx: int, text: str, start_ms: float
    ) -> None:
        """Publish when a clause becomes audible so captions can follow the audio.

        Over the WebSocket transport the browser owns the playback clock, so it gets the cue
        and its offset. Over WebRTC the server owns it (the bridge's audio clock), so a clock
        task sends `caption_show` at the right moment instead.
        """
        if self._abort_reason is not None:
            return
        self._turn_cues.append((start_ms, text))
        if self._media_bridge is None:
            await self._emit(
                {
                    "type": "caption_cue",
                    "turn_id": turn_id,
                    "index": clause_idx,
                    "text": text,
                    "start_ms": round(start_ms, 1),
                }
            )
        elif self._caption_turn_id != turn_id or self._caption_task is None or self._caption_task.done():
            # One clock per turn. A clock still lingering on the previous turn is replaced,
            # otherwise a one-clause reply would never get its caption.
            self._stop_caption_clock()
            self._caption_turn_id = turn_id
            self._caption_task = asyncio.create_task(self._run_caption_clock(turn_id))

    async def _run_caption_clock(self, turn_id: str) -> None:
        shown = 0
        silent_s = 0.0
        while True:
            bridge = self._media_bridge
            if bridge is None or self._last_turn_id != turn_id:
                return
            started = getattr(bridge, "active_turn_id", None) == turn_id
            clock_ms = float(bridge.audio_clock_ms) if started else -1.0
            cues = self._turn_cues
            while shown < len(cues) and cues[shown][0] <= clock_ms:
                await self._emit(
                    {
                        "type": "caption_show",
                        "turn_id": turn_id,
                        "index": shown,
                        "text": cues[shown][1],
                    }
                )
                shown += 1
            pipeline_done = self._active_turn_id != turn_id
            if pipeline_done and not bridge.is_playing(grace_ms=0):
                # Playback has drained. Leave once every clause was shown, or after a short
                # wait if frames for the rest never arrived (a renderer fault must not leave
                # this task polling until the next turn).
                silent_s += CAPTION_CLOCK_TICK_S
                if shown >= len(cues) or silent_s >= CAPTION_CLOCK_SETTLE_S:
                    break
            else:
                silent_s = 0.0
            await asyncio.sleep(CAPTION_CLOCK_TICK_S)
        await asyncio.sleep(CAPTION_LINGER_S)
        await self._emit({"type": "caption_hide", "turn_id": turn_id})

    def _stop_caption_clock(self) -> None:
        if self._caption_task is not None and not self._caption_task.done():
            self._caption_task.cancel()
        self._caption_task = None
        self._caption_turn_id = None
