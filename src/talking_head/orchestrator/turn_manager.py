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
import logging
import time
import uuid
from typing import Any, Awaitable, Callable

from talking_head.audio_dsp import AudioDSPConfig, AudioDSPProcessor
from talking_head.chunking import SpeechChunker
from talking_head.clients.heylook import UNSET, LLMClient
from talking_head.clients.renderer_client import RendererClient
from talking_head.clients.stt import STTClient
from talking_head.clients.tts import TTSClient
from talking_head.interfaces import VisionDecision, VisionObserver
from talking_head.orchestrator.vision_observer import VISION_MODES, SmartVisionObserver
from talking_head.protocol import DEFAULT_PERSONAS, Persona, RenderedFrameEvent, TurnMetrics

EventSink = Callable[[dict[str, Any]], Awaitable[None]]
TurnFinishedCallback = Callable[[dict[str, Any]], Awaitable[None]]

logger = logging.getLogger(__name__)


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
        chunking_enabled: bool = True,
        first_chunk_min_chars: int = 24,
        chunk_min_chars: int = 40,
        chunk_max_chars: int = 160,
        show_inpaint_box: bool = False,
        model: str | None = None,
        tts_model: str | None = None,
        tts_voice: str | None = None,
        tts_instruct_policy: Callable[[str | None], tuple[bool, int]] | None = None,
        max_tokens: int | None = UNSET,
        temperature: float | None = UNSET,
        top_p: float | None = UNSET,
        top_k: int | None = UNSET,
        min_p: float | None = UNSET,
        presence_penalty: float | None = UNSET,
        layer_contrast: float | None = UNSET,
        on_turn_finished: TurnFinishedCallback | None = None,
        memories_provider: Callable[[], list[str]] | None = None,
        on_before_turn_start: Callable[[], Awaitable[Any]] | None = None,
    ) -> None:
        self._llm = llm
        self._stt = stt
        self._tts = tts
        self._renderer = renderer
        self._emit = emit

        self.persona: Persona = persona or DEFAULT_PERSONAS["teacher"].model_copy(deep=True)
        self.thinking_enabled = thinking_enabled
        self.thinking_budget_tokens = thinking_budget_tokens
        self.reasoning_effort = reasoning_effort
        self.thinking_max_wait_seconds = thinking_max_wait_seconds
        self.vision_enabled = vision_enabled
        if vision_mode is not None and vision_mode in VISION_MODES:
            self.vision_mode = vision_mode
        else:
            self.vision_mode = "show_and_tell" if vision_enabled else "off"
        self.vision_observer: VisionObserver = vision_observer or SmartVisionObserver()
        self.chunking_enabled = chunking_enabled
        self.first_chunk_min_chars = first_chunk_min_chars
        self.chunk_min_chars = chunk_min_chars
        self.chunk_max_chars = chunk_max_chars
        self.show_inpaint_box = show_inpaint_box
        self.model = model
        self.tts_model = tts_model
        self.tts_voice = tts_voice
        self._tts_instruct_policy = tts_instruct_policy
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.layer_contrast = layer_contrast
        self._on_turn_finished = on_turn_finished
        self._memories_provider = memories_provider
        self._on_before_turn_start = on_before_turn_start

        self.history: list[dict[str, Any]] = []
        self.last_assistant_reply: str = ""
        self._active_task: asyncio.Task[None] | None = None
        self._active_turn_id: str | None = None
        self._last_turn_id: str | None = None
        self._active_stt_req_id: str | None = None
        self._active_heylook_req_id: str | None = None
        self._active_metrics: TurnMetrics | None = None
        self._turn_seq: int = 0
        self._turn_t0: float = 0.0
        self._frame_times_ms: list[float] = []
        self._last_webcam_b64: str | None = None
        self._media_bridge: Any = None
        self._last_idle_frame: RenderedFrameEvent | None = None
        self._last_spoken_frame_s: float = 0.0
        self._ws_playback_end_s: float = 0.0
        self._abort_reason: str | None = None

    def set_media_bridge(self, bridge: Any | None) -> None:
        """Attach or detach a WebRTC MediaSyncBridge (suppresses redundant WS frame payloads)."""
        self._media_bridge = bridge
        if bridge is not None and self._last_idle_frame is not None:
            bridge.push_frame(self._last_idle_frame)

    def is_speaking_playback(self, *, grace_ms: int = 750) -> bool:
        """True while a turn is active or speaker audio is playing / within `grace_ms` echo tail."""
        if self._media_bridge is not None:
            return self.is_busy or bool(self._media_bridge.is_playing(grace_ms=grace_ms))
        now = time.monotonic()
        if self._ws_playback_end_s > 0.0:
            return self.is_busy or (now < self._ws_playback_end_s + (grace_ms / 1000.0))
        if self._last_spoken_frame_s <= 0.0:
            return self.is_busy
        return self.is_busy or ((now - self._last_spoken_frame_s) * 1000.0 < grace_ms)

    @property
    def is_busy(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    def update_webcam_frame(self, jpeg_b64: str) -> None:
        self._last_webcam_b64 = jpeg_b64.split(",", 1)[-1] if jpeg_b64 else None

    def set_persona(self, persona: Persona) -> None:
        self.persona = persona.model_copy(deep=True)

    def effective_voice(self) -> str:
        """Return the active TTS voice (session/config override wins over generic 'default')."""
        if self.tts_voice:
            return self.tts_voice
        return self.persona.voice or "default"

    def effective_tts_instruct(self) -> str:
        """Return capability-gated, trimmed TTS style cue ('' when blank or unsupported)."""
        raw = (self.persona.tts_instruct or "").strip()
        if not raw:
            return ""
        if self._tts_instruct_policy is not None:
            supported, max_chars = self._tts_instruct_policy(self.tts_model)
            if not supported:
                return ""
            return raw[: max(1, max_chars)]
        return raw[:512]

    def clear_history(self) -> None:
        self.history.clear()
        if hasattr(self.vision_observer, "reset"):
            self.vision_observer.reset()

    async def on_renderer_frame(self, frame: RenderedFrameEvent) -> None:
        """Forward rendered avatar frames (to WebRTC bridge or WS) and record telemetry."""
        if frame.is_idle:
            self._last_idle_frame = frame
        else:
            now = time.monotonic()
            self._last_spoken_frame_s = now
            dur_s = max(0.0, float(frame.duration_ms)) / 1000.0
            self._ws_playback_end_s = max(self._ws_playback_end_s, now) + dur_s
        if (
            not frame.is_idle
            and self._active_metrics is not None
            and frame.turn_id == self._active_metrics.turn_id
        ):
            now_ms = (time.perf_counter() - self._turn_t0) * 1000.0
            if self._active_metrics.renderer_first_frame_ms is None:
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

    async def abort_active_turn(self, reason: str = "barge_in", *, notify: bool = True) -> None:
        """Immediately cancel any in-flight turn across STT, heylook, TTS, WebRTC, and the 4090 renderer."""
        turn_id = self._active_turn_id
        stt_req_id = self._active_stt_req_id
        req_id = self._active_heylook_req_id
        task = self._active_task
        was_playing = (
            self._media_bridge is not None and bool(self._media_bridge.is_playing(grace_ms=0))
        ) or (self._ws_playback_end_s > time.monotonic())
        abort_target_id = turn_id or (self._last_turn_id if was_playing else None)
        if turn_id:
            logger.info("Aborting turn=%s reason=%s req=%s", turn_id, reason, req_id)
            self._abort_reason = reason
        elif abort_target_id:
            logger.info("Flushing tail playback turn=%s reason=%s", abort_target_id, reason)

        if self._media_bridge is not None:
            self._media_bridge.abort(abort_target_id)
        self._ws_playback_end_s = 0.0
        self._last_spoken_frame_s = 0.0

        if self._active_metrics is not None and task is not None and not task.done():
            self._active_metrics.aborted = True

        # Signal server-side TTS abort before task cancellation clears in-flight IDs
        tts_aborted_ids: list[str] = []
        if hasattr(self._tts, "abort_active"):
            try:
                if turn_id:
                    try:
                        tts_aborted_ids = await self._tts.abort_active(
                            prefix=f"th-{turn_id}-tts-"
                        )
                    except TypeError:
                        tts_aborted_ids = await self._tts.abort_active()
                else:
                    tts_aborted_ids = await self._tts.abort_active()
            except Exception as exc:
                logger.warning("TTS abort_active failed turn=%s: %s", turn_id, exc)
                tts_aborted_ids = []

        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        if stt_req_id and hasattr(self._stt, "abort_request"):
            try:
                await self._stt.abort_request(stt_req_id)
            except Exception as exc:
                logger.warning("STT abort_request failed turn=%s: %s", turn_id, exc)
        if req_id:
            await self._llm.abort_request(req_id)
        if abort_target_id:
            await self._renderer.abort(abort_target_id)
            if notify:
                await self._emit(
                    {
                        "type": "turn_aborted",
                        "turn_id": abort_target_id,
                        "reason": reason,
                        "heylook_stt_req_id": stt_req_id,
                        "heylook_request_id": req_id,
                        "tts_aborted_ids": tts_aborted_ids,
                    }
                )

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
            logger.debug("on_before_turn_start hook failed: %s", exc)

    async def start_audio_turn(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
        """Kick off a full STT -> LLM -> TTS -> Renderer turn from captured speech."""
        await self._notify_before_turn_start()
        if self.is_busy:
            await self.abort_active_turn(reason="new_utterance")

        turn_id = uuid.uuid4().hex[:10]
        self._active_turn_id = turn_id
        self._last_turn_id = turn_id
        self._active_task = asyncio.create_task(
            self._run_turn(turn_id=turn_id, pcm16=pcm16, sample_rate=sample_rate, user_text=None)
        )
        return turn_id

    async def start_text_turn(self, text: str) -> str:
        """Kick off a turn directly from typed text (skips STT; ideal for testing/demos)."""
        await self._notify_before_turn_start()
        if self.is_busy:
            await self.abort_active_turn(reason="new_text_turn")

        turn_id = uuid.uuid4().hex[:10]
        self._active_turn_id = turn_id
        self._last_turn_id = turn_id
        self._active_task = asyncio.create_task(
            self._run_turn(turn_id=turn_id, pcm16=None, sample_rate=16000, user_text=text.strip())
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

    async def start_proactive_vision_turn(self, *, reason: str = "scene_change") -> str | None:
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
        trigger_kind_override: str | None = None,
        assistant_history_prefix: str = "",
    ) -> None:
        self._turn_t0 = time.perf_counter()
        self._frame_times_ms = []
        self._active_heylook_req_id = None
        self._abort_reason = None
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

        if is_proactive:
            vision_decision = VisionDecision(
                attach_image_b64=self._last_webcam_b64,
                reason=proactive_reason or "proactive",
            )
        else:
            vision_decision = await self.vision_observer.inspect_turn(
                latest_jpeg_b64=self._last_webcam_b64,
                vision_enabled=self.vision_enabled,
                mode=self.vision_mode,
            )
        image_b64 = vision_decision.attach_image_b64
        use_chunking = self.chunking_enabled
        metrics = TurnMetrics(
            turn_id=turn_id,
            started_at_ms=round(time.time() * 1000.0, 1),
            vision_attached=image_b64 is not None,
            chunking_enabled=use_chunking,
        )
        self._active_metrics = metrics
        logger.info(
            "turn_start turn=%s persona=%s trigger=%s vision=%s mode=%s reason=%s chunking=%s think=%s",
            turn_id,
            self.persona.id,
            trigger_kind,
            metrics.vision_attached,
            self.vision_mode,
            vision_decision.reason,
            use_chunking,
            self.thinking_enabled,
        )

        await self._emit(
            {
                "type": "turn_start",
                "turn_id": turn_id,
                "persona": self.persona.model_dump(),
                "trigger_kind": trigger_kind,
                "thinking_enabled": self.thinking_enabled,
                "vision_attached": metrics.vision_attached,
                "vision_mode": self.vision_mode,
                "vision_reason": vision_decision.reason,
                "chunking_enabled": use_chunking,
                "vision_preview_b64": image_b64 or "",
            }
        )

        tts_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
        tts_worker_task: asyncio.Task[None] | None = None

        try:
            # ── Stage 1: STT ────────────────────────────────────────────────
            proactive_cue = ""
            if is_proactive:
                metrics.stt_ms = 0.0
                proactive_cue = (
                    f"[Proactive visual check ({proactive_reason}). Look at the current camera frame. "
                    "If something interesting, funny, or helpful just happened worth commenting on out loud, "
                    "respond naturally in character in 1-2 short spoken sentences. "
                    "If nothing needs commentary, reply with the exact token [PASS] and nothing else.]"
                )
            elif user_text is None:
                assert pcm16 is not None
                stt_req_id = f"th-{turn_id}-stt"
                metrics.heylook_stt_req_id = stt_req_id
                await self._emit({"type": "stage", "turn_id": turn_id, "stage": "stt"})
                self._active_stt_req_id = stt_req_id
                try:
                    stt_res = await self._stt.transcribe(
                        pcm16, sample_rate=sample_rate, request_id=stt_req_id
                    )
                finally:
                    self._active_stt_req_id = None
                metrics.stt_ms = round(stt_res.latency_ms, 1)
                user_text = stt_res.text
                await self._emit(
                    {
                        "type": "stt_result",
                        "turn_id": turn_id,
                        "text": user_text,
                        "latency_ms": metrics.stt_ms,
                        "backend": stt_res.backend,
                        "model": stt_res.model,
                    }
                )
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
                    }
                )
                return

            if is_proactive:
                llm_messages = list(self.history) + [{"role": "user", "content": proactive_cue}]
            else:
                assert user_text is not None
                self.history.append({"role": "user", "content": user_text})
                # Keep conversation window bounded for predictable KV/RAM cost
                if len(self.history) > 16:
                    self.history = self.history[-16:]
                llm_messages = list(self.history)

            # ── Stage 2+3+4 overlapped: LLM -> SpeechChunker -> TTS -> 4090 ──
            async def tts_and_render_worker() -> None:
                audio_chunk_seq = 0
                last_sample_rate = 24000
                while True:
                    item = await tts_queue.get()
                    if item is None:
                        break
                    clause_idx, clause_text = item
                    tts_req_id = f"th-{turn_id}-tts-c{clause_idx}"
                    metrics.heylook_tts_req_ids.append(tts_req_id)
                    await self._emit(
                        {
                            "type": "tts_clause",
                            "turn_id": turn_id,
                            "clause_index": clause_idx,
                            "text": clause_text,
                        }
                    )
                    dsp_cfg = AudioDSPConfig(
                        speech_speed=self.persona.speech_speed,
                        speech_pitch_semitones=self.persona.speech_pitch_semitones,
                        voice_fx_preset=self.persona.voice_fx_preset,
                    )
                    dsp: AudioDSPProcessor | None = None
                    tts_kwargs: dict[str, Any] = {
                        "voice": self.effective_voice(),
                        "model": self.tts_model,
                        "instruct": self.effective_tts_instruct(),
                        "request_id": tts_req_id,
                    }
                    for opt_key in (
                        "language",
                        "temperature",
                        "top_p",
                        "repetition_penalty",
                        "streaming_interval",
                    ):
                        if opt_key in self.persona.tts_overrides and self.persona.tts_overrides[opt_key] is not None:
                            tts_kwargs[opt_key] = self.persona.tts_overrides[opt_key]
                    async for audio in self._tts.synthesize_stream(
                        clause_text,
                        **tts_kwargs,
                    ):
                        last_sample_rate = audio.sample_rate
                        if dsp is None and not dsp_cfg.is_identity():
                            dsp = AudioDSPProcessor(audio.sample_rate, dsp_cfg)
                        pcm_out = dsp.process(audio.pcm16) if dsp is not None else audio.pcm16
                        if not pcm_out:
                            continue
                        if metrics.tts_first_audio_ms is None:
                            metrics.tts_first_audio_ms = round(
                                (time.perf_counter() - self._turn_t0) * 1000.0, 1
                            )
                        metrics.tts_chunks += 1
                        await self._renderer.send_audio_chunk(
                            turn_id=turn_id,
                            chunk_index=audio_chunk_seq,
                            pcm16=pcm_out,
                            sample_rate=audio.sample_rate,
                            text=clause_text,
                            is_final=False,
                        )
                        audio_chunk_seq += 1
                    if dsp is not None:
                        tail = dsp.flush()
                        if tail:
                            if metrics.tts_first_audio_ms is None:
                                metrics.tts_first_audio_ms = round(
                                    (time.perf_counter() - self._turn_t0) * 1000.0, 1
                                )
                            metrics.tts_chunks += 1
                            await self._renderer.send_audio_chunk(
                                turn_id=turn_id,
                                chunk_index=audio_chunk_seq,
                                pcm16=tail,
                                sample_rate=last_sample_rate,
                                text=clause_text,
                                is_final=False,
                            )
                            audio_chunk_seq += 1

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

            tts_worker_task = asyncio.create_task(tts_and_render_worker())

            await self._emit({"type": "stage", "turn_id": turn_id, "stage": "llm"})
            llm_t0 = time.perf_counter()
            chunker = SpeechChunker(
                first_chunk_min_chars=self.first_chunk_min_chars,
                min_chars=self.chunk_min_chars,
                max_chars=self.chunk_max_chars,
            )
            clause_idx = 0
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

            effective_system = self.persona.system_prompt
            if self._memories_provider is not None:
                try:
                    raw_facts = self._memories_provider() or []
                except Exception as exc:
                    logger.debug("memories_provider failed: %s", exc)
                    raw_facts = []
                facts = [str(f).strip() for f in raw_facts if str(f).strip()][:12]
                if facts:
                    effective_system = (
                        f"{effective_system.rstrip()}\n\nKnown facts about this caller:\n"
                        + "\n".join(f"- {f}" for f in facts)
                    )

            llm_req_id = f"th-{turn_id}-llm"
            self._active_heylook_req_id = llm_req_id
            metrics.heylook_request_id = llm_req_id
            pass_gate_open = not is_proactive
            pass_prefix_buf = ""
            proactive_passed = False
            try:
                async for ev in self._llm.stream_turn(
                    system_prompt=effective_system,
                    messages=llm_messages,
                    model=self.model,
                    thinking_enabled=(False if is_proactive else self.thinking_enabled),
                    thinking_budget_tokens=self.thinking_budget_tokens,
                    reasoning_effort=(None if is_proactive else self.reasoning_effort),
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    min_p=self.min_p,
                    presence_penalty=self.presence_penalty,
                    layer_contrast=self.layer_contrast,
                    image_b64=image_b64,
                    request_id=llm_req_id,
                ):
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
                        got_text_delta = True
                        if reasoning_watchdog is not None and not reasoning_watchdog.done():
                            reasoning_watchdog.cancel()
                        if metrics.llm_ttft_ms is None:
                            metrics.llm_ttft_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
                        if not pass_gate_open:
                            pass_prefix_buf += ev.text
                            stripped = pass_prefix_buf.lstrip()
                            upper = stripped.upper()
                            if upper.startswith("[PASS]"):
                                proactive_passed = True
                                break
                            if not stripped or "[PASS]".startswith(upper):
                                continue
                            # Definitely not [PASS]; release buffered prefix into TTS/UI
                            pass_gate_open = True
                            emit_delta = pass_prefix_buf
                            pass_prefix_buf = ""
                        else:
                            emit_delta = ev.text
                        assistant_chunks.append(emit_delta)
                        await self._emit(
                            {"type": "llm_text", "turn_id": turn_id, "delta": emit_delta}
                        )
                        if use_chunking:
                            for ready in chunker.push(emit_delta):
                                await tts_queue.put((clause_idx, ready))
                                clause_idx += 1
                    elif ev.kind == "usage":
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
            finally:
                if reasoning_watchdog is not None and not reasoning_watchdog.done():
                    reasoning_watchdog.cancel()
                    try:
                        await reasoning_watchdog
                    except asyncio.CancelledError:
                        pass

            if is_proactive and not pass_gate_open and not proactive_passed:
                leftover = pass_prefix_buf.strip()
                if not leftover or leftover.upper().startswith("[PASS]"):
                    proactive_passed = True
                else:
                    pass_gate_open = True
                    assistant_chunks.append(pass_prefix_buf)
                    await self._emit(
                        {"type": "llm_text", "turn_id": turn_id, "delta": pass_prefix_buf}
                    )
                    if use_chunking:
                        for ready in chunker.push(pass_prefix_buf):
                            await tts_queue.put((clause_idx, ready))
                            clause_idx += 1

            if proactive_passed:
                final_status = "passed"
                if self._active_heylook_req_id:
                    try:
                        await self._llm.abort_request(self._active_heylook_req_id)
                    except Exception as exc:
                        logger.debug("proactive [PASS] abort_request failed: %s", exc)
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

            if use_chunking:
                trailing = chunker.flush()
                if trailing:
                    await tts_queue.put((clause_idx, trailing))
            else:
                # "Bad SaaS Mode": wait until the full LLM response finishes before starting TTS
                from talking_head.chunking import clean_for_speech

                whole = clean_for_speech("".join(assistant_chunks))
                if whole:
                    await tts_queue.put((clause_idx, whole))

            metrics.llm_total_ms = round((time.perf_counter() - llm_t0) * 1000.0, 1)
            full_thinking = "".join(assistant_thinking_chunks).strip()
            full_reply = "".join(assistant_chunks).strip()
            if full_reply:
                self.last_assistant_reply = full_reply
                history_text = (
                    f"{assistant_history_prefix}{full_reply}"
                    if assistant_history_prefix
                    else full_reply
                )
                if is_proactive:
                    self.history.append(
                        {"role": "user", "content": f"[Proactive visual observation: {proactive_reason}]"}
                    )
                    if len(self.history) > 16:
                        self.history = self.history[-16:]
                if full_thinking:
                    # Replay thinking blocks in multi-turn history so heylook preserves KV prefixes
                    self.history.append(
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": full_thinking},
                                {"type": "text", "text": history_text},
                            ],
                        }
                    )
                else:
                    self.history.append({"role": "assistant", "content": history_text})

            # Wait for all queued TTS clauses to finish pushing to the renderer
            await tts_queue.put(None)
            await tts_worker_task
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

            await self._emit(
                {
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "reply": full_reply,
                    "metrics": metrics.model_dump(),
                }
            )
        except asyncio.CancelledError:
            final_status = "aborted"
            metrics.aborted = True
            metrics.e2e_turn_ms = round((time.perf_counter() - self._turn_t0) * 1000.0, 1)
            if tts_worker_task is not None and not tts_worker_task.done():
                tts_worker_task.cancel()
                try:
                    await tts_worker_task
                except asyncio.CancelledError:
                    pass
            raise
        except Exception as exc:
            final_status = "error"
            metrics.e2e_turn_ms = round((time.perf_counter() - self._turn_t0) * 1000.0, 1)
            logger.exception("turn_error turn=%s: %s", turn_id, exc)
            if tts_worker_task is not None and not tts_worker_task.done():
                tts_worker_task.cancel()
            await self._emit(
                {
                    "type": "error",
                    "turn_id": turn_id,
                    "message": str(exc),
                    "metrics": metrics.model_dump(),
                }
            )
        finally:
            if self._on_turn_finished is not None and (user_text or is_proactive):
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
                            "vision_b64": image_b64,
                            "metrics": metrics,
                        }
                    )
                except Exception as exc:
                    logger.warning("on_turn_finished hook failed turn=%s: %s", turn_id, exc)
            if self._active_turn_id == turn_id:
                self._active_turn_id = None
                self._active_heylook_req_id = None
