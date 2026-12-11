"""Shared wire protocol models between browser UI, Mac orchestrator, and 4090 renderer."""

from __future__ import annotations

from collections import deque
from typing import Any, Literal

from pydantic import BaseModel, Field

from talking_head.prompts import (
    BABUSHKA_SHEET,
    DIRK_SHEET,
    INTERVIEWER_SHEET,
    SKEPTIC_SHEET,
    TEACHER_SHEET,
)


class BoundedIdSet:
    """Fixed-capacity set-like ring for aborted turn IDs (prevents unbounded growth)."""

    def __init__(self, maxlen: int = 256) -> None:
        self._maxlen = max(1, maxlen)
        self._order: deque[str] = deque()
        self._items: set[str] = set()

    def add(self, item: str) -> None:
        if item in self._items:
            return
        if len(self._order) >= self._maxlen:
            oldest = self._order.popleft()
            self._items.discard(oldest)
        self._order.append(item)
        self._items.add(item)

    def discard(self, item: str) -> None:
        self._items.discard(item)

    def clear(self) -> None:
        self._order.clear()
        self._items.clear()

    def __contains__(self, item: object) -> bool:
        return item in self._items

    def __len__(self) -> int:
        return len(self._items)


class Persona(BaseModel):
    id: str
    name: str
    tagline: str
    system_prompt: str
    voice_mode: str = "custom_voice"
    voice: str = "default"
    voice_ref_sha256: str | None = None
    voice_ref_text: str = ""
    tts_instruct: str = ""
    tts_overrides: dict[str, Any] = Field(default_factory=dict)
    tts_prosody: dict[str, float] = Field(default_factory=dict)
    llm_steering: dict[str, float] = Field(default_factory=dict)
    llm_temperature: float | None = None
    dynamic_emotion_instruct: bool | None = None
    speech_speed: float = 1.0
    speech_pitch_semitones: float = 0.0
    voice_fx_preset: str = "none"
    badge: str = "WIDE · 1.00x"
    greeting: str = ""
    starter_hooks: list[str] = Field(default_factory=list)
    dumb_mode: bool = False
    appearance_summary: str = ""
    show_own_portrait: bool = True


DEFAULT_PERSONAS: dict[str, Persona] = {
    "dirk": Persona(
        id="dirk",
        name="Dirk",
        tagline="Warm, funny, laid-back buddy in a grey suit and floral headscarf",
        system_prompt=DIRK_SHEET,
        voice="ryan",
        tts_instruct=(
            "Speak in a warm, friendly, relaxed conversational tone with playful energy and natural timing."
        ),
        badge="DIRK · LIVE",
    ),
    "teacher": Persona(
        id="teacher",
        name="Ms. Sterling",
        tagline="Cheerful, super-kind classroom teacher who loves curious and silly questions",
        system_prompt=TEACHER_SHEET,
        voice="vivian",
        tts_instruct=(
            "Speak in a warm, bright, genuinely encouraging teacher tone with friendly enthusiasm."
        ),
        badge="MS. STERLING · LIVE",
    ),
    "interviewer": Persona(
        id="interviewer",
        name="Brad Miller",
        tagline="Friendly, earnest hiring manager running a fun mock video job interview",
        system_prompt=INTERVIEWER_SHEET,
        voice="aiden",
        tts_instruct=(
            "Speak in a warm, upbeat, welcoming recruiter tone with genuine enthusiasm and easy pace."
        ),
        badge="BRAD MILLER · LIVE",
    ),
    "babushka": Persona(
        id="babushka",
        name="Babushka Olga",
        tagline="Cozy, affectionate grandmother who wants to feed you and hear your stories",
        system_prompt=BABUSHKA_SHEET,
        voice="serena",
        tts_instruct=(
            "Speak in a warm, affectionate, joyful grandmotherly tone with gentle warmth and unhurried cadence."
        ),
        badge="OLGA · LIVE",
    ),
    "skeptic": Persona(
        id="skeptic",
        name="Sam Patel",
        tagline="Friendly, upbeat engineer who loves chatting and explaining how this avatar works",
        system_prompt=SKEPTIC_SHEET,
        voice="aiden",
        tts_instruct=(
            "Speak in a warm, upbeat, approachable conversational engineer tone with light humor."
        ),
        badge="SAM PATEL · LIVE",
    ),
}


class TurnMetrics(BaseModel):
    """Exact measured stage timings (ms) for one conversational turn."""

    turn_id: str
    started_at_ms: float
    stt_ms: float | None = None
    llm_ttft_ms: float | None = None
    llm_total_ms: float | None = None
    llm_thinking_tokens: int = 0
    llm_output_tokens: int = 0
    llm_prompt_tokens: int = 0
    llm_cache_read_tokens: int | None = None
    llm_cache_outcome: str | None = None
    llm_cache_cause: str | None = None
    llm_tok_per_sec: float | None = None
    tts_first_audio_ms: float | None = None
    tts_chunks: int = 0
    tts_voice_cache: str | None = None
    renderer_first_frame_ms: float | None = None
    renderer_avg_frame_ms: float | None = None
    renderer_fps: float | None = None
    renderer_vram_mb: float | None = None
    e2e_first_frame_ms: float | None = None
    e2e_turn_ms: float | None = None
    # Silence the end-of-turn detector waited before it ended the caller's turn, in audio time.
    # It happens before `started_at_ms`, so it is not part of the other timings.
    vad_endpoint_ms: float | None = None
    # When the first spoken frame left the orchestrator for the browser (WebRTC: handed to the
    # video track; WS-PTS: sent), and when the last speech audio was sent (WebRTC only).
    delivery_first_frame_ms: float | None = None
    delivery_playback_end_ms: float | None = None
    # Reported by the browser. WS-PTS: when the first spoken frame was shown and when the
    # reply's audio ended. WebRTC: the receiver's average jitter-buffer delay over the turn.
    client_first_frame_ms: float | None = None
    client_playback_end_ms: float | None = None
    client_rtc_audio_jitter_ms: float | None = None
    client_rtc_video_jitter_ms: float | None = None
    aborted: bool = False
    vision_attached: bool = False
    vision_media_tier: str | None = None
    vision_cached: int | None = None
    vision_total: int | None = None
    chunking_enabled: bool = True
    heylook_request_id: str | None = None
    heylook_stt_req_id: str | None = None
    heylook_tts_req_ids: list[str] = Field(default_factory=list)
    heylook_perf: dict[str, Any] = Field(default_factory=dict)
    # Orchestrator-side annotations for this turn (error text, voice fallback, reply cap,
    # merged utterances). Persisted under the `talking_head` key of the stored perf JSON.
    notes: dict[str, Any] = Field(default_factory=dict)


class RenderChunkRequest(BaseModel):
    """Sent from Mac orchestrator -> RTX 4090 renderer over WebSocket."""

    type: Literal["audio_chunk"] = "audio_chunk"
    turn_id: str
    chunk_index: int
    sample_rate: int
    pcm16_b64: str = ""
    text: str = ""
    is_final: bool = False


class RenderAbortRequest(BaseModel):
    type: Literal["abort"] = "abort"
    turn_id: str


class RenderConfigureRequest(BaseModel):
    type: Literal["configure"] = "configure"
    portrait_b64: str | None = None
    persona_id: str | None = None
    show_inpaint_box: bool | None = None


class RenderedFrameEvent(BaseModel):
    """Sent from RTX 4090 renderer -> Mac orchestrator (and onward to browser)."""

    type: Literal["frame"] = "frame"
    turn_id: str
    chunk_index: int
    frame_index: int
    pts_ms: float = 0.0
    duration_ms: float = 40.0
    jpeg_b64: str
    pcm16_b64: str = ""
    sample_rate: int = 24000
    render_ms: float
    fps: float
    vram_mb: float | None = None
    backend: str = "mock"
    is_idle: bool = False
    is_settle: bool = False
    is_chunk_final: bool = False
    is_turn_final: bool = False
    inpaint_bbox: list[int] | None = None


class RenderedIdleClipEvent(BaseModel):
    """Pre-baked seamless idle animation clip pushed once per portrait to WebRTC."""

    type: Literal["idle_clip"] = "idle_clip"
    pose_key: str = ""
    fps: float = 25.0
    ping_pong: bool = True
    frames_b64: list[str] = Field(default_factory=list)
    backend: str = "flashhead_lite"
