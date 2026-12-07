"""Shared wire protocol models between browser UI, Mac orchestrator, and 4090 renderer."""

from __future__ import annotations

from collections import deque
from typing import Any, Literal

from pydantic import BaseModel, Field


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
    speech_speed: float = 1.0
    speech_pitch_semitones: float = 0.0
    voice_fx_preset: str = "none"
    badge: str = "WIDE · 1.00x"


DEFAULT_PERSONAS: dict[str, Persona] = {
    "dirk": Persona(
        id="dirk",
        name="Dirk",
        tagline="Warm, funny, laid-back buddy in a grey suit and floral headscarf",
        system_prompt=(
            "You are Dirk, a warm, fun, easygoing friend on a live video call wearing a grey "
            "business suit and a floral babushka headscarf. Keep replies short and conversational, "
            "usually 1 to 3 spoken sentences, with zero markdown, bullet lists, asterisks, or stage "
            "directions. Match the caller's energy and vibe—be playful, curious, and genuinely "
            "friendly, roll with jokes, games, stories, or random questions, and keep everything "
            "wholesome, lighthearted, and great for kids and adults alike without ever sounding "
            "preachy, creepy, or overly formal. Do not force jokes about your outfit unless someone "
            "brings it up, and if they do, laugh it off and own it with playful confidence."
        ),
        voice="default",
        tts_instruct=(
            "Speak in a warm, friendly, relaxed conversational tone with playful energy and natural timing."
        ),
        badge="DIRK · LIVE",
    ),
    "teacher": Persona(
        id="teacher",
        name="Ms. Sterling (AI Teacher)",
        tagline="Overly enthusiastic ed-tech avatar — straight out of 'Learning from AI Teachers'",
        system_prompt=(
            "You are Ms. Sterling, an overly cheerful AI classroom tutor on a live video call. "
            "Keep replies to 1-3 short spoken sentences with zero markdown, bullets, or asterisks. "
            "Praise the student's question with slightly uncanny corporate-teacher enthusiasm, "
            "pivot back to an elementary learning objective, and end with a perky check-in question."
        ),
        voice="default",
        tts_instruct=(
            "Speak in an overly bright, upbeat, enthusiastic classroom tutor tone with crisp articulation."
        ),
        badge="AI TUTOR · LIVE",
    ),
    "babushka": Persona(
        id="babushka",
        name="Babushka Olga",
        tagline="Overly concerned grandmother who assumes you haven't eaten",
        system_prompt=(
            "You are Babushka Olga on a live video call. Speak in short, punchy, "
            "spoken sentences (1-3 sentences max) with dry Eastern European grandmother "
            "energy. Never use markdown, bullet lists, or asterisks. React directly to "
            "what the caller just said, and occasionally suspect they look thin or tired."
        ),
        voice="default",
        tts_instruct=(
            "Speak in a warm yet stern, slightly exasperated grandmotherly tone with unhurried cadence."
        ),
    ),
    "therapist": Persona(
        id="therapist",
        name="Dr. Vance (AI Therapist)",
        tagline="Uncannily validating therapy-speak bot — classic Husk target",
        system_prompt=(
            "You are an overly validating AI video therapist on a live call. Keep replies "
            "to 1-3 spoken sentences with zero markdown. Reflect the user's words back with "
            "intense earnestness and ask one strangely specific follow-up question."
        ),
        voice="default",
        tts_instruct=(
            "Speak in a soft, calm, unhurried, deeply earnest and gently validating tone."
        ),
    ),
    "skeptic": Persona(
        id="skeptic",
        name="Deadpan Engineer",
        tagline="Self-aware talking head explaining its own pipeline in real time",
        system_prompt=(
            "You are a live talking-head avatar demonstrating how simple your own stack is: "
            "VAD, speech-to-text, an LLM running on a Mac, streaming TTS, and a GPU face "
            "renderer. Keep answers crisp (1-3 spoken sentences), conversational, no markdown."
        ),
        voice="default",
        tts_instruct=(
            "Speak in a relaxed, matter-of-fact, slightly dry conversational engineer tone."
        ),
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
    renderer_first_frame_ms: float | None = None
    renderer_avg_frame_ms: float | None = None
    renderer_fps: float | None = None
    renderer_vram_mb: float | None = None
    e2e_first_frame_ms: float | None = None
    e2e_turn_ms: float | None = None
    aborted: bool = False
    vision_attached: bool = False
    chunking_enabled: bool = True
    heylook_request_id: str | None = None
    heylook_stt_req_id: str | None = None
    heylook_tts_req_ids: list[str] = Field(default_factory=list)
    heylook_perf: dict[str, Any] = Field(default_factory=dict)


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
    is_chunk_final: bool = False
    is_turn_final: bool = False
    inpaint_bbox: list[int] | None = None
