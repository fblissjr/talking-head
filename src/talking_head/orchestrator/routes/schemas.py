"""Request bodies of the HTTP routes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field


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
    tts_overrides: dict[str, Any] | None = None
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
    tts_overrides: dict[str, Any] | None = None
    llm_temperature: float | None = None
    dynamic_emotion_instruct: bool | None = None
    tags: list[str] | None = None
    starter_hooks: list[str] | None = None
    memory_enabled: bool | None = None
    dumb_mode: bool | None = None
    appearance_summary: str | None = None
    show_own_portrait: bool | None = None
    guided_session_id: str | None = None
    change_note: str = "Updated in Workshop"


class CharacterVoiceRequest(BaseModel):
    row_version: int
    voice_name: str = ""
    voice_ref_sha256: str | None = None
    wav_b64: str | None = None
    ref_text: str = ""
    register_on_heylook: bool = True
    # When True, reset non-neutral delivery DSP / style / prosody overrides back to clean defaults
    # so inherited character tweaks cannot formant-shift or disguise the newly cloned voice.
    reset_delivery_overrides: bool = False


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
    # Optional deterministic seed for reproducible VoiceDesign previews (heylook v2.0.424+).
    seed: int | None = Field(default=None, ge=0, le=4294967294)
    # When True, reset non-neutral delivery DSP / style / prosody overrides on lock.
    reset_delivery_overrides: bool = False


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
    # Optional per-audition sampling overrides for side-by-side A/B testing (heylook v2.0.424+/v2.0.425+).
    temperature: float | None = Field(default=None, ge=0.05, le=2.0)
    top_k: int | None = Field(default=None, ge=0, le=2048)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    subtalker_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    subtalker_top_k: int | None = Field(default=None, ge=0, le=2048)
    subtalker_top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    repetition_penalty: float | None = Field(default=None, ge=1.0, le=3.0)
    seed: int | None = Field(default=None, ge=0, le=4294967294)


class ActivateVersionRequest(BaseModel):
    row_version: int


class MemoryCreateRequest(BaseModel):
    fact_text: str
    profile_id: str = "family"
    category: Literal["fact", "preference", "event", "inside_joke", "relationship"] = "fact"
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


class TuneRequest(BaseModel):
    model: str | None = None
    # None probes vision whenever the model supports it; False skips the webcam-frame turns.
    probe_vision: bool | None = None
    probe_tts: bool = True
    dry_run: bool = False


class AdminSqlQueryRequest(BaseModel):
    sql: str
    allow_writes: bool = Field(
        default=False,
        validation_alias=AliasChoices("allow_writes", "allow_write"),
    )
    max_rows: int = Field(default=200, ge=1, le=500)


class AdminSqlGenerateRequest(BaseModel):
    prompt: str
    allow_writes: bool = Field(
        default=False,
        validation_alias=AliasChoices("allow_writes", "allow_write"),
    )
