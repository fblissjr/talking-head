"""Explicit configuration for talking-head orchestrator and renderer.

Follows heylookitsanllm's no-silent-fallback discipline: every active backend
and endpoint is explicitly reported to the UI so the user always knows what is
actually executing.

Layered precedence when loading configuration:
    explicit user keys in talking-head.toml
      > empirical auto-tuned keys in talking-head.tuned.toml (optional sibling)
      > runtime capability defaults / Pydantic defaults
"""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator

logger = logging.getLogger(__name__)

_RETIRED_MUSETALK_MSG = (
    'Renderer backend "musetalk" has been retired. '
    'Set [renderer] backend = "flashhead_lite" (or "mock") in your config.'
)


class OrchestratorConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    # Default avatar portrait shown in the UI and sent to the renderer on session start.
    default_persona: str = "dirk"
    # Eagerly dispatch first speakable clauses to TTS while LLM is still streaming.
    chunking_enabled: bool = True
    # Use WebRTC (H.264/Opus) when `aiortc` is installed for open-speaker browser AEC.
    prefer_webrtc: bool = True
    # Run zero-cost runtime capability discovery & model-aware adaptation on startup / model switch.
    auto_tune_runtime: bool = True
    # SpeechChunker thresholds (overridden by talking-head.tuned.toml or explicit config).
    first_chunk_min_chars: int = 24
    chunk_min_chars: int = 40
    chunk_max_chars: int = 160
    # Longest edge (px) for browser webcam frames; auto-adjusted from /v1/models/{id}/image-plan.
    vision_max_edge: int = 512
    # Run watermarked free-form Memory Dreaming when an idle session closes.
    auto_dream_on_close: bool = True
    # Semantic memory deduplication & superseding (EmbeddingGemma 2 cosine similarity).
    # Skip-only dedup defaults to 0.95 (calibrated against real saved character_memories).
    # Superseding stays separately gated off because similarity alone cannot separate
    # same-category distinct facts ("loves pizza" vs "loves spaghetti") from updates.
    memory_dedup_enabled: bool = True
    memory_dedup_supersede_enabled: bool = False
    memory_dedup_skip_threshold: float = Field(default=0.95, ge=0.5, le=0.995)
    memory_dedup_supersede_threshold: float = Field(default=0.85, ge=0.5, le=0.99)
    # Soft ceiling on characters spoken per reply. Generation stops at the first sentence end
    # past it, so a character cannot monologue however its prompt is written. 0 disables.
    max_spoken_chars: int = 280
    # Seed/load 1-way Talking Head system presets on heylook at startup; None tracks `auto_tune_runtime`.
    sync_system_presets: bool | None = None
    # Optional WebRTC ICE servers (e.g. [{"urls": ["stun:stun.l.google.com:19302"]}]).
    ice_servers: list[dict[str, Any]] = Field(default_factory=list)


class HeylookConfig(BaseModel):
    backend: Literal["heylook_messages", "mock"] = "heylook_messages"
    base_url: str = "http://127.0.0.1:8000"
    api_key: str = ""
    api_key_file: str = ""
    model: str = ""
    thinking_enabled: bool = False
    thinking_budget_tokens: int = 128
    # Optional per-model reasoning depth (validated against engine.thinking.depth.values).
    # None auto-selects the lowest-latency non-off tier when thinking is enabled.
    reasoning_effort: str | None = None
    # Optional dead-air ceiling (seconds): if thinking runs longer than this before any spoken
    # text arrives, call POST /v1/requests/{id}/reasoning-end to close thinking gracefully.
    thinking_max_wait_seconds: float | None = None
    # Optional sampler overrides; None omits the field so heylook's 4-layer sampler cascade applies.
    # Optional output token ceiling (leave unset so heylook/model defaults and max_spoken_chars govern).
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    # Layer Contrastive Decoding (DoLa) strength (0 = off); capability-gated on `layer_contrast`.
    layer_contrast: float | None = None
    # Per-turn streaming read timeout on POST /v1/messages (kept tight because cold loads
    # run on POST /v1/models/{id}/load?warm=true under `load_timeout_seconds`).
    timeout_seconds: float = 30.0
    # Dedicated timeout for explicit POST /v1/models/{id}/load?warm=true (multi-GB cold loads).
    load_timeout_seconds: float = 180.0
    # Explicitly warm-load cold models on startup / model switch before Turn 1.
    preload_on_start: bool = True


class STTConfig(BaseModel):
    backend: Literal["heylook_audio", "openai_compat", "mock"] = "heylook_audio"
    base_url: str = "http://127.0.0.1:8081"
    api_key: str = ""
    api_key_file: str = ""
    model: str = "mlx-community/parakeet-tdt-0.6b-v3"
    language: str = "en"
    timeout_seconds: float = 15.0


class TTSConfig(BaseModel):
    backend: Literal["heylook_audio", "openai_compat", "mock"] = "heylook_audio"
    base_url: str = "http://127.0.0.1:8081"
    api_key: str = ""
    api_key_file: str = ""
    model: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
    voice: str = "default"
    # Default TTS language sent on `heylook_audio`: avoids Qwen3-TTS `spk_is_dialect`
    # overrides (e.g. `eric`/`dylan`) and keeps TalkerPrefixCache keys uniform. Set "" to omit.
    language: str = "english"
    # Optional TTS voice style/emotion cue (heylook v2.0.317+ CustomVoice/VoiceDesign; capability-gated).
    instruct: str = ""
    # Let the LLM pick a per-reply vocal mood tag (e.g. [laughing], [whisper]) that steers
    # Qwen3-TTS CustomVoice `instruct` for that turn. Off by default until A/B-listened.
    dynamic_emotion_instruct: bool = False
    # Route `cloned_voice` characters to a Base Qwen3-TTS checkpoint (full ICL with ref_audio
    # + ref_text) ahead of donor-backed CustomVoice (x_vector_only). Built-in speakers stay on
    # CustomVoice; heylook v2.0.426+ holds both resident without evicting the LLM. Base does
    # not support `instruct` or `prosody` steering (auto-gated via /v1/models capabilities).
    prefer_base_for_clones: bool = False
    ref_audio_path: str = ""
    ref_text: str = ""
    # Optional Qwen3-TTS Talker & Code Predictor sampling controls (heylook v2.0.424+/v2.0.425+).
    # Left None by default so unset knobs stay omitted from wire payloads and use the model's
    # checkpoint defaults. Per-character `engine_overrides.qwen3_tts` overrides take precedence.
    temperature: float | None = Field(default=None, ge=0.05, le=2.0)
    top_k: int | None = Field(default=None, ge=0, le=2048)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    subtalker_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    subtalker_top_k: int | None = Field(default=None, ge=0, le=2048)
    subtalker_top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    repetition_penalty: float | None = Field(default=None, ge=1.0, le=3.0)
    seed: int | None = Field(default=None, ge=0, le=4294967294)
    sample_rate: int = 24000
    timeout_seconds: float = 30.0


class VADConfig(BaseModel):
    backend: Literal["energy", "silero_smart_turn"] = "energy"
    silence_ms: int = 650
    min_speech_ms: int = 260
    pre_roll_ms: int = 250
    rms_threshold: float = 0.022
    # Stricter speech thresholds while avatar speakers are playing (open-speaker AEC safety net)
    barge_in_rms_multiplier: float = 2.4
    # Require sustained loud speech (ms) before aborting an active turn (ignores clicks/AEC onset pops)
    barge_in_min_speech_ms: int = 280
    # Longest dip below the barge-in thresholds (ms) tolerated inside a building interruption
    # before the count restarts: two Silero frames, enough to ride through a stop consonant.
    # Without it, interrupting needed an unbroken run of loud frames.
    barge_in_gap_ms: int = 64
    # While the avatar talks, how far back an interruption's audio reaches: from where the plain
    # detector (silero_threshold, rms_threshold) first heard speech, so words spoken before the
    # strict thresholds were crossed reach the transcript (reasoned: a lead-in like "Okay, can
    # you"). A quiet stretch longer than barge_in_onset_hold_ms ends that look-back.
    barge_in_lookback_ms: int = 1500
    barge_in_onset_hold_ms: int = 300
    # Learn how much of the avatar's own voice reaches the mic: after a stretch of playback
    # nobody interrupted, the barge-in level drops toward that leak level times
    # barge_in_echo_margin, never above rms_threshold * barge_in_rms_multiplier (today's level)
    # and never below rms_threshold. Off for push-to-talk, where voice barge-in is disabled.
    barge_in_adaptive: bool = True
    barge_in_echo_margin: float = 2.0
    silero_onnx_path: str = ""
    silero_threshold: float = 0.5
    silero_barge_in_threshold: float = 0.85
    barge_in_grace_ms: int = 750
    smart_turn_onnx_path: str = ""
    smart_turn_threshold: float = 0.5
    max_incomplete_silence_ms: int = 2200


class RendererConfig(BaseModel):
    ws_url: str = "ws://127.0.0.1:8766/ws/render"
    # /ws/render is unauthenticated; keep bound to loopback unless running on a dedicated GPU host.
    host: str = "127.0.0.1"
    port: int = 8766
    backend: Literal["mock", "flashhead_lite"] = "mock"
    target_fps: int = 25
    jpeg_quality: int = 82
    show_inpaint_box: bool = False
    flashhead_repo_dir: str = ""
    flashhead_ckpt_dir: str = ""
    flashhead_wav2vec_dir: str = ""
    flashhead_portrait: str = ""
    # Number of 24-frame silent diffusion chunks pre-baked per portrait for the 25 FPS
    # WebRTC ping-pong idle loop (3 = 72 frames ≈ 2.9 s forward / ~5.7 s cycle; 0 disables).
    flashhead_idle_loop_chunks: int = Field(default=3, ge=0, le=8)
    # Non-audible mouth-closing settle frames emitted after speech ends (0 disables; 8 ≈ 320 ms).
    flashhead_settle_frames: int = Field(default=8, ge=0, le=24)
    # Optional native PyTorch torch._scaled_mm rowwise W8A8 FP8 linear GEMMs for DiT blocks (SM89+).
    flashhead_fp8: bool = False
    # torch.compile mode for FlashHead DiT ("default", "reduce-overhead", "max-autotune-no-cudagraphs", "none").
    flashhead_compile_mode: Literal[
        "default", "reduce-overhead", "max-autotune-no-cudagraphs", "none"
    ] = "default"

    @model_validator(mode="before")
    @classmethod
    def _handle_retired_musetalk_config(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if str(data.get("backend") or "").strip().lower() == "musetalk":
            raise ValueError(_RETIRED_MUSETALK_MSG)
        retired_keys = sorted(k for k in data if str(k).startswith("musetalk_"))
        if retired_keys:
            logger.warning(
                "Ignoring retired MuseTalk [renderer] config keys (%s); MuseTalk has been retired.",
                ", ".join(retired_keys),
            )
            return {k: v for k, v in data.items() if not str(k).startswith("musetalk_")}
        return data


class VisionConfig(BaseModel):
    """Tier-1 Decisions visual observer, Qwen4 patch-aligned sizing, and avatar self-awareness."""

    # Tier-1 classifier backend:
    #   "local_cuda": run google/embeddinggemma-2 locally on RTX 4090 (bfloat16; vision+text+audio ~1.98 GiB VRAM)
    #   "heylook_ane": call non-evicting CoreAI ANE POST /v1/embeddings on heylook
    #   "pixel_diff": CPU-only 32x32 luminance frame-diff (SmartVisionObserver legacy fallback)
    classifier_backend: Literal["local_cuda", "heylook_ane", "pixel_diff"] = "local_cuda"
    embedding_model_path: str = "models/google_embeddinggemma-2"
    embedding_device: str = "cuda"
    # Cross-modal text probe prefix from config_sentence_transformers.json ("Retrieval-query" or "Classification").
    embedding_prompt_name: str = "Retrieval-query"
    embedding_dimensions: int = Field(default=768, ge=128, le=768)
    # Load the gemma4_audio tower on local CUDA EmbeddingGemma 2 (~582 MiB extra BF16 VRAM;
    # ~70 ms audio embed vs ~200 ms on Mac ANE, completely hidden behind ANE STT).
    # FailoverEmbedder still routes audio to heylook CoreAI ANE if disabled or VRAM-constrained.
    embedding_enable_audio_tower: bool = True
    # Live Tier-1 audio affect probes (laughter, frustration, downcast, excited) overlapped with
    # STT via EmbeddingGemma 2 audio (non-evicting CoreAI ANE or local CUDA audio tower).
    live_audio_probes_enabled: bool = True
    # Preferred per-image soft-token budget sent to heylook ANE when advertised in
    # engine.embedding.vision_tokens (pinning 280 keeps CUDA BF16 <-> ANE FP16 parity at ~0.996+).
    embedding_vision_tokens: int = Field(default=280, ge=70, le=1120)
    # Semantic Workshop media ingest scoring (portrait anchor/reflex-pose rerank + audio_windows
    # clean-speech clip selection). Ships off until calibrated on real uploads.
    workshop_semantic_ingest: bool = False
    # Camera probe catalog: what each webcam frame is compared against and which results reach
    # the LLM as cues. Empty = the shipped probes/default.json; set a path to swap in your own
    # (for example the output of `python -m talking_head.orchestrator.probe_calibration`).
    probe_catalog: str = ""
    # Browser low-res classifier poll cadence (ms) and edge cap when webcam vision is active.
    classifier_poll_ms: int = Field(default=400, ge=150, le=5000)
    classifier_max_edge: int = Field(default=384, ge=128, le=1024)
    # Aspect-aware VLM token budgets (snapped to engine.vision.patch_align_px, default 32 px).
    ambient_max_tokens: int = Field(default=128, ge=64, le=1024)
    detail_max_tokens: int = Field(default=260, ge=64, le=2048)
    avatar_portrait_max_tokens: int = Field(default=144, ge=64, le=512)
    # How the avatar knows what it looks like:
    #   "auto": native system media when heylook supports_system_media, else Mirror Pass text summary
    #   "system_media": native system media when supported, else pinned Turn-0 bootstrap
    #   "turn0_prefill": always prepend pinned Turn-0 portrait outside history (vision models only)
    #   "mirror_pass": cached text-only visual self-description in system prompt
    #   "off": disabled
    avatar_awareness_mode: Literal[
        "auto", "system_media", "turn0_prefill", "mirror_pass", "off"
    ] = "auto"
    # Overlap POST /v1/cache/warm (open_final_user_turn=True) on Mac Metal while ANE STT runs.
    speculative_warm_on_stt: bool = True
    # Allow zero-MP4 2-4 frame video bursts when heylook advertises engine.vision.supports_video.
    allow_video_bursts: bool = True
    video_burst_fps: float = Field(default=2.0, ge=0.5, le=8.0)
    video_burst_max_frames: int = Field(default=4, ge=2, le=8)
    video_burst_max_tokens: int = Field(default=108, ge=32, le=512)
    video_burst_max_edge: int = Field(default=384, ge=128, le=1024)
    # Minimum free CUDA VRAM (MiB) required before loading local embeddinggemma-2
    # (~1.98 GiB BF16 with text + vision + audio towers; falls back to Mac ANE if lower).
    classifier_min_free_vram_mb: int = Field(default=2200, ge=256, le=32768)
    # Bounded multi-turn camera/video history (excluding pinned system/Turn-0 avatar).
    # Retaining 2 media turns preserves KV prefixes across back-to-back camera turns on
    # heylook v2.0.346+ (prefix-scoped APC) and gives short-term visual comparison.
    max_retained_media_turns: int = Field(default=2, ge=1, le=4)
    # Optional: skip Tier-1 classifier inference during active avatar speech playback.
    pause_classifier_during_speech: bool = False


class StorageConfig(BaseModel):
    data_dir: str = "data"
    # Conversations stay ephemeral in RAM by default (only extracted memories are saved).
    # Set true here or toggle "Save chat" during a call to persist transcripts to SQLite.
    # Webcam images, audio, and video are never saved to disk.
    save_conversations: bool = False
    # Maximum immutable character_versions retained per character (0 = unlimited; active, live-call,
    # and built-in seed versions are always protected).
    max_character_versions: int = Field(default=20, ge=0, le=1000)
    # Allow INSERT/UPDATE/DELETE from the Admin SQL tab (requires BOTH this server opt-in
    # AND checking "Allow writes" in the UI; DDL/PRAGMA/ATTACH/VACUUM remain blocked).
    admin_sql_allow_write: bool = False
    # At app start, delete stored media nothing uses (`db/cleanup.py`).
    cleanup_on_start: bool = True

    @model_validator(mode="before")
    @classmethod
    def _reject_retired_storage_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "store_vision_snapshots" in data:
            logger.warning(
                "Ignoring retired [storage] store_vision_snapshots: webcam images, audio, and video are never saved to disk."
            )
            return {k: v for k, v in data.items() if k != "store_vision_snapshots"}
        return data


class AuthConfig(BaseModel):
    mode: Literal["none", "trusted_proxy"] = "none"
    trusted_proxy_ips: list[str] = Field(default_factory=list)
    proxy_secret_header: str = "X-Proxy-Secret"
    proxy_secret: str = ""
    proxy_secret_file: str = ""
    user_header: str = "Remote-User"
    email_header: str = "Remote-Email"
    name_header: str = "Remote-Name"
    groups_header: str = "Remote-Groups"
    admin_group: str = "admins"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_file: str = ""


class AppConfig(BaseModel):
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    heylook: HeylookConfig = Field(default_factory=HeylookConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    renderer: RendererConfig = Field(default_factory=RendererConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    # Provenance & empirical telemetry written by `talking-head-tune` into talking-head.tuned.toml.
    tune_meta: dict[str, Any] = Field(default_factory=dict)

    _explicit_fields: dict[str, set[str]] = PrivateAttr(default_factory=dict)
    _config_path: Path | None = PrivateAttr(default=None)
    _tuned_path: Path | None = PrivateAttr(default=None)
    # section -> fields whose current value was supplied by the tuned overlay (never explicit ones).
    _tuned_fields: dict[str, set[str]] = PrivateAttr(default_factory=dict)

    def is_explicit(self, section: str, field: str) -> bool:
        """True if `section.field` was explicitly set in the user's primary TOML."""
        return field in self._explicit_fields.get(section, set())

    def tuned_fields(self) -> dict[str, set[str]]:
        """Fields currently supplied by the tuned overlay, so a stale overlay can be undone."""
        return {sec: set(keys) for sec, keys in self._tuned_fields.items()}

    def set_tuned_fields(self, fields: dict[str, set[str]]) -> None:
        """Replace the overlay provenance after the tuner rewrites or discards the overlay."""
        self._tuned_fields = {sec: set(keys) for sec, keys in fields.items() if keys}

    @property
    def config_path(self) -> Path | None:
        return self._config_path

    @property
    def tuned_path(self) -> Path | None:
        return self._tuned_path

    def with_mock_mode(self) -> AppConfig:
        """Return a copy wired end-to-end with zero-GPU mock backends."""
        copy = self.model_copy(deep=True)
        copy.heylook.backend = "mock"
        copy.stt.backend = "mock"
        copy.tts.backend = "mock"
        copy.renderer.backend = "mock"
        copy.vision.classifier_backend = "pixel_diff"
        copy.vision.embedding_enable_audio_tower = False
        copy.vision.live_audio_probes_enabled = False
        copy.vision.speculative_warm_on_stt = False
        copy.orchestrator.sync_system_presets = False
        copy.orchestrator.auto_dream_on_close = False
        copy._explicit_fields = {k: set(v) for k, v in self._explicit_fields.items()}
        copy._config_path = self._config_path
        copy._tuned_path = self._tuned_path
        copy._tuned_fields = {k: set(v) for k, v in self._tuned_fields.items()}
        return copy


def tuned_config_path_for(config_path: Path | None) -> Path:
    """Return the companion `.tuned.toml` path for a given config file (or CWD default)."""
    if config_path is None:
        return Path("talking-head.tuned.toml")
    if config_path.name.endswith(".tuned.toml"):
        return config_path
    suffix = config_path.suffix or ".toml"
    return config_path.with_name(f"{config_path.stem}.tuned{suffix}")


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        else:
            merged[k] = v
    return merged


_EMPTY_AS_UNSET_MODEL_KEYS: dict[str, frozenset[str]] = {
    "heylook": frozenset({"model"}),
    "stt": frozenset({"model"}),
    "tts": frozenset({"model"}),
}


def _strip_empty_auto_keys(raw: dict[str, Any]) -> dict[str, Any]:
    """Treat `model = ""` as unset so it neither shadows `.tuned.toml` nor blocks auto-ranking."""
    out: dict[str, Any] = {}
    for sec, val in raw.items():
        auto_keys = _EMPTY_AS_UNSET_MODEL_KEYS.get(sec)
        if isinstance(val, dict) and auto_keys:
            out[sec] = {
                k: v
                for k, v in val.items()
                if not (k in auto_keys and isinstance(v, str) and not v.strip())
            }
        else:
            out[sec] = val
    return out


def _extract_explicit_fields(raw: dict[str, Any]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for sec, val in raw.items():
        if isinstance(val, dict):
            out[sec] = set(val.keys())
    return out


def resolve_heylook_base_url(explicit_url: str = "") -> str:
    """Resolve heylook base URL from explicit setting or HEYLOOK_URL env."""
    if explicit_url.strip():
        return explicit_url.strip()
    env_url = os.environ.get("HEYLOOK_URL", "").strip()
    if env_url:
        return env_url
    return "http://127.0.0.1:8000"


def load_config(
    path: str | Path | None = None,
    *,
    mock: bool = False,
    load_tuned: bool = True,
) -> AppConfig:
    """Load TOML config (plus optional sibling `.tuned.toml` overlay).

    Precedence:
      1. Explicit keys in `path` / `TALKING_HEAD_CONFIG` / `./talking-head.toml`
      2. Empirical tuned keys in sibling `*.tuned.toml` (when `load_tuned=True` and `not mock`)
      3. Environment URL fallback (`HEYLOOK_URL`) when `heylook.base_url` is unset
      4. Pydantic field defaults
    """
    chosen: Path | None = None
    if path is not None:
        chosen = Path(path)
        if not chosen.exists():
            raise FileNotFoundError(f"Config file not found: {chosen}")
    else:
        env_path = os.environ.get("TALKING_HEAD_CONFIG")
        if env_path:
            chosen = Path(env_path)
            if not chosen.exists():
                raise FileNotFoundError(f"TALKING_HEAD_CONFIG not found: {chosen}")
        elif Path("talking-head.toml").exists():
            chosen = Path("talking-head.toml")

    user_raw: dict[str, Any] = {}
    if chosen is not None:
        with chosen.open("rb") as f:
            user_raw = _strip_empty_auto_keys(tomllib.load(f))

    tuned_path = tuned_config_path_for(chosen)
    tuned_raw: dict[str, Any] = {}
    loaded_tuned_path: Path | None = None
    if load_tuned and not mock and tuned_path.exists():
        with tuned_path.open("rb") as f:
            tuned_raw = tomllib.load(f)
        loaded_tuned_path = tuned_path

    merged = _deep_merge_dicts(tuned_raw, user_raw) if tuned_raw else dict(user_raw)
    explicit = _extract_explicit_fields(user_raw)

    # Apply HEYLOOK_URL only if neither user TOML nor tuned TOML specified base_url.
    heylook_sec = merged.get("heylook")
    if not isinstance(heylook_sec, dict) or not str(heylook_sec.get("base_url") or "").strip():
        env_url = resolve_heylook_base_url("")
        if env_url != "http://127.0.0.1:8000":
            merged.setdefault("heylook", {})
            if isinstance(merged["heylook"], dict):
                merged["heylook"]["base_url"] = env_url

    cfg = AppConfig.model_validate(merged)
    cfg._explicit_fields = explicit
    cfg._config_path = chosen
    cfg._tuned_path = loaded_tuned_path
    cfg._tuned_fields = {
        sec: keys - explicit.get(sec, set())
        for sec, keys in _extract_explicit_fields(tuned_raw).items()
        if sec != "tune_meta" and keys - explicit.get(sec, set())
    }

    # When stt/tts use `heylook_audio` without an explicit base_url, inherit heylook.base_url
    # rather than falling back to the standalone mlx-audio default port (8081).
    for audio_sec in ("stt", "tts"):
        sub = getattr(cfg, audio_sec)
        sec_raw = merged.get(audio_sec)
        has_merged_url = isinstance(sec_raw, dict) and bool(str(sec_raw.get("base_url") or "").strip())
        if sub.backend == "heylook_audio" and not cfg.is_explicit(audio_sec, "base_url") and not has_merged_url:
            sub.base_url = cfg.heylook.base_url

    if mock:
        cfg = cfg.with_mock_mode()
    return cfg


def resolve_data_dir(cfg: AppConfig) -> Path:
    """Resolve data directory, letting TALKING_HEAD_DATA_DIR override the unset default."""
    env_data_dir = os.environ.get("TALKING_HEAD_DATA_DIR", "").strip()
    default_data_dir = StorageConfig.model_fields["data_dir"].default
    if (
        env_data_dir
        and cfg.storage.data_dir == default_data_dir
        and not cfg.is_explicit("storage", "data_dir")
    ):
        return Path(env_data_dir)
    return Path(cfg.storage.data_dir)
