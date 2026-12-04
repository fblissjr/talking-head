"""Explicit configuration for talking-head orchestrator and renderer.

Follows heylookitsanllm's no-silent-fallback discipline: every active backend
and endpoint is explicitly reported to the UI so the user always knows what is
actually executing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (MuseTalk 1.5 RTX 4090 worker venv)
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]

from pydantic import BaseModel, Field


class OrchestratorConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    # Default avatar portrait shown in the UI and sent to the renderer on session start.
    default_persona: str = "teacher"
    # Eagerly dispatch first speakable clauses to TTS while LLM is still streaming.
    chunking_enabled: bool = True
    # Use WebRTC (H.264/Opus) when `aiortc` is installed for open-speaker browser AEC.
    prefer_webrtc: bool = True


class HeylookConfig(BaseModel):
    backend: Literal["heylook_messages", "mock"] = "heylook_messages"
    base_url: str = "http://127.0.0.1:8000"
    api_key: str = ""
    model: str = ""
    thinking_enabled: bool = False
    thinking_budget_tokens: int = 128
    # Optional overrides; None defers to heylook's 4-layer sampler cascade.
    max_tokens: int | None = 180
    temperature: float | None = None
    timeout_seconds: float = 30.0


class STTConfig(BaseModel):
    backend: Literal["heylook_audio", "openai_compat", "mock"] = "heylook_audio"
    base_url: str = "http://127.0.0.1:8081"
    api_key: str = ""
    model: str = "mlx-community/parakeet-tdt-0.6b-v3"
    language: str = "en"
    timeout_seconds: float = 15.0


class TTSConfig(BaseModel):
    backend: Literal["heylook_audio", "openai_compat", "mock"] = "heylook_audio"
    base_url: str = "http://127.0.0.1:8081"
    api_key: str = ""
    model: str = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
    voice: str = "default"
    ref_audio_path: str = ""
    ref_text: str = ""
    sample_rate: int = 24000
    timeout_seconds: float = 30.0


class VADConfig(BaseModel):
    backend: Literal["energy", "silero_smart_turn"] = "energy"
    silence_ms: int = 650
    min_speech_ms: int = 220
    pre_roll_ms: int = 250
    rms_threshold: float = 0.015
    # Stricter speech thresholds while avatar speakers are playing (open-speaker AEC safety net)
    barge_in_rms_multiplier: float = 2.2
    silero_onnx_path: str = ""
    silero_threshold: float = 0.5
    silero_barge_in_threshold: float = 0.78
    barge_in_grace_ms: int = 350
    smart_turn_onnx_path: str = ""
    smart_turn_threshold: float = 0.5
    max_incomplete_silence_ms: int = 2200


class RendererConfig(BaseModel):
    ws_url: str = "ws://127.0.0.1:8766/ws/render"
    host: str = "0.0.0.0"
    port: int = 8766
    backend: Literal["mock", "musetalk", "flashhead_lite"] = "mock"
    target_fps: int = 25
    jpeg_quality: int = 82
    show_inpaint_box: bool = False
    musetalk_repo_dir: str = ""
    # Directory created by `talking-head-prep-avatar` (or a parent dir containing `<persona_id>/` kits).
    musetalk_avatar_dir: str = ""
    musetalk_idle_video: str = ""
    musetalk_version: Literal["v15", "v1"] = "v15"
    musetalk_batch_size: int = 8
    musetalk_whisper_dir: str = ""
    musetalk_vae_dir: str = ""
    musetalk_unet_model_path: str = ""
    musetalk_unet_config: str = ""
    flashhead_repo_dir: str = ""
    flashhead_ckpt_dir: str = ""
    flashhead_wav2vec_dir: str = ""
    flashhead_portrait: str = ""
    # False avoids GPU lock contention on speech onset; True runs continuous silent diffusion.
    flashhead_use_idle_diffusion: bool = False


class AppConfig(BaseModel):
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    heylook: HeylookConfig = Field(default_factory=HeylookConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    renderer: RendererConfig = Field(default_factory=RendererConfig)

    def with_mock_mode(self) -> AppConfig:
        """Return a copy wired end-to-end with zero-GPU mock backends."""
        copy = self.model_copy(deep=True)
        copy.heylook.backend = "mock"
        copy.stt.backend = "mock"
        copy.tts.backend = "mock"
        copy.renderer.backend = "mock"
        return copy


def load_config(path: str | Path | None = None, *, mock: bool = False) -> AppConfig:
    """Load TOML config if provided or present at ./talking-head.toml."""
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

    raw: dict = {}
    if chosen is not None:
        with chosen.open("rb") as f:
            raw = tomllib.load(f)

    cfg = AppConfig.model_validate(raw)
    if mock:
        cfg = cfg.with_mock_mode()
    return cfg
