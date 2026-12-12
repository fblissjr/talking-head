"""Shared objects of one app, and the helpers built on them.

`create_orchestrator_app` builds every object; nothing here constructs one. A helper module
has `build(services)`, which returns its functions bound to those objects.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from talking_head.auth import RequestAuthResolver
from talking_head.clients.heylook import LLMClient
from talking_head.config import AppConfig
from talking_head.db import BlobStore, Repository
from talking_head.orchestrator.app_presets import AppPresetRegistry
from talking_head.orchestrator.call_registry import CallRegistry
from talking_head.orchestrator.decisions_audio import DecisionsAudioObserver
from talking_head.orchestrator.decisions_vision import ProbeCatalog, VisionEmbedder
from talking_head.orchestrator.dreamer import MemoryDreamer
from talking_head.transport.webrtc import WebRTCManager


@dataclass
class AppServices:
    config: AppConfig
    repo: Repository
    blobs: BlobStore
    llm: LLMClient
    clients: dict[str, Any]  # "stt" and "tts"; rebuilt in place when a tune changes them
    app_presets: AppPresetRegistry
    auth_resolver: RequestAuthResolver
    webrtc: WebRTCManager
    calls: CallRegistry  # active live calls keyed by WebSocket session_id
    runtime_state: dict[str, Any]
    shared_vision_embedder: VisionEmbedder | None
    resolved_data_dir: Path
    in_process_renderer: bool
    dreamer: MemoryDreamer
    ensure_system_presets_synced: Callable[[], Awaitable[None]]
    probe_catalog: ProbeCatalog
    shared_audio_observer: DecisionsAudioObserver | None = None
    dream_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    shared_vad: dict[str, Any] = field(
        default_factory=lambda: {"silero_session": None, "smart_turn": None}
    )

    # Helper namespaces, set in dependency order by `create_orchestrator_app`.
    access: Any = None
    live_sessions: Any = None
    model_info: Any = None
    voices: Any = None
    characters: Any = None
    presets: Any = None
    # The `/api/voices` handler, which the guided creator also calls.
    voice_catalog: Any = None
