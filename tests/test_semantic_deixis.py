"""Tests for Phase 2B semantic visual & motion deixis probes on EmbeddingGemma 2."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import pytest
from PIL import Image

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.orchestrator.decisions_vision import (
    DEFAULT_TALKING_HEAD_PROBES,
    DecisionsVisionObserver,
    load_probe_catalog,
)
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend
from talking_head.vision_geometry import VisionGeometry


def _color_jpeg_b64(rgb: tuple[int, int, int], size: tuple[int, int] = (320, 240)) -> str:
    img = Image.new("RGB", size, color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _SemanticDeixisEmbedder:
    """Deterministic embedder with distinct orthogonal axes for visual/motion deixis."""

    backend_name = "semantic_fake"
    dimensions = 6
    prompt_name = "Retrieval-query"

    def __init__(self, *, fail_on_utterance: bool = False) -> None:
        self.fail_on_utterance = fail_on_utterance
        self.text_batches: list[list[str]] = []

    @staticmethod
    def _unit(vec: list[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    def _encode_text(self, raw: str) -> np.ndarray:
        t = raw.lower()
        # Axes: 0=base/camera-neutral, 1=detail+, 2=detail-, 3=motion+, 4=motion-, 5=extra
        if "asking someone on this video call" in t or "holding something up to the webcam" in t or "visually inspect my appearance" in t:
            return self._unit([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        if "ordinary voice conversation about general knowledge" in t or "figurative phrases like i see" in t or "chatting about abstract topics" in t:
            return self._unit([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        if "watch me move live on camera" in t or "performing a live physical action" in t or "track my live movement" in t:
            return self._unit([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        if "without live movement on camera" in t or "static appearance like hair" in t or "without asking anyone to watch physical motion" in t:
            return self._unit([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        # Natural spoken test utterances:
        if "hair look messy" in t or "shirt look on me" in t:
            return self._unit([0.0, 0.9, 0.0, 0.1, 0.6, 0.0])
        if "nodding or shaking" in t or "spin this pen" in t:
            return self._unit([0.0, 0.3, 0.0, 0.9, 0.0, 0.0])
        if "sky on mars" in t or "see what you mean" in t or "tell me a joke" in t:
            return self._unit([0.0, 0.0, 0.9, 0.0, 0.9, 0.0])
        return self._unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None
    ) -> np.ndarray:
        self.text_batches.append(list(texts))
        if self.fail_on_utterance and len(texts) == 1:
            raise RuntimeError("transient text embed error")
        return np.stack([self._encode_text(t) for t in texts], axis=0)

    async def embed_image(
        self, jpeg_b64: str, *, request_id: str | None = None
    ) -> np.ndarray:
        _ = (jpeg_b64, request_id)
        return self._unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    async def embed_frames(
        self, frames_b64: list[str], *, request_id: str | None = None
    ) -> np.ndarray:
        _ = (frames_b64, request_id)
        return self._unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    async def abort_request(self, request_id: str) -> None:
        return None

    async def aclose(self) -> None:
        return None


class _DegenerateEmbedder(_SemanticDeixisEmbedder):
    """Maps every text to the same vector (mimics vision-only synthetic test mocks)."""

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None
    ) -> np.ndarray:
        self.text_batches.append(list(texts))
        return np.stack([self._unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) for _ in texts], axis=0)


def test_default_catalog_includes_deixis_and_custom_catalog_omits_cleanly(tmp_path: Path) -> None:
    assert DEFAULT_TALKING_HEAD_PROBES.deixis is not None
    assert len(DEFAULT_TALKING_HEAD_PROBES.deixis.detail_positive_prompts) == 3
    assert len(DEFAULT_TALKING_HEAD_PROBES.deixis.motion_negative_prompts) == 3

    minimal = tmp_path / "minimal.json"
    minimal.write_text(json.dumps({"choices": [], "binaries": [], "scores": []}), encoding="utf-8")
    loaded = load_probe_catalog(minimal)
    assert loaded.deixis is None


@pytest.mark.asyncio
async def test_semantic_deixis_escalates_natural_speech_and_rejects_regex_false_positives() -> None:
    embedder = _SemanticDeixisEmbedder()
    obs = DecisionsVisionObserver(embedder, ema_alpha=0.9)
    geom = VisionGeometry(patch_align_px=32, min_pixels=65536, supports_video=True)
    frame = _color_jpeg_b64((140, 140, 140), size=(640, 480))

    # Turn 1: first_frame establishes baseline
    d1 = await obs.inspect_turn(
        latest_jpeg_b64=frame,
        vision_enabled=True,
        mode="smart_kv",
        now=10.0,
        user_text="Tell me a joke.",
        geometry=geom,
    )
    assert d1.media_tier == "still_ambient"
    assert obs._engine is not None and obs._engine.deixis_ready is True

    # Hard negative that WOULD have tripped _DETAIL_DEIXIS_RE ("what color") stays cues_only!
    d2 = await obs.inspect_turn(
        latest_jpeg_b64=frame,
        vision_enabled=True,
        mode="smart_kv",
        now=11.0,
        user_text="What color is the sky on Mars?",
        geometry=geom,
    )
    assert d2.media_tier == "cues_only"
    assert d2.attach_image_b64 is None

    # Natural visual question with NO regex keywords escalates cleanly to still_detail
    d3 = await obs.inspect_turn(
        latest_jpeg_b64=frame,
        vision_enabled=True,
        mode="smart_kv",
        now=12.0,
        user_text="Does my hair look messy right now?",
        geometry=geom,
    )
    assert d3.media_tier == "still_detail"
    assert d3.reason == "semantic_visual_deixis"
    assert d3.attach_image_b64 is not None

    # Natural motion question with NO regex keywords escalates to video_burst when ring has frames
    obs.push_frame(frame, now=12.5)
    obs.push_frame(frame, now=13.0)
    d4 = await obs.inspect_turn(
        latest_jpeg_b64=frame,
        vision_enabled=True,
        mode="smart_kv",
        now=13.2,
        user_text="Am I nodding or shaking my head right now?",
        allow_video=True,
        geometry=geom,
    )
    assert d4.media_tier == "video_burst"
    assert d4.reason == "semantic_motion_deixis_video"
    assert d4.attach_video_frames_b64 is not None
    assert len(d4.attach_video_frames_b64) == 2

    # Same motion question with allow_video=False degrades cleanly to still_detail
    d5 = await obs.inspect_turn(
        latest_jpeg_b64=frame,
        vision_enabled=True,
        mode="smart_kv",
        now=13.5,
        user_text="Am I nodding or shaking my head right now?",
        allow_video=False,
        geometry=geom,
    )
    assert d5.media_tier == "still_detail"
    assert d5.reason == "semantic_visual_deixis"


@pytest.mark.asyncio
async def test_semantic_deixis_fallbacks_for_degenerate_mock_short_text_and_errors() -> None:
    # 1) Degenerate mock collapses prototypes -> falls back to regex without embedding user text
    deg = _DegenerateEmbedder()
    obs_deg = DecisionsVisionObserver(deg)
    res_detail = await obs_deg.classify_deixis("Hey look at this drawing!")
    assert res_detail.kind == "detail"
    assert res_detail.source == "regex"
    assert obs_deg._engine is not None and obs_deg._engine.deixis_ready is False
    # Only the single startup prototype batch ran; user utterance was not embedded.
    assert len(deg.text_batches) == 1

    # 2) Single-word utterance below min_words skips embedding
    sem = _SemanticDeixisEmbedder()
    obs_sem = DecisionsVisionObserver(sem)
    res_short = await obs_sem.classify_deixis("Hi")
    assert res_short.kind == "none"
    assert res_short.source == "regex"
    assert len(sem.text_batches) == 0

    # 3) Transient embed_texts error on utterance falls back to regex cleanly
    flaky = _SemanticDeixisEmbedder(fail_on_utterance=True)
    obs_flaky = DecisionsVisionObserver(flaky)
    res_err = await obs_flaky.classify_deixis("Watch this trick right now!")
    assert res_err.kind == "motion"
    assert res_err.source == "regex"


@pytest.mark.asyncio
async def test_turn_manager_audio_turn_uses_semantic_deixis_once_and_skips_when_camera_off() -> None:
    embedder = _SemanticDeixisEmbedder()
    observer = DecisionsVisionObserver(embedder, ema_alpha=0.9)
    llm_calls: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []

    class _RecordingLLM:
        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            llm_calls.append(
                {
                    "system_prompt": kwargs["system_prompt"],
                    "image_b64": kwargs.get("image_b64"),
                }
            )
            yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
            yield LLMStreamEvent(kind="text", text="Looks good!")
            yield LLMStreamEvent(kind="done")

        async def abort_request(self, req_id: str) -> bool:
            return True

        async def end_reasoning(self, req_id: str) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    stt = MockSTTClient(canned_text="Does my hair look messy right now?")
    renderer = InProcessRendererClient(MockAvatarBackend())
    manager = TurnManager(
        llm=_RecordingLLM(),
        stt=stt,
        tts=MockTTSClient(),
        renderer=renderer,
        emit=lambda _ev: asyncio.sleep(0),
        vision_enabled=False,
        vision_mode="off",
        vision_observer=observer,
        on_turn_finished=lambda rec: asyncio.sleep(0, result=finished.append(rec)),
    )
    pcm = (np.zeros(16000, dtype=np.int16)).tobytes()
    await renderer.connect(manager.on_renderer_frame)
    try:
        # Turn 1 (camera OFF): zero embed_texts calls
        await manager.start_audio_turn(pcm, sample_rate=16000)
        await manager.wait_active_turn()
        assert len(embedder.text_batches) == 0

        # Turn 2 (camera ON, first frame baseline)
        manager.vision_enabled = True
        manager.vision_mode = "smart_kv"
        frame = _color_jpeg_b64((150, 150, 150))
        manager.update_webcam_frame(frame)
        stt.canned_text = "Tell me a joke."
        await manager.start_audio_turn(pcm, sample_rate=16000)
        await manager.wait_active_turn()
        assert llm_calls[-1]["image_b64"] is not None  # first frame

        # Turn 3 (camera ON, static frame, spoken natural deixis with NO regex keywords)
        batches_before = len(embedder.text_batches)
        stt.canned_text = "Does my hair look messy right now?"
        await manager.start_audio_turn(pcm, sample_rate=16000)
        await manager.wait_active_turn()

        # Utterance embedded strictly ONCE (passed into _inspect_vision_turn, never duplicated)
        assert len(embedder.text_batches) == batches_before + 1
        assert embedder.text_batches[-1] == ["Does my hair look messy right now?"]
        # Escalated to still_detail and attached to LLM!
        assert llm_calls[-1]["image_b64"] is not None
        metrics = finished[-1]["metrics"]
        assert metrics.vision_media_tier == "still_detail"
        assert metrics.notes["deixis_probe"]["kind"] == "detail"
        assert metrics.notes["deixis_probe"]["source"] == "semantic"
        # System prompt stays identical between Turn 2 and Turn 3 (KV cache intact)
        assert llm_calls[-2]["system_prompt"] == llm_calls[-1]["system_prompt"]
    finally:
        await renderer.aclose()
