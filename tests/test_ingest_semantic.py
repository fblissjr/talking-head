"""Offline unit tests for Phase 1B Workshop semantic portrait & voice-clip scoring."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

import numpy as np
import pytest

from talking_head.clients.embeddings import AudioWindowEmbedding, l2_normalize_rows
from talking_head.config import OrchestratorConfig, VisionConfig
from talking_head.ingest import (
    pick_clean_voice_clip_semantic,
    rerank_portrait_candidates,
)


def test_phase1_and_audio_tower_flag_defaults() -> None:
    vcfg = VisionConfig()
    ocfg = OrchestratorConfig()
    assert vcfg.embedding_enable_audio_tower is True
    assert vcfg.live_audio_probes_enabled is True
    assert vcfg.workshop_semantic_ingest is False
    assert ocfg.memory_dedup_enabled is True
    assert ocfg.memory_dedup_supersede_enabled is False
    assert ocfg.memory_dedup_skip_threshold == 0.95


class _DeterministicPortraitEmbedder:
    """Maps JPEG marker bytes and text probe phrases onto a clean 6-d orthogonal basis.

    Axes:
      0: neutral closed-mouth front-facing anchor
      1: talking mid-sentence / blurry / turned away (anchor negative)
      2: smiling
      3: surprised
      4: waving
      5: thinking
    """

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.text_tasks: list[str | None] = []

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None, task: str | None = None
    ) -> np.ndarray:
        _ = prompt_name
        self.text_tasks.append(task)
        if self.should_fail:
            raise RuntimeError("portrait embedder offline")
        rows: list[np.ndarray] = []
        for raw in texts:
            t = raw.lower()
            v = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            if "mouth closed" in t or "closed lips" in t:
                v[0] = 1.0
            elif "mouth wide open" in t or "blurry" in t or "side profile" in t:
                v[1] = 1.0
            elif "unsmiling" in t or "neutral flat" in t:
                v[0] = 0.8
            elif "smiling" in t or "laughing" in t:
                v[2] = 1.0
            elif "surprised" in t or "wide eyes" in t:
                v[3] = 1.0
            elif "waving" in t:
                v[4] = 1.0
            elif "thoughtful" in t or "pondering" in t:
                v[5] = 1.0
            else:
                # Contrastive neutral negative for pose probes
                v[0] = 0.8
            rows.append(np.asarray(v, dtype=np.float32))
        return l2_normalize_rows(np.stack(rows, axis=0))

    async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
        _ = request_id
        tag = base64.b64decode(jpeg_b64).decode("ascii")
        mapping = {
            "OPEN_MOUTH": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "NEUTRAL_ANCHOR": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "SMILING_POSE": [0.3, 0.0, 0.95, 0.0, 0.0, 0.0],
            "SURPRISED_POSE": [0.2, 0.0, 0.0, 0.98, 0.0, 0.0],
            "NO_FACE_NEUTRAL": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
        return l2_normalize_rows(np.asarray(mapping[tag], dtype=np.float32))


def test_rerank_portrait_candidates_promotes_anchor_and_tags_reflex_poses() -> None:
    cands = [
        # Highest sharpness, but mid-sentence open mouth!
        {"index": 0, "timestamp_s": 0.5, "sharpness": 500.0, "face_detected": True, "cropped_jpeg": b"OPEN_MOUTH"},
        # Slightly lower sharpness, but ideal closed-mouth front-facing anchor
        {"index": 1, "timestamp_s": 2.0, "sharpness": 240.0, "face_detected": True, "cropped_jpeg": b"NEUTRAL_ANCHOR"},
        # Expressive smiling frame
        {"index": 2, "timestamp_s": 4.0, "sharpness": 220.0, "face_detected": True, "cropped_jpeg": b"SMILING_POSE"},
        # Expressive surprised frame
        {"index": 3, "timestamp_s": 6.0, "sharpness": 200.0, "face_detected": True, "cropped_jpeg": b"SURPRISED_POSE"},
        # Faceless frame stays behind face-detected frames even if neutral
        {"index": 4, "timestamp_s": 8.0, "sharpness": 900.0, "face_detected": False, "cropped_jpeg": b"NO_FACE_NEUTRAL"},
    ]
    embedder = _DeterministicPortraitEmbedder()
    ranked = asyncio.run(rerank_portrait_candidates(cands, embedder, max_keep=4))

    assert embedder.text_tasks == ["query"]
    assert len(ranked) == 4
    assert [c["index"] for c in ranked] == [0, 1, 2, 3]
    # Anchor frame promoted to #0 over sharper open-mouth frame
    assert ranked[0]["cropped_jpeg"] == b"NEUTRAL_ANCHOR"
    assert ranked[0]["anchor_score"] > 0.9
    # Open-mouth frame dropped behind anchor & smiling frames
    assert ranked[-1]["cropped_jpeg"] == b"OPEN_MOUTH"
    assert ranked[-1]["anchor_score"] < 0.1
    # Reflex pose tags attached cleanly
    by_tag = {c["cropped_jpeg"]: c for c in ranked}
    assert by_tag[b"SMILING_POSE"]["suggested_pose"] == "smiling"
    assert by_tag[b"SURPRISED_POSE"]["suggested_pose"] == "surprised"
    # Faceless frame was trimmed by max_keep=4
    assert b"NO_FACE_NEUTRAL" not in by_tag


def test_rerank_portrait_candidates_falls_back_on_error() -> None:
    cands = [
        {"index": 0, "timestamp_s": 0.5, "sharpness": 500.0, "face_detected": True, "cropped_jpeg": b"OPEN_MOUTH"},
        {"index": 1, "timestamp_s": 2.0, "sharpness": 240.0, "face_detected": True, "cropped_jpeg": b"NEUTRAL_ANCHOR"},
    ]
    ranked = asyncio.run(rerank_portrait_candidates(cands, _DeterministicPortraitEmbedder(should_fail=True), max_keep=2))
    assert [c["cropped_jpeg"] for c in ranked] == [b"OPEN_MOUTH", b"NEUTRAL_ANCHOR"]
    assert "anchor_score" not in ranked[0]


def _make_speech_like_pcm16(duration_s: float, *, sr: int = 24000, amp: float = 0.25) -> bytes:
    """Generate modulated speech-like bursts with brief pauses so SNR & speech_ratio look realistic."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 0.7 s on / 0.3 s quiet cadence (70% active speech ratio)
    env = ((t % 1.0) < 0.7).astype(np.float32)
    sig = amp * env * np.sin(2.0 * np.pi * 190.0 * t)
    return np.clip(np.round(sig * 32767.0), -32768, 32767).astype("<i2").tobytes()


class _DeterministicAudioWindowEmbedder:
    """Marks window [0..8.5 s] as background music and [12..20.5 s] as clean solo speech."""

    supports_audio = True

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.window_calls = 0

    async def embed_texts(
        self, texts: list[str], *, prompt_name: str | None = None, task: str | None = None
    ) -> np.ndarray:
        _ = (prompt_name, task)
        if self.should_fail:
            raise RuntimeError("audio embedder offline")
        rows: list[np.ndarray] = []
        for raw in texts:
            t = raw.lower()
            if "solo human speech" in t or "speaking clearly" in t:
                rows.append(np.array([1.0, 0.0], dtype=np.float32))
            else:
                rows.append(np.array([0.0, 1.0], dtype=np.float32))
        return l2_normalize_rows(np.stack(rows, axis=0))

    async def embed_audio_windows(
        self, wav_bytes: bytes, *, seconds: float = 8.5, stride: float = 3.0, request_id: str | None = None
    ) -> list[AudioWindowEmbedding]:
        _ = (wav_bytes, seconds, stride, request_id)
        self.window_calls += 1
        return [
            # Window 0: louder music/laughter -> negative semantic score
            AudioWindowEmbedding(0.0, 8.5, np.array([0.0, 1.0], dtype=np.float32)),
            # Window 1: clean solo speech -> strong positive semantic score (below short window)
            AudioWindowEmbedding(12.0, 20.5, np.array([0.85, 0.15], dtype=np.float32)),
            # Voiced ultra-short window (< 1.0 s) with HIGHER semantic score -> must be gated out!
            AudioWindowEmbedding(23.0, 23.4, np.array([1.0, 0.0], dtype=np.float32)),
        ]


def test_pick_clean_voice_clip_semantic_prefers_clean_speech_over_music() -> None:
    sr = 24000
    # First 12 s: louder music-like energy; second 12 s: clean slightly quieter speech
    part_music = _make_speech_like_pcm16(12.0, sr=sr, amp=0.45)
    part_clean = _make_speech_like_pcm16(12.0, sr=sr, amp=0.22)
    full_pcm = part_music + part_clean

    embedder = _DeterministicAudioWindowEmbedder()
    chosen_pcm, meta = asyncio.run(
        pick_clean_voice_clip_semantic(full_pcm, embedder, sample_rate=sr)
    )
    assert embedder.window_calls == 1
    assert len(chosen_pcm) > 0
    assert meta["selector"] == "embedding_audio_windows"
    assert meta["semantic_clean_score"] > 0.85
    # Chosen start is in the second half (around 12 s), NOT the louder first half or gated 23 s window
    assert 11.0 <= meta["start_s"] <= 13.0
    assert 6.0 <= meta["duration_s"] <= 10.0


def test_pick_clean_voice_clip_semantic_falls_back_on_error_or_no_audio() -> None:
    sr = 24000
    pcm = _make_speech_like_pcm16(16.0, sr=sr, amp=0.25)

    chosen_err, meta_err = asyncio.run(
        pick_clean_voice_clip_semantic(
            pcm, _DeterministicAudioWindowEmbedder(should_fail=True), sample_rate=sr
        )
    )
    assert len(chosen_err) > 0
    assert "selector" not in meta_err
    assert 6.0 <= meta_err["duration_s"] <= 10.0

    class _NoAudio:
        supports_audio = False

    chosen_no, meta_no = asyncio.run(
        pick_clean_voice_clip_semantic(pcm, _NoAudio(), sample_rate=sr)
    )
    assert len(chosen_no) > 0
    assert "selector" not in meta_no
