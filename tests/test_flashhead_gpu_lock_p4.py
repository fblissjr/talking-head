"""Tests for P4: FlashHead JPEG encoding runs strictly outside `_gpu_lock`."""

from __future__ import annotations

import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from talking_head.config import RendererConfig
from talking_head.renderer.flashhead_backend import (
    FlashHeadAudioAccumulator,
    FlashHeadLiteBackend,
)


def _make_backend_with_lock_probe(tmp_path: Path) -> tuple[FlashHeadLiteBackend, list[bool]]:
    """Build a FlashHeadLiteBackend whose `_encode_rgb` tests whether another thread can acquire `_gpu_lock`."""
    cfg = RendererConfig(backend="flashhead_lite", flashhead_idle_loop_chunks=1)
    backend = FlashHeadLiteBackend(cfg)
    backend._repo_dir = tmp_path
    backend._motion_frames_num = 0
    backend._slice_len = 3
    backend._cached_audio_duration = 0.2

    class _FakeLatent:
        def __getitem__(self, _idx: Any) -> "_FakeLatent":
            return self

        def clone(self) -> "_FakeLatent":
            return _FakeLatent()

    pipe = types.SimpleNamespace(
        person_name="p1",
        ref_img_latent_dict={"p1": _FakeLatent()},
        latent_motion_frames=_FakeLatent(),
        reset_person_name=lambda name: setattr(pipe, "person_name", name),
    )
    backend._pipeline = pipe
    backend._active_pose_key = "p1"
    backend._fn_get_audio_embedding = lambda _p, audio, _s, _e: audio
    backend._fn_run_pipeline = lambda _p, _emb: np.full((3, 64, 64, 3), 120, dtype=np.uint8)

    lock_free_during_encode: list[bool] = []
    orig_encode = backend._encode_rgb

    def _probe_encode(img: Image.Image) -> str:
        # Try acquiring `_gpu_lock` from a DIFFERENT thread while encoding is in progress:
        # since `_gpu_lock` is an RLock, only another thread can observe whether it is held!
        result = [False]

        def _try_acquire() -> None:
            got = backend._gpu_lock.acquire(blocking=False)
            if got:
                result[0] = True
                backend._gpu_lock.release()

        t = threading.Thread(target=_try_acquire)
        t.start()
        t.join()
        lock_free_during_encode.append(result[0])
        return orig_encode(img)

    backend._encode_rgb = _probe_encode  # type: ignore[method-assign]
    return backend, lock_free_during_encode


def test_p4_live_infer_and_idle_bake_release_gpu_lock_before_jpeg_encoding(tmp_path: Path) -> None:
    backend, lock_free = _make_backend_with_lock_probe(tmp_path)
    audio = np.zeros(3200, dtype=np.float32)

    # 1) _infer_chunk_sync releases _gpu_lock before JPEG encoding
    jpegs1 = backend._infer_chunk_sync(audio, 3)
    assert len(jpegs1) == 3
    assert lock_free and all(lock_free), f"_gpu_lock was held during _infer_chunk_sync encode: {lock_free}"

    # 2) _infer_pose_chunk_sync releases _gpu_lock before JPEG encoding
    lock_free.clear()
    acc = FlashHeadAudioAccumulator()
    jpegs2 = backend._infer_pose_chunk_sync(audio, 3, pose_key="p1", acc=acc)
    assert len(jpegs2) == 3
    assert lock_free and all(lock_free), f"_gpu_lock was held during _infer_pose_chunk_sync encode: {lock_free}"

    # 3) _bake_idle_chunk_sync releases _gpu_lock before JPEG encoding
    lock_free.clear()
    clip = backend._bake_idle_chunk_sync("p1", force=True)
    assert clip is not None and len(clip.frames_b64) == 3
    assert lock_free and all(lock_free), f"_gpu_lock was held during _bake_idle_chunk_sync encode: {lock_free}"
