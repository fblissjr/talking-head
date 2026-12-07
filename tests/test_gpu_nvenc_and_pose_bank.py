"""Tests for Wave 2 GPU halves: FlashHead multi-pose VRAM bank and h264_nvenc WebRTC encoder."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from talking_head.config import RendererConfig
from talking_head.renderer.flashhead_backend import FlashHeadLiteBackend
from talking_head.transport.webrtc import (
    WebRTCManager,
    install_nvenc_h264_encoder,
    probe_nvenc_h264,
)


def _img_b64(rgb: tuple[int, int, int]) -> str:
    im = Image.new("RGB", (64, 64), rgb)
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.asyncio
async def test_flashhead_pose_bank_hits_eviction_and_persona_recall(tmp_path: Path) -> None:
    backend = FlashHeadLiteBackend(RendererConfig(backend="flashhead_lite"))
    backend._repo_dir = tmp_path
    backend._max_pose_bank = 2

    encode_calls: list[str] = []

    class _FakeVAE:
        def encode(self, video_frames: torch.Tensor) -> torch.Tensor:
            encode_calls.append("vae_encode")
            return torch.ones((16, 2, 4, 4), dtype=torch.float32) * float(len(encode_calls))

    class _FakePipeline:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.param_dtype = torch.float32
            self.target_h = 512
            self.target_w = 512
            self.frame_num = 4
            self.vae = _FakeVAE()
            self.cond_image_dict: dict = {}
            self.cond_image_tensor_dict: dict = {}
            self.ref_img_latent_dict: dict = {}
            self.person_name: str | None = None
            self.reset_calls: list[str] = []

        def reset_person_name(self, person_name: str | None = None) -> None:
            if person_name is not None and person_name in self.cond_image_dict:
                self.person_name = person_name
            self.reset_calls.append(str(self.person_name))

    fake_pipe = _FakePipeline()
    backend._pipeline = fake_pipe

    def fake_get_base_data(pipeline, *, cond_image_path_or_dir: str, base_seed: int, use_face_crop: bool) -> None:
        stem = Path(cond_image_path_or_dir).stem
        encode_calls.append("get_base_data")
        pipeline.cond_image_dict[stem] = Image.open(cond_image_path_or_dir).convert("RGB")
        pipeline.cond_image_tensor_dict[stem] = torch.zeros((1, 3, 1, 512, 512))
        pipeline.ref_img_latent_dict[stem] = torch.ones((16, 2, 4, 4))
        pipeline.person_name = stem

    backend._fn_get_base_data = fake_get_base_data
    backend._fn_resize_and_centercrop = lambda im, size: torch.zeros((1, 3, 1, size[0], size[1]))

    b64_a = _img_b64((200, 30, 30))
    b64_b = _img_b64((30, 200, 30))
    b64_c = _img_b64((30, 30, 200))

    # 1. Cold init on Portrait A -> get_base_data (miss #1)
    await backend.configure(portrait_b64=b64_a, persona_id="alice")
    assert backend.pose_bank_misses == 1
    assert backend.pose_bank_hits == 0
    assert encode_calls == ["get_base_data"]

    # 2. Portrait B -> incremental vae_encode without wiping A (miss #2)
    await backend.configure(portrait_b64=b64_b, persona_id="bob")
    assert backend.pose_bank_misses == 2
    assert encode_calls == ["get_base_data", "vae_encode"]
    assert backend.pose_bank_stats()["size"] == 2

    # 3. Switch back to Portrait A -> instant cache HIT (0 extra encodes!)
    await backend.configure(portrait_b64=b64_a, persona_id="alice")
    assert backend.pose_bank_hits == 1
    assert encode_calls == ["get_base_data", "vae_encode"]

    # 4. Recall Bob by persona_id alone -> instant cache HIT (0 extra encodes!)
    await backend.configure(persona_id="bob")
    assert backend.pose_bank_hits == 2
    assert encode_calls == ["get_base_data", "vae_encode"]

    # 5. Add Portrait C -> evicts LRU ("alice", since "bob" was touched most recently)
    await backend.configure(portrait_b64=b64_c, persona_id="carol")
    assert backend.pose_bank_misses == 3
    assert backend.pose_bank_stats()["size"] == 2
    assert "alice" not in backend._persona_pose_keys
    assert "bob" in backend._persona_pose_keys
    await backend.aclose()


def test_nvenc_probe_and_aiortc_h264_encoder_live() -> None:
    if not probe_nvenc_h264():
        pytest.skip("h264_nvenc not available on this host")

    import av
    from aiortc.codecs.h264 import H264Encoder

    enc_name = install_nvenc_h264_encoder()
    assert enc_name == "h264_nvenc"
    mgr = WebRTCManager()
    assert mgr.video_encoder_name == "h264_nvenc"

    encoder = H264Encoder()
    frame = av.VideoFrame.from_ndarray(
        np.full((512, 512, 3), 90, dtype=np.uint8), format="rgb24"
    ).reformat(format="yuv420p")
    from fractions import Fraction

    frame.pts = 0
    frame.time_base = Fraction(1, 90000)
    pkts, ts = encoder.encode(frame, force_keyframe=True)
    assert isinstance(ts, int)
    assert len(pkts) >= 1
    assert encoder.codec is not None
    assert encoder.codec.name == "h264_nvenc"
