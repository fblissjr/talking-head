"""Offline unit tests for Phase 0 shared multimodal EmbeddingGemma 2 service."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import numpy as np
import pytest

from talking_head.audio_utils import pcm16_to_wav_bytes
from talking_head.clients.embeddings import (
    AudioWindowEmbedding,
    EmbeddingSpace,
    FailoverEmbedder,
    HeylookAneEmbeddingAdapter,
    LocalCudaEmbeddingGemma2,
    _decode_pil_rgb,
    l2_normalize_rows,
    pad_audio_to_sscp_multiple,
    resolve_prompt_name,
    trim_visual_padding,
)
from talking_head.clients.heylook import (
    HeylookHTTPStatusError,
    HeylookMessagesClient,
    HeylookModelInfo,
)
from talking_head.config import HeylookConfig


def _make_wav(duration_s: float, *, sr: int = 16000) -> bytes:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    pcm = (np.sin(2.0 * np.pi * 220.0 * t) * 12000.0).astype("<i2")
    return pcm16_to_wav_bytes(pcm.tobytes(), sample_rate=sr)


def test_resolve_prompt_name_tasks_and_aliases() -> None:
    adv = ("SearchQuery", "Document", "SentenceSimilarity", "Classification")
    assert resolve_prompt_name(task="query", advertised=adv) == "SearchQuery"
    assert resolve_prompt_name(task="document", advertised=adv) == "Document"
    assert resolve_prompt_name(task="similarity", advertised=adv) == "SentenceSimilarity"
    assert resolve_prompt_name(task="classification", advertised=adv) == "Classification"
    # Alias mapping: local ST prompt name maps to heylook SearchQuery
    assert resolve_prompt_name(prompt_name="Retrieval-query", advertised=adv) == "SearchQuery"
    # Explicit empty string disables prompt_name
    assert resolve_prompt_name(prompt_name="", task="query", advertised=adv) == ""
    # No advertised set -> first canonical alias
    assert resolve_prompt_name(task="similarity") == "SentenceSimilarity"


def test_pad_audio_to_sscp_multiple_640() -> None:
    empty = pad_audio_to_sscp_multiple(np.zeros((0,), dtype=np.float32))
    assert empty.size == 0

    exact = np.ones((16000,), dtype=np.float32)  # 25 * 640
    out_exact = pad_audio_to_sscp_multiple(exact)
    assert out_exact.shape == (16000,)
    assert np.allclose(out_exact, 1.0)

    ragged = np.ones((20800,), dtype=np.float32)  # 1.3 s at 16 kHz -> next multiple is 21120
    out_ragged = pad_audio_to_sscp_multiple(ragged)
    assert out_ragged.shape == (21120,)
    assert np.allclose(out_ragged[:20800], 1.0)
    assert np.allclose(out_ragged[20800:], 0.0)


def test_heylook_ane_adapter_vision_tokens_prompt_hygiene_and_audio_windows() -> None:
    recorded: list[dict[str, Any]] = []

    class FakeHeylookClient:
        async def list_model_info(self, *, force_refresh: bool = False) -> list[HeylookModelInfo]:
            _ = force_refresh
            return [
                HeylookModelInfo.from_api_dict(
                    {
                        "id": "embeddinggemma-2-ane",
                        "capabilities": ["embeddings"],
                        "engine": {
                            "runtime": "coreai-ane",
                            "embedding": {
                                "compute": "ane",
                                "modalities": ["text", "image", "audio", "video"],
                                "dimensions": 768,
                                "prompts": [
                                    "SearchQuery",
                                    "Document",
                                    "SentenceSimilarity",
                                    "Classification",
                                ],
                                "vision_tokens": [140, 280],
                                "audio_windows": {
                                    "max_seconds": 30.0,
                                    "supports_stride": True,
                                    "max_windows": 256,
                                },
                                "video_windows": {"max_seconds": 30.0, "supports_stride": True},
                                "limits": {"items": 16},
                            },
                        },
                    }
                )
            ]

        async def embed(
            self,
            *,
            model: str,
            inputs: list[dict[str, Any]],
            dimensions: int | None = None,
            vision_tokens: int | None = None,
            request_id: str | None = None,
            timeout_seconds: float = 15.0,
        ) -> dict[str, Any]:
            recorded.append(
                {
                    "model": model,
                    "inputs": inputs,
                    "dimensions": dimensions,
                    "vision_tokens": vision_tokens,
                    "request_id": request_id,
                    "timeout_seconds": timeout_seconds,
                }
            )
            item0 = inputs[0]
            content0 = item0.get("content") or []
            if content0 and content0[0].get("type") == "audio" and "windows" in content0[0]:
                return {
                    "data": [
                        {
                            "index": 0,
                            "embedding": [1.0, 0.0, 0.0, 0.0],
                            "windows": [
                                {"start": 0.0, "end": 8.5, "frame_times": [], "embedding": [1.0, 0.0, 0.0, 0.0]},
                                {"start": 3.0, "end": 11.5, "frame_times": [], "embedding": [0.0, 1.0, 0.0, 0.0]},
                            ],
                        }
                    ]
                }
            return {
                "data": [
                    {"index": idx, "embedding": [1.0, 0.0, 0.0, 0.0]} for idx in range(len(inputs))
                ]
            }

        async def abort_request(self, request_id: str) -> bool:
            _ = request_id
            return True

    async def _run() -> None:
        adapter = HeylookAneEmbeddingAdapter(
            FakeHeylookClient(),
            prompt_name="Retrieval-query",
            dimensions=768,
            preferred_vision_tokens=280,
        )
        # 1) Text with task="similarity" -> SentenceSimilarity on each item, no vision_tokens
        vecs = await adapter.embed_texts(["likes tea", "drinks tea"], task="similarity")
        assert vecs.shape == (2, 4)
        assert all(item["prompt_name"] == "SentenceSimilarity" for item in recorded[-1]["inputs"])
        assert recorded[-1]["vision_tokens"] is None

        # 2) Image -> prompt_name MUST be omitted, vision_tokens pinned to 280
        img_vec = await adapter.embed_image("AAAA")
        assert img_vec.shape == (4,)
        assert "prompt_name" not in recorded[-1]["inputs"][0]
        assert recorded[-1]["vision_tokens"] == 280

        # 3) Audio -> prompt_name MUST be omitted
        wav = _make_wav(1.5)
        aud_vec = await adapter.embed_audio(wav)
        assert aud_vec.shape == (4,)
        assert "prompt_name" not in recorded[-1]["inputs"][0]

        # 4) Audio windows -> native server-side windows block, prompt_name MUST be omitted
        wins = await adapter.embed_audio_windows(wav, seconds=8.5, stride=3.0)
        assert len(wins) == 2
        assert wins[0].start_s == 0.0 and wins[0].end_s == 8.5
        assert wins[1].start_s == 3.0 and wins[1].end_s == 11.5
        assert "prompt_name" not in recorded[-1]["inputs"][0]
        assert recorded[-1]["inputs"][0]["content"][0]["windows"] == {"seconds": 8.5, "stride": 3.0}

        # Space key reflects ANE model & runtime
        assert adapter.space_key() == EmbeddingSpace(
            model_id="embeddinggemma-2-ane", runtime="heylook_ane", dimensions=768
        )

    asyncio.run(_run())


def test_heylook_client_embed_retries_503_and_sends_vision_tokens() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(
                503,
                headers={"Retry-After": "0.01"},
                json={"error": {"type": "overloaded_error", "message": "ANE transient OOM"}},
            )
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]})

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        client = HeylookMessagesClient(HeylookConfig(base_url="http://mock-heylook"))
        await client._client.aclose()
        client._client = httpx.AsyncClient(base_url="http://mock-heylook", transport=transport)
        try:
            res = await client.embed(
                model="embeddinggemma-2-ane",
                inputs=[
                    {
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/jpeg", "data": "AA=="},
                            }
                        ]
                    }
                ],
                dimensions=768,
                vision_tokens=280,
                max_attempts=2,
            )
            assert len(calls) == 2
            assert calls[0]["vision_tokens"] == 280
            assert "prompt_name" not in calls[0]
            assert res["data"][0]["embedding"] == [0.5, 0.5]
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_heylook_client_embed_fails_fast_on_auth_misconfigured_503() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        _ = request
        calls += 1
        return httpx.Response(
            503,
            headers={"Retry-After": "1"},
            json={"error": {"type": "auth_misconfigured", "message": "bad server auth"}},
        )

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        client = HeylookMessagesClient(HeylookConfig(base_url="http://mock-heylook"))
        await client._client.aclose()
        client._client = httpx.AsyncClient(base_url="http://mock-heylook", transport=transport)
        try:
            with pytest.raises(RuntimeError, match="503"):
                await client.embed(
                    model="embeddinggemma-2-ane",
                    inputs=[{"content": [{"type": "text", "text": "hello"}]}],
                    max_attempts=3,
                )
            assert calls == 1
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_failover_embedder_routes_audio_to_secondary_without_tripping_primary() -> None:
    class PrimaryNoAudio:
        backend_name = "local_cuda"
        dimensions = 4
        prompt_name = "Retrieval-query"
        supports_audio = False

        def __init__(self) -> None:
            self.image_calls = 0

        def space_key(self) -> EmbeddingSpace:
            return EmbeddingSpace("local", "local_cuda", 4)

        async def embed_texts(self, texts: list[str], *, prompt_name: str | None = None, task: str | None = None) -> np.ndarray:
            _ = (prompt_name, task)
            return l2_normalize_rows(np.ones((len(texts), 4), dtype=np.float32))

        async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
            _ = (jpeg_b64, request_id)
            self.image_calls += 1
            return l2_normalize_rows(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        async def embed_frames(self, frames_b64: list[str], *, request_id: str | None = None) -> np.ndarray:
            return await self.embed_image(frames_b64[0], request_id=request_id)

        async def abort_request(self, request_id: str) -> None:
            _ = request_id

        async def aclose(self) -> None:
            pass

    class SecondaryWithAudio(PrimaryNoAudio):
        backend_name = "heylook_ane"
        supports_audio = True

        def __init__(self) -> None:
            super().__init__()
            self.audio_calls = 0

        def space_key(self) -> EmbeddingSpace:
            return EmbeddingSpace("ane", "heylook_ane", 4)

        async def embed_audio(self, wav_bytes: bytes, *, request_id: str | None = None) -> np.ndarray:
            _ = (wav_bytes, request_id)
            self.audio_calls += 1
            return l2_normalize_rows(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

        async def embed_audio_windows(
            self, wav_bytes: bytes, *, seconds: float = 10.0, stride: float = 5.0, request_id: str | None = None
        ) -> list[AudioWindowEmbedding]:
            vec = await self.embed_audio(wav_bytes, request_id=request_id)
            return [AudioWindowEmbedding(0.0, seconds, vec)]

    async def _run() -> None:
        primary = PrimaryNoAudio()
        secondary = SecondaryWithAudio()
        router = FailoverEmbedder(primary, secondary)
        assert router.supports_audio is True

        # Audio routes straight to secondary
        aud = await router.embed_audio(b"wav")
        assert aud[1] == pytest.approx(1.0)
        assert secondary.audio_calls == 1
        assert router.backend_name == "local_cuda"  # Did NOT trip failover!

        # Subsequent image call still runs on primary
        img = await router.embed_image("AA==")
        assert img[0] == pytest.approx(1.0)
        assert primary.image_calls == 1
        assert secondary.image_calls == 0

    asyncio.run(_run())


def test_pad_audio_to_sscp_multiple_rejects_non_finite_and_caps_max_samples() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        pad_audio_to_sscp_multiple(np.array([0.0, float("nan"), 0.1], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        pad_audio_to_sscp_multiple(np.array([0.0, float("inf")], dtype=np.float32))

    over = np.ones((500_000,), dtype=np.float32)
    capped = pad_audio_to_sscp_multiple(over)
    assert capped.shape == (480_000,)
    assert capped.size % 640 == 0


def test_decode_pil_rgb_applies_exif_orientation() -> None:
    import base64
    import io
    from PIL import Image

    # 20x10 landscape image tagged EXIF Orientation=6 (rotate 90 deg CW -> 10x20 portrait)
    img = Image.new("RGB", (20, 10), color=(255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    decoded = _decode_pil_rgb(base64.b64encode(buf.getvalue()).decode("ascii"))
    assert decoded.size == (10, 20)


def test_trim_visual_padding_slices_sentinel_patches_and_aligns_to_kernel() -> None:
    import torch

    # Single 16:9 image: 2376 valid patches padded to 2520 with (-1, -1)
    pv = torch.randn(1, 2520, 768)
    ids = torch.full((1, 2520, 2), -1, dtype=torch.long)
    ids[:, :2376, :] = 0
    out = trim_visual_padding({"pixel_values": pv, "image_position_ids": ids}, pooling_kernel_size=3)
    assert out["pixel_values"].shape == (1, 2376, 768)
    assert out["image_position_ids"].shape == (1, 2376, 2)

    # Video tensor (2 frames, 1080 valid patches padded to 1260)
    vpv = torch.randn(2, 1260, 768)
    vids = torch.full((2, 1260, 2), -1, dtype=torch.long)
    vids[:, :1080, :] = 1
    out_v = trim_visual_padding(
        {"pixel_values_videos": vpv, "video_position_ids": vids}, pooling_kernel_size=3
    )
    assert out_v["pixel_values_videos"].shape == (2, 1080, 768)
    assert out_v["video_position_ids"].shape == (2, 1080, 2)

    # Non-multiple-of-9 count rounds up to next multiple of 9 (10 -> 18)
    pv2 = torch.randn(1, 36, 4)
    ids2 = torch.full((1, 36, 2), -1, dtype=torch.long)
    ids2[:, :10, :] = 0
    out2 = trim_visual_padding({"pixel_values": pv2, "image_position_ids": ids2}, pooling_kernel_size=3)
    assert out2["pixel_values"].shape == (1, 18, 4)


def test_local_cuda_pooling_modes_text_chunking_and_vision_kwargs(tmp_path) -> None:
    import base64
    import io
    import torch
    from PIL import Image

    emb = LocalCudaEmbeddingGemma2(tmp_path, device="cpu", dimensions=128, vision_tokens=140)
    emb._device = torch.device("cpu")
    emb._dtype = torch.float32
    emb._loaded = True

    # 1) SentenceTransformers v6 string pooling_mode ("cls", "lasttoken", "max", "mean")
    hidden = torch.zeros((1, 3, 128), dtype=torch.float32)
    hidden[0, 0, 0] = 1.0  # CLS
    hidden[0, 1, 1] = 2.0  # middle (max on dim 1)
    hidden[0, 2, 2] = 1.0  # last valid token
    mask = torch.tensor([[1, 1, 1]], dtype=torch.long)

    emb._pooling_cfg = {"pooling_mode": "cls"}
    assert emb._pool_and_project_sync(hidden, mask)[0, 0] == pytest.approx(1.0)
    emb._pooling_cfg = {"pooling_mode": "lasttoken"}
    assert emb._pool_and_project_sync(hidden, mask)[0, 2] == pytest.approx(1.0)
    emb._pooling_cfg = {"pooling_mode": "max"}
    max_vec = emb._pool_and_project_sync(hidden, mask)[0]
    assert max_vec[1] > max_vec[0]

    # Non-finite and zero-norm guards
    bad = hidden.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        emb._pool_and_project_sync(bad, mask)
    with pytest.raises(RuntimeError, match="non-finite or zero-norm"):
        emb._pool_and_project_sync(torch.zeros((1, 2, 128)), torch.ones((1, 2)))

    # 2) Text chunking preserves row order & passes explicit max_length=8192
    proc_calls: list[dict[str, Any]] = []
    forward_batches: list[int] = []

    class _FakeProc:
        tokenizer = type("_Tok", (), {"padding_side": "right"})()

        def __call__(self, **kwargs: Any) -> dict[str, Any]:
            proc_calls.append(kwargs)
            if "text" in kwargs:
                # 4 rows: lengths [2, 3000, 3, 3000] -> 4*3000=12000 > 8192 triggers chunking
                lens = [2, 3000, 3, 3000]
                ids = torch.zeros((4, 3000), dtype=torch.long)
                attn = torch.zeros((4, 3000), dtype=torch.long)
                for r, n in enumerate(lens):
                    ids[r, :n] = r + 1
                    attn[r, :n] = 1
                return {"input_ids": ids, "attention_mask": attn}
            return {"input_ids": torch.ones((1, 4), dtype=torch.long), "attention_mask": torch.ones((1, 4), dtype=torch.long)}

    class _FakeModel:
        def __call__(self, **moved: Any) -> Any:
            ids = moved["input_ids"]
            forward_batches.append(int(ids.shape[0]))
            # Encode row id (ids[:, 0]) into distinct orthogonal axis so order restoration is verified
            h = torch.zeros((ids.shape[0], ids.shape[1], 128), dtype=torch.float32)
            for b in range(ids.shape[0]):
                axis = int(ids[b, 0].item())
                h[b, :, axis] = 1.0
            return type("_Out", (), {"last_hidden_state": h})()

    emb._pooling_cfg = {"pooling_mode": "mean"}
    emb._processor = _FakeProc()
    emb._model = _FakeModel()

    vecs = emb._embed_texts_sync(["a", "b", "c", "d"], prompt_name=None)
    assert proc_calls[0]["max_length"] == 8192
    assert proc_calls[0]["truncation"] is True
    assert len(forward_batches) >= 2  # actually chunked
    for row in range(4):
        assert vecs[row, row + 1] == pytest.approx(1.0)

    # 3) Image forwards images_kwargs={"max_soft_tokens": 140}, 2-frame video forwards do_sample_frames=False
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    emb._embed_image_sync(b64)
    assert proc_calls[-1]["images_kwargs"] == {"max_soft_tokens": 140}
    emb._embed_frames_sync([b64, b64])
    assert proc_calls[-1]["videos_kwargs"] == {"do_sample_frames": False}


def test_heylook_ane_adapter_recovers_after_cooldown_swift_schema_and_joint_frames() -> None:
    calls: list[dict[str, Any]] = []
    ready = {"flag": False}
    reject_joint = {"flag": False}

    class _FakeClient:
        async def list_model_info(self, *, force_refresh: bool = False) -> list[HeylookModelInfo]:
            _ = force_refresh
            if not ready["flag"]:
                return []
            # Native Swift heylookitsanllm-macos schema: runtime="coreai", compute_placement="ane", max_batch_size=8
            return [
                HeylookModelInfo.from_api_dict(
                    {
                        "id": "embeddinggemma-2-ane",
                        "capabilities": ["embedding"],
                        "engine": {
                            "runtime": {"value": "coreai", "provenance": "detected"},
                            "thinking": None,
                            "settings": {},
                            "cache": {},
                            "embedding": {
                                "compute_placement": "ane",
                                "modalities": ["text", "image", "audio"],
                                "dimensions": [128, 256, 512, 768],
                                "vision_tokens": [140, 280],
                                "limits": {"max_batch_size": 8},
                            },
                        },
                    }
                )
            ]

        async def embed(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            items = kwargs["inputs"]
            if reject_joint["flag"] and len(items) == 1 and len(items[0].get("content", [])) > 1:
                raise HeylookHTTPStatusError("400 too many tokens", status_code=400, path="/v1/embeddings")
            return {
                "data": [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(items))]
            }

        async def abort_request(self, request_id: str) -> bool:
            _ = request_id
            return True

    async def _run() -> None:
        adapter = HeylookAneEmbeddingAdapter(_FakeClient(), dimensions=300, preferred_vision_tokens=280)
        adapter._unavailable_cooldown_s = 0.01

        # Initial empty /v1/models fails temporarily
        with pytest.raises(RuntimeError, match="coreai-ane"):
            await adapter.embed_image("AA==")

        # After cooldown elapses and server finishes booting, adapter recovers cleanly
        ready["flag"] = True
        await asyncio.sleep(0.02)
        vec = await adapter.embed_image("AA==")
        assert vec.shape == (4,)
        assert adapter._max_items == 8
        # Non-Matryoshka dim 300 snapped to nearest advertised Matryoshka width (256)
        assert calls[-1]["dimensions"] == 256
        assert adapter.space_key().dimensions == 256

        # Joint 2-frame embed: 1 HTTP call, 2 image blocks in 1 item, vision_tokens=140
        calls.clear()
        await adapter.embed_frames(["AA==", "BB=="], request_id="req-frame-1")
        assert len(calls) == 1
        assert len(calls[0]["inputs"]) == 1
        assert len(calls[0]["inputs"][0]["content"]) == 2
        assert calls[0]["vision_tokens"] == 140
        assert calls[0]["request_id"] == "req-frame-1"

        # 400 on joint item falls back to 1 batched POST with distinct request_id
        calls.clear()
        reject_joint["flag"] = True
        await adapter.embed_frames(["AA==", "BB=="], request_id="req-frame-2")
        assert len(calls) == 2
        assert len(calls[1]["inputs"]) == 2
        assert calls[1]["request_id"] == "req-frame-2-b"
        assert calls[1]["vision_tokens"] == 280

    asyncio.run(_run())


def test_failover_embedder_propagates_409_cancellation_without_tripping_cooldown() -> None:
    class _CancelPrimary:
        backend_name = "local_cuda"
        dimensions = 4
        prompt_name = "Retrieval-query"
        supports_audio = True

        async def embed_audio(self, wav_bytes: bytes, *, request_id: str | None = None) -> np.ndarray:
            _ = (wav_bytes, request_id)
            raise HeylookHTTPStatusError("409 cancelled", status_code=409, path="/v1/embeddings")

        async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
            _ = (jpeg_b64, request_id)
            raise HeylookHTTPStatusError("409 cancelled", status_code=409, path="/v1/embeddings")

        async def embed_frames(self, frames_b64: list[str], *, request_id: str | None = None) -> np.ndarray:
            _ = (frames_b64, request_id)
            return l2_normalize_rows(np.ones(4, dtype=np.float32))

        async def embed_texts(self, texts: list[str], *, prompt_name: str | None = None) -> np.ndarray:
            _ = prompt_name
            return l2_normalize_rows(np.ones((len(texts), 4), dtype=np.float32))

        async def abort_request(self, request_id: str) -> None:
            _ = request_id

        async def aclose(self) -> None:
            pass

    class _CountingSecondary(_CancelPrimary):
        backend_name = "heylook_ane"

        def __init__(self) -> None:
            self.calls = 0

        async def embed_audio(self, wav_bytes: bytes, *, request_id: str | None = None) -> np.ndarray:
            _ = (wav_bytes, request_id)
            self.calls += 1
            return l2_normalize_rows(np.ones(4, dtype=np.float32))

        async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
            _ = (jpeg_b64, request_id)
            self.calls += 1
            return l2_normalize_rows(np.ones(4, dtype=np.float32))

    async def _run() -> None:
        sec = _CountingSecondary()
        router = FailoverEmbedder(_CancelPrimary(), sec)
        with pytest.raises(HeylookHTTPStatusError) as exc_aud:
            await router.embed_audio(b"wav", request_id="r1")
        assert exc_aud.value.status_code == 409
        with pytest.raises(HeylookHTTPStatusError) as exc_img:
            await router.embed_image("AA==", request_id="r2")
        assert exc_img.value.status_code == 409
        assert sec.calls == 0
        assert router.backend_name == "local_cuda"

    asyncio.run(_run())
