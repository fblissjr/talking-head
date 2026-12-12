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
    l2_normalize_rows,
    pad_audio_to_sscp_multiple,
    resolve_prompt_name,
)
from talking_head.clients.heylook import HeylookMessagesClient, HeylookModelInfo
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
