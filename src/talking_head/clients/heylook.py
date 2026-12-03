"""Native client for fblissjr/heylookitsanllm (/v1/messages SSE + abort).

Speaks heylook's exact Anthropic-Messages-inspired SSE protocol:
- POST /v1/messages with `stream: true`, `thinking: {type, budget_tokens}`,
  and multimodal `image` content blocks (`source: {type: "base64", ...}`).
- Parses `message_start` (captures server request id for cancellation),
  `content_block_delta` (`thinking_delta` + `text_delta`),
  `message_delta` (usage + stop_reason), and `message_stop` (performance).
- Supports explicit server-side abort via `DELETE /v1/requests/{id}` on barge-in.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

import httpx

from talking_head.config import HeylookConfig


@dataclass
class LLMStreamEvent:
    kind: str  # "request_id" | "thinking" | "text" | "usage" | "performance" | "done"
    text: str = ""
    request_id: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    performance: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None


class LLMClient(Protocol):
    async def list_models(self) -> list[str]: ...

    def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        thinking_enabled: bool | None = None,
        thinking_budget_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_b64: str | None = None,
        image_media_type: str = "image/jpeg",
    ) -> AsyncIterator[LLMStreamEvent]: ...

    async def abort_request(self, request_id: str) -> bool: ...

    async def aclose(self) -> None: ...


def build_messages_payload(
    *,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    thinking_enabled: bool,
    thinking_budget_tokens: int,
    max_tokens: int,
    temperature: float,
    image_b64: str | None = None,
    image_media_type: str = "image/jpeg",
) -> dict[str, Any]:
    """Construct a schema-valid heylookitsanllm POST /v1/messages body."""
    wire_messages: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        is_last_user = idx == len(messages) - 1 and msg["role"] == "user"
        if is_last_user and image_b64:
            wire_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": image_media_type,
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": msg["content"]},
                    ],
                }
            )
        else:
            wire_messages.append({"role": msg["role"], "content": msg["content"]})

    thinking: dict[str, Any] = {"type": "enabled" if thinking_enabled else "disabled"}
    if thinking_enabled and thinking_budget_tokens > 0:
        thinking["budget_tokens"] = thinking_budget_tokens

    return {
        "model": model,
        "system": system_prompt,
        "messages": wire_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "thinking": thinking,
        "stream": True,
    }


def parse_sse_data(raw_data: str) -> list[LLMStreamEvent]:
    """Convert one SSE `data:` JSON frame from heylook /v1/messages into typed events."""
    payload = json.loads(raw_data)
    etype = payload.get("type")
    out: list[LLMStreamEvent] = []

    if etype == "message_start":
        msg = payload.get("message") or {}
        req_id = msg.get("id")
        if req_id:
            out.append(LLMStreamEvent(kind="request_id", request_id=str(req_id)))
    elif etype == "content_block_delta":
        delta = payload.get("delta") or {}
        dtype = delta.get("type")
        if dtype == "thinking_delta":
            # heylook emits both `thinking` and `text` spellings on ThinkingDelta
            chunk = delta.get("thinking") or delta.get("text") or ""
            if chunk:
                out.append(LLMStreamEvent(kind="thinking", text=chunk))
        elif dtype == "text_delta":
            chunk = delta.get("text") or ""
            if chunk:
                out.append(LLMStreamEvent(kind="text", text=chunk))
    elif etype == "message_delta":
        usage = payload.get("usage") or {}
        delta = payload.get("delta") or {}
        out.append(
            LLMStreamEvent(
                kind="usage",
                usage=usage,
                stop_reason=delta.get("stop_reason"),
            )
        )
    elif etype == "message_stop":
        perf = payload.get("performance") or {}
        if perf:
            out.append(LLMStreamEvent(kind="performance", performance=perf))
        out.append(LLMStreamEvent(kind="done"))
    elif etype == "error":
        err = payload.get("error") or payload
        raise RuntimeError(f"heylook stream error: {err}")

    return out


class HeylookMessagesClient:
    """Real HTTP/SSE client for ~/workspace/heylookitsanllm."""

    def __init__(self, config: HeylookConfig) -> None:
        self._cfg = config
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            timeout=httpx.Timeout(
                connect=5.0,
                read=config.timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
        )
        self._cached_model: str | None = config.model or None

    async def list_models(self) -> list[str]:
        resp = await self._client.get("/v1/models")
        resp.raise_for_status()
        body = resp.json()
        data = body.get("data") or body.get("models") or []
        return [m["id"] for m in data if isinstance(m, dict) and "id" in m]

    async def _resolve_model(self, override: str | None) -> str:
        if override:
            return override
        if self._cached_model:
            return self._cached_model
        models = await self.list_models()
        if not models:
            raise RuntimeError(
                f"No models reported by {self._cfg.base_url}/v1/models; "
                "set [heylook].model in talking-head.toml"
            )
        self._cached_model = models[0]
        return self._cached_model

    async def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        thinking_enabled: bool | None = None,
        thinking_budget_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_b64: str | None = None,
        image_media_type: str = "image/jpeg",
    ) -> AsyncIterator[LLMStreamEvent]:
        resolved_model = await self._resolve_model(model)
        payload = build_messages_payload(
            model=resolved_model,
            system_prompt=system_prompt,
            messages=messages,
            thinking_enabled=(
                self._cfg.thinking_enabled if thinking_enabled is None else thinking_enabled
            ),
            thinking_budget_tokens=(
                self._cfg.thinking_budget_tokens
                if thinking_budget_tokens is None
                else thinking_budget_tokens
            ),
            max_tokens=self._cfg.max_tokens if max_tokens is None else max_tokens,
            temperature=self._cfg.temperature if temperature is None else temperature,
            image_b64=image_b64,
            image_media_type=image_media_type,
        )

        async with self._client.stream(
            "POST",
            "/v1/messages",
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                raise RuntimeError(
                    f"heylook /v1/messages failed ({resp.status_code}): "
                    f"{body.decode('utf-8', errors='replace')[:500]}"
                )

            req_header = resp.headers.get("x-request-id")
            if req_header:
                yield LLMStreamEvent(kind="request_id", request_id=req_header)

            async for line in resp.aiter_lines():
                if not line or line.startswith(":") or line.startswith("event:"):
                    continue
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    for ev in parse_sse_data(raw):
                        yield ev

    async def abort_request(self, request_id: str) -> bool:
        """Send server-side abort to heylookitsanllm (DELETE /v1/requests/{id})."""
        try:
            resp = await self._client.delete(f"/v1/requests/{request_id}", timeout=2.0)
            return resp.status_code < 400
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


class MockHeylookClient:
    """Zero-dependency streaming mock that exercises thinking, vision, and abort paths."""

    def __init__(self, token_delay_s: float = 0.028) -> None:
        self._delay = token_delay_s
        self.aborted_ids: list[str] = []

    async def list_models(self) -> list[str]:
        return ["mock-mlx-qwen3-vl-8b"]

    async def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
        thinking_enabled: bool | None = None,
        thinking_budget_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_b64: str | None = None,
        image_media_type: str = "image/jpeg",
    ) -> AsyncIterator[LLMStreamEvent]:
        req_id = f"mock-req-{abs(hash((len(messages), system_prompt[:16]))) % 100000:05d}"
        yield LLMStreamEvent(kind="request_id", request_id=req_id)

        last_user = messages[-1]["content"] if messages else "hello"
        if thinking_enabled:
            thought = (
                f"Caller said '{last_user[:40]}'. Stay in character, keep it brief, "
                "no markdown, sound reactive and slightly uncanny."
            )
            for word in thought.split(" "):
                await asyncio.sleep(self._delay)
                yield LLMStreamEvent(kind="thinking", text=word + " ")

        vision_note = (
            " Also, I can see a webcam frame attached to this turn, though honestly I am just guessing what is in your room."
            if image_b64
            else ""
        )
        if "Babushka" in system_prompt:
            reply = (
                f"Oh, you say '{last_user}', yes? Look at you, sitting by that bright screen "
                f"like a pale Turnip instead of eating soup.{vision_note} Tell Babushka why you are still awake."
            )
        elif "therapist" in system_prompt.lower():
            reply = (
                f"I hear how deeply '{last_user}' is resonating in your body right now.{vision_note} "
                "Let us pause and sit with that feeling—what color would you say it is?"
            )
        else:
            reply = (
                f"You just said '{last_user}', which went straight from audio to text to a local LLM, "
                f"and now these words are being chunked into TTS and painted onto my face.{vision_note} "
                "That really is the whole trick."
            )

        words = reply.split(" ")
        for idx, word in enumerate(words):
            await asyncio.sleep(self._delay)
            suffix = " " if idx < len(words) - 1 else ""
            yield LLMStreamEvent(kind="text", text=word + suffix)

        yield LLMStreamEvent(
            kind="usage",
            usage={"input_tokens": 120, "output_tokens": len(words)},
            stop_reason="end_turn",
        )
        yield LLMStreamEvent(
            kind="performance",
            performance={
                "tokens_per_second": round(1.0 / max(self._delay, 1e-3), 1),
                "backend": "mock",
            },
        )
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> bool:
        self.aborted_ids.append(request_id)
        return True

    async def aclose(self) -> None:
        return None


def create_llm_client(config: HeylookConfig) -> LLMClient:
    if config.backend == "mock":
        return MockHeylookClient()
    return HeylookMessagesClient(config)
