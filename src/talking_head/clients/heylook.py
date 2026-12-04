"""Native client for fblissjr/heylookitsanllm (/v1/messages SSE + abort).

Speaks heylook's exact Anthropic-Messages-conformant SSE protocol (v2.0.272+):
- Sends optional `x-api-key` (config / HEYLOOK_API_KEY / ~/.heylook/api_key)
  and a fresh per-request `X-Request-ID` UUID so in-flight calls are immediately
  cancellable via `DELETE /v1/requests/{id}` even during load or vision prefill.
- Filters `/v1/models` on `capabilities` (`chat`, `vision`, `thinking`,
  `thinking_budget`) and omits unset sampler overrides so heylook's 4-layer
  sampler cascade applies.
- Parses `message_start`, `heylook_progress` (prefill progress), `ping`
  keepalives, `content_block_delta` (`thinking_delta` + `text_delta`),
  `message_delta` (usage including `cache_read_input_tokens`), and
  `message_stop` (`performance.generation_tps` + `performance.cache`).
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Protocol

import httpx

from talking_head.config import HeylookConfig


@dataclass
class HeylookModelInfo:
    id: str
    capabilities: set[str] = field(default_factory=set)
    thinking_default: bool = False
    provider: str = ""

    @property
    def supports_chat(self) -> bool:
        # Backward compat if an older/mock server omits `capabilities`
        return not self.capabilities or "chat" in self.capabilities

    @property
    def supports_vision(self) -> bool:
        return not self.capabilities or "vision" in self.capabilities

    @property
    def supports_thinking(self) -> bool:
        return not self.capabilities or "thinking" in self.capabilities

    @property
    def supports_thinking_budget(self) -> bool:
        return not self.capabilities or "thinking_budget" in self.capabilities


@dataclass
class LLMStreamEvent:
    kind: str  # "request_id" | "prefill_progress" | "thinking" | "text" | "usage" | "performance" | "done"
    text: str = ""
    request_id: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    performance: dict[str, Any] = field(default_factory=dict)
    prefill: dict[str, Any] = field(default_factory=dict)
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


def resolve_heylook_api_key(explicit_key: str = "") -> str | None:
    """Resolve optional heylook access key: explicit -> HEYLOOK_API_KEY -> key file."""
    if explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("HEYLOOK_API_KEY", "").strip()
    if env_key:
        return env_key
    key_file_env = os.environ.get("HEYLOOK_API_KEY_FILE", "").strip()
    candidate = Path(key_file_env) if key_file_env else (Path.home() / ".heylook" / "api_key")
    try:
        if candidate.is_file():
            raw = candidate.read_text(encoding="utf-8").strip()
            if raw:
                return raw
    except OSError:
        return None
    return None


def build_messages_payload(
    *,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    thinking_enabled: bool,
    thinking_budget_tokens: int,
    max_tokens: int | None = None,
    temperature: float | None = None,
    image_b64: str | None = None,
    image_media_type: str = "image/jpeg",
    include_thinking: bool = True,
    include_thinking_budget: bool = True,
) -> dict[str, Any]:
    """Construct a schema-valid heylookitsanllm POST /v1/messages body.

    Unset sampler fields (`max_tokens=None`, `temperature=None`) are omitted so
    heylook's 4-layer sampler cascade (vendor metadata -> model config) applies.
    """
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

    body: dict[str, Any] = {
        "model": model,
        "system": system_prompt,
        "messages": wire_messages,
        "stream": True,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    if include_thinking:
        thinking: dict[str, Any] = {"type": "enabled" if thinking_enabled else "disabled"}
        if thinking_enabled and include_thinking_budget and thinking_budget_tokens > 0:
            thinking["budget_tokens"] = thinking_budget_tokens
        body["thinking"] = thinking
    return body


def parse_sse_data(raw_data: str) -> list[LLMStreamEvent]:
    """Convert one SSE `data:` JSON frame from heylook /v1/messages into typed events."""
    payload = json.loads(raw_data)
    etype = payload.get("type")
    out: list[LLMStreamEvent] = []

    if etype == "ping":
        return out
    if etype == "heylook_progress":
        prefill = payload.get("prefill") or {}
        if prefill:
            out.append(LLMStreamEvent(kind="prefill_progress", prefill=prefill))
    elif etype == "message_start":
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
        perf = payload.get("performance")
        if isinstance(perf, dict) and perf:
            out.append(LLMStreamEvent(kind="performance", performance=perf))
        out.append(LLMStreamEvent(kind="done"))
    elif etype == "error":
        err = payload.get("error") or payload
        if isinstance(err, dict):
            err_type = err.get("type") or "stream_error"
            err_msg = err.get("message") or json.dumps(err)
            raise RuntimeError(f"heylook stream error ({err_type}): {err_msg}")
        raise RuntimeError(f"heylook stream error: {err}")

    return out


class HeylookMessagesClient:
    """Real HTTP/SSE client for heylookitsanllm."""

    def __init__(self, config: HeylookConfig) -> None:
        self._cfg = config
        self._api_key = resolve_heylook_api_key(config.api_key)
        headers: dict[str, str] = {}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(
                connect=5.0,
                read=config.timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
        )
        self._cached_model: str | None = config.model or None
        self._model_meta: dict[str, HeylookModelInfo] = {}

    async def list_model_info(self) -> list[HeylookModelInfo]:
        resp = await self._client.get("/v1/models")
        if resp.status_code >= 400:
            raise self._format_http_error("/v1/models", resp.status_code, resp.text)
        body = resp.json()
        data = body.get("data") or body.get("models") or []
        infos: list[HeylookModelInfo] = []
        for m in data:
            if not isinstance(m, dict) or "id" not in m:
                continue
            caps_raw = m.get("capabilities")
            caps = {str(c) for c in caps_raw} if isinstance(caps_raw, list) else set()
            info = HeylookModelInfo(
                id=str(m["id"]),
                capabilities=caps,
                thinking_default=bool(m.get("thinking_default", False)),
                provider=str(m.get("provider") or ""),
            )
            self._model_meta[info.id] = info
            infos.append(info)
        return infos

    async def list_models(self) -> list[str]:
        """Return chat-capable model IDs (excluding embedding-only models)."""
        infos = await self.list_model_info()
        return [info.id for info in infos if info.supports_chat]

    async def _resolve_model(self, override: str | None) -> tuple[str, HeylookModelInfo | None]:
        if override:
            if override not in self._model_meta:
                try:
                    await self.list_model_info()
                except Exception:
                    pass
            return override, self._model_meta.get(override)
        if self._cached_model:
            if self._cached_model not in self._model_meta:
                try:
                    await self.list_model_info()
                except Exception:
                    pass
            return self._cached_model, self._model_meta.get(self._cached_model)
        models = await self.list_models()
        if not models:
            raise RuntimeError(
                f"No chat-capable models reported by {self._cfg.base_url}/v1/models; "
                "set [heylook].model in talking-head.toml"
            )
        self._cached_model = models[0]
        return self._cached_model, self._model_meta.get(self._cached_model)

    @staticmethod
    def _format_http_error(path: str, status_code: int, raw_body: str) -> RuntimeError:
        snippet = raw_body[:500]
        err_code = ""
        try:
            parsed = json.loads(raw_body)
            err_obj = parsed.get("error") if isinstance(parsed, dict) else None
            if isinstance(err_obj, dict):
                err_code = str(err_obj.get("code") or "")
        except Exception:
            pass

        if status_code == 401:
            return RuntimeError(
                f"heylook {path} returned 401 auth_required: set [heylook].api_key, "
                "HEYLOOK_API_KEY, or ~/.heylook/api_key"
            )
        if status_code == 403:
            return RuntimeError(
                f"heylook {path} returned 403 ({err_code or 'host/origin rejected'}): {snippet}"
            )
        if status_code == 503 and err_code == "auth_misconfigured":
            return RuntimeError(
                "heylook returned 503 auth_misconfigured: check ~/.heylook/api_key "
                "permissions (must be chmod 0600 and non-empty)"
            )
        if status_code == 503:
            return RuntimeError(f"heylook {path} busy (503 model_overloaded): {snippet}")
        return RuntimeError(f"heylook {path} failed ({status_code}): {snippet}")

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
        resolved_model, meta = await self._resolve_model(model)
        if image_b64 and meta is not None and not meta.supports_vision:
            raise RuntimeError(
                f"Model {resolved_model!r} does not advertise 'vision' capability; "
                "disable webcam vision or switch to a vision model."
            )

        want_thinking = (
            self._cfg.thinking_enabled if thinking_enabled is None else thinking_enabled
        )
        budget = (
            self._cfg.thinking_budget_tokens
            if thinking_budget_tokens is None
            else thinking_budget_tokens
        )
        payload = build_messages_payload(
            model=resolved_model,
            system_prompt=system_prompt,
            messages=messages,
            thinking_enabled=want_thinking,
            thinking_budget_tokens=budget,
            max_tokens=self._cfg.max_tokens if max_tokens is None else max_tokens,
            temperature=self._cfg.temperature if temperature is None else temperature,
            image_b64=image_b64,
            image_media_type=image_media_type,
            include_thinking=(meta.supports_thinking if meta is not None else True),
            include_thinking_budget=(meta.supports_thinking_budget if meta is not None else True),
        )

        # Fresh per-request X-Request-ID enables DELETE /v1/requests/{id} even during prefill/load.
        client_req_id = f"th-{uuid.uuid4().hex}"
        yield LLMStreamEvent(kind="request_id", request_id=client_req_id)

        async with self._client.stream(
            "POST",
            "/v1/messages",
            json=payload,
            headers={
                "Accept": "text/event-stream",
                "X-Request-ID": client_req_id,
            },
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise self._format_http_error("/v1/messages", resp.status_code, body)

            req_header = resp.headers.get("x-request-id")
            if req_header and req_header != client_req_id:
                yield LLMStreamEvent(kind="request_id", request_id=req_header)

            async for line in resp.aiter_lines():
                if not line or line.startswith(":") or line.startswith("event:"):
                    continue
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    for ev in parse_sse_data(raw):
                        # Keep client_req_id authoritative for DELETE /v1/requests/{id}
                        if ev.kind == "request_id" and client_req_id:
                            continue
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
        prompt_l = system_prompt.lower()
        if "ms. sterling" in prompt_l or "classroom tutor" in prompt_l:
            reply = (
                f"Wow, what a fantastic question about '{last_user}'!{vision_note} "
                "Let's unpack that together using our growth mindset—what do you think comes next?"
            )
        elif "babushka" in prompt_l:
            reply = (
                f"Oh, you say '{last_user}', yes? Look at you, sitting by that bright screen "
                f"like a pale Turnip instead of eating soup.{vision_note} Tell Babushka why you are still awake."
            )
        elif "therapist" in prompt_l:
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

        cached = 96 if len(messages) > 1 and not image_b64 else 0
        yield LLMStreamEvent(
            kind="usage",
            usage={
                "input_tokens": 24 if cached else 120,
                "cache_read_input_tokens": cached,
                "output_tokens": len(words),
            },
            stop_reason="end_turn",
        )
        yield LLMStreamEvent(
            kind="performance",
            performance={
                "generation_tps": round(1.0 / max(self._delay, 1e-3), 1),
                "tokens_per_second": round(1.0 / max(self._delay, 1e-3), 1),
                "cache": {
                    "outcome": "reused" if cached else "miss",
                    "cause": "new_image_set" if image_b64 else ("cold" if not cached else None),
                    "cached_tokens": cached,
                },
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
