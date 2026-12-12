import json
import pytest

from talking_head.clients.heylook import build_messages_payload, parse_sse_data


def test_build_messages_payload_text_and_thinking_disabled() -> None:
    payload = build_messages_payload(
        model="qwen3-8b",
        system_prompt="Be brief.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=128,
        max_tokens=150,
        temperature=0.6,
    )
    assert payload["model"] == "qwen3-8b"
    assert payload["stream"] is True
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["messages"] == [{"role": "user", "content": "Hi"}]


def test_build_messages_payload_attaches_vision_to_last_user_turn() -> None:
    payload = build_messages_payload(
        model="qwen3-vl-8b",
        system_prompt="Be brief.",
        messages=[
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "Reply"},
            {"role": "user", "content": "What am I holding?"},
        ],
        thinking_enabled=True,
        thinking_budget_tokens=64,
        max_tokens=150,
        temperature=0.7,
        image_b64="ZmFrZWpwZWc=",
    )
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 64}
    assert payload["messages"][0] == {"role": "user", "content": "First"}
    last = payload["messages"][-1]
    assert last["role"] == "user"
    assert isinstance(last["content"], list)
    assert last["content"][0]["type"] == "image"
    assert last["content"][0]["source"]["data"] == "ZmFrZWpwZWc="
    assert last["content"][1] == {"type": "text", "text": "What am I holding?"}


def test_parse_sse_data_handles_heylook_events() -> None:
    evs_start = parse_sse_data(
        json.dumps({"type": "message_start", "message": {"id": "msg_abc123"}})
    )
    assert len(evs_start) == 1
    assert evs_start[0].kind == "request_id"
    assert evs_start[0].request_id == "msg_abc123"

    # Both Anthropic `thinking` and heylook `text` spellings on thinking_delta
    evs_think_a = parse_sse_data(
        json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "hmm ", "text": "hmm "},
            }
        )
    )
    assert evs_think_a[0].kind == "thinking" and evs_think_a[0].text == "hmm "

    evs_think_b = parse_sse_data(
        json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "text": "ok"},
            }
        )
    )
    assert evs_think_b[0].kind == "thinking" and evs_think_b[0].text == "ok"

    evs_text = parse_sse_data(
        json.dumps(
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Hello!"},
            }
        )
    )
    assert evs_text[0].kind == "text" and evs_text[0].text == "Hello!"

    evs_stop = parse_sse_data(
        json.dumps(
            {
                "type": "message_stop",
                "performance": {"tokens_per_second": 92.4, "prompt_cache_hit": True},
            }
        )
    )
    assert [e.kind for e in evs_stop] == ["performance", "done"]
    assert evs_stop[0].performance["tokens_per_second"] == 92.4


def test_build_messages_payload_omits_unset_cascade_and_thinking_caps() -> None:
    payload = build_messages_payload(
        model="qwen3-30b-a3b",
        system_prompt="Be brief.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=True,
        thinking_budget_tokens=128,
        max_tokens=None,
        temperature=None,
        include_thinking=True,
        include_thinking_budget=False,
    )
    assert "temperature" not in payload
    assert "max_tokens" not in payload
    assert payload["thinking"] == {"type": "enabled"}

    no_think = build_messages_payload(
        model="plain-chat",
        system_prompt="Be brief.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        include_thinking=False,
    )
    assert "thinking" not in no_think


def test_parse_sse_data_handles_ping_prefill_and_cache_telemetry() -> None:
    assert parse_sse_data(json.dumps({"type": "ping"})) == []

    prog = parse_sse_data(
        json.dumps({"type": "heylook_progress", "prefill": {"processed": 512, "total": 2048}})
    )
    assert len(prog) == 1
    assert prog[0].kind == "prefill_progress"
    assert prog[0].prefill == {"processed": 512, "total": 2048}

    delta = parse_sse_data(
        json.dumps(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"input_tokens": 30, "cache_read_input_tokens": 180, "output_tokens": 22},
            }
        )
    )
    assert delta[0].usage["cache_read_input_tokens"] == 180


def test_parse_sse_data_raises_on_error_event() -> None:
    with pytest.raises(RuntimeError, match="heylook stream error"):
        parse_sse_data(json.dumps({"type": "error", "error": {"message": "model busy"}}))


def test_build_messages_payload_sampler_passthrough_and_layer_contrast_gating() -> None:
    # Unset optional samplers are omitted so heylook's 4-layer cascade applies
    plain = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="Be deadpan.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=64,
        max_tokens=160,
    )
    for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "layer_contrast"):
        assert k not in plain

    # Explicit samplers pass through cleanly; layer_contrast respects capability gate & >0 check
    tuned = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="Be deadpan.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=64,
        max_tokens=160,
        temperature=0.90,
        top_p=0.92,
        top_k=40,
        min_p=0.05,
        presence_penalty=0.55,
        layer_contrast=0.65,
        include_layer_contrast=True,
    )
    assert tuned["temperature"] == 0.90
    assert tuned["top_p"] == 0.92
    assert tuned["top_k"] == 40
    assert tuned["min_p"] == 0.05
    assert tuned["presence_penalty"] == 0.55
    assert tuned["layer_contrast"] == 0.65
    assert "repetition_penalty" not in tuned

    # Unsupported model (include_layer_contrast=False) or 0.0 omits layer_contrast (avoids 400)
    gated = build_messages_payload(
        model="plain-chat",
        system_prompt="Be deadpan.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        layer_contrast=0.65,
        include_layer_contrast=False,
    )
    assert "layer_contrast" not in gated

    zero_lc = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="Be deadpan.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        layer_contrast=0.0,
        include_layer_contrast=True,
    )
    assert "layer_contrast" not in zero_lc


def test_llm_client_protocol_conformance() -> None:
    import asyncio

    from talking_head.clients.heylook import (
        HeylookMessagesClient,
        LLMClient,
        MockHeylookClient,
    )
    from talking_head.config import HeylookConfig

    mock = MockHeylookClient(token_delay_s=0.0)
    assert isinstance(mock, LLMClient)

    async def _run() -> None:
        real = HeylookMessagesClient(HeylookConfig(base_url="http://127.0.0.1:8000"))
        try:
            assert isinstance(real, LLMClient)
        finally:
            await real.aclose()

    asyncio.run(_run())


def test_build_messages_payload_thinking_budget_zero_uncap_vs_none_inherit() -> None:
    # heylook v2.0.419+: budget_tokens=0 explicitly uncaps thinking (overrides model.heylook.toml)
    uncapped = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="Be brief.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=True,
        thinking_budget_tokens=0,
        max_tokens=160,
    )
    assert uncapped["thinking"] == {"type": "enabled", "budget_tokens": 0}
    assert uncapped["max_tokens"] == 160  # no artificial budget headroom added for 0

    # None omits budget_tokens so the model's own default (if any) applies
    inherited = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="Be brief.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=True,
        thinking_budget_tokens=None,
        max_tokens=160,
    )
    assert inherited["thinking"] == {"type": "enabled"}

    # Disabled thinking never includes budget_tokens
    disabled = build_messages_payload(
        model="Qwen4-35B-A3B-MLX-8bit-e4bit",
        system_prompt="Be brief.",
        messages=[{"role": "user", "content": "Hi"}],
        thinking_enabled=False,
        thinking_budget_tokens=0,
        max_tokens=160,
    )
    assert disabled["thinking"] == {"type": "disabled"}
