"""Empirical tuner: representative probes, truthful overlay contents, stale-overlay handling.

Every server here is an `httpx.MockTransport`. Nothing in this file talks to a real heylook.
"""

from __future__ import annotations

import asyncio
import json
import tomllib
from pathlib import Path
from typing import Any

import httpx
import pytest

from talking_head import tuner
from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.config import AppConfig, HeylookConfig, OrchestratorConfig, load_config
from talking_head.tuner import (
    TUNE_SCHEMA,
    EmpiricalMetrics,
    GPUInfo,
    RuntimeProfile,
    TuneReport,
    apply_tuned_sections_live,
    compute_capability_fingerprint,
    derive_load_timeout_seconds,
    detect_capability_drift,
    discard_tuned_overlay,
    overlay_stale_reasons,
    render_tuned_toml,
    run_empirical_tune,
    tune_chunker_from_tps,
)

LLM_ID = "Qwen4-35B-A3B-MLX-8bit"
STT_ID = "parakeet-tdt-0.6b-v3"
TTS_ID = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
SERVER_VERSION = "2.0.336"


# ── Pure derivations ─────────────────────────────────────────────────────────


def test_chunker_tuning_is_monotonic_bounded_and_limited_to_the_measured_knob() -> None:
    floor = tuner._FIRST_CHUNK_MIN_CHARS_FLOOR
    ceiling = OrchestratorConfig.model_fields["chunk_min_chars"].default

    # Only the knob a probe informs is ever returned.
    assert set(tune_chunker_from_tps(40.0, tts_ttfa_ms=250.0)) == {"first_chunk_min_chars"}
    assert tune_chunker_from_tps(None, tts_ttfa_ms=250.0) == {}
    assert tune_chunker_from_tps(0.0) == {}

    by_tps = [tune_chunker_from_tps(float(t))["first_chunk_min_chars"] for t in range(2, 240, 3)]
    assert by_tps == sorted(by_tps), "a faster LLM must never get a shorter first clause"
    assert by_tps[0] == floor and by_tps[-1] == ceiling
    assert len({v for v in by_tps if floor < v < ceiling}) >= 3, "the derivation must actually move"

    by_ttfa = [
        tune_chunker_from_tps(60.0, tts_ttfa_ms=float(ms))["first_chunk_min_chars"]
        for ms in range(0, 1200, 20)
    ]
    assert by_ttfa == sorted(by_ttfa, reverse=True), "slower TTS must never lengthen the first clause"
    assert by_ttfa[0] > by_ttfa[-1]
    assert all(floor <= v <= ceiling for v in by_tps + by_ttfa)


def test_load_timeout_takes_the_largest_estimate_not_the_first() -> None:
    # A page-cache-warm load finishes quickly; the weight size still bounds a true cold load.
    quick_only = derive_load_timeout_seconds(measured_cold_load_ms=3500.0)
    size_only = derive_load_timeout_seconds(resident_memory_mb=61440.0)
    both = derive_load_timeout_seconds(measured_cold_load_ms=3500.0, resident_memory_mb=61440.0)
    assert quick_only < size_only
    assert both == size_only
    assert derive_load_timeout_seconds() == HeylookConfig.model_fields["load_timeout_seconds"].default


# ── A mock heylook that records what the tuner asks of it ────────────────────


def _models_payload() -> dict[str, Any]:
    return {
        "data": [
            {
                "id": LLM_ID,
                "provider": "mlx",
                "capabilities": ["chat", "vision", "thinking", "thinking_budget"],
            },
            {
                "id": STT_ID,
                "provider": "mlx",
                "capabilities": ["stt"],
                "engine": {"audio": {"kind": "stt", "sample_rate": 16000}},
            },
            {
                "id": TTS_ID,
                "provider": "mlx",
                "capabilities": ["tts", "tts_streaming"],
                "engine": {
                    "audio": {
                        "kind": "tts",
                        "tts_model_type": "custom_voice",
                        "sample_rate": 24000,
                        "supports_streaming_pcm": True,
                        "voices": ["ryan"],
                    }
                },
            },
        ]
    }


def _sse(events: list[dict[str, Any]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


class _FakeHeylook:
    """Answers the endpoints the tuner uses and keeps every /v1/messages request body."""

    def __init__(self, *, thinking_delay_s: float = 0.0, text_after_image_hits: bool = True) -> None:
        self.message_bodies: list[dict[str, Any]] = []
        self.thinking_delay_s = thinking_delay_s
        self.text_after_image_hits = text_after_image_hits
        self._prev_had_image = False

    @staticmethod
    def _images_in(body: dict[str, Any]) -> list[tuple[int, str]]:
        found: list[tuple[int, str]] = []
        for idx, msg in enumerate(body["messages"]):
            if isinstance(msg["content"], list):
                for block in msg["content"]:
                    if block.get("type") == "image":
                        found.append((idx, block["source"]["data"]))
        return found

    async def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/capabilities":
            return httpx.Response(
                200,
                json={
                    "server_version": SERVER_VERSION,
                    "endpoints": {
                        "messages": {"endpoint": "/v1/messages"},
                        "audio_speech": {"endpoint": "/v1/audio/speech"},
                        "audio_transcriptions": {"endpoint": "/v1/audio/transcriptions"},
                    },
                },
            )
        if path == "/v1/system/metrics":
            return httpx.Response(
                200,
                json={"system": {}, "models": {LLM_ID: {"memory_mb": 36000.0}, TTS_ID: {}, STT_ID: {}}},
            )
        if path == "/v1/models":
            return httpx.Response(200, json=_models_payload())
        if path.endswith("/image-plan"):
            return httpx.Response(
                200, json={"images": [{"size": [512, 512], "target": [512, 512], "tokens": 258}]}
            )
        if path == "/v1/messages":
            body = json.loads(request.content)
            self.message_bodies.append(body)
            thinking_on = body.get("thinking", {}).get("type") == "enabled"
            imgs_in_body = self._images_in(body)
            last_idx = len(body["messages"]) - 1
            newest_has_image = any(idx == last_idx for idx, _ in imgs_in_body)
            follow_up = len(body["messages"]) > 1
            if newest_has_image:
                cache = {"outcome": "miss", "cause": "new_image_set", "cached_tokens": 0}
            elif follow_up and (self.text_after_image_hits or not self._prev_had_image):
                cache = {"outcome": "hit", "cause": "prefix_reuse", "cached_tokens": 310}
            else:
                cache = {"outcome": "miss", "cause": "cold_prefix", "cached_tokens": 0}
            self._prev_had_image = newest_has_image
            events: list[dict[str, Any]] = [{"type": "message_start", "message": {"id": "srv-1"}}]
            perf: dict[str, Any] = {"generation_tps": 53.0, "cache": cache}
            if thinking_on:
                await asyncio.sleep(self.thinking_delay_s)
                perf["thinking_duration_ms"] = self.thinking_delay_s * 1000.0
                events.append(
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "thinking_delta", "thinking": "keep it short"},
                    }
                )
            events += [
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Pretty good, thanks."}},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
                {"type": "message_stop", "performance": perf},
            ]
            return _sse(events)
        return httpx.Response(404)


@pytest.fixture
def fake_heylook(monkeypatch: pytest.MonkeyPatch):
    """Route every HeylookMessagesClient the tuner builds to a `_FakeHeylook`."""

    def install(server: _FakeHeylook) -> _FakeHeylook:
        class _Routed(HeylookMessagesClient):
            def __init__(self, config: HeylookConfig) -> None:
                super().__init__(config)
                self._unused = self._client
                self._client = httpx.AsyncClient(
                    base_url=config.base_url, transport=httpx.MockTransport(server.handler)
                )

            async def aclose(self) -> None:
                await self._unused.aclose()
                await super().aclose()

        async def no_tts(*_a: Any, **_k: Any) -> tuple[float | None, bool | None]:
            return 260.0, True

        async def no_renderer(*_a: Any, **_k: Any) -> tuple[str | None, float | None]:
            return None, None

        monkeypatch.setattr(tuner, "HeylookMessagesClient", _Routed)
        monkeypatch.setattr(tuner, "_probe_tts_ttfa", no_tts)
        monkeypatch.setattr(tuner, "_probe_renderer_health", no_renderer)
        monkeypatch.setattr(tuner, "probe_local_gpu", lambda: GPUInfo(available=False))
        return server

    return install


def _write_user_config(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "talking-head.toml"
    path.write_text(
        f"""
[heylook]
base_url = "https://heylook.example.test"
api_key = "sk-test-do-not-leak"
thinking_enabled = true
thinking_budget_tokens = 64
{extra}
""",
        encoding="utf-8",
    )
    return path


async def test_probes_mirror_a_live_turn_and_overlay_holds_only_measured_values(
    tmp_path: Path, fake_heylook, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = fake_heylook(_FakeHeylook(thinking_delay_s=0.08))
    monkeypatch.setattr(tuner, "_THINKING_PENALTY_ADVISORY_MS", 30.0)
    cfg = load_config(_write_user_config(tmp_path), load_tuned=False)
    out = tmp_path / "talking-head.tuned.toml"

    report = await run_empirical_tune(cfg, write_path=out)

    bodies = server.message_bodies
    assert len(bodies) == 7, "2 thinking-off + 2 thinking-on + 3 vision turns"
    # Every probe carries the realistic-length prompt, not a one-liner.
    assert {b["system"] for b in bodies} == {tuner._PROBE_SYSTEM_PROMPT}
    assert len(tuner._PROBE_SYSTEM_PROMPT) > 10 * len("Reply in 1 short spoken sentence.")

    off_pair, on_pair, vision = bodies[0:2], bodies[2:4], bodies[4:7]
    assert [b["thinking"]["type"] for b in off_pair] == ["disabled", "disabled"]
    assert [len(b["messages"]) for b in off_pair] == [1, 3]
    # Thinking-on probe uses the CONFIGURED budget, as a live turn would.
    assert [b["thinking"] for b in on_pair] == [{"type": "enabled", "budget_tokens": 64}] * 2
    assert [len(b["messages"]) for b in on_pair] == [1, 3]
    # Vision: frame on turn 1, retained turn-1 frame + DIFFERENT frame on turn 2, and both
    # frames retained on text-only turn 3 (matching TurnManager's max_retained_media_turns=2).
    imgs = [server._images_in(b) for b in vision]
    assert [len(i) for i in imgs] == [1, 2, 2]
    assert imgs[0][0][0] == 0
    assert [idx for idx, _ in imgs[1]] == [0, 2]
    assert imgs[1][0][1] == imgs[0][0][1] and imgs[1][1][1] != imgs[0][0][1]
    assert [idx for idx, _ in imgs[2]] == [0, 2]
    assert [len(b["messages"]) for b in vision] == [1, 3, 5]

    m = report.metrics
    assert m.configured_thinking_enabled is True
    assert m.warm_ttft_ms is not None and m.warm_generation_tps == 53.0
    assert (m.cache_outcome, m.cache_cause, m.cache_read_tokens) == ("hit", "prefix_reuse", 310)
    assert m.thinking_first_text_ms is not None and m.thinking_first_text_ms >= 70.0
    assert m.thinking_duration_ms == 80.0
    assert m.thinking_penalty_ms == round(m.thinking_first_text_ms - m.warm_ttft_ms, 1)
    assert (m.vision_followup_cache_outcome, m.vision_followup_cache_cause) == ("miss", "new_image_set")
    assert m.text_after_vision_cache_outcome == "hit"
    assert m.probe_errors == []

    # The overlay: measurements, pins, and nothing that no probe informed.
    sections = report.tuned_sections
    assert sections["heylook"] == {"model": LLM_ID}
    assert sections["stt"] == {"model": STT_ID}
    assert sections["tts"] == {"model": TTS_ID}
    # Throughput in this fake server derives a first clause above the default, so it is written.
    assert sections["orchestrator"] == {"first_chunk_min_chars": 32}
    assert "renderer" not in sections
    flat = {f"{sec}.{k}" for sec, body in sections.items() if sec != "tune_meta" for k in body}
    for never in (
        "heylook.thinking_max_wait_seconds",
        "heylook.preload_on_start",
        "heylook.reasoning_effort",
        "heylook.timeout_seconds",
        "heylook.load_timeout_seconds",
        "orchestrator.chunk_min_chars",
        "orchestrator.chunk_max_chars",
        "stt.base_url",
        "tts.base_url",
        "stt.backend",
        "tts.backend",
    ):
        assert never not in flat

    meta = sections["tune_meta"]
    assert meta["schema"] == TUNE_SCHEMA
    assert meta["stt_model"] == STT_ID and meta["tts_model"] == TTS_ID
    for key in (
        "warm_ttft_ms",
        "thinking_first_text_ms",
        "thinking_penalty_ms",
        "cache_outcome",
        "vision_followup_cache_outcome",
        "vision_followup_cache_cause",
        "text_after_vision_cache_outcome",
        "tts_ttfa_ms",
    ):
        assert key in meta, key

    # Findings the tuner must not apply are reported, pointing at the keys that hold the numbers.
    recs = " ".join(report.recommendations)
    assert "thinking_enabled = false" in recs and "explicitly" in recs
    assert "vision_followup_cache_cause" in recs and "only when the scene changes" in recs
    assert any("timeout_seconds left at its default" in n for n in report.notes)

    written = out.read_text(encoding="utf-8")
    assert "sk-test-do-not-leak" not in written and "api_key" not in written
    assert "RECOMMENDATION" in written
    parsed = tomllib.loads(written)
    assert parsed["tune_meta"]["schema"] == TUNE_SCHEMA
    assert parsed["heylook"] == {"model": LLM_ID}

    # A fresh overlay is in sync with the server it was measured on.
    reloaded = load_config(cfg.config_path)
    assert reloaded.tuned_fields() == {
        "orchestrator": {"first_chunk_min_chars"},
        "heylook": {"model"},
        "stt": {"model"},
        "tts": {"model"},
    }
    assert overlay_stale_reasons(reloaded, report.profile) == []


async def test_vision_report_says_when_one_frame_costs_two_slow_turns(
    tmp_path: Path, fake_heylook
) -> None:
    fake_heylook(_FakeHeylook(text_after_image_hits=False))
    cfg = load_config(_write_user_config(tmp_path), load_tuned=False)

    report = await run_empirical_tune(cfg, dry_run=True)

    assert report.metrics.text_after_vision_cache_outcome == "miss"
    assert any("one frame costs two slow turns" in r for r in report.recommendations)
    assert report.written_path is None


async def test_vision_probe_can_be_skipped_and_explicit_audio_choices_are_respected(
    tmp_path: Path, fake_heylook
) -> None:
    server = fake_heylook(_FakeHeylook())
    cfg = load_config(
        _write_user_config(
            tmp_path,
            extra='\n[tts]\nmodel = "my-own-tts"\n\n[stt]\nbackend = "openai_compat"\nbase_url = "http://stt.example.test"\n',
        ),
        load_tuned=False,
    )

    report = await run_empirical_tune(cfg, probe_vision=False, dry_run=True)

    assert len(server.message_bodies) == 4
    assert report.metrics.vision_followup_cache_outcome is None
    # An explicit model is the user's; a section pointed at another server is not heylook's to pin.
    assert "tts" not in report.tuned_sections and "stt" not in report.tuned_sections
    assert report.tuned_sections["tune_meta"]["tts_model"] == "my-own-tts"
    assert report.tuned_sections["tune_meta"]["stt_model"] == ""


async def test_mock_mode_never_writes_the_default_overlay_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_renderer(*_a: Any, **_k: Any) -> tuple[str | None, float | None]:
        return None, None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tuner, "probe_local_gpu", lambda: GPUInfo(available=False))
    monkeypatch.setattr(tuner, "_probe_renderer_health", no_renderer)
    cfg = load_config(_write_user_config(tmp_path), mock=True)

    report = await run_empirical_tune(cfg, probe_tts=False)

    assert report.written_path is None
    assert not (tmp_path / "talking-head.tuned.toml").exists()


# ── Stale overlays ───────────────────────────────────────────────────────────

_LEGACY_OVERLAY = f"""
[tune_meta]
fingerprint = "deadbeef12345678"
server_version = "{SERVER_VERSION}"
selected_model = "{LLM_ID}"
audio_on_heylook = true

[orchestrator]
first_chunk_min_chars = 24
vision_max_edge = 384

[heylook]
model = "{LLM_ID}"
timeout_seconds = 20.0
load_timeout_seconds = 60.0
thinking_max_wait_seconds = 3.0
preload_on_start = true

[stt]
backend = "heylook_audio"
base_url = "https://old-host.example.test"
model = "{STT_ID}"

[tts]
backend = "heylook_audio"
base_url = "https://old-host.example.test"
model = "{TTS_ID}"
"""


def _live_profile(**overrides: Any) -> RuntimeProfile:
    prof = RuntimeProfile(
        server_version=SERVER_VERSION,
        selected_model=LLM_ID,
        chat_models=[LLM_ID],
        audio_on_heylook=True,
        audio_stt_models=[STT_ID],
        audio_tts_models=[TTS_ID],
    )
    for key, value in overrides.items():
        setattr(prof, key, value)
    prof.fingerprint = compute_capability_fingerprint(prof)
    return prof


def _current_overlay(**meta_overrides: Any) -> str:
    meta = {
        "schema": TUNE_SCHEMA,
        "server_version": SERVER_VERSION,
        "selected_model": LLM_ID,
        "stt_model": STT_ID,
        "tts_model": TTS_ID,
        "audio_on_heylook": True,
        "fingerprint": "0000000000000000",
    }
    meta.update(meta_overrides)
    lines = ["[tune_meta]"]
    lines += [f"{k} = {json.dumps(v)}" for k, v in meta.items()]
    lines += ["", "[heylook]", f'model = "{LLM_ID}"', "", "[tts]", f'model = "{TTS_ID}"', ""]
    return "\n".join(lines)


def test_legacy_overlay_is_stale_and_discard_restores_defaults(tmp_path: Path) -> None:
    user = _write_user_config(tmp_path, extra="timeout_seconds = 45.0\n")
    (tmp_path / "talking-head.tuned.toml").write_text(_LEGACY_OVERLAY, encoding="utf-8")
    cfg = load_config(user)

    # Provenance: what the overlay supplies, minus what the user set explicitly.
    assert "timeout_seconds" not in cfg.tuned_fields()["heylook"]
    assert cfg.tuned_fields()["heylook"] >= {"thinking_max_wait_seconds", "load_timeout_seconds", "model"}
    assert cfg.heylook.thinking_max_wait_seconds == 3.0
    assert cfg.stt.base_url == "https://old-host.example.test"

    reasons = overlay_stale_reasons(cfg, _live_profile())
    assert len(reasons) == 1 and "older tuner" in reasons[0]

    reverted = discard_tuned_overlay(cfg)

    defaults = HeylookConfig()
    assert cfg.heylook.thinking_max_wait_seconds is None
    assert cfg.heylook.load_timeout_seconds == defaults.load_timeout_seconds
    assert cfg.heylook.model == ""
    assert cfg.heylook.timeout_seconds == 45.0, "explicit user key must survive"
    assert cfg.orchestrator.vision_max_edge == OrchestratorConfig().vision_max_edge
    # Reverted audio endpoints follow the LLM URL again instead of the standalone-audio default.
    assert cfg.stt.base_url == cfg.tts.base_url == "https://heylook.example.test"
    assert cfg.tuned_fields() == {}
    assert "heylook.thinking_max_wait_seconds" in reverted and "stt.base_url" in reverted
    assert "heylook.timeout_seconds" not in reverted
    assert "heylook.preload_on_start" not in reverted, "a value equal to the default is not a revert"
    # Nothing left to discard, and the drift stays visible until a re-tune.
    assert overlay_stale_reasons(cfg, _live_profile()) == []
    assert any("older tuner" in r for r in detect_capability_drift(cfg.tune_meta, _live_profile()))


@pytest.mark.parametrize(
    ("meta_overrides", "profile_overrides", "expect"),
    [
        ({}, {}, None),
        ({"server_version": "2.0.304"}, {}, "heylook upgraded"),
        ({}, {"audio_tts_models": ["some-other-tts"]}, "TTS model"),
        ({}, {"chat_models": ["other-llm"], "selected_model": "other-llm"}, "no longer offered"),
        ({}, {"selected_model": "other-llm", "chat_models": [LLM_ID, "other-llm"]}, "active model changed"),
        ({"gpu_name": "NVIDIA RTX 3090"}, {"gpu": GPUInfo(available=True, name="NVIDIA RTX 4090")}, "GPU changed"),
    ],
)
def test_overlay_staleness_follows_structural_drift_only(
    tmp_path: Path,
    meta_overrides: dict[str, Any],
    profile_overrides: dict[str, Any],
    expect: str | None,
) -> None:
    user = _write_user_config(tmp_path)
    (tmp_path / "talking-head.tuned.toml").write_text(
        _current_overlay(**meta_overrides), encoding="utf-8"
    )
    cfg = load_config(user)
    live = _live_profile(**profile_overrides)

    reasons = overlay_stale_reasons(cfg, live)

    if expect is None:
        assert reasons == []
        # The saved fingerprint differs from the live one: advisory drift, not staleness.
        assert detect_capability_drift(cfg.tune_meta, live) == [
            "model capabilities, drafter, or reasoning depth metadata changed"
        ]
    else:
        assert any(expect in r for r in reasons), reasons


def test_overlay_is_kept_when_the_server_could_not_be_consulted(tmp_path: Path) -> None:
    user = _write_user_config(tmp_path)
    (tmp_path / "talking-head.tuned.toml").write_text(_LEGACY_OVERLAY, encoding="utf-8")
    cfg = load_config(user)

    assert overlay_stale_reasons(cfg, RuntimeProfile()) == []
    assert overlay_stale_reasons(cfg, RuntimeProfile(server_version="mock")) == []


# ── Applying a fresh tune to a running config ────────────────────────────────


def test_live_apply_matches_a_restart_and_says_what_needs_one(tmp_path: Path) -> None:
    user = _write_user_config(tmp_path, extra='reasoning_effort = "low"\n')
    (tmp_path / "talking-head.tuned.toml").write_text(_LEGACY_OVERLAY, encoding="utf-8")
    cfg = load_config(user)
    assert cfg.heylook.timeout_seconds == 20.0

    new_sections = {
        "tune_meta": {"schema": TUNE_SCHEMA, "server_version": SERVER_VERSION},
        "orchestrator": {"first_chunk_min_chars": 32},
        "heylook": {"model": "newer-llm", "timeout_seconds": 45.0, "reasoning_effort": "high"},
        "tts": {"model": TTS_ID},
        "renderer": {"flashhead_fp8": True},
    }
    outcome = apply_tuned_sections_live(cfg, new_sections)

    # In force now: the new value, plus legacy overlay values going back to their defaults.
    assert cfg.orchestrator.first_chunk_min_chars == 32
    assert cfg.heylook.thinking_max_wait_seconds is None
    assert cfg.heylook.load_timeout_seconds == HeylookConfig().load_timeout_seconds
    assert set(outcome["live"]) == {
        "orchestrator.first_chunk_min_chars",
        "heylook.thinking_max_wait_seconds",
        "heylook.load_timeout_seconds",
        "heylook.timeout_seconds",
        "stt.model",
    }
    # Stored for sessions opened from now on.
    assert cfg.heylook.model == "newer-llm" and cfg.orchestrator.vision_max_edge == 512
    assert set(outcome["new_sessions"]) == {"heylook.model", "orchestrator.vision_max_edge"}
    # Read once at process start: reported, and NOT written into the running config. The
    # legacy overlay pinned audio to another host; only a restart moves the bound HTTP clients.
    assert set(outcome["restart"]) == {
        "renderer.flashhead_fp8",
        "stt.base_url",
        "tts.base_url",
    }
    assert cfg.heylook.timeout_seconds == 45.0
    assert cfg.renderer.flashhead_fp8 is False
    assert cfg.stt.base_url == cfg.tts.base_url == "https://old-host.example.test"
    # The user's explicit key wins and is named.
    assert outcome["kept_explicit"] == ["heylook.reasoning_effort"]
    assert cfg.heylook.reasoning_effort == "low"

    assert cfg.tuned_fields() == {
        "orchestrator": {"first_chunk_min_chars"},
        "heylook": {"model", "timeout_seconds"},
        "tts": {"model"},
        "renderer": {"flashhead_fp8"},
    }
    assert cfg.tune_meta["schema"] == TUNE_SCHEMA


def test_live_apply_leaves_a_section_alone_when_layer1_would_move_its_endpoint(
    tmp_path: Path,
) -> None:
    # Started while heylook was unreachable: audio still points at the standalone default.
    user = tmp_path / "talking-head.toml"
    user.write_text('[heylook]\nbase_url = "https://heylook.example.test"\n', encoding="utf-8")
    cfg = load_config(user)
    cfg.stt.base_url = "http://127.0.0.1:8081"
    before = (cfg.stt.backend, cfg.stt.base_url, cfg.stt.model)

    outcome = apply_tuned_sections_live(
        cfg,
        {"tune_meta": {"schema": TUNE_SCHEMA}},
        _live_profile(recommended_stt_model=STT_ID, recommended_tts_model=TTS_ID),
    )

    assert (cfg.stt.backend, cfg.stt.base_url, cfg.stt.model) == before
    assert {"stt.base_url", "stt.model"} <= set(outcome["restart"])


def test_rendered_overlay_carries_notes_as_comments_and_stays_valid_toml() -> None:
    report = TuneReport(
        tuned_at="2026-12-08T12:00:00+00:00",
        profile=RuntimeProfile(),
        metrics=EmpiricalMetrics(),
        tuned_sections={"tune_meta": {"schema": TUNE_SCHEMA}, "heylook": {"model": LLM_ID}},
        recommendations=["Thinking delays the first spoken word. " * 6],
        notes=["heylook.timeout_seconds left at its default."],
    )
    rendered = render_tuned_toml(report)
    comment_lines = [ln for ln in rendered.splitlines() if ln.startswith("#")]
    assert any(ln.startswith("# RECOMMENDATION:") for ln in comment_lines)
    assert any(ln.startswith("# note:") for ln in comment_lines)
    assert max(len(ln) for ln in comment_lines) <= 100
    assert tomllib.loads(rendered) == {
        "tune_meta": {"schema": TUNE_SCHEMA},
        "heylook": {"model": LLM_ID},
    }


# ── Orchestrator wiring: startup and POST /api/tune ──────────────────────────


def _route_orchestrator_llm_to(monkeypatch: pytest.MonkeyPatch, server: _FakeHeylook) -> None:
    """Make the orchestrator's own heylook client talk to `server`."""
    import talking_head.clients.heylook as heylook_mod

    class _Routed(HeylookMessagesClient):
        def __init__(self, config: HeylookConfig) -> None:
            super().__init__(config)
            self._unused = self._client
            self._client = httpx.AsyncClient(
                base_url=config.base_url, transport=httpx.MockTransport(server.handler)
            )

        async def aclose(self) -> None:
            await self._unused.aclose()
            await super().aclose()

    monkeypatch.setattr(heylook_mod, "HeylookMessagesClient", _Routed)
    monkeypatch.setattr(tuner, "probe_local_gpu", lambda: GPUInfo(available=False))


def test_startup_ignores_a_stale_overlay_and_re_resolves_from_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from fastapi.testclient import TestClient

    from talking_head.orchestrator.app import create_orchestrator_app

    _route_orchestrator_llm_to(monkeypatch, _FakeHeylook())
    user = _write_user_config(tmp_path)
    (tmp_path / "talking-head.tuned.toml").write_text(_LEGACY_OVERLAY, encoding="utf-8")
    cfg = load_config(user)
    assert cfg.heylook.thinking_max_wait_seconds == 3.0

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with caplog.at_level("WARNING"), TestClient(app) as client:
        prof = client.get("/api/profile").json()
        status = client.get("/api/status").json()

    assert len(prof["tuned_overlay_ignored"]) == 1
    assert "older tuner" in prof["tuned_overlay_ignored"][0]
    assert prof["tuned_fields"] == {}
    # The overlay's constants are gone ...
    assert cfg.heylook.thinking_max_wait_seconds is None
    assert cfg.heylook.load_timeout_seconds == HeylookConfig().load_timeout_seconds
    # ... and Layer 1 resolved the models and endpoints again from the live server.
    assert status["backends"]["llm"]["model"] == LLM_ID
    assert status["backends"]["stt"] == {
        "backend": "heylook_audio",
        "base_url": "https://heylook.example.test",
        "model": STT_ID,
    }
    assert status["backends"]["tts"]["model"] == TTS_ID
    assert status["backends"]["tts"]["base_url"] == "https://heylook.example.test"
    warnings = [r.getMessage() for r in caplog.records if "stale tuned overlay" in r.getMessage()]
    assert len(warnings) == 1 and "talking-head-tune" in warnings[0]


def test_startup_keeps_an_overlay_that_still_matches_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from talking_head.orchestrator.app import create_orchestrator_app

    _route_orchestrator_llm_to(monkeypatch, _FakeHeylook())
    user = _write_user_config(tmp_path)
    (tmp_path / "talking-head.tuned.toml").write_text(
        _current_overlay() + "\n[orchestrator]\nfirst_chunk_min_chars = 32\n", encoding="utf-8"
    )
    cfg = load_config(user)

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        prof = client.get("/api/profile").json()

    assert prof["tuned_overlay_ignored"] == []
    assert prof["tuned_fields"]["orchestrator"] == ["first_chunk_min_chars"]
    assert cfg.orchestrator.first_chunk_min_chars == 32


def test_api_tune_reports_live_apply_follows_undiverged_sessions_and_refuses_mid_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from fastapi.testclient import TestClient

    import talking_head.orchestrator.app as app_mod

    cfg = load_config(_write_user_config(tmp_path), mock=True)
    cfg.orchestrator.prefer_webrtc = False
    calls: list[dict[str, Any]] = []

    async def fake_tune(_cfg: Any, **kwargs: Any) -> TuneReport:
        calls.append(kwargs)
        return TuneReport(
            tuned_at="2026-12-08T12:00:00+00:00",
            profile=RuntimeProfile(server_version="mock"),
            metrics=EmpiricalMetrics(warm_ttft_ms=210.0, warm_generation_tps=53.0),
            tuned_sections={
                "tune_meta": {"schema": TUNE_SCHEMA},
                "orchestrator": {"first_chunk_min_chars": 32, "chunk_min_chars": 48},
                "heylook": {"timeout_seconds": 45.0},
                "tts": {"base_url": "http://restarted-tts.example.test"},
            },
            written_path=None if kwargs.get("dry_run") else str(tmp_path / "talking-head.tuned.toml"),
            recommendations=["Thinking delays the first spoken word."],
        )

    from talking_head.orchestrator.routes import system as system_routes

    monkeypatch.setattr(system_routes, "run_empirical_tune", fake_tune)
    app = app_mod.create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"
        default_first = ready["first_chunk_min_chars"]
        assert default_first != 32

        # The user moves one knob live in X-Ray; the other still mirrors the config.
        ws.send_json({"type": "set_config", "chunk_min_chars": 44})
        upd = ws.receive_json()
        while upd["type"] != "config_updated":
            upd = ws.receive_json()
        assert upd["chunk_min_chars"] == 44

        # A dry run changes nothing and reports no live-apply.
        dry = client.post("/api/tune", json={"dry_run": True}).json()
        assert "live_apply" not in dry and cfg.orchestrator.first_chunk_min_chars == default_first
        # Leaving probe_vision out lets the tuner decide from the model's capabilities.
        assert calls[-1]["probe_vision"] is None

        # A probe must not share the generation slot with a live turn.
        sessions = app.state.calls.all()
        assert sessions, "expected a live call in app.state.calls"
        mgr = sessions[0].manager
        mgr._active_task = types.SimpleNamespace(done=lambda: False)
        busy = client.post("/api/tune", json={})
        assert busy.status_code == 409 and "live turn" in busy.json()["detail"]
        mgr._active_task = None
        assert len(calls) == 1, "a refused tune must not have probed"

        resp = client.post("/api/tune", json={})
        assert resp.status_code == 200
        body = resp.json()
        assert body["recommendations"] == ["Thinking delays the first spoken word."]
        assert body["live_apply"]["live"] == [
            "heylook.timeout_seconds",
            "orchestrator.chunk_min_chars",
            "orchestrator.first_chunk_min_chars",
        ]
        assert body["live_apply"]["restart"] == ["tts.base_url"]
        assert cfg.orchestrator.first_chunk_min_chars == 32 and cfg.orchestrator.chunk_min_chars == 48
        assert cfg.heylook.timeout_seconds == 45.0
        assert cfg.tts.base_url == "https://heylook.example.test"

        synced = ws.receive_json()
        while synced["type"] != "config_updated":
            synced = ws.receive_json()
        assert synced["first_chunk_min_chars"] == 32, "an untouched knob follows the re-tune"
        assert synced["chunk_min_chars"] == 44, "a knob the user set live survives the re-tune"


# ── Speech first-audio is a median, not one sample ──────────────────────


def _probe_returning(values: list[Any]):
    """A stand-in for the speech probe that answers with each value in turn."""
    calls: list[int] = []

    async def _probe(**_kw: Any) -> dict[str, Any]:
        value = values[len(calls) % len(values)]
        calls.append(1)
        if isinstance(value, Exception):
            raise value
        if value is None:
            return {"ok": False, "status_code": 503, "error": "busy"}
        return {"ok": True, "ttfa_ms": value, "raw_pcm": True}

    return _probe, calls


def _tts_cfg() -> AppConfig:
    cfg = AppConfig()
    cfg.tts.backend = "heylook_audio"
    cfg.tts.base_url = "http://heylook.test"
    cfg.tts.model = "probe-tts"
    return cfg


@pytest.mark.asyncio
async def test_speech_first_audio_is_the_median_of_several_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    # The first request after an idle spell is the slow one. On its own it would size the
    # first clause smaller than the warm connection a call actually uses.
    probe, calls = _probe_returning([289.0, 190.0, 200.0])
    monkeypatch.setattr(tuner, "probe_tts_stream", probe)
    ms, raw = await tuner._probe_tts_ttfa(_tts_cfg())
    assert ms == 200.0 and raw is True
    assert len(calls) == tuner._TTS_PROBE_SAMPLES

    cold_only = tuner.tune_chunker_from_tps(62.0, tts_ttfa_ms=289.0)["first_chunk_min_chars"]
    from_median = tuner.tune_chunker_from_tps(62.0, tts_ttfa_ms=ms)["first_chunk_min_chars"]
    assert cold_only < from_median, "the lone cold sample is what made the tuned value flip"


@pytest.mark.asyncio
async def test_speech_probe_tolerates_failed_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    probe, _ = _probe_returning([RuntimeError("connection reset"), None, 180.0])
    monkeypatch.setattr(tuner, "probe_tts_stream", probe)
    assert await tuner._probe_tts_ttfa(_tts_cfg()) == (180.0, True)

    probe, _ = _probe_returning([None])
    monkeypatch.setattr(tuner, "probe_tts_stream", probe)
    assert await tuner._probe_tts_ttfa(_tts_cfg()) == (None, None)


@pytest.mark.asyncio
async def test_tuner_v20356_multimodal_capabilities_budget_image_plan_and_prefix_apc(
    tmp_path: Path, fake_heylook
) -> None:
    """Slice 3: tuner discovers system_media, video, cache_warm, prosody, coreai-ane, and budget /image-plan."""
    assert "vision" in tuner._SECTION_MODELS

    seen_image_plan_bodies: list[dict[str, Any]] = []

    class _V20356Heylook(_FakeHeylook):
        async def handler(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v1/capabilities":
                return httpx.Response(
                    200,
                    json={
                        "server_version": "2.0.356",
                        "endpoints": {
                            "messages": {"endpoint": "/v1/messages"},
                            "cache_warm": {"endpoint": "/v1/cache/warm"},
                            "audio_speech": {"endpoint": "/v1/audio/speech"},
                            "audio_transcriptions": {"endpoint": "/v1/audio/transcriptions"},
                        },
                    },
                )
            if path == "/v1/models":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": LLM_ID,
                                "provider": "mlx",
                                "capabilities": ["chat", "vision", "system_media", "video", "thinking"],
                                "engine": {
                                    "vision": {
                                        "patch_align_px": 32,
                                        "min_pixels": 65536,
                                        "supports_system_media": True,
                                        "supports_video": True,
                                    },
                                    "settings": {
                                        "metal_keep_alive": {"value": "120"},
                                    },
                                },
                            },
                            {
                                "id": STT_ID,
                                "provider": "coreai",
                                "capabilities": ["stt"],
                                "engine": {"runtime": {"value": "coreai-ane"}, "audio": {"kind": "stt"}},
                            },
                            {
                                "id": TTS_ID,
                                "provider": "mlx",
                                "capabilities": ["tts", "tts_streaming", "voice_cloning", "tts_instruct", "tts_prosody"],
                                "engine": {
                                    "audio": {
                                        "kind": "tts",
                                        "tts_model_type": "custom_voice",
                                        "sample_rate": 24000,
                                        "supports_streaming_pcm": True,
                                        "supports_ref_audio": True,
                                        "supports_instruct": True,
                                        "supports_prosody": True,
                                        "prosody_axes": ["warm", "whisper", "energetic", "urgent"],
                                        "builtin_voices": ["ryan"],
                                    }
                                },
                            },
                            {
                                "id": "embeddinggemma-2-ane",
                                "provider": "coreai",
                                "capabilities": ["embedding"],
                                "engine": {
                                    "runtime": {"value": "coreai-ane"},
                                    "embedding": {"compute": "ane", "modalities": ["text", "image"]},
                                },
                            },
                        ]
                    },
                )
            if path.endswith("/image-plan"):
                body = json.loads(request.content)
                seen_image_plan_bodies.append(body)
                return httpx.Response(
                    200,
                    json={
                        "images": [
                            {
                                "size": [640, 480],
                                "target": [640, 480],
                                "tokens": 300,
                                "recommended": [576, 448],
                                "recommended_tokens": 252,
                            }
                        ]
                    },
                )
            if path == "/v1/messages":
                body = json.loads(request.content)
                self.message_bodies.append(body)
                follow_up = len(body["messages"]) > 1
                # Simulate v2.0.346+ prefix-scoped APC reusing cached prefix even on new-frame follow-ups!
                cache = (
                    {"outcome": "reused", "cause": "prefix_reuse", "cached_tokens": 320}
                    if follow_up
                    else {"outcome": "miss", "cause": "cold", "cached_tokens": 0}
                )
                return _sse(
                    [
                        {"type": "message_start", "message": {"id": "srv-356"}},
                        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Looking great!"}},
                        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
                        {"type": "message_stop", "performance": {"generation_tps": 55.0, "cache": cache}},
                    ]
                )
            return await super().handler(request)

    fake_heylook(_V20356Heylook())
    cfg = load_config(_write_user_config(tmp_path), load_tuned=False)
    report = await run_empirical_tune(cfg, dry_run=True)

    assert seen_image_plan_bodies and all(b.get("max_tokens") == 260 for b in seen_image_plan_bodies)
    p = report.profile
    assert p.recommended_vision_max_edge == 576
    assert p.vision_tokens_est == 252
    assert p.supports_system_media is True
    assert p.supports_video is True
    assert p.supports_cache_warm is True
    assert p.metal_keep_alive_seconds == 120
    assert p.tts_supports_prosody is True
    assert p.tts_prosody_axes == ["warm", "whisper", "energetic", "urgent"]
    assert p.ane_embedding_model == "embeddinggemma-2-ane"

    meta = report.tuned_sections["tune_meta"]
    assert meta["supports_system_media"] is True
    assert meta["supports_video"] is True
    assert meta["supports_cache_warm"] is True
    assert meta["metal_keep_alive_seconds"] == 120
    assert meta["tts_supports_prosody"] is True
    assert meta["ane_embedding_model"] == "embeddinggemma-2-ane"

    assert any("Prefix-scoped media APC reused cached tokens" in r for r in report.recommendations)
    lines = "\n".join(tuner.format_report_lines(report))
    assert "system_media, video, cache_warm, metal_keep_alive=120s" in lines
    assert "embeddinggemma-2-ane" in lines
    assert "prosody(4 axes)" in lines
    assert "320 tok reused" in lines
    assert f'heylook.model="{LLM_ID}"' in lines
    assert "orchestrator.vision_max_edge=576" in lines


@pytest.mark.asyncio
async def test_tts_probe_populates_voice_cache_meta_without_changing_return_tuple(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _probe(**_kw: Any) -> dict[str, Any]:
        return {"ok": True, "ttfa_ms": 172.0, "raw_pcm": True, "voice_cache": "prefix_hit"}

    monkeypatch.setattr(tuner, "probe_tts_stream", _probe)
    meta: dict[str, Any] = {}
    assert await tuner._probe_tts_ttfa(_tts_cfg(), meta_out=meta) == (172.0, True)
    assert meta["voice_cache"] == "prefix_hit"

    rep = TuneReport(
        tuned_at="2026-12-09T00:00:00+00:00",
        profile=RuntimeProfile(server_version="2.0.360", selected_model=LLM_ID),
        metrics=EmpiricalMetrics(
            tts_ttfa_ms=172.0,
            tts_raw_pcm=True,
            tts_voice_cache="prefix_hit",
            renderer_backend="flashhead_lite",
            renderer_vram_mb=4200.0,
            vision_followup_ttft_ms=210.0,
            vision_followup_cache_outcome="reused",
            vision_followup_cache_read_tokens=260,
            vision_followup_cached_images=2,
            vision_followup_total_images=2,
        ),
        tuned_sections={"heylook": {"model": LLM_ID}},
    )
    text = "\n".join(tuner.format_report_lines(rep))
    assert "voice_cache=prefix_hit" in text
    assert "raw PCM16" in text
    assert "v-hit 2/2" in text
    assert "renderer: flashhead_lite (4200 MiB VRAM)" in text
    assert f'heylook.model="{LLM_ID}"' in text


@pytest.mark.asyncio
async def test_tuner_empty_think_block_does_not_record_false_low_thinking_penalty(
    tmp_path: Path, fake_heylook
) -> None:
    """When Qwen4 emits an empty <think></think> (0 thinking deltas, no thinking_duration_ms),
    tuner must leave thinking_penalty_ms unset instead of misreporting prefix-change latency."""

    class _EmptyThinkHeylook(_FakeHeylook):
        async def handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/messages":
                body = json.loads(request.content)
                self.message_bodies.append(body)
                return _sse(
                    [
                        {"type": "message_start", "message": {"id": "srv-et"}},
                        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Pasta sounds great!"}},
                        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
                        {
                            "type": "message_stop",
                            "performance": {
                                "generation_tps": 55.0,
                                "cache": {"outcome": "reused", "cached_tokens": 300},
                            },
                        },
                    ]
                )
            return await super().handler(request)

    fake_heylook(_EmptyThinkHeylook())
    cfg = load_config(_write_user_config(tmp_path), load_tuned=False)
    report = await run_empirical_tune(cfg, probe_vision=False, probe_tts=False, dry_run=True)

    assert report.metrics.thinking_duration_ms is None
    assert report.metrics.thinking_penalty_ms is None
    assert "thinking_penalty_ms" not in report.tuned_sections["tune_meta"]
    assert any("empty <think>" in n for n in report.notes)



