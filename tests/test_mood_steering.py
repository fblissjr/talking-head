"""Tests for Feature #2: dynamic per-reply vocal mood steering & SQLite vocal_cues persistence."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import HeylookModelInfo, LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import HTTPTTSClient, MockTTSClient, sanitize_prosody_weights
from talking_head.config import AppConfig, TTSConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import (
    MOOD_INSTRUCT_MAP,
    MOOD_PROSODY_MAP,
    MOOD_TAGS,
    PROACTIVE_PASS_TOKEN,
    VOICE_CALL_RULES,
    MoodPrefixParser,
    build_system_prompt,
    compose_tts_instruct,
    compose_tts_prosody,
)
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend

DEFAULT_PROSODY_AXES: tuple[str, ...] = (
    "warm",
    "whisper",
    "energetic",
    "urgent",
    "amused",
    "tender",
    "sigh",
    "stern",
)


class _DeltaLLM:
    """Streams an explicit sequence of raw text deltas."""

    def __init__(self, deltas: list[str], *, delay_s: float = 0.0) -> None:
        self.deltas = deltas
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []
        self.aborted: list[str] = []

    async def list_models(self) -> list[str]:
        return ["delta-llm"]

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        self.calls.append(
            {**kwargs, "messages": [dict(m) for m in kwargs.get("messages", [])]}
        )
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
        for d in self.deltas:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield LLMStreamEvent(kind="text", text=d)
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> None:
        self.aborted.append(request_id)


class _SpyTTS(MockTTSClient):
    """Records `(text, instruct)` for every synthesized clause."""

    def __init__(self) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.calls: list[tuple[str, str | None]] = []

    async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
        self.calls.append((text, kwargs.get("instruct")))
        async for chunk in super().synthesize_stream(text, **kwargs):
            yield chunk


async def _make_mgr(
    llm: Any,
    *,
    tts: Any = None,
    persona: Any = None,
    dynamic_emotion_instruct: bool = True,
    tts_instruct_policy: Any = None,
    on_turn_finished: Any = None,
) -> tuple[TurnManager, InProcessRendererClient, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=25))
    mgr = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=tts or _SpyTTS(),
        renderer=renderer,
        emit=emit,
        persona=persona or DEFAULT_PERSONAS["dirk"].model_copy(deep=True),
        dynamic_emotion_instruct=dynamic_emotion_instruct,
        tts_instruct_policy=tts_instruct_policy,
        on_turn_finished=on_turn_finished,
    )
    await renderer.connect(mgr.on_renderer_frame)
    return mgr, renderer, events


def test_mood_prefix_parser_cases() -> None:
    # 1. Single-token valid mood
    p1 = MoodPrefixParser()
    out1 = p1.push("[laughing] Ha, no way!")
    assert p1.resolved is True
    assert p1.tag_present is True
    assert p1.mood == "laughing"
    assert out1 == "Ha, no way!"

    # 2. Split delta-by-delta across brackets and leading space after tag
    p2 = MoodPrefixParser()
    chunks = ["  [", "la", "ugh", "ing", "]", "  Wait, ", "really?"]
    collected = "".join(p2.push(c) for c in chunks)
    assert p2.resolved is True
    assert p2.mood == "laughing"
    assert p2.raw_tag == "laughing"
    assert collected == "Wait, really?"

    # 3. Missing tag: resolves immediately on first token (zero stall)
    p3 = MoodPrefixParser()
    assert p3.push("Hello") == "Hello"
    assert p3.resolved is True
    assert p3.tag_present is False
    assert p3.mood == "neutral"

    # 4. Unknown single-word bracket tag (uppercase): stripped cleanly, falls back to neutral
    p4 = MoodPrefixParser()
    assert p4.push("[CHEEKY]") == ""
    assert p4.resolved is True
    assert p4.tag_present is True
    assert p4.raw_tag == "cheeky"
    assert p4.mood == "neutral"
    assert p4.push(" Still talking.") == "Still talking."

    # 5. Malformed / unclosed bracket (>24 chars or newline) never stalls
    p5 = MoodPrefixParser(max_prefix_chars=24)
    assert p5.push("[this bracket never closes") == "[this bracket never closes"
    assert p5.resolved is True
    assert p5.tag_present is False
    assert p5.mood == "neutral"

    p6 = MoodPrefixParser()
    assert p6.push("[oops\n") == "[oops\n"
    assert p6.resolved is True
    assert p6.mood == "neutral"

    # 6. Stream ends with tiny unresolved prefix
    p7 = MoodPrefixParser()
    assert p7.push("[") == ""
    assert p7.flush() == "["
    assert p7.resolved is True

    # 7. Stray mid-reply mood tags (single-chunk and split across tokens) are stripped cleanly
    p8 = MoodPrefixParser()
    out8 = p8.push("[amused] Moon fact!\n\n[neutral] Want another one?") + p8.flush()
    assert p8.mood == "amused"
    assert out8 == "Moon fact!\n\nWant another one?"

    p9 = MoodPrefixParser()
    chunks9 = ["[warm] Hello there!\n\n", "[", "frien", "dly]", " Want ", "more? [item 1]"]
    out9 = "".join(p9.push(c) for c in chunks9) + p9.flush()
    assert p9.mood == "warm"
    assert out9 == "Hello there!\n\nWant more? [item 1]"

    # Trailing dangling '[' at stream end is flushed without loss
    p10 = MoodPrefixParser()
    out10 = p10.push("Hello [") + p10.flush()
    assert out10 == "Hello ["

    # Unclosed leading `[` followed by newline + inline `[tag]` still strips the later tag
    p11 = MoodPrefixParser()
    out11 = p11.push("[oops\n[neutral] Still clean!") + p11.flush()
    assert p11.resolved is True
    assert p11.mood == "neutral"
    assert out11 == "[oops\nStill clean!"

    p12 = MoodPrefixParser()
    out12 = p12.push("[oops\n[neu") + p12.push("tral] Split clean!") + p12.flush()
    assert out12 == "[oops\nSplit clean!"


def test_build_system_prompt_and_compose_tts_instruct() -> None:
    default_sys = build_system_prompt("You are Dirk.")
    assert VOICE_CALL_RULES in default_sys
    assert "[laughing]" not in default_sys

    mood_sys = build_system_prompt("You are Dirk.", expressive_voice=True)
    assert "Start every reply with one mood tag in square brackets" in mood_sys
    assert "[laughing]" in mood_sys
    assert "no other brackets" in mood_sys
    # No contradictory standalone plain-words-without-brackets rule
    assert mood_sys.count("the synthesiser would read them out or stumble") == 1

    base = "Speak in a warm, friendly tone."
    assert compose_tts_instruct(base, "neutral") == base
    assert compose_tts_instruct(base, "unknown") == base
    composed = compose_tts_instruct(base, "whisper")
    assert composed.startswith("Speak in a warm, friendly tone. Deliver this line ")
    assert MOOD_INSTRUCT_MAP["whisper"] in composed

    blank_composed = compose_tts_instruct("", "excited")
    assert blank_composed == f"Deliver this line {MOOD_INSTRUCT_MAP['excited']}."

    clipped = compose_tts_instruct(base, "laughing", max_chars=24)
    assert len(clipped) == 24


def test_default_off_keeps_base_instruct_and_plain_prompt() -> None:
    async def _run() -> None:
        llm = _DeltaLLM(["Hello there, friend."])
        tts = _SpyTTS()
        mgr, renderer, events = await _make_mgr(
            llm, tts=tts, dynamic_emotion_instruct=False
        )
        try:
            await mgr.start_text_turn("Hi Dirk")
            await mgr.wait_active_turn()
        finally:
            await renderer.aclose()

        assert VOICE_CALL_RULES in llm.calls[0]["system_prompt"]
        assert tts.calls == [("Hello there, friend.", DEFAULT_PERSONAS["dirk"].tts_instruct)]
        assert not any(ev["type"] == "vocal_cue" for ev in events)
        assert mgr.history[-1]["content"] == "Hello there, friend."

    asyncio.run(_run())


def test_mood_steering_multi_clause_db_and_history_continuity(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()
    char = repo.get_character("dirk")
    assert char is not None
    sess_id = "sess-mood-1"
    repo.create_session(
        session_id=sess_id,
        profile_id="family",
        character_id=char["id"],
        character_version_id=char["active_version_id"],
    )

    async def _persist(record: dict[str, Any]) -> None:
        repo.record_turn(
            turn_id=record["turn_id"],
            session_id=sess_id,
            seq_num=record["seq_num"],
            character_version_id=char["active_version_id"],
            trigger_kind=record["trigger_kind"],
            user_text=record["user_text"],
            assistant_text=record["assistant_text"],
            thinking_text=record["thinking_text"],
            status=record["status"],
            abort_reason=record["abort_reason"],
            metrics=record["metrics"],
            vocal_cues=record.get("vocal_cues"),
        )

    async def _run() -> None:
        llm = _DeltaLLM(
            ["[", "laugh", "ing]", " No way! ", "Wait, you actually ", "built a rocket?"]
        )
        tts = _SpyTTS()
        mgr, renderer, events = await _make_mgr(
            llm,
            tts=tts,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
            on_turn_finished=_persist,
        )
        try:
            await mgr.start_text_turn("I built a backyard rocket")
            await mgr.wait_active_turn()
        finally:
            await renderer.aclose()

        expected_instruct = compose_tts_instruct(DEFAULT_PERSONAS["dirk"].tts_instruct, "laughing")
        assert len(tts.calls) >= 2
        assert all(instruct == expected_instruct for _, instruct in tts.calls)
        assert all("[laughing]" not in text for text, _ in tts.calls)

        llm_texts = "".join(ev["delta"] for ev in events if ev["type"] == "llm_text")
        assert llm_texts == "No way! Wait, you actually built a rocket?"
        cues = [ev for ev in events if ev["type"] == "caption_cue"]
        assert cues and all("[laughing]" not in c["text"] for c in cues)

        vocal_evs = [ev for ev in events if ev["type"] == "vocal_cue"]
        assert len(vocal_evs) == 1
        assert vocal_evs[0]["mood"] == "laughing"
        assert vocal_evs[0]["steered"] is True
        assert vocal_evs[0]["instruct"] == expected_instruct

        complete_evs = [ev for ev in events if ev["type"] == "turn_complete"]
        assert complete_evs[0]["mood"] == "laughing"
        assert "[laughing]" not in complete_evs[0]["reply"]

        # Multi-turn history keeps [mood] prefix so prompt pattern stays steady
        assert mgr.history[-1]["content"].startswith("[laughing] No way!")

    asyncio.run(_run())

    rows = repo.list_recent_turns(session_id=sess_id)
    assert len(rows) == 1
    assert rows[0]["assistant_text"] == "No way! Wait, you actually built a rocket?"
    cues_row = json.loads(rows[0]["vocal_cues_json"])
    assert cues_row["mood"] == "laughing"
    assert cues_row["steered"] is True
    db.close()


def test_mood_tag_survives_mid_turn_abort_and_post_finish_tail_rewrite() -> None:
    async def _run_tail_rewrite() -> None:
        llm = _DeltaLLM(["[excited] First sentence here. Second sentence follows."])
        mgr, renderer, _events = await _make_mgr(
            llm,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        try:
            await mgr.start_text_turn("Tell me two things")
            await mgr.wait_active_turn()
            assert mgr.history[-1]["content"].startswith("[excited] First sentence here.")
            mgr._turn_cues = [(0.0, "First sentence here."), (1800.0, "Second sentence follows.")]
            mgr._rewrite_interrupted_tail(["First sentence here."])
            assert mgr.history[-1]["content"] == "[excited] First sentence here—"
        finally:
            await renderer.aclose()

    asyncio.run(_run_tail_rewrite())

    async def _run_mid_turn_abort() -> None:
        llm = _DeltaLLM(
            ["[whisper] Secret one. ", "Secret two that keeps going. ", "Secret three forever."],
            delay_s=0.12,
        )
        mgr, renderer, _events = await _make_mgr(
            llm,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        try:
            await mgr.start_text_turn("Tell me a secret")
            await asyncio.sleep(0.18)
            mgr._turn_audio_start_s = 1.0  # ensure _heard_clauses treats clause 0 as already heard
            if not mgr._turn_cues:
                mgr._turn_cues.append((0.0, "Secret one."))
            await mgr.abort_active_turn(reason="vad_barge_in")
            assert mgr.history[-1]["role"] == "assistant"
            assert mgr.history[-1]["content"].startswith("[whisper] Secret one—")
        finally:
            await renderer.aclose()

    asyncio.run(_run_mid_turn_abort())


def test_cloned_voice_or_unsupported_model_disables_mood_steering() -> None:
    async def _run() -> None:
        cloned = DEFAULT_PERSONAS["teacher"].model_copy(
            update={"voice_mode": "cloned_voice", "voice": "teacher_clone", "tts_instruct": ""}
        )
        llm = _DeltaLLM(["[warm] Hello class!"])
        tts = _SpyTTS()
        mgr, ren, ev = await _make_mgr(
            llm,
            tts=tts,
            persona=cloned,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (False, 512),
        )
        try:
            assert mgr.supports_dynamic_emotion() is False
            await mgr.start_text_turn("Hi")
            await mgr.wait_active_turn()
        finally:
            await ren.aclose()

        # Mood prompt rule must not be sent, instruct stays empty, stray [warm] stripped cleanly
        assert "Start every reply with one mood tag" not in llm.calls[0]["system_prompt"]
        assert tts.calls == [("Hello class!", "")]
        assert mgr.history[-1]["content"] == "Hello class!"
        cue = [e for e in ev if e["type"] == "vocal_cue"]
        assert cue and cue[0]["mood"] == "neutral" and cue[0]["steered"] is False

    asyncio.run(_run())


def test_cloned_voice_unlocks_mood_steering_on_dual_capable_model() -> None:
    """On CustomVoice v2.0.351+ (voice_cloning + tts_instruct), cloned voices get dynamic mood steering."""

    async def _run() -> None:
        cloned = DEFAULT_PERSONAS["teacher"].model_copy(
            update={
                "voice_mode": "cloned_voice",
                "voice": "teacher_clone_1",
                "tts_instruct": "Warm, patient classroom voice.",
            }
        )
        llm = _DeltaLLM(["[whisper] Keep this secret between us."])
        tts = _SpyTTS()
        mgr, ren, ev = await _make_mgr(
            llm,
            tts=tts,
            persona=cloned,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        try:
            assert mgr.supports_dynamic_emotion() is True
            await mgr.start_text_turn("Tell me a secret")
            await mgr.wait_active_turn()
        finally:
            await ren.aclose()

        expected = compose_tts_instruct("Warm, patient classroom voice.", "whisper")
        assert "Start every reply with one mood tag" in llm.calls[0]["system_prompt"]
        assert tts.calls == [("Keep this secret between us.", expected)]
        cue = [e for e in ev if e["type"] == "vocal_cue"]
        assert cue and cue[0]["mood"] == "whisper" and cue[0]["steered"] is True

    asyncio.run(_run())


def test_prosody_map_sanitization_and_model_parsing() -> None:
    # Every mood tag is mapped strictly onto the 8 supported L8..L20 axes
    assert set(MOOD_PROSODY_MAP.keys()) == set(MOOD_TAGS)
    for mood, vec in MOOD_PROSODY_MAP.items():
        for axis, w in vec.items():
            assert axis in DEFAULT_PROSODY_AXES, f"Unexpected axis {axis!r} for {mood!r}"
            assert -2.0 <= w <= 2.0

    # Strict sanitizer rejects booleans, NaN/inf, strings, unknown axes, and near-zero weights
    sanitized = sanitize_prosody_weights(
        {
            "warm": 3.5,
            "whisper": -2.7,
            "amused": True,  # bool MUST be excluded
            "tender": False,
            "sigh": float("nan"),
            "stern": float("inf"),
            "urgent": 0.0002,  # near-zero dropped
            "bogus_axis": 1.0,
            "energetic": "0.8",  # non-numeric ignored
        },
        allowed_axes=DEFAULT_PROSODY_AXES,
        weight_min=-2.0,
        weight_max=2.0,
        max_axes=16,
    )
    assert sanitized == {"warm": 2.0, "whisper": -2.0}

    # compose_tts_prosody blends mood preset with session slider overrides + respects bounds
    blended = compose_tts_prosody(
        "amused",
        overrides={"warm": 0.5, "whisper": 0.7, "unknown": 1.0, "stern": True},
        allowed_axes=DEFAULT_PROSODY_AXES,
        weight_min=-2.0,
        weight_max=2.0,
    )
    assert blended == {"amused": 0.5, "warm": 0.7, "whisper": 0.7}

    # HeylookModelInfo parses supports_tts_prosody, tts_prosody_axes, and tts_prosody_bounds
    info = HeylookModelInfo.from_api_dict(
        {
            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
            "capabilities": ["tts", "tts_streaming", "voice_cloning", "tts_instruct", "tts_prosody"],
            "engine": {
                "audio": {
                    "kind": "tts",
                    "supports_prosody": True,
                    "prosody_axes": list(DEFAULT_PROSODY_AXES),
                    "limits": {
                        "prosody_weight_min": -1.5,
                        "prosody_weight_max": 1.5,
                        "max_prosody_axes": 4,
                    },
                }
            },
        }
    )
    assert info.supports_tts_prosody is True
    assert info.tts_prosody_axes == list(DEFAULT_PROSODY_AXES)
    assert info.tts_prosody_bounds == (-1.5, 1.5, 4)


@pytest.mark.asyncio
async def test_http_tts_client_sends_prosody_only_on_heylook_audio() -> None:
    import httpx

    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=b"\x00\x00" * 400, headers={"x-audio-sample-rate": "24000"})

    hl_tts = HTTPTTSClient(
        TTSConfig(backend="heylook_audio", base_url="http://hl.test", model="CustomVoice", voice="ryan")
    )
    await hl_tts._client.aclose()
    hl_tts._client = httpx.AsyncClient(base_url="http://hl.test", transport=httpx.MockTransport(handler))
    try:
        async for _ in hl_tts.synthesize_stream(
            "Hi there.", prosody={"warm": 0.8, "whisper": True, "zero": 0.0}  # type: ignore[dict-item]
        ):
            pass
        async for _ in hl_tts.synthesize_stream("Plain.", prosody={"warm": 0.0}):
            pass
    finally:
        await hl_tts.aclose()

    assert seen_bodies[0]["prosody"] == {"warm": 0.8}
    assert "prosody" not in seen_bodies[1]

    # openai_compat never attaches heylook-only `prosody`
    oai_tts = HTTPTTSClient(
        TTSConfig(backend="openai_compat", base_url="http://oai.test", model="CustomVoice", voice="ryan")
    )
    await oai_tts._client.aclose()
    oai_tts._client = httpx.AsyncClient(base_url="http://oai.test", transport=httpx.MockTransport(handler))
    try:
        async for _ in oai_tts.synthesize_stream("Hi there.", prosody={"warm": 0.8}):
            pass
    finally:
        await oai_tts.aclose()
    assert "prosody" not in seen_bodies[2]


@pytest.mark.asyncio
async def test_turn_manager_zero_prefix_miss_prosody_steering_keeps_instruct_constant() -> None:
    """When tts_prosody is supported, consecutive mood switches keep `instruct` constant and steer via `prosody`."""

    class _ProsodySpyTTS(MockTTSClient):
        def __init__(self) -> None:
            super().__init__(sample_rate=24000, chunk_ms=160)
            self.recorded: list[tuple[str, str | None, dict[str, float] | None]] = []

        async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
            self.recorded.append((text, kwargs.get("instruct"), kwargs.get("prosody")))
            async for ch in super().synthesize_stream(text, **kwargs):
                yield ch

    class _SeqLLM(_DeltaLLM):
        def __init__(self, turns: list[list[str]]) -> None:
            super().__init__([])
            self._turns = list(turns)

        async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
            self.deltas = self._turns.pop(0)
            async for ev in super().stream_turn(**kwargs):
                yield ev

    llm = _SeqLLM(
        [
            ["[neutral] Regular check-in."],
            ["[warm] Welcome back!"],
            ["[whisper] Keep this secret!"],
        ]
    )
    tts = _ProsodySpyTTS()
    events: list[dict[str, Any]] = []
    persona = DEFAULT_PERSONAS["dirk"].model_copy(
        update={"tts_instruct": "Warm, cheerful studio voice."}
    )
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=25))
    mgr = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=tts,
        renderer=renderer,
        emit=lambda ev: asyncio.sleep(0, result=events.append(ev)),
        persona=persona,
        dynamic_emotion_instruct=True,
        tts_instruct_policy=lambda _m: (True, 512),
        tts_prosody_policy=lambda _m: (True, list(DEFAULT_PROSODY_AXES), -2.0, 2.0, 16),
    )
    await renderer.connect(mgr.on_renderer_frame)
    try:
        await mgr.start_text_turn("Check in")
        await mgr.wait_active_turn()
        await mgr.start_text_turn("Hi!")
        await mgr.wait_active_turn()
        mgr.tts_prosody = {"tender": 0.4}
        await mgr.start_text_turn("Tell me a secret")
        await mgr.wait_active_turn()
    finally:
        await renderer.aclose()

    # Neutral turn keeps standing `instruct` with empty prosody; prosody-steered turns omit `instruct`
    # so L0..L7/L21..L27 standing instruct never overpowers opposing L8..L20 vectors (e.g. whisper).
    assert tts.recorded[0][1] == "Warm, cheerful studio voice."
    assert tts.recorded[0][2] is None
    assert tts.recorded[1][1] == ""
    assert tts.recorded[1][2] == {"warm": 0.55}
    assert tts.recorded[2][1] == ""
    assert tts.recorded[2][2] == {"whisper": 0.7, "tender": 0.4}
    cues = [e for e in events if e["type"] == "vocal_cue"]
    assert cues[0]["mood"] == "neutral" and cues[0]["steered"] is False
    assert cues[1]["steering_mode"] == "prosody" and cues[1]["prosody"] == {"warm": 0.55}
    assert cues[2]["steering_mode"] == "prosody" and cues[2]["prosody"] == {"whisper": 0.7, "tender": 0.4}


def test_prosody_axis_normalization_is_case_insensitive() -> None:
    from talking_head.clients.tts import sanitize_prosody_weights
    from talking_head.prompts import compose_tts_prosody

    assert sanitize_prosody_weights({"Warm": 0.6, "WHISPER": -0.4}, allowed_axes=["warm", "whisper"]) == {
        "warm": 0.6,
        "whisper": -0.4,
    }
    assert compose_tts_prosody("warm", overrides={"Warm": 0.3, "Tender": 0.25}, allowed_axes=["warm", "tender"]) == {
        "warm": 0.85,
        "tender": 0.25,
    }


@pytest.mark.asyncio
async def test_tts_voice_cache_header_propagates_to_turn_metrics() -> None:
    import httpx
    from talking_head.clients.tts import HTTPTTSClient, TTSAudioChunk
    from talking_head.config import TTSConfig

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/speech"
        return httpx.Response(
            200,
            content=b"\x01\x00" * 2400,
            headers={
                "x-audio-sample-rate": "24000",
                "x-audio-voice-cache": "prefix_hit",
            },
        )

    client = HTTPTTSClient(
        TTSConfig(backend="heylook_audio", base_url="http://heylook.test", model="custom-tts", voice="ryan"),
        http_client=httpx.AsyncClient(base_url="http://heylook.test", transport=httpx.MockTransport(handler)),
    )
    chunks = [ch async for ch in client.synthesize_stream("Hello there!", voice="ryan", model="custom-tts")]
    assert chunks and all(ch.voice_cache == "prefix_hit" for ch in chunks)
    await client._client.aclose()

    # TurnManager propagates voice_cache onto TurnMetrics.tts_voice_cache
    class _CacheTagTTS(MockTTSClient):
        async def synthesize_stream(self, text: str, **kwargs: Any) -> AsyncIterator[TTSAudioChunk]:
            yield TTSAudioChunk(pcm16=b"\x00\x01" * 1200, sample_rate=24000, text=text, voice_cache="prefix_hit")

    mgr, renderer, events = await _make_mgr(
        _DeltaLLM(["Hello there!"]),
        tts=_CacheTagTTS(),
    )
    try:
        await mgr.start_text_turn("Hi")
        m = await mgr.wait_active_turn()
        assert m is not None
        assert m.tts_voice_cache == "prefix_hit"
        done = [e for e in events if e["type"] == "turn_complete"]
        assert done and done[0]["metrics"]["tts_voice_cache"] == "prefix_hit"
    finally:
        await renderer.aclose()


@pytest.mark.asyncio
async def test_standing_prosody_preserves_instruct_on_neutral_turns_and_suppresses_on_opposing() -> None:
    from talking_head.protocol import Persona

    persona = Persona(
        id="tester",
        name="Tester",
        tagline="Test",
        badge="TEST · LIVE",
        system_prompt="You are Tester.",
        voice="ryan",
        tts_instruct="Bright warm storyteller",
    )
    mgr, renderer, _ = await _make_mgr(
        _DeltaLLM(["Hello."]),
        persona=persona,
        tts_instruct_policy=lambda _m: (True, 512),
    )
    mgr._tts_prosody_policy = lambda _m: (True, list(DEFAULT_PROSODY_AXES), -2.0, 2.0, 16)
    try:
        # Option A: standing prosody suppresses instruct even for warm weights to prevent
        # heylook's 44% stacked L2 damping; clearing standing prosody restores instruct on neutral turns.
        mgr.tts_prosody = {"warm": 0.4}
        assert mgr.effective_tts_instruct(mood="neutral") == ""
        assert mgr.effective_tts_instruct(mood="excited") == ""
        mgr.tts_prosody = {"whisper": 0.6}
        assert mgr.effective_tts_instruct(mood="neutral") == ""
        mgr.tts_prosody = {}
        assert mgr.effective_tts_instruct(mood="neutral") == "Bright warm storyteller"
    finally:
        await renderer.aclose()


def test_audition_forwards_and_gates_tts_prosody(tmp_path: Path) -> None:
    from talking_head.clients.heylook import HeylookModelInfo

    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(
        cfg,
        in_process_renderer=True,
        data_dir=tmp_path / "audition_prosody_data",
    )
    tts_client = app.state.services.clients["tts"]
    with TestClient(app) as client:
        # 1. Mock TTS backend gates prosody off so unsupported backends never receive it.
        r_gated = client.post(
            "/api/characters/dirk/audition",
            json={
                "text": "Hello there!",
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
                "tts_instruct": "Warm and relaxed",
                "tts_prosody": {"warm": 0.6, "whisper": 0.7},
            },
        )
        assert r_gated.status_code == 200
        assert r_gated.headers["content-type"].startswith("audio/wav")
        assert tts_client.last_call["prosody"] is None
        assert tts_client.last_call["instruct"] == "Warm and relaxed"

        # 2. When a heylook_audio model advertises prosody axes, audition forwards sanitized
        #    prosody and suppresses opposing instruct when whisper >= 0.5.
        cfg.tts.backend = "heylook_audio"
        cfg.tts.model = "qwen3-tts-prosody"
        llm = app.state.services.llm
        llm.supports_model_catalog = True  # type: ignore[misc]
        llm._model_meta["qwen3-tts-prosody"] = HeylookModelInfo.from_api_dict(
            {
                "id": "qwen3-tts-prosody",
                "capabilities": ["audio", "tts", "tts_instruct", "tts_prosody"],
                "engine": {
                    "audio": {
                        "preset_speakers": ["ryan"],
                        "supports_prosody": True,
                        "prosody_axes": ["warm", "whisper"],
                        "limits": {
                            "prosody_weight_min": -2.0,
                            "prosody_weight_max": 2.0,
                            "max_prosody_axes": 8,
                        },
                    }
                },
            }
        )

        r_opposing = client.post(
            "/api/characters/dirk/audition",
            json={
                "text": "Keep it down!",
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
                "tts_instruct": "Warm and relaxed",
                "tts_prosody": {"warm": 0.6, "whisper": 0.7, "unknown_axis": 1.0},
            },
        )
        assert r_opposing.status_code == 200
        assert tts_client.last_call["prosody"] == {"warm": 0.6, "whisper": 0.7}
        assert tts_client.last_call["instruct"] == ""

        # 3. Option A: any active prosody suppresses instruct (prevents 44% stacked L2 damping).
        r_warm = client.post(
            "/api/characters/dirk/audition",
            json={
                "text": "Hello again!",
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
                "tts_instruct": "Warm and relaxed",
                "tts_prosody": {"warm": 0.6},
            },
        )
        assert r_warm.status_code == 200
        assert tts_client.last_call["prosody"] == {"warm": 0.6}
        assert tts_client.last_call["instruct"] == ""

        # 4. Explicit empty dict `{}` overrides a saved persona.tts_prosody on unsaved audition.
        cur = client.get("/api/characters/dirk").json()
        p_save = client.patch(
            "/api/characters/dirk",
            json={"row_version": cur["row_version"], "tts_prosody": {"warm": 0.6}},
        )
        assert p_save.status_code == 200
        r_cleared = client.post(
            "/api/characters/dirk/audition",
            json={
                "text": "Preview reset prosody.",
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
                "tts_prosody": {},
            },
        )
        assert r_cleared.status_code == 200
        assert not tts_client.last_call["prosody"]



