"""talking-head-bench end to end against a mock orchestrator on a real port."""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uvicorn

from talking_head import bench
from talking_head.config import AppConfig, OrchestratorConfig
from talking_head.orchestrator.app import create_orchestrator_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_wav(path: Path, *, rate: int, lead_s: float, tone_s: float, tail_s: float) -> None:
    t = np.arange(int(rate * tone_s)) / rate
    tone = (np.sin(2 * np.pi * 220 * t) * 9000).astype("<i2")
    pcm = np.concatenate(
        [np.zeros(int(rate * lead_s), "<i2"), tone, np.zeros(int(rate * tail_s), "<i2")]
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


def test_load_utterance_trims_and_resamples(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    _write_wav(path, rate=24000, lead_s=0.3, tone_s=0.8, tail_s=0.5)
    utt = bench.load_utterance(path)
    # Trimmed to the tone, give or take one 20 ms window at each edge.
    assert utt.speech_ms == pytest.approx(800.0, abs=40.0)
    assert len(utt.pcm16) % 2 == 0


@pytest.fixture
def mock_server(tmp_path: Path) -> Any:
    cfg = AppConfig(orchestrator=OrchestratorConfig(default_persona="dirk")).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline:
            raise AssertionError("mock server did not start")
        time.sleep(0.05)
    yield cfg, f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.mark.realtime_mocks
def test_bench_replays_utterances_times_barge_in_and_writes_results(
    tmp_path: Path, mock_server: Any, monkeypatch: Any
) -> None:
    cfg, url = mock_server

    async def _no_versions(_cfg: AppConfig) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(bench, "_versions", _no_versions)
    utt_dir = tmp_path / "utts"
    utt_dir.mkdir()
    _write_wav(utt_dir / "00.wav", rate=16000, lead_s=0.1, tone_s=0.8, tail_s=0.3)
    _write_wav(utt_dir / "01.wav", rate=24000, lead_s=0.1, tone_s=0.6, tail_s=0.3)
    args = argparse.Namespace(
        config=None,
        url=url,
        utterances=str(utt_dir),
        character=None,
        profile_name="bench",
        repeat=1,
        barge_in=True,
        barge_delay=0.3,
        echo_db=None,
        gap=0.3,
        timeout=30.0,
        label="test",
        out_dir=str(tmp_path / "results"),
    )
    path = asyncio.run(bench.run_bench(args, cfg))
    out = json.loads(path.read_text())

    assert "url" not in out
    backends = (out.get("server_status") or {}).get("backends") or {}
    for bcfg in backends.values():
        if isinstance(bcfg, dict):
            assert not any(k == "url" or k.endswith("_url") for k in bcfg)

    assert path.name.endswith("-bench-test.json")
    turns = [t for t in out["trials"] if t["kind"] == "turn"]
    assert [t["status"] for t in turns] == ["completed", "completed"]
    for t in turns:
        # The caller's wait runs from the end of their speech: the end-of-turn silence first.
        assert t["speech_end_to_utterance_ready_ms"] >= 0
        assert t["speech_end_to_first_frame_ms"] >= t["speech_end_to_turn_start_ms"]
        assert t["vad_endpoint_ms"] is not None
        assert t["delivery_first_frame_ms"] is not None
    # Mock replies run for seconds, so each one is interrupted and stops.
    barges = [t for t in out["trials"] if t["kind"] == "barge_in"]
    assert [t["status"] for t in barges] == ["aborted", "aborted"]
    assert all(t["barge_in_to_abort_ms"] > 0 for t in barges)
    summary = out["summary"]["all_turns"]
    assert summary["speech_end_to_first_frame_ms"]["n"] == 2
    assert out["utterance_set"]["set_sha256"]
    assert out["session_config"]["persona_id"] == "dirk"
    # The commit is the one the server reported for its own code.
    from talking_head.version import code_version

    assert out["commit"] == (code_version()["commit"] or "unknown")
    assert "system_prompt" not in json.dumps(out["session_config"]).replace(
        "system_prompt_sha256", ""
    )


def test_memories_are_quieted_before_each_repeat(mock_server: Any) -> None:
    _cfg, url = mock_server

    async def _run() -> tuple[int, list[Any]]:
        import httpx

        async with httpx.AsyncClient(base_url=url, timeout=30.0) as http:
            profile_id = await bench._bench_profile(http, "bench")
            resp = await http.post(
                "/api/characters/dirk/memories",
                json={"fact_text": "The caller likes kites.", "profile_id": profile_id},
            )
            resp.raise_for_status()
            count = await bench._quiet_memories(http, "dirk", profile_id)
            left = (
                await http.get("/api/characters/dirk/memories", params={"profile_id": profile_id})
            ).json()["memories"]
            return count, left

    count, left = asyncio.run(_run())
    assert count == 1
    assert left == [], "an active memory would change the next repeat's prompt"


def test_barge_in_waits_for_the_abort_not_for_turn_complete() -> None:
    """On a fast rig turn_complete arrives before the interruption; the abort comes later."""

    class _Mic:
        def play(self, _pcm: bytes) -> tuple[Any, Any]:
            loop = asyncio.get_running_loop()
            started, ended = loop.create_future(), loop.create_future()
            now = time.perf_counter()
            started.set_result(now)
            ended.set_result(now)
            return started, ended

    async def _run() -> dict[str, Any]:
        rx = bench.Receiver(ws=None)
        utt = bench.Utterance("u", b"\x00\x00" * 160, "x")

        async def _server() -> None:
            await asyncio.sleep(0.05)
            trace = bench.TurnTrace("t1", time.perf_counter())
            rx.turns["t1"], rx.order = trace, ["t1"]
            rx.new_turn.set()
            trace.first_frame = time.perf_counter()
            trace.audio_ms = 5000.0  # a long reply, still playing when interrupted
            trace.first_frame_seen.set()
            trace.complete = time.perf_counter()
            trace.done.set()  # generation finished at once
            await asyncio.sleep(1.2)  # the abort lands well after the interruption starts
            trace.aborted = time.perf_counter()
            trace.aborted_seen.set()

        server = asyncio.create_task(_server())
        row = await bench.run_barge_in(
            _Mic(), rx, utt, utt, delay_s=0.1, timeout_s=0.5, gap_s=0.0  # type: ignore[arg-type]
        )
        await server
        return row

    row = asyncio.run(_run())
    assert row["status"] == "aborted"
    assert row["barge_in_to_abort_ms"] == pytest.approx(1100.0, abs=150.0)


def test_mic_echo_feeds_the_avatar_back_at_the_given_level() -> None:
    import base64

    import numpy as np

    t = np.arange(480) / 24000.0  # one 20 ms frame of avatar audio at 24 kHz
    tone = (np.sin(2 * np.pi * 220 * t) * 0.5 * 32767).astype("<i2").tobytes()
    silence = bytes(bench.FRAME_SAMPLES * 2)

    quiet = bench.Mic(None, echo_gain=10 ** (-20 / 20.0))
    quiet.hear_avatar(base64.b64encode(tone).decode(), 24000)
    mixed = np.frombuffer(quiet._mix_echo(silence), dtype="<i2").astype(np.float32) / 32768
    out_rms = float(np.sqrt(np.mean(mixed**2)))
    assert abs(20 * np.log10(out_rms / (0.5 / np.sqrt(2)))) - 20 < 1.5, "about 20 dB down"
    assert quiet._mix_echo(silence) == silence, "the leak is used once"

    aborted = bench.Mic(None, echo_gain=0.1)
    aborted.hear_avatar(base64.b64encode(tone).decode(), 24000)
    aborted.stop_hearing_avatar()
    assert aborted._mix_echo(silence) == silence, "an aborted reply stops leaking"

    off = bench.Mic(None)
    off.hear_avatar(base64.b64encode(tone).decode(), 24000)
    assert off._mix_echo(silence) == silence


def test_a_turn_that_heard_nothing_is_not_taken_as_the_answer() -> None:
    """An empty transcript (the avatar's own tail, say) must not end the bench's wait."""

    class _Mic:
        def play(self, _pcm: bytes) -> tuple[Any, Any]:
            loop = asyncio.get_running_loop()
            started, ended = loop.create_future(), loop.create_future()
            started.set_result(time.perf_counter())
            ended.set_result(time.perf_counter())
            return started, ended

    class _Ws:
        def __init__(self) -> None:
            self.q: asyncio.Queue[str] = asyncio.Queue()

        def __aiter__(self) -> "_Ws":
            return self

        async def __anext__(self) -> str:
            return await self.q.get()

    async def _run() -> dict[str, Any]:
        ws = _Ws()
        rx = bench.Receiver(ws)
        reader = asyncio.create_task(rx.run())
        utt = bench.Utterance("u", b"\x00\x00" * 160, "x")
        for msg in (
            {"type": "turn_start", "turn_id": "empty"},
            {"type": "turn_complete", "turn_id": "empty", "metrics": {}, "heard_nothing": True},
            {"type": "turn_start", "turn_id": "real"},
            {"type": "turn_complete", "turn_id": "real", "metrics": {"llm_ttft_ms": 200.0}},
        ):
            ws.q.put_nowait(json.dumps(msg))
        row = await bench.run_trial(_Mic(), rx, utt, timeout_s=2.0, gap_s=0.0)  # type: ignore[arg-type]
        reader.cancel()
        return row

    row = asyncio.run(_run())
    assert row["turn_id"] == "real"
    assert row["status"] == "completed"
    assert row["heard_nothing"] == 1
    assert row["extra_turns"] == 0


def test_code_version_names_the_server_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Results name the code the server ran, not the bench's checkout."""
    from talking_head import version

    version.code_version.cache_clear()
    monkeypatch.setenv(version.CODE_VERSION_ENV, "abc1234")
    assert version.code_version() == {"commit": "abc1234", "dirty": None, "source": "env"}
    version.code_version.cache_clear()
    monkeypatch.delenv(version.CODE_VERSION_ENV)
    got = version.code_version()
    assert got["source"] in ("git", "unknown")
    version.code_version.cache_clear()


def test_sanitize_backends_strips_all_endpoint_urls() -> None:
    raw = {
        "llm": {"backend": "heylook_messages", "base_url": "https://private.example", "model": "q4"},
        "stt": {"backend": "heylook_audio", "base_url": "https://private.example", "model": "stt1"},
        "tts": {"backend": "heylook_audio", "base_url": "https://private.example", "voice": "ryan"},
        "renderer": {"mode": "remote_ws", "backend": "flashhead_lite", "ws_url": "ws://127.0.0.1:8766/ws/render"},
        "vad": {"backend": "silero_smart_turn", "silence_ms": 650},
    }
    cleaned = bench._sanitize_backends(raw)
    assert cleaned == {
        "llm": {"backend": "heylook_messages", "model": "q4"},
        "stt": {"backend": "heylook_audio", "model": "stt1"},
        "tts": {"backend": "heylook_audio", "voice": "ryan"},
        "renderer": {"mode": "remote_ws", "backend": "flashhead_lite"},
        "vad": {"backend": "silero_smart_turn", "silence_ms": 650},
    }
