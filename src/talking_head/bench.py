"""talking-head-bench: replay recorded utterances into a live call and write a dated results file.

It connects to a running orchestrator like a browser on the WS-PTS path: a mic stream of 20 ms
frames, silence between utterances, and replies received as frames. For each utterance it
times what a caller waits for, from the end of their speech, and keeps the server's own metrics
for the same turn. With `--barge-in` it also interrupts replies and times how fast they stop.

Results go to `bench/results/<date>-<commit>-bench-<label>.json`; those files are the only
place measured numbers live (docs/FOUNDATION_PLAN.md, section M).

The run uses its own caller profile (`--profile-name`) and deactivates that profile's memories
for the character first, so earlier runs' memories don't change the prompt between runs.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import subprocess
import time
import wave
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
import numpy as np
import websockets

from talking_head.audio_utils import resample_pcm16_mono
from talking_head.config import AppConfig, load_config
from talking_head.telemetry import latency_summary

SAMPLE_RATE = 16000
# The mic frame size a browser sends over WebRTC; the WS path accepts any size.
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
# Below this level (int16 RMS, about -40 dBFS) a 20 ms window counts as silence when trimming.
# Reasoned: far under speech, above the dither of a clean recording.
QUIET_RMS = 330.0

# Timings the bench takes itself, all in ms on its own clock.
CLIENT_FIELDS: tuple[str, ...] = (
    "speech_end_to_utterance_ready_ms",
    "speech_end_to_turn_start_ms",
    "speech_end_to_first_frame_ms",
    "speech_end_to_turn_complete_ms",
    "barge_in_to_abort_ms",
    "barge_in_to_last_old_frame_ms",
)
# Server metrics kept per trial, from the turn's `turn_complete`.
SERVER_FIELDS: tuple[str, ...] = (
    "vad_endpoint_ms",
    "stt_ms",
    "llm_ttft_ms",
    "llm_total_ms",
    "tts_first_audio_ms",
    "renderer_first_frame_ms",
    "delivery_first_frame_ms",
    "e2e_turn_ms",
    "llm_cache_outcome",
    "llm_prompt_tokens",
    "llm_output_tokens",
)


@dataclass
class Utterance:
    name: str
    pcm16: bytes
    sha256: str

    @property
    def speech_ms(self) -> float:
        return len(self.pcm16) / 2 / SAMPLE_RATE * 1000.0


def load_utterance(path: Path) -> Utterance:
    """A WAV as 16 kHz mono PCM16, trimmed of leading and trailing silence."""
    raw = path.read_bytes()
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"{path.name}: only 16-bit PCM WAV is supported")
        channels, rate = wf.getnchannels(), wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype("<i2")
    data = pcm.tobytes()
    if rate != SAMPLE_RATE:
        data = resample_pcm16_mono(data, rate, SAMPLE_RATE).astype("<i2").tobytes()
    return Utterance(path.stem, trim_silence(data), hashlib.sha256(raw).hexdigest())


def trim_silence(pcm16: bytes) -> bytes:
    samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32)
    n = len(samples) // FRAME_SAMPLES
    if n == 0:
        return pcm16
    windows = samples[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES)
    loud = np.flatnonzero(np.sqrt((windows**2).mean(axis=1)) >= QUIET_RMS)
    if len(loud) == 0:
        return b""
    start, end = int(loud[0]) * FRAME_SAMPLES, (int(loud[-1]) + 1) * FRAME_SAMPLES
    return samples[start:end].astype("<i2").tobytes()


class Mic:
    """A live mic: 20 ms frames in real time, silence unless an utterance is playing.

    With an echo gain, it also hears the avatar: each reply frame's audio is added back at that
    gain, standing in for what open speakers leak into a real mic after echo cancellation."""

    def __init__(self, ws: Any, *, echo_gain: float | None = None) -> None:
        self._ws = ws
        self._echo_gain = echo_gain
        self._echo = np.zeros(0, dtype=np.float32)
        self._pending: list[bytes] = []
        self._current: bytes = b""
        self._offset = 0
        self._started: asyncio.Future[float] | None = None
        self._ended: asyncio.Future[float] | None = None

    def play(self, pcm16: bytes) -> tuple[asyncio.Future[float], asyncio.Future[float]]:
        """Queue speech; resolves to (first sample sent, last sample sent) perf_counter times."""
        loop = asyncio.get_running_loop()
        self._started, self._ended = loop.create_future(), loop.create_future()
        self._pending.append(pcm16)
        return self._started, self._ended

    def hear_avatar(self, pcm16_b64: str, sample_rate: int) -> None:
        if self._echo_gain is None or not pcm16_b64:
            return
        pcm = base64.b64decode(pcm16_b64)
        if sample_rate != SAMPLE_RATE:
            pcm = resample_pcm16_mono(pcm, sample_rate, SAMPLE_RATE).astype("<i2").tobytes()
        leak = np.frombuffer(pcm, dtype="<i2").astype(np.float32) * self._echo_gain
        self._echo = np.concatenate([self._echo, leak])

    def stop_hearing_avatar(self) -> None:
        """The reply was aborted: like the browser dropping its queued audio, the leak stops."""
        self._echo = np.zeros(0, dtype=np.float32)

    def _mix_echo(self, chunk: bytes) -> bytes:
        if self._echo_gain is None or len(self._echo) == 0:
            return chunk
        n = min(FRAME_SAMPLES, len(self._echo))
        mixed = np.frombuffer(chunk, dtype="<i2").astype(np.float32)
        mixed[:n] += self._echo[:n]
        self._echo = self._echo[n:]
        return np.clip(mixed, -32768, 32767).astype("<i2").tobytes()

    async def run(self) -> None:
        frame_bytes = FRAME_SAMPLES * 2
        silence = bytes(frame_bytes)
        t0 = time.perf_counter()
        i = 0
        while True:
            delay = t0 + i * FRAME_MS / 1000.0 - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            i += 1
            if not self._current and self._pending:
                self._current, self._offset = self._pending.pop(0), 0
                if self._started is not None and not self._started.done():
                    self._started.set_result(time.perf_counter())
            if self._current:
                chunk = self._current[self._offset : self._offset + frame_bytes]
                self._offset += frame_bytes
                if self._offset >= len(self._current):
                    self._current = b""
                    if self._ended is not None and not self._ended.done():
                        self._ended.set_result(time.perf_counter())
                chunk = chunk.ljust(frame_bytes, b"\x00")
            else:
                chunk = silence
            chunk = self._mix_echo(chunk)
            await self._ws.send(
                json.dumps({"type": "audio_pcm", "pcm16_b64": _b64(chunk), "sample_rate": SAMPLE_RATE})
            )


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


@dataclass
class TurnTrace:
    """What the bench saw of one server turn, on its own clock."""

    turn_id: str
    turn_start: float
    first_frame: float | None = None
    last_frame: float | None = None
    audio_ms: float = 0.0
    complete: float | None = None
    aborted: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    first_frame_seen: asyncio.Event = field(default_factory=asyncio.Event)
    # Set by turn_aborted, which can arrive after turn_complete: a reply the server finished
    # generating is still aborted while it plays.
    aborted_seen: asyncio.Event = field(default_factory=asyncio.Event)
    # Speech-to-text found no words (often the avatar's own tail with --echo-db): not an answer.
    heard_nothing: bool = False


class Receiver:
    """Reads the session's messages and keeps per-turn traces."""

    def __init__(self, ws: Any, mic: Mic | None = None) -> None:
        self._ws = ws
        self._mic = mic
        self.turns: dict[str, TurnTrace] = {}
        self.order: list[str] = []
        self.utterance_ready_at: list[float] = []
        self.new_turn = asyncio.Event()
        self.errors: list[str] = []
        # Turns that heard nothing, dropped from `order` so they never stand in for an answer.
        self.heard_nothing: list[str] = []

    async def run(self) -> None:
        async for raw in self._ws:
            now = time.perf_counter()
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "vad_utterance_ready":
                self.utterance_ready_at.append(now)
            elif kind == "turn_start":
                tid = str(msg["turn_id"])
                self.turns[tid] = TurnTrace(tid, now)
                self.order.append(tid)
                self.new_turn.set()
            elif kind == "frame" and not msg.get("is_idle"):
                if self._mic is not None:
                    self._mic.hear_avatar(
                        str(msg.get("pcm16_b64") or ""), int(msg.get("sample_rate") or 24000)
                    )
                trace = self.turns.get(str(msg.get("turn_id")))
                if trace is None:
                    continue
                if trace.first_frame is None and not msg.get("is_settle"):
                    trace.first_frame = now
                    trace.first_frame_seen.set()
                trace.last_frame = now
                if not msg.get("is_settle"):
                    trace.audio_ms += float(msg.get("duration_ms") or 0.0)
            elif kind in ("turn_complete", "turn_aborted", "turn_error", "error"):
                trace = self.turns.get(str(msg.get("turn_id")))
                if kind == "error" and trace is None:
                    self.errors.append(str(msg.get("message")))
                    continue
                if trace is None:
                    continue
                if kind == "turn_complete" and msg.get("heard_nothing"):
                    trace.heard_nothing = True
                    if trace.turn_id in self.order:
                        self.order.remove(trace.turn_id)
                    self.heard_nothing.append(trace.turn_id)
                    trace.first_frame_seen.set()  # wake anyone waiting for its reply
                elif kind == "turn_complete":
                    trace.complete = now
                    trace.metrics = dict(msg.get("metrics") or {})
                elif kind == "turn_aborted":
                    if self._mic is not None:
                        self._mic.stop_hearing_avatar()
                    if trace.aborted is None:
                        trace.aborted = now
                    trace.aborted_seen.set()
                else:
                    trace.error = str(msg.get("message"))
                    self.errors.append(trace.error)
                trace.done.set()

    async def next_turn(self, after: int, timeout: float) -> TurnTrace:
        deadline = time.perf_counter() + timeout
        while len(self.order) <= after:
            self.new_turn.clear()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("no turn started")
            await asyncio.wait_for(self.new_turn.wait(), remaining)
        return self.turns[self.order[after]]


async def _answering_turn(
    rx: Receiver, before: int, timeout_s: float, *, until: str
) -> TurnTrace:
    """The turn answering the bench's utterance, skipping turns that heard nothing.

    `until` names the event to wait for on it: "done" or "first_frame_seen".
    """
    deadline = time.perf_counter() + timeout_s
    while True:
        trace = await rx.next_turn(before, max(0.0, deadline - time.perf_counter()))
        await asyncio.wait_for(
            getattr(trace, until).wait(), max(0.0, deadline - time.perf_counter())
        )
        if not trace.heard_nothing:
            return trace


def _ms(a: float | None, b: float | None) -> float | None:
    return round((b - a) * 1000.0, 1) if a is not None and b is not None else None


# How long past a reply's end a barge-in may still be reported as its abort. Reasoned: covers
# the end-of-speech detector's confirmation time, well under a second of extra wait.
BARGE_IN_MARGIN_S = 2.0


def _reply_end(trace: TurnTrace) -> float:
    """When the reply's audio would finish playing, on the bench clock (frames arrive about as
    fast as they are rendered; playback runs at real time from the first one)."""
    if trace.first_frame is None:
        return trace.turn_start
    return trace.first_frame + trace.audio_ms / 1000.0


async def _settle(trace: TurnTrace, gap_s: float) -> None:
    """Wait until the reply would have finished playing, plus a gap, so the next utterance is
    not taken as a barge-in."""
    if trace.first_frame is not None:
        await asyncio.sleep(max(0.0, _reply_end(trace) - time.perf_counter()))
    await asyncio.sleep(gap_s)


async def run_trial(
    mic: Mic, rx: Receiver, utt: Utterance, *, timeout_s: float, gap_s: float
) -> dict[str, Any]:
    before = len(rx.order)
    ready_before = len(rx.utterance_ready_at)
    _, ended = mic.play(utt.pcm16)
    speech_end = await ended
    row: dict[str, Any] = {"kind": "turn", "utterance": utt.name, "speech_ms": round(utt.speech_ms, 1)}
    empties_before = len(rx.heard_nothing)
    try:
        trace = await _answering_turn(rx, before, timeout_s, until="done")
    except TimeoutError:
        row["status"] = "timeout"
        return row
    ready = rx.utterance_ready_at[ready_before] if len(rx.utterance_ready_at) > ready_before else None
    row.update(
        turn_id=trace.turn_id,
        status="completed" if trace.complete else ("error" if trace.error else "aborted"),
        speech_end_to_utterance_ready_ms=_ms(speech_end, ready),
        speech_end_to_turn_start_ms=_ms(speech_end, trace.turn_start),
        speech_end_to_first_frame_ms=_ms(speech_end, trace.first_frame),
        speech_end_to_turn_complete_ms=_ms(speech_end, trace.complete),
        reply_audio_ms=round(trace.audio_ms, 1),
        **{k: trace.metrics.get(k) for k in SERVER_FIELDS},
    )
    await _settle(trace, gap_s)
    # Nobody interrupted this reply: an abort, or a turn the bench didn't start, means the
    # avatar's own voice (with --echo-db) was taken for the caller's.
    row["self_interrupted"] = trace.aborted is not None
    row["extra_turns"] = max(0, len(rx.order) - before - 1)
    row["heard_nothing"] = len(rx.heard_nothing) - empties_before
    return row


async def run_barge_in(
    mic: Mic,
    rx: Receiver,
    utt: Utterance,
    interrupt: Utterance,
    *,
    delay_s: float,
    timeout_s: float,
    gap_s: float,
) -> dict[str, Any]:
    """Speak, then interrupt the reply `delay_s` after its first frame arrives."""
    before = len(rx.order)
    mic.play(utt.pcm16)
    row: dict[str, Any] = {"kind": "barge_in", "utterance": utt.name, "interrupt": interrupt.name}
    try:
        trace = await _answering_turn(rx, before, timeout_s, until="first_frame_seen")
    except TimeoutError:
        row["status"] = "timeout"
        return row
    await asyncio.sleep(delay_s)
    if trace.done.is_set() and time.perf_counter() >= _reply_end(trace):
        row["status"] = "reply_ended_first"
        await _settle(trace, gap_s)
        return row
    started, _ = mic.play(interrupt.pcm16)
    barge_at = await started
    # Wait for the abort itself, not for the turn to be done: on a fast rig the reply finishes
    # generating (turn_complete) long before it finishes playing. Past the reply's end plus a
    # margin, it was not interrupted.
    while not trace.aborted_seen.is_set():
        if trace.done.is_set():
            limit = _reply_end(trace) + BARGE_IN_MARGIN_S
        else:
            limit = barge_at + timeout_s
        remaining = limit - time.perf_counter()
        if remaining <= 0:
            break
        try:
            await asyncio.wait_for(trace.aborted_seen.wait(), min(remaining, 0.25))
        except TimeoutError:
            continue
    # Frames of the old turn can still be in flight after the abort; give them a moment.
    await asyncio.sleep(0.5)
    row.update(
        turn_id=trace.turn_id,
        status="aborted" if trace.aborted_seen.is_set() else "not_interrupted",
        barge_in_to_abort_ms=_ms(barge_at, trace.aborted),
        barge_in_to_last_old_frame_ms=(
            max(0.0, _ms(barge_at, trace.last_frame) or 0.0) if trace.last_frame else None
        ),
    )
    # Let the interrupting utterance's own reply finish before the next trial.
    try:
        follow = await rx.next_turn(before + 1, timeout_s)
        await asyncio.wait_for(follow.done.wait(), timeout_s)
        await _settle(follow, gap_s)
    except TimeoutError:
        pass
    return row


# ── Run setup ─────────────────────────────────────────────────────────────────


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


async def _bench_profile(http: httpx.AsyncClient, name: str) -> str:
    rows = (await http.get("/api/profiles")).json().get("profiles", [])
    for row in rows:
        if row.get("display_name") == name:
            return str(row["id"])
    resp = await http.post("/api/profiles", json={"display_name": name, "role": "member"})
    resp.raise_for_status()
    return str(resp.json()["id"])


async def _deactivate_memories(http: httpx.AsyncClient, character_id: str, profile_id: str) -> int:
    resp = await http.get(
        f"/api/characters/{character_id}/memories", params={"profile_id": profile_id}
    )
    if resp.status_code >= 400:
        return 0
    count = 0
    for mem in resp.json().get("memories", []):
        if mem.get("active"):
            patched = await http.patch(
                f"/api/memories/{mem['id']}",
                json={"row_version": mem["row_version"], "active": False},
            )
            count += patched.status_code < 400
    return count


# How long to wait for a closed session's memory pass. Reasoned: a memory pass is one LLM
# request; past this something is stuck and the run goes on without it.
MEMORY_PASS_WAIT_S = 180.0


async def _quiet_memories(http: httpx.AsyncClient, character_id: str, profile_id: str) -> int:
    """Let any memory pass for this profile finish, then deactivate what it wrote, so each
    repeat starts from the same prompt. Returns how many memories were deactivated."""
    # A closed session's pass is scheduled just after the close.
    await asyncio.sleep(1.0)
    deadline = time.perf_counter() + MEMORY_PASS_WAIT_S
    while time.perf_counter() < deadline:
        resp = await http.get(
            f"/api/characters/{character_id}/dream-jobs", params={"profile_id": profile_id}
        )
        jobs = resp.json().get("jobs", []) if resp.status_code < 400 else []
        if not any(j.get("status") == "running" for j in jobs):
            break
        await asyncio.sleep(1.0)
    return await _deactivate_memories(http, character_id, profile_id)


async def _versions(cfg: AppConfig) -> dict[str, Any]:
    """heylook's server version and the renderer's health, read the way the doctor reads them."""
    from talking_head.clients.heylook import build_heylook_headers, build_http_async_client
    from talking_head.doctor import ws_url_to_http_health

    out: dict[str, Any] = {}
    if cfg.heylook.backend != "mock":
        try:
            headers = build_heylook_headers(
                cfg.heylook.api_key, explicit_key_file=cfg.heylook.api_key_file, backend="heylook"
            )
            async with build_http_async_client(
                base_url=cfg.heylook.base_url, headers=headers, timeout=httpx.Timeout(5.0)
            ) as client:
                caps = await client.get("/v1/capabilities")
                out["heylook_server_version"] = caps.json().get("server_version")
        except Exception as exc:
            out["heylook_error"] = str(exc)
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            out["renderer_health"] = (await client.get(ws_url_to_http_health(cfg.renderer.ws_url))).json()
    except Exception as exc:
        out["renderer_error"] = str(exc)
    return out


def _session_config(ready: dict[str, Any]) -> dict[str, Any]:
    """The call's effective settings from `session_ready`, without the prompt text itself."""
    skip = {"type", "session_id", "persona", "profile"}
    out = {k: v for k, v in ready.items() if k not in skip}
    persona = ready.get("persona") or {}
    out["persona_id"] = persona.get("id")
    out["system_prompt_sha256"] = hashlib.sha256(
        str(persona.get("system_prompt") or "").encode()
    ).hexdigest()
    return out


async def _open_session(ws_url: str, params: dict[str, str]) -> tuple[Any, dict[str, Any]]:
    ws = await websockets.connect(f"{ws_url}?{urlencode(params)}", max_size=None)
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("type") == "session_ready":
            return ws, msg


async def run_bench(args: argparse.Namespace, cfg: AppConfig | None = None) -> Path:
    cfg = cfg or load_config(args.config)
    base = args.url or f"http://{cfg.orchestrator.host}:{cfg.orchestrator.port}"
    parsed = urlparse(base)
    ws_url = f"{'wss' if parsed.scheme == 'https' else 'ws'}://{parsed.netloc}/ws/session"

    files = sorted(Path(args.utterances).glob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files in {args.utterances} (see --synthesize)")
    utterances = [load_utterance(p) for p in files]
    utterances = [u for u in utterances if u.pcm16]

    async with httpx.AsyncClient(base_url=base, timeout=30.0) as http:
        profile_id = await _bench_profile(http, args.profile_name)
        params = {"profile_id": profile_id}
        if args.character:
            params["character_id"] = args.character
        # A first connection to learn the character, then clear its memories for this profile
        # before the measured session reads them.
        probe, ready = await _open_session(ws_url, params)
        await probe.close()
        character_id = str(ready.get("character_id") or "")
        status = (await http.get("/api/status")).json()

    versions = await _versions(cfg)
    rows: list[dict[str, Any]] = []
    deactivated = 0
    for rep in range(args.repeat):
        if character_id:
            # Before every repeat: the previous session's close starts a memory pass.
            async with httpx.AsyncClient(base_url=base, timeout=30.0) as http:
                deactivated += await _quiet_memories(http, character_id, profile_id)
        ws, ready = await _open_session(ws_url, params)
        mic = Mic(ws, echo_gain=None if args.echo_db is None else 10 ** (args.echo_db / 20.0))
        rx = Receiver(ws, mic)
        tasks = [asyncio.create_task(rx.run()), asyncio.create_task(mic.run())]
        try:
            await asyncio.sleep(args.gap)
            for i, utt in enumerate(utterances):
                row = await run_trial(mic, rx, utt, timeout_s=args.timeout, gap_s=args.gap)
                row.update(repeat=rep, index=i)
                rows.append(row)
                print(_progress(row), flush=True)
            if args.barge_in:
                for i, utt in enumerate(utterances):
                    interrupt = utterances[(i + 1) % len(utterances)]
                    row = await run_barge_in(
                        mic,
                        rx,
                        utt,
                        interrupt,
                        delay_s=args.barge_delay,
                        timeout_s=args.timeout,
                        gap_s=args.gap,
                    )
                    row.update(repeat=rep, index=i)
                    rows.append(row)
                    print(_progress(row), flush=True)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await ws.close()

    turn_rows = [r for r in rows if r["kind"] == "turn" and r.get("status") == "completed"]
    first = [r for r in turn_rows if r["index"] == 0]
    later = [r for r in turn_rows if r["index"] > 0]
    fields = (*CLIENT_FIELDS, *(f for f in SERVER_FIELDS if f.endswith("_ms")))
    summary: dict[str, Any] = {
        "all_turns": latency_summary(turn_rows, fields),
        "first_turn": latency_summary(first, fields),
        "later_turns": latency_summary(later, fields),
        "barge_in": latency_summary([r for r in rows if r["kind"] == "barge_in"], fields),
        "statuses": _count(r.get("status") for r in rows),
        "self_interrupted": sum(1 for r in rows if r.get("self_interrupted")),
        "extra_turns": sum(int(r.get("extra_turns") or 0) for r in rows),
        "heard_nothing": sum(int(r.get("heard_nothing") or 0) for r in rows),
        "llm_cache_outcome": _count(r.get("llm_cache_outcome") for r in turn_rows),
    }
    if args.repeat > 1:
        # Run-to-run noise: the spread of each repeat's median.
        summary["per_repeat_p50"] = {
            str(rep): latency_summary([r for r in turn_rows if r["repeat"] == rep], fields)
            for rep in range(args.repeat)
        }

    # The server's code, as the server reports it: the bench's own checkout can differ (a server
    # started from another copy). Unknown is recorded as unknown, never guessed.
    server_code = status.get("code_version") or {}
    commit = str(server_code.get("commit") or "unknown")
    now = datetime.now(UTC)
    server_status = {
        k: status.get(k) for k in ("backends", "thinking_enabled", "vision", "webrtc_video_encoder")
    }
    server_status["backends"] = _sanitize_backends(server_status.get("backends"))

    out = {
        "kind": "bench",
        "created_at": now.isoformat(timespec="seconds"),
        "commit": commit,
        "dirty": server_code.get("dirty"),
        "bench_commit": _git("rev-parse", "--short", "HEAD") or None,
        "label": args.label,
        "transport": "ws_pts",
        "profile_name": args.profile_name,
        "memories_deactivated": deactivated,
        "repeat": args.repeat,
        "gap_s": args.gap,
        "barge_delay_s": args.barge_delay if args.barge_in else None,
        "echo_db": args.echo_db,
        "utterance_set": {
            "dir": str(args.utterances),
            "files": [
                {"name": u.name, "sha256": u.sha256, "speech_ms": round(u.speech_ms, 1)}
                for u in utterances
            ],
            "set_sha256": hashlib.sha256("".join(u.sha256 for u in utterances).encode()).hexdigest(),
        },
        "versions": versions,
        "server_status": server_status,
        "session_config": _session_config(ready),
        "summary": summary,
        "trials": rows,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{now:%Y-%m-%d}-{commit}-bench-{args.label}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    return path


def _sanitize_backends(backends: Any) -> Any:
    """Strip host/endpoint URLs before writing bench results (URLs stay in local config only)."""
    if not isinstance(backends, dict):
        return backends
    cleaned: dict[str, Any] = {}
    for name, cfg in backends.items():
        if isinstance(cfg, dict):
            cleaned[name] = {
                k: v for k, v in cfg.items() if k != "url" and not str(k).endswith("_url")
            }
        else:
            cleaned[name] = cfg
    return cleaned


def _count(values: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        if v is not None:
            out[str(v)] = out.get(str(v), 0) + 1
    return out


def _progress(row: dict[str, Any]) -> str:
    if row["kind"] == "barge_in":
        return f"barge_in {row['utterance']}: {row.get('status')} abort={row.get('barge_in_to_abort_ms')} ms"
    flags = " SELF-INTERRUPTED" if row.get("self_interrupted") else ""
    if row.get("extra_turns"):
        flags += f" extra_turns={row['extra_turns']}"
    if row.get("heard_nothing"):
        flags += f" heard_nothing={row['heard_nothing']}"
    return (
        f"turn {row['utterance']}: {row.get('status')} "
        f"first_frame={row.get('speech_end_to_first_frame_ms')} ms "
        f"cache={row.get('llm_cache_outcome')}{flags}"
    )


# ── Building an utterance set ─────────────────────────────────────────────────


async def synthesize_set(args: argparse.Namespace) -> list[Path]:
    """Speak each line of `--lines` with heylook's TTS into `--utterances` as WAV files, so the
    set is fixed audio from then on."""
    from talking_head.clients.heylook import create_llm_client
    from talking_head.clients.tts import create_tts_client
    from talking_head.tuner import apply_runtime_profile, resolve_runtime_profile

    cfg = load_config(args.config)
    if cfg.heylook.backend != "mock" and cfg.tts.backend == "heylook_audio":
        llm_client = create_llm_client(cfg.heylook)
        try:
            hl_arg = llm_client if llm_client.supports_model_catalog else None
            prof = await resolve_runtime_profile(cfg, llm=hl_arg)
            cfg, _applied = apply_runtime_profile(cfg, prof)
        finally:
            await llm_client.aclose()
    lines = [
        ln.strip()
        for ln in Path(args.lines).read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    out_dir = Path(args.utterances)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = create_tts_client(
        cfg.tts, fallback_api_key=cfg.heylook.api_key, fallback_api_key_file=cfg.heylook.api_key_file
    )
    written: list[Path] = []
    try:
        for i, text in enumerate(lines):
            wav = await client.synthesize_wav(text, voice=args.voice or None)
            path = out_dir / f"{i:02d}.wav"
            path.write_bytes(wav)
            written.append(path)
            print(f"{path.name}: {text}", flush=True)
    finally:
        await client.aclose()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--config", default=None, help="Path to talking-head.toml")
    parser.add_argument("--url", default=None, help="Orchestrator base URL (default: from config)")
    parser.add_argument("--utterances", default="bench/utterances", help="Directory of .wav files")
    parser.add_argument("--character", default=None, help="Character to call (default: server's)")
    parser.add_argument("--profile-name", default="bench", help="Caller profile for bench turns")
    parser.add_argument("--repeat", type=int, default=1, help="Sessions to run over the set")
    parser.add_argument("--barge-in", action="store_true", help="Also time interrupting replies")
    parser.add_argument(
        "--barge-delay", type=float, default=1.0, help="Seconds after a reply's first frame to interrupt"
    )
    parser.add_argument(
        "--echo-db",
        type=float,
        default=None,
        help="Feed the avatar's audio back into the mic this many dB down (e.g. -20): speaker leak",
    )
    parser.add_argument("--gap", type=float, default=1.5, help="Seconds of silence between trials")
    parser.add_argument("--timeout", type=float, default=60.0, help="Seconds to wait for a turn")
    parser.add_argument("--label", default="run", help="Results file label")
    parser.add_argument("--out-dir", default="bench/results")
    parser.add_argument(
        "--synthesize",
        action="store_true",
        help="Build the utterance set from --lines with heylook's TTS, then exit",
    )
    parser.add_argument("--lines", default="bench/utterances.txt", help="One utterance per line")
    parser.add_argument("--voice", default="", help="TTS voice for --synthesize")
    args = parser.parse_args()
    if args.synthesize:
        asyncio.run(synthesize_set(args))
        return
    print(asyncio.run(run_bench(args)))


if __name__ == "__main__":
    main()
