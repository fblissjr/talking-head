"""The in-process renderer now runs the same connection as the server: face rule, worker, errors."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.protocol import RenderedFrameEvent
from talking_head.renderer import connection as conn_mod
from talking_head.renderer.mock_backend import MockAvatarBackend


def test_in_process_draws_nothing_before_its_own_face(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before the shared connection class, the in-process idle loop drew straight away with
    whatever face the backend had last; now it waits for its own configure."""
    monkeypatch.setattr(conn_mod, "IDLE_TICK_S", 0.02)

    async def _run() -> list[RenderedFrameEvent]:
        frames: list[RenderedFrameEvent] = []

        async def on_frame(ev: RenderedFrameEvent) -> None:
            frames.append(ev)

        client = InProcessRendererClient(MockAvatarBackend())
        await client.connect(on_frame)
        await asyncio.sleep(0.6)  # past the old 0.25 s idle tick, well inside the grace period
        assert frames == []
        await client.configure(persona_id="dirk")
        await asyncio.sleep(0.1)
        await client.aclose()
        return frames

    frames = asyncio.run(_run())
    assert frames, "configure draws the connection's own face"


def test_in_process_failure_reaches_the_caller_and_the_connection_continues() -> None:
    async def _run() -> tuple[str, int]:
        backend = MockAvatarBackend()
        frames: list[RenderedFrameEvent] = []

        async def on_frame(ev: RenderedFrameEvent) -> None:
            frames.append(ev)

        orig = backend.render_audio_chunk
        calls = {"n": 0}

        def flaky(**kw: Any):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("renderer hiccup")
            return orig(**kw)

        backend.render_audio_chunk = flaky  # type: ignore[method-assign]
        client = InProcessRendererClient(backend)
        await client.connect(on_frame)
        await client.configure(persona_id="dirk")
        err = ""
        try:
            await client.send_audio_chunk(
                turn_id="t1", chunk_index=0, pcm16=b"\x00\x00" * 4000, sample_rate=16000, is_final=True
            )
        except RuntimeError as exc:
            err = str(exc)
        before = len(frames)
        await client.send_audio_chunk(
            turn_id="t2", chunk_index=0, pcm16=b"\x00\x00" * 4000, sample_rate=16000, is_final=True
        )
        spoken = sum(1 for f in frames[before:] if f.turn_id == "t2")
        await client.aclose()
        return err, spoken

    err, spoken = asyncio.run(_run())
    assert err == "renderer hiccup"
    assert spoken > 0


def test_speech_before_any_configure_names_the_startup_face() -> None:
    """Every render call from a connection names its face, so none can inherit another's."""

    async def _run() -> tuple[list[Any], str | None]:
        backend = MockAvatarBackend()
        seen: list[Any] = []
        orig = backend.render_audio_chunk

        def spy(**kw: Any):  # type: ignore[no-untyped-def]
            seen.append(kw.get("pose_key"))
            return orig(**kw)

        backend.render_audio_chunk = spy  # type: ignore[method-assign]
        # Another call configures a different face on the same backend first.
        await backend.configure(persona_id="someone-else", portrait_b64=None)
        client = InProcessRendererClient(backend)
        await client.connect(lambda _ev: asyncio.sleep(0))
        await client.send_audio_chunk(
            turn_id="t1", chunk_index=0, pcm16=b"\x00\x00" * 4000, sample_rate=16000, is_final=True
        )
        await client.aclose()
        return seen, backend.default_pose_key()

    seen, default_key = asyncio.run(_run())
    assert default_key is not None
    assert seen == [default_key]
