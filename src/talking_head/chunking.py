"""Streaming sentence/clause chunker for low-latency LLM -> TTS handoff.

Why this exists: waiting for the full LLM response before calling TTS adds 1-3s
of dead air. Instead we emit the first speakable clause as soon as punctuation
(or a reasonable comma/length threshold) arrives, so TTS + avatar rendering
start while the LLM is still generating token 15.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"([.!?]+)(?:\s+|$)")
_CLAUSE_END = re.compile(r"([,;:\u2014]+)(?:\s+|$)")
_STAGE_DIRECTION_LINE = re.compile(r"(?m)^[ \t]*\*(?!\*)([^*\n]{1,80})\*[ \t]*$")
_MARKDOWN_STRIP = re.compile(r"[*_`#]+")


def clean_for_speech(text: str) -> str:
    """Strip stage-direction lines and markdown artifacts before TTS synthesis."""
    without_stage = _STAGE_DIRECTION_LINE.sub("", text)
    cleaned = _MARKDOWN_STRIP.sub("", without_stage)
    return " ".join(cleaned.split())


class SpeechChunker:
    """Accumulates streaming LLM text deltas and yields speakable chunks early."""

    def __init__(
        self,
        *,
        first_chunk_min_chars: int = 24,
        min_chars: int = 40,
        max_chars: int = 160,
    ) -> None:
        self._first_chunk_min_chars = first_chunk_min_chars
        self._min_chars = min_chars
        self._max_chars = max_chars
        self._buffer = ""
        self._emitted_any = False

    def push(self, delta: str) -> list[str]:
        """Feed a streaming text delta; returns zero or more ready speech chunks."""
        if not delta:
            return []
        self._buffer += delta
        out: list[str] = []

        while True:
            chunk = self._try_pop()
            if chunk is None:
                break
            cleaned = clean_for_speech(chunk)
            if cleaned:
                self._emitted_any = True
                out.append(cleaned)
        return out

    def flush(self) -> str | None:
        """Emit any trailing text when the LLM stream ends."""
        rem = clean_for_speech(self._buffer)
        self._buffer = ""
        if rem:
            self._emitted_any = True
            return rem
        return None

    def _try_pop(self) -> str | None:
        buf = self._buffer
        if not buf.strip():
            return None

        # 1. Always split eagerly on sentence terminators once we have a few words.
        m = _SENTENCE_END.search(buf)
        if m and m.end() >= (8 if self._emitted_any else 6):
            piece = buf[: m.end()]
            self._buffer = buf[m.end() :]
            return piece

        # 2. For the VERY FIRST chunk (or long run-on sentences), split on clause punctuation.
        threshold = self._first_chunk_min_chars if not self._emitted_any else self._min_chars
        if len(buf) >= threshold:
            cm = _CLAUSE_END.search(buf, pos=threshold // 2)
            if cm:
                piece = buf[: cm.end()]
                self._buffer = buf[cm.end() :]
                return piece

        # 3. Hard ceiling so a punctuation-free rant never stalls TTS indefinitely.
        if len(buf) >= self._max_chars:
            split_at = buf.rfind(" ", 0, self._max_chars)
            if split_at == -1:
                split_at = self._max_chars
            piece = buf[:split_at]
            self._buffer = buf[split_at:].lstrip()
            return piece

        return None
