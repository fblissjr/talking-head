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
_SENTENCE_FINAL = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*\s*$")
_STAGE_DIRECTION_LINE = re.compile(r"(?m)^[ \t]*\*(?!\*)([^*\n]{1,80})\*[ \t]*$")
# **bold** and __bold__ keep their words; they are emphasis, not narration.
_BOLD_SPAN = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
# *two or more words* inside a sentence is narration ("*settles in comfortably*"), so it is
# dropped. A single starred word is emphasis and keeps its word once the stars are stripped.
# The stars must hug the words: "5 * 3 * 2" is arithmetic, not narration.
_INLINE_STAGE_DIRECTION = re.compile(
    r"(?<![*\w])\*(?!\*)(?=\S)[^*\n]*\s[^*\n]*(?<=\S)\*(?![*\w])"
)
# A star between two numbers is a multiplication sign.
_TIMES_SIGN = re.compile(r"(?<=\d)\s*\*\s*(?=\d)")
# [laughs], [sound of rain]: bracketed cues the synthesiser would read out.
_BRACKET_CUE = re.compile(r"\[[^\]\n]{1,40}\]")
# (laughs), (sighing softly), (clears throat): a short lowercase parenthetical that opens with
# a verb narrating a sound or a gesture. Any other parenthetical is something the speaker is
# saying, "(perhaps cumin)" or "(kids love it)", and is kept.
_CUE_VERBS = (
    "laugh", "chuckle", "giggle", "snicker", "cackle", "chortle", "sigh", "gasp", "groan",
    "grunt", "grin", "smile", "smirk", "wink", "nod", "shrug", "pause", "whisper", "cough",
    "sniff", "sniffle", "sob", "yawn", "hum", "snort", "scoff", "gulp", "wince", "frown",
    "blush", "beam", "mutter", "murmur", "exhale", "inhale", "squint", "blink", "grimace",
    "hesitate", "wheeze", "shiver", "shudder",
)  # fmt: skip
_CUE_VERBS_DOUBLING = frozenset({"grin", "nod", "shrug", "hum", "sob"})


def _cue_forms(verb: str) -> tuple[str, str]:
    """`laugh` -> (`laughs`, `laughing`), with the usual spelling changes."""
    if verb.endswith("e"):
        return verb + "s", verb[:-1] + "ing"
    if verb in _CUE_VERBS_DOUBLING:
        return verb + "s", verb + verb[-1] + "ing"
    if verb.endswith(("sh", "ch")):
        return verb + "es", verb + "ing"
    return verb + "s", verb + "ing"


_CUE_WORD = "|".join(form for verb in _CUE_VERBS for form in _cue_forms(verb))
_WHOSE = r"(?:(?:his|her|their|my|an|one) )?"
_GESTURE = (
    rf"clear(?:s|ing) {_WHOSE}throat|roll(?:s|ing) {_WHOSE}eyes|"
    rf"(?:shak(?:es|ing)|tilt(?:s|ing)) {_WHOSE}head|rais(?:es|ing) {_WHOSE}eyebrows?"
)
_PAREN_CUE = re.compile(rf"\((?:(?:{_CUE_WORD})(?: [a-z]+){{0,2}}|{_GESTURE})\)")
_EMOJI = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # pictographs, emoticons, transport, supplemental symbols
    "\U0001F1E6-\U0001F1FF"  # regional indicators (flags)
    "\u2600-\u27BF"  # misc symbols and dingbats
    "\u2B00-\u2BFF"  # stars and arrows used as emoji
    "\uFE0F\u200D"  # variation selector and zero-width joiner
    "]+"
)
_MARKDOWN_STRIP = re.compile(r"[*_`#]+")
_LEADING_JUNK = re.compile(r"^[\s.,;:!?\-\u2013\u2014]+")


def clean_for_speech(text: str) -> str:
    """Remove everything a speech synthesiser would read out wrongly.

    Drops narrated stage directions, bracketed cues and emoji, and strips markdown markers
    while keeping the words they wrapped.
    """
    out = _STAGE_DIRECTION_LINE.sub("", text)
    out = _BOLD_SPAN.sub(r"\2", out)
    out = _TIMES_SIGN.sub(" times ", out)
    out = _INLINE_STAGE_DIRECTION.sub(" ", out)
    out = _BRACKET_CUE.sub(" ", out)
    out = _PAREN_CUE.sub(" ", out)
    out = _EMOJI.sub("", out)
    out = _MARKDOWN_STRIP.sub("", out)
    out = " ".join(out.split())
    # Removing a cue can leave its punctuation stranded: "Well , hello" / "Hi . there".
    return re.sub(r"\s+([,.;:!?])", r"\1", out)


def ends_sentence(text: str) -> bool:
    """True when `text` finishes on sentence-final punctuation (ignoring closing quotes)."""
    return bool(_SENTENCE_FINAL.search(text))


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
            cleaned = self._clean(chunk)
            if cleaned:
                self._emitted_any = True
                out.append(cleaned)
        return out

    def _clean(self, chunk: str) -> str:
        cleaned = clean_for_speech(chunk)
        if not self._emitted_any:
            # A reply that opens on stray punctuation (a cut-off thought spilling into the
            # answer) would make the synthesiser start with a pause or a click.
            cleaned = _LEADING_JUNK.sub("", cleaned)
        return cleaned

    def flush(self) -> str | None:
        """Emit any trailing text when the LLM stream ends."""
        rem = self._clean(self._buffer)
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
        #    Take the first terminator that leaves enough to say: a reply opening with a short
        #    interjection ("Oh! ...", "Yes. ...") must not block the sentence after it.
        min_end = 8 if self._emitted_any else 6
        for m in _SENTENCE_END.finditer(buf):
            if m.end() >= min_end:
                piece = buf[: m.end()]
                self._buffer = buf[m.end() :]
                return piece

        # 2. For the VERY FIRST chunk, split on clause punctuation so TTFA stays low;
        # chunks 2+ wait for a full sentence boundary for natural prosody.
        if not self._emitted_any and len(buf) >= self._first_chunk_min_chars:
            cm = _CLAUSE_END.search(buf, pos=self._first_chunk_min_chars // 2)
            if cm:
                piece = buf[: cm.end()]
                self._buffer = buf[cm.end() :]
                return piece

        # 3. Hard ceiling so a punctuation-free rant never stalls TTS indefinitely.
        if len(buf) >= self._max_chars:
            min_clause = max(8, min(self._min_chars, self._max_chars // 2))
            cm = None
            for match in _CLAUSE_END.finditer(buf):
                if match.end() <= self._max_chars:
                    if match.end() >= min_clause:
                        cm = match
                else:
                    break
            if cm is not None and cm.end() > 0:
                piece = buf[: cm.end()]
                self._buffer = buf[cm.end() :].lstrip()
                return piece
            split_at = buf.rfind(" ", 0, self._max_chars)
            if split_at == -1:
                split_at = self._max_chars
            piece = buf[:split_at]
            self._buffer = buf[split_at:].lstrip()
            return piece

        return None
