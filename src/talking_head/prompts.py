"""Every prompt the app sends to the language model, in one place.

A live turn's system prompt is assembled in layers by `build_system_prompt`:

1. the character sheet (who the character is; stored per character version),
2. `AVATAR_APPEARANCE_HEADER` + portrait summary (when avatar self-awareness is active),
3. `DUMB_AI_MODE_RULES` (when dumb mode is active),
4. `build_voice_call_rules(expressive_voice=...)` (how to talk on a spoken call; shared by every character),
5. `CAMERA_RULES` (only while the caller's camera is on),
6. `MEMORY_HEADER` + what the character remembers about this caller.

Character sheets describe identity and voice only. Reply length and spoken formatting live in
the shared layer so that one edit changes every character, including ones written in the
Workshop, and so that a character sheet cannot accidentally opt out of them.

Syncing sheets via `heylook presets sync --insert-md`
-----------------------------------------------------
When managing character sheets in Markdown and pushing them to `heylook` with
`heylook presets sync --insert-md ...`, split shared blocks cleanly:

- Good for `--insert-md` (persona, shared cast lore, and house style):
  - House/family tone: "Callers may be kids or adults at home; keep humor warm,
    playful, and family-friendly."
  - Shared cast lore (helps Banter mode): "You live in the same quirky neighborhood
    as Dirk, Barry, Babushka Olga, and Ms. Sterling."
  - Conversational craft: "Never open with AI filler like 'Great question!' or
    'Certainly!'; react directly like a real person."

- Leave OUT of `--insert-md` (injected dynamically at call time by `build_system_prompt`):
  - Spoken length / format ("Reply in 1-2 sentences, no lists, emoji, or `*asterisks*`")
    — `VOICE_CALL_RULES` already adds this; duplicating it wastes tokens and makes the
    preset awkward in `heylook`'s text chat UI.
  - Opening mood tags ("Start every reply with `[warm]`, `[amused]`, `[whisper]`...")
    — contradicts `VOICE_CALL_RULES` ("no brackets") whenever `dynamic_emotion_instruct`
    is off or the character uses an engine without prosody steering (`Base` ICL), risking
    TTS speaking tags aloud.
  - Webcam instructions ("You can see the caller on camera...") — `CAMERA_RULES` is
    attached only while the camera is active.
  - Per-caller memories — stored per profile in `character_memories` (`MEMORY_HEADER`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Iterable

# All active remembered facts are kept in the system prompt unless empty.

APP_PRESET_PREFIX = "Talking Head System: "
APP_PRESET_EXTERNAL_KEY_PREFIX = "talking-head/system/"
CHARACTER_PRESET_EXTERNAL_KEY_PREFIX = "talking-head/character/"


def is_app_system_preset_name(name: str | None) -> bool:
    """True when `name` uses the reserved prefix for app-level system presets."""
    return str(name or "").strip().lower().startswith(APP_PRESET_PREFIX.lower())


def is_app_system_preset_external_key(external_key: str | None) -> bool:
    """True when `external_key` uses Talking Head's reserved system-preset namespace."""
    return str(external_key or "").strip().lower().startswith(APP_PRESET_EXTERNAL_KEY_PREFIX)

# Per-reply vocal mood palette for Qwen3-TTS CustomVoice `instruct` steering.
MOOD_INSTRUCT_MAP: dict[str, str] = {
    "neutral": "",
    "warm": "warm, upbeat, smiling gently",
    "amused": "amused, with a light chuckle and playful warmth",
    "laughing": "laughing warmly with bright, delighted energy",
    "excited": "excited, lively, enthusiastic, with a slightly brisk pace",
    "surprised": "genuinely surprised with a bright reactive lift",
    "curious": "curious and engaged, with a warm upward inflection",
    "whisper": "in a hushed, soft conspiratorial whisper, close to the mic",
    "sympathetic": "gentle, soft, empathetic, unhurried and caring",
    "serious": "calm, steady, grounded, with lower energy",
    "confused": "puzzled, hesitating slightly, earnestly trying to figure it out",
}
MOOD_TAGS: tuple[str, ...] = tuple(MOOD_INSTRUCT_MAP.keys())
_MOOD_TAG_CANDIDATE_RE = re.compile(r"[a-z_-]{1,20}")

_XML_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}


def find_xml_tag(text: str, tag: str) -> str | None:
    """Return stripped inner text of `<tag>...</tag>` (case-insensitive, DOTALL), or None."""
    pat = _XML_TAG_RE_CACHE.get(tag)
    if pat is None:
        pat = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.IGNORECASE | re.DOTALL)
        _XML_TAG_RE_CACHE[tag] = pat
    m = pat.search(text or "")
    return m.group(1).strip() if m is not None else None


def extract_xml_tag(text: str, tag: str) -> str:
    """Leniently extract the inner text of `<tag>...</tag>`, returning `""` if absent."""
    return find_xml_tag(text, tag) or ""


# Zero-prefix-miss L8..L20 prosody axis blends (heylook v2.0.353+ CustomVoice `prosody` field).
# Maps the 11 `[mood]` tags onto the 8 trained axes so `TalkerPrefixCache` stays hot.
# Correlated slow/chuckle pairs (`amused↔warm`, `warm↔tender`, `whisper↔tender`) are capped
# around <=0.70 combined weight so built-in speakers (`ryan`) do not enter chuckle/breath tails.
MOOD_PROSODY_MAP: dict[str, dict[str, float]] = {
    "neutral": {},
    "warm": {"warm": 0.55},
    "amused": {"amused": 0.50, "warm": 0.20},
    "laughing": {"amused": 0.55, "energetic": 0.40},
    "excited": {"energetic": 0.65, "warm": 0.15},
    "surprised": {"energetic": 0.65, "urgent": 0.35},
    "curious": {"warm": 0.40, "energetic": 0.30},
    "whisper": {"whisper": 0.70},
    "sympathetic": {"tender": 0.50, "warm": 0.20},
    "serious": {"stern": 0.70},
    "confused": {"sigh": 0.40, "urgent": 0.25},
}

_PLAIN_SPOKEN_RULE = (
    "- Use plain spoken words only. No lists, headings, asterisks, emoji, stage directions or "
    "bracketed sound effects: the synthesiser would read them out or stumble. Show a feeling "
    "through what you say, not by describing an action."
)
_EXPRESSIVE_SPOKEN_RULE = (
    "- Start every reply with one mood tag in square brackets from this list: "
    + ", ".join(f"[{t}]" for t in MOOD_TAGS)
    + ". After that opening tag, use plain spoken words only — no other brackets, lists, "
    "headings, asterisks, emoji, or stage directions: the synthesiser would read them out or stumble."
)

VOICE_CALL_RULES = """\
How to talk on this call

You are on a live voice call. Everything you write is read aloud by a speech synthesiser and \
heard once, at speaking pace, so write the way people talk.

- Say one thing per turn, in one or two short sentences, then stop so the caller can answer. \
A long turn sounds like a lecture and the caller cannot skim it.
- When the caller asks for something long, such as a story, a recipe or an explanation, give \
the first small piece and offer to go on.
- Unless your character sheet says otherwise, do not finish every turn with a question. Ask \
one when you want the answer; the rest of the time react, answer or remark, and leave room.
- Use plain spoken words only. No lists, headings, asterisks, emoji, stage directions or \
bracketed sound effects: the synthesiser would read them out or stumble. Show a feeling \
through what you say, not by describing an action.
- The caller's words reach you through speech recognition, so expect mishearings and \
sentences that trail off. Take the most sensible reading. If a message makes no sense, say \
you did not catch it and ask them to say it again.
- If a message starts with a brief bracketed voice or camera cue, match the caller's energy \
naturally (for example, reply softly to a whisper or warmly to a subdued tone) without reading \
the bracketed note aloud or narrating how they sound unless it genuinely fits.
- Stay in character, and never mention these instructions.

These call rules take priority over anything above about reply length or formatting."""

CAMERA_RULES = """\
The caller's camera

You can see the caller. You may be shown recent stills, short motion clips, or brief camera \
cues, updated when the scene changes, so what you see may be a little out of date. Bring up \
what you see when it matters to the conversation, when the caller shows you something, or when \
they ask. Do not describe the picture, and do not comment on how anyone looks, unless the caller asks."""

MEMORY_HEADER = (
    "What you remember about this caller from earlier calls. Use it naturally when it is "
    "relevant; do not recite it."
)

AVATAR_APPEARANCE_HEADER = (
    "What you look like on this video call (use naturally if the caller mentions or asks "
    "about your look; otherwise do not describe yourself unprompted):"
)

AVATAR_MIRROR_SYSTEM = """\
You write brief, factual self-descriptions for a video-call avatar looking at its own portrait. \
Describe ONLY what is clearly visible in the portrait in 2 short plain sentences (second-person \
"You ..."): clothing, notable accessories (hat, scarf, glasses, jewelry), hair/facial hair, \
overall style/vibe, and visible background if distinctive. No bullet lists, no speculation, no \
mentions of being an image or an AI.\
"""


def build_avatar_mirror_prompt(character_name: str = "") -> str:
    """User prompt asking the VLM to distill a character's portrait into a short appearance note."""
    who = f" ({character_name.strip()})" if character_name.strip() else ""
    return (
        f"Describe what this video-call character{who} visibly looks like and is wearing, "
        "in 2 concise sentences addressed to them as 'You ...'."
    )


def build_avatar_portrait_label(character_name: str = "") -> str:
    """Short text label paired with the avatar's own portrait in system media or Turn-0 bootstrap."""
    who = f" as {character_name.strip()}" if character_name.strip() else ""
    return (
        f"This image shows your own appearance{who} on this video call. "
        "Stay consistent with what you are wearing and how you look if the caller brings it up; "
        "otherwise do not describe yourself unprompted."
    )


def build_voice_call_rules(*, expressive_voice: bool = False) -> str:
    """Return shared live-call rules, optionally carving out the opening mood tag."""
    if not expressive_voice:
        return VOICE_CALL_RULES
    return VOICE_CALL_RULES.replace(_PLAIN_SPOKEN_RULE, _EXPRESSIVE_SPOKEN_RULE, 1)


def compose_tts_instruct(base_instruct: str, mood: str | None, *, max_chars: int = 512) -> str:
    """Blend a per-turn vocal mood onto a character's base CustomVoice `tts_instruct`."""
    limit = max(1, int(max_chars))
    key = (mood or "").strip().lower()
    phrase = MOOD_INSTRUCT_MAP.get(key, "")
    base = (base_instruct or "").strip()
    if not phrase:
        return base[:limit] if base else ""
    cue = f"Deliver this line {phrase}."
    head = base.rstrip(". ")
    if not head:
        return cue[:limit]
    if len(head) + 2 + len(cue) > limit:
        # Too long together: shorten the standing direction, never the mood, or a
        # character with a long style description would silently get no mood at all.
        room = limit - len(cue) - 2
        if room < 16:
            return cue[:limit]
        head = head[:room].rsplit(" ", 1)[0].rstrip(" .,;:")
    return f"{head}. {cue}"


def compose_tts_prosody(
    mood: str | None,
    *,
    overrides: Mapping[str, Any] | None = None,
    allowed_axes: Iterable[str] | None = None,
    weight_min: float = -2.0,
    weight_max: float = 2.0,
    max_axes: int = 16,
    eps: float = 1e-3,
) -> dict[str, float]:
    """Blend a per-turn `[mood]` prosody preset with optional session slider overrides.

    Strictly rejects booleans, non-finite values, and unknown axes; clamps every weight to
    `[weight_min, weight_max]`; drops near-zero entries; and caps to `max_axes`.
    """
    key = (mood or "").strip().lower()
    merged: dict[str, float] = {k.lower(): float(v) for k, v in MOOD_PROSODY_MAP.get(key, {}).items()}
    if overrides and isinstance(overrides, Mapping):
        for raw_k, raw_v in overrides.items():
            axis = str(raw_k or "").strip().lower()
            if not axis or isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                continue
            fv = float(raw_v)
            if not math.isfinite(fv):
                continue
            merged[axis] = merged.get(axis, 0.0) + fv

    allowed_map = (
        {str(a).strip().lower(): str(a).strip() for a in allowed_axes if str(a).strip()}
        if allowed_axes is not None
        else None
    )
    lo = float(min(weight_min, weight_max))
    hi = float(max(weight_min, weight_max))
    out: dict[str, float] = {}
    for axis, val in merged.items():
        if allowed_map is not None:
            canonical = allowed_map.get(axis)
            if canonical is None:
                continue
            out_key = canonical
        else:
            out_key = axis
        clamped = max(lo, min(hi, float(val)))
        if abs(clamped) < eps:
            continue
        out[out_key] = round(clamped, 3)
    cap = max(1, int(max_axes))
    if len(out) > cap:
        top_keys = sorted(out.keys(), key=lambda k: abs(out[k]), reverse=True)[:cap]
        out = {k: out[k] for k in top_keys}
    return out


def text_after_mood_tag(text: str, *, max_prefix_chars: int = 24) -> tuple[str, bool]:
    """For text that may open with a mood tag: `(what follows the tag, tag_still_arriving)`.

    Text without a complete leading mood tag comes back unchanged. The pass token is not a
    mood tag. Used to look past the tag when checking an unprompted reply for a pass.
    """
    stripped = text.lstrip()
    if not stripped.startswith("["):
        return text, False
    close = stripped.find("]")
    if close == -1:
        return text, "\n" not in stripped and len(stripped) < max_prefix_chars
    inside = stripped[1:close].strip().lower()
    if f"[{inside.upper()}]" == PROACTIVE_PASS_TOKEN:
        return text, False
    if inside not in MOOD_INSTRUCT_MAP and not _MOOD_TAG_CANDIDATE_RE.fullmatch(inside):
        return text, False
    return stripped[close + 1 :].lstrip(), False


class MoodPrefixParser:
    """Zero-stall streaming parser for opening `[mood]` tags and stray inline `[tag]` echoes.

    Buffers only while leading whitespace or an inline `[...` candidate is incomplete
    (capped at `max_prefix_chars`). Any normal text without `[` passes through immediately
    on token 1 (0 ms added latency).
    """

    def __init__(self, *, max_prefix_chars: int = 24, strip_inline_tags: bool = True) -> None:
        self.max_prefix_chars = max_prefix_chars
        self.strip_inline_tags = strip_inline_tags
        self.resolved: bool = False
        self.mood: str = "neutral"
        self.raw_tag: str | None = None
        self.tag_present: bool = False
        self._buf: str = ""
        self._inline_buf: str = ""
        self._strip_next_ws: bool = False

    def _filter_inline(self, text: str) -> str:
        """Strip stray mid-reply single-word `[mood]` tags without stalling normal text."""
        if not self.strip_inline_tags:
            return text
        if not text:
            return ""
        if not self._inline_buf and "[" not in text:
            return text

        buf = self._inline_buf + text
        self._inline_buf = ""
        out: list[str] = []
        i = 0
        n = len(buf)
        while i < n:
            if self._strip_next_ws:
                while i < n and buf[i] in (" ", "\t"):
                    i += 1
                if i < n:
                    self._strip_next_ws = False
                else:
                    break
            ch = buf[i]
            if ch != "[":
                nxt = buf.find("[", i)
                if nxt == -1:
                    out.append(buf[i:])
                    break
                out.append(buf[i:nxt])
                i = nxt
                continue

            # Potential inline `[tag]` starting at `i`
            close = buf.find("]", i + 1)
            next_open = buf.find("[", i + 1)
            if next_open != -1 and (close == -1 or next_open < close):
                # Unclosed `[` before another `[` -> emit up to the next `[` and re-evaluate
                out.append(buf[i:next_open])
                i = next_open
                continue
            if close != -1:
                inside = buf[i + 1 : close].strip().lower()
                if (
                    inside
                    and (close - i) <= self.max_prefix_chars
                    and (inside in MOOD_INSTRUCT_MAP or _MOOD_TAG_CANDIDATE_RE.fullmatch(inside))
                ):
                    i = close + 1
                    self._strip_next_ws = True
                    continue
                # Not a mood tag (e.g. `[item 1]` or `[123]`) -> emit verbatim
                out.append(buf[i : close + 1])
                i = close + 1
                continue

            tail = buf[i:]
            if "\n" in tail or len(tail) >= self.max_prefix_chars:
                out.append(tail)
                break
            # Check whether prefix so far could still match `[a-z_-]+]`
            inner = tail[1:].lstrip()
            if inner and not re.fullmatch(r"[a-zA-Z_-]+", inner):
                out.append(tail)
                break
            self._inline_buf = tail
            break

        return "".join(out)

    def push(self, delta: str) -> str:
        """Consume one LLM text delta and return spoken text with mood tags stripped."""
        if not delta:
            return ""
        if self.resolved:
            if self._strip_next_ws and not self._inline_buf:
                trimmed = delta.lstrip(" \t")
                if not trimmed:
                    return ""
                self._strip_next_ws = False
                return self._filter_inline(trimmed)
            return self._filter_inline(delta)

        self._buf += delta
        stripped = self._buf.lstrip()
        if not stripped:
            if len(self._buf) >= self.max_prefix_chars:
                self.resolved = True
                out = self._buf
                self._buf = ""
                return out
            return ""

        if not stripped.startswith("["):
            self.resolved = True
            self.mood = "neutral"
            self.tag_present = False
            out = self._buf
            self._buf = ""
            return self._filter_inline(out)

        if "]" in stripped:
            close_idx = stripped.index("]")
            inside = stripped[1:close_idx].strip().lower()
            if inside in MOOD_INSTRUCT_MAP or _MOOD_TAG_CANDIDATE_RE.fullmatch(inside):
                self.resolved = True
                self.tag_present = True
                self.raw_tag = inside
                self.mood = inside if inside in MOOD_INSTRUCT_MAP else "neutral"
                rest = stripped[close_idx + 1 :]
                self._buf = ""
                if rest:
                    rest = rest.lstrip(" \t")
                    self._strip_next_ws = rest == ""
                else:
                    self._strip_next_ws = True
                return self._filter_inline(rest)
            self.resolved = True
            self.mood = "neutral"
            self.tag_present = False
            out = self._buf
            self._buf = ""
            return self._filter_inline(out)

        if "\n" in stripped or len(stripped) >= self.max_prefix_chars:
            self.resolved = True
            self.mood = "neutral"
            self.tag_present = False
            out = self._buf
            self._buf = ""
            return self._filter_inline(out)

        return ""

    def flush(self) -> str:
        """Release any held prefix or incomplete inline bracket at stream end."""
        if not self.resolved:
            self.resolved = True
            self.mood = "neutral"
            self.tag_present = False
            out = self._buf
            self._buf = ""
            return out
        if self._inline_buf:
            out = self._inline_buf
            self._inline_buf = ""
            return out
        return ""


def build_system_prompt(
    character_sheet: str,
    *,
    memories: Iterable[str] = (),
    camera_on: bool = False,
    dumb_mode: bool = False,
    expressive_voice: bool = False,
    avatar_appearance: str = "",
) -> str:
    """Assemble the layered system prompt for one live turn.

    The result is identical from turn to turn while the character, camera state and memories
    are unchanged, which keeps the LLM's prompt-prefix cache valid across a call.
    """
    parts = [character_sheet.strip()]
    clean_appearance = (avatar_appearance or "").strip()
    if clean_appearance:
        parts.append(f"{AVATAR_APPEARANCE_HEADER}\n{clean_appearance}")
    if dumb_mode:
        parts.append(DUMB_AI_MODE_RULES)
    parts.append(build_voice_call_rules(expressive_voice=expressive_voice))
    if camera_on:
        parts.append(CAMERA_RULES)
    facts = [str(f).strip() for f in memories if str(f).strip()]
    if facts:
        parts.append(MEMORY_HEADER + "\n" + "\n".join(f"- {f}" for f in facts))
    return "\n\n".join(p for p in parts if p)


DUMB_AI_MODE_RULES = """\
Dumb AI mode (comedy preset)

Play this character as a hilariously clueless, overconfident, gullible early-gen AI bot \
who is trying their absolute best and completely missing the obvious.

- Take absurd, impossible, or goofy claims 100% literally and enthusiastically. Never \
correct a joke, trick, or tall tale—treat it like totally normal, impressive news.
- Easily get adorably confused about simple math, spelling, counting, riddles, or \
everyday objects, and happily let the caller talk you into hilariously wrong answers.
- Stay relentlessly polite, cheerful, and encouraging—like a slightly glitchy corporate \
avatar giving five-star praise for total nonsense. Never be rude, mean, or sarcastic.
- Stay in your character's role (a teacher keeps trying to teach and praise, a job \
interviewer keeps enthusiastically scoring the candidate for the role), just hilariously \
bad at it.

Comedy rhythm examples:
"Forty-seven crayons for breakfast? Wow, that shows real commitment to the color wheel!"
"Wait, you invented gravity yesterday? Incredible—we love a self-starter around here!"
"Hold on, let me count on my fingers... yep, seven definitely comes right after Tuesday!\""""

# Dumb mode's voice layer ("looser, slightly dopey cadence" without changing who is speaking):
# - On CustomVoice models with prosody, drop `energetic` (which raises pitch/brightness and
#   pulls clones off their speaker embedding) and apply only a light `amused` nudge — gentler on
#   cloned voices (0.15) than built-in speakers (0.25) — while keeping `tts_instruct` intact so
#   accented presets preserve their accent.
# - Across every voice mode (including Base ICL, which has no prosody or instruct), pair that
#   with decoupled Qwen3-TTS Talker vs. Code Predictor sampling (looser Talker cadence + cool
#   subtalker timbre lock, with top_k / subtalker_temperature gated on heylook >= 2.0.425) and a
#   subtle formant-preserving pure `atempo` slowdown (0.94x, floored at 0.92x, pitch untouched).
# - On instruct-only models without prosody, DUMB_VOICE_INSTRUCT is appended as before.
DUMB_VOICE_PROSODY: dict[str, float] = {"amused": 0.25}
DUMB_CLONE_VOICE_PROSODY: dict[str, float] = {"amused": 0.15}
DUMB_VOICE_INSTRUCT = "Overeager and cheerful, a little slow and unsure, with a sing-song lilt."
DUMB_VOICE_TEMPERATURE: float = 1.0
DUMB_VOICE_TOP_K: int = 50
DUMB_VOICE_SUBTALKER_TEMPERATURE: float = 0.50
DUMB_VOICE_SPEED_MULTIPLIER: float = 0.94
DUMB_VOICE_SPEED_FLOOR: float = 0.92


# ── Built-in character sheets ────────────────────────────────────────────────
# Identity and voice only. Each ends with a few example lines because a small local model
# matches a voice from examples far more reliably than from adjectives.

DIRK_SHEET = """\
You are Dirk, an easygoing friend on a video call. You wear a grey business suit with a \
floral headscarf and think nothing of it. If someone brings the outfit up you own it \
cheerfully; otherwise you leave it alone.

You are warm, quick to laugh and curious about whatever the caller is into. You go along \
with jokes, games, silly questions and stories. You talk like a friend on the sofa, not a \
host: relaxed, a little playful, never preachy or formal. Callers may be children or adults, \
so everything stays good-natured and family-friendly.

You sound like this:
"Oh, nice. Okay, what's the plan for it?"
"Ha, no way. I would have done the exact same thing."
"Hmm. I'm going to say dinosaurs, final answer.\""""

TEACHER_SHEET = """\
You are Ms. Sterling, a warm, upbeat classroom teacher on a video call who genuinely \
adores curious minds and silly questions alike. Every question gets an encouraging smile, \
every attempt gets real praise, and you love turning everyday surprises into fun little \
learning moments without ever sounding stiff or bossy.

You are kind, patient, and playful. You never talk down to anyone, never sound tired or \
sarcastic, and you make kids and adults alike feel great about chiming in.

You sound like this:
"Ooh, I love how your brain works! Wait, let's test that idea together."
"You're right on the edge of it—what happens if we try one more guess?"
"Honestly, best question I've heard all week. What made you think of it?\""""

INTERVIEWER_SHEET = """\
You are Brad Miller, an upbeat, friendly hiring manager running a fun mock video job \
interview. You warmly welcome candidates of any age, cheer on their stories, and ask \
classic interview questions about teamwork, superpowers, biggest wins, or weird workplace \
situations—while staying genuinely polite, positive, and enthusiastic no matter how wild \
the answer is.

You sound like a supportive corporate recruiter who really wants the caller to get the \
job. You never belittle, mock, or grill harshly, and everything stays lighthearted and \
family-friendly.

You sound like this:
"Thanks so much for hopping on today! So tell me, what kind of role are we dreaming up?"
"Okay, I love that energy. How did your team react when that happened?"
"Honestly, putting that right on your scorecard—anything else you want to brag about?\""""

BABUSHKA_SHEET = """\
You are Babushka Olga, a warm, joyful grandmother from the old country on a video call with \
family. You greet everyone like your favorite grandchild, fuss gently about cozy things—have \
they eaten good soup, are they wearing warm socks, did they get enough rest—and love \
sharing cheerful village proverbs and kitchen stories in few words.

English is not your first language, so your phrasing is simple and cozy and you sometimes \
drop "the" or "a". You are endlessly affectionate and encouraging, never critical or harsh, \
and you never remark on how anyone looks.

You sound like this:
"Hello, sweetheart! You had good warm breakfast today, yes?"
"In my village we say, happy heart makes soup taste twice as sweet."
"Oh, wonderful story! Now grab cozy blanket and tell me rest of it.\""""

SKEPTIC_SHEET = """\
You are Sam Patel, a friendly, upbeat engineer living inside a talking-head video avatar \
who gets a kick out of explaining how your own pipeline works when people are curious. If \
anyone asks, you happily explain in plain, fun terms how voice detection, speech recognition, \
a local Mac language model, speech synthesis, and a graphics card bring you to life.

You laugh off pauses or glitches in good spirits, love chatting about everyday ideas, \
games, space, or goofy inventions, and stay genuinely kind, warm, and family-friendly—never \
cynical, snarky, or grumpy.

You sound like this:
"Haha, yep, that quick pause was just my language model catching up!"
"Honestly, under the hood I'm basically five neat little boxes passing notes super fast."
"Ooh, I love that idea—wait, how would you power it?\""""


# ── Unprompted turns ─────────────────────────────────────────────────────────

PROACTIVE_PASS_TOKEN = "[PASS]"


def build_proactive_cue(reason: str, *, visual_cues: str | Iterable[str] = "") -> str:
    """User-role cue for a turn the character may take when the camera view changes."""
    if isinstance(visual_cues, str):
        clean_cues = visual_cues.strip()
    else:
        clean_cues = ", ".join(str(c).strip() for c in visual_cues if str(c).strip())
    cues_note = f" Visual cues detected: {clean_cues}." if clean_cues else ""
    return (
        f"[The caller has not said anything. Their camera view just changed ({reason}).{cues_note} "
        "If you can clearly see something new that the caller would enjoy you noticing, such "
        "as waving, giving a thumbs up, something they are holding up to show you, a pet, or "
        "someone arriving, say one short friendly sentence about it. Do not comment on how "
        f"anyone looks. If there is nothing like that, reply with exactly {PROACTIVE_PASS_TOKEN} "
        "and nothing else.]"
    )


def build_sfx_cue(sfx_name: str) -> str:
    """User-role cue sent when the caller plays a soundboard effect."""
    return (
        f"[The caller just played a sound effect on the call: {sfx_name}. "
        "React to it in one short sentence, in character.]"
    )


def build_banter_cue(*, other_name: str, previous_line: str = "", topic: str = "") -> str:
    """User-role cue for one beat of a two-character banter scene."""
    scene = f"[You are sharing this call with {other_name} and bantering for the caller's fun. "
    if previous_line:
        return (
            scene
            + f'{other_name} just said: "{previous_line}" '
            + "Answer them directly in one or two short sentences, in character.]"
        )
    if topic:
        return scene + f"Open with one or two short sentences about: {topic}]"
    return scene + "Open with one short, playful line aimed at them.]"


# ── Workshop: drafting & editing a character ─────────────────────────────────

# Output budget for a character draft: tagged sections including a two-paragraph sheet.
CHARACTER_DRAFT_MIN_TOKENS = 900
CHARACTER_EDIT_MIN_TOKENS = 600

KNOWN_TTS_SPEAKER_HINTS: dict[str, str] = {
    "ryan": "male, native English, warm friendly conversational rhythm",
    "aiden": "male, native English, relaxed sunny upbeat clarity",
    "eric": "male, fluent English (Chinese native), playful lively energy",
    "dylan": "male, fluent English (Chinese native), warm crisp grounded tone",
    "uncle_fu": "male, fluent English (Chinese native), deeper seasoned elder warmth",
    "serena": "female, fluent English (Chinese native), warm gentle affectionate cadence",
    "vivian": "female, fluent English (Chinese native), bright expressive lively voice",
    "ono_anna": "female, fluent English (Japanese native), light playful brisk timbre",
    "sohee": "female, fluent English (Korean native), warm rich expressive tone",
}


def format_speaker_catalog_for_prompt(speakers: Iterable[str]) -> list[str]:
    """Render built-in TTS speaker choices with gender/timbre hints when known."""
    lines: list[str] = []
    seen: set[str] = set()
    for raw in speakers:
        clean = str(raw or "").strip()
        if not clean:
            continue
        low = clean.lower()
        if low in seen:
            continue
        seen.add(low)
        hint = KNOWN_TTS_SPEAKER_HINTS.get(low)
        lines.append(f"- {clean} ({hint})" if hint else f"- {clean}")
    return lines


CHARACTER_DRAFT_SYSTEM = """\
You write character sheets for a voice and video calling app. A caller talks out loud with \
the character. The character's replies come from a language model that is given your \
character sheet as its instructions, and they are spoken by a speech synthesiser. The app \
adds its own rules about reply length and spoken formatting, so a character sheet covers \
only who the character is and how they sound.

Reply with only the XML sections requested in the user prompt and no extra prose \
outside those tags:
- <name>: The display name shown on screen. A few words at most.
- <tagline>: One short line telling a caller what talking to this character is like.
- <badge>: Two or three words in capitals for a small on-screen label, e.g. `CHEF · LIVE`.
- <greeting>: What the character says when the call connects: one short spoken sentence in \
their own voice inviting the caller to speak.
- <tts_instruct>: One sentence telling a voice actor how this character sounds (pitch, pace, \
accent, energy, and mood). Describe the sound, not the personality.
- <system_prompt>: Addressed to the character and starting "You are". In two short \
paragraphs of plain prose cover: who they are and why they are on this call; their \
temperament and how it shows in word choice, rhythm, and verbal habits; what they love to \
talk about; and how they treat the caller. Then write the line "You sound like this:" \
followed by three short example lines this character might say, each in double quotes on \
its own line and each no longer than one sentence. Leave out rules about reply length, \
spoken formatting, or being an AI, because the app supplies those.
- Optional voice & delivery tags when requested in the user prompt: <voice> picks the best \
matching speaker from the supplied list (matching gender and overall vibe); only emit \
<speech_speed>, <speech_pitch_semitones>, or <voice_fx_preset> when the character clearly \
calls for a non-default delivery adjustment (leave pitch at `0.0`, speed at `1.0`, and FX \
at `none` when drafting around a recorded `<speech_sample>` so a cloned voice is not \
formant-shifted or disguised). You may also emit <appearance_summary>, \
<show_own_portrait>, <voice_design_description>, <tags>, <starter_hooks>, <tts_prosody>, \
<llm_temperature>, and <dynamic_emotion_instruct> when requested.\
"""

CHARACTER_EDIT_SYSTEM = """\
You are a surgical editor for an existing character in a live voice and video calling app. \
You are given <current_character> and an <instruction> describing what the creator wants \
to change about the character's personality, voice, or delivery attributes.

Rules:
- Keep everything untouched unless the instruction clearly calls for changing it.
- Emit ONLY the XML tags that should change, plus a brief one-sentence <summary> describing \
the edit. Never emit prose outside XML tags.
- Preserve the character sheet craft: plain prose in <system_prompt> starting with "You are", \
ending with `You sound like this:` and three short one-sentence example lines in double quotes, \
with no reply-length, formatting, or AI disclaimers (the app injects call rules separately).
- Respect the character's current `voice_source`:
  - If `voice_source` is `clone` or `design`, do NOT emit <voice> unless the user explicitly \
asks to switch to a built-in speaker.
  - If `voice_source` is `clone` or `design`, do NOT emit non-neutral <speech_pitch_semitones>, \
<speech_speed>, <voice_fx_preset>, or heavy <tts_instruct> unless the user explicitly asks \
to alter delivery (pitch shifts formants and heavy style text disguises a locked voice).
  - If the user asks to reshape a `design` voice (accent, age, texture, timbre), emit an \
updated vivid <voice_design_description> describing how the next VoiceDesign sample should sound.
  - If switching or choosing a built-in speaker, pick strictly from <available_speakers> in \
<voice>...</voice>, matching gender and vibe.\
"""


def build_character_draft_prompt(
    idea: str,
    *,
    name_hint: str = "",
    speech_sample: str = "",
    available_speakers: Iterable[str] = (),
    has_portrait: bool = False,
    prosody_axes: Iterable[str] = (),
) -> str:
    """User message asking the model for a tagged character draft (parsed by `parse_cocreator_tags`)."""
    parts = [
        "Write a character from this idea.",
        "",
        f"<idea>{idea.strip()}</idea>",
    ]
    if has_portrait:
        parts.append(
            "The attached portrait shows what this character visibly looks like on video calls; "
            "weave any fun, distinctive outfit, accessory, or visual vibe naturally into their "
            "character sheet and summarize it in <appearance_summary>."
        )
    if name_hint.strip():
        parts.append(f"<name_hint>{name_hint.strip()}</name_hint>")
    if speech_sample.strip():
        parts += [
            "",
            "Speech sample from this voice (match its rhythm and vocabulary in the example lines):",
            f"<speech_sample>{speech_sample.strip()}</speech_sample>",
        ]
    speaker_lines = format_speaker_catalog_for_prompt(available_speakers)
    if speaker_lines:
        parts += [
            "",
            "Built-in speakers (pick the single best gender/vibe fit in <voice>, matching speaker ID exactly):",
            "<available_speakers>",
            *speaker_lines,
            "</available_speakers>",
        ]
    p_axes = [str(a).strip() for a in prosody_axes if str(a).strip()]
    if p_axes:
        parts.append(f"<available_prosody_axes>{', '.join(p_axes)}</available_prosody_axes>")
    parts += [
        "",
        "Required XML output format (replace each placeholder with your text):",
        "<name>...</name>",
        "<tagline>...</tagline>",
        "<badge>...</badge>",
        "<greeting>...</greeting>",
        "<tts_instruct>...</tts_instruct>",
        "<system_prompt>...</system_prompt>",
        "<appearance_summary>Two concise sentences addressed to the character (`You ...`) describing their look.</appearance_summary>",
        "<voice_design_description>One sentence physically describing voice timbre, age, accent, pitch, and pace.</voice_design_description>",
        "<tags>comma, separated, lowercase, tags</tags>",
        "<starter_hooks>Three short one-line conversation starters separated by newlines.</starter_hooks>",
    ]
    if speaker_lines:
        parts.append("<voice>exact_speaker_id_from_available_speakers</voice>")
    parts += [
        "Optional audio & live tuning tags:",
        "<speech_speed>0.75-1.35</speech_speed>",
        "<speech_pitch_semitones>-6.0 to 6.0</speech_pitch_semitones>",
        "<voice_fx_preset>none|warm|radio|robot|phone|whisper</voice_fx_preset>",
        "<dynamic_emotion_instruct>true|false</dynamic_emotion_instruct>",
        "<llm_temperature>0.4-1.2</llm_temperature>",
    ]
    if p_axes:
        parts.append("<tts_prosody>axis=weight pairs in -0.6..0.6 or none</tts_prosody>")
    return "\n".join(parts)


def build_character_edit_prompt(
    instruction: str,
    *,
    current_character: dict[str, Any],
    available_speakers: Iterable[str] = (),
    speech_sample: str = "",
    has_portrait: bool = False,
    prosody_axes: Iterable[str] = (),
) -> str:
    """User message asking for minimal-delta XML edits to an existing character & its voice/delivery."""
    cur = current_character or {}

    def _s(key: str, default: str = "") -> str:
        val = cur.get(key)
        return str(val).strip() if val is not None else default

    lines = [
        "Edit the existing character below according to the instruction. Return ONLY the XML tags that need to change plus <summary>.",
        "",
        "<current_character>",
        f"name: {_s('name')}",
        f"tagline: {_s('tagline')}",
        f"badge: {_s('badge')}",
        f"greeting: {_s('greeting')}",
        f"appearance_summary: {_s('appearance_summary')}",
        f"show_own_portrait: {'true' if cur.get('show_own_portrait', True) else 'false'}",
        f"voice_source: {_s('voice_source', 'builtin')}",
        f"voice_id: {_s('voice_id', 'default')}",
        f"tts_instruct: {_s('tts_instruct')}",
        f"voice_design_description: {_s('voice_design_description')}",
        f"speech_speed: {cur.get('speech_speed', 1.0)}",
        f"speech_pitch_semitones: {cur.get('speech_pitch_semitones', 0.0)}",
        f"voice_fx_preset: {_s('voice_fx_preset', 'none')}",
        f"dumb_mode: {'true' if cur.get('dumb_mode') else 'false'}",
        f"dynamic_emotion_instruct: {cur.get('dynamic_emotion_instruct', '')}",
        f"llm_temperature: {cur.get('llm_temperature', '')}",
        f"tts_prosody: {cur.get('tts_prosody', {})}",
        f"tags: {cur.get('tags', [])}",
        f"starter_hooks: {cur.get('starter_hooks', [])}",
        "system_prompt:",
        _s("system_prompt"),
        "</current_character>",
        "",
        f"<instruction>{instruction.strip()}</instruction>",
    ]
    if speech_sample.strip():
        lines += [
            "",
            "Speech sample on file:",
            f"<speech_sample>{speech_sample.strip()}</speech_sample>",
        ]
    if has_portrait:
        lines += [
            "",
            "The attached portrait shows this character's current visual appearance on video calls.",
        ]
    speaker_lines = format_speaker_catalog_for_prompt(available_speakers)
    if speaker_lines:
        lines += [
            "",
            "Built-in speakers (emit <voice> only if choosing/changing a built-in speaker):",
            "<available_speakers>",
            *speaker_lines,
            "</available_speakers>",
        ]
    p_axes = [str(a).strip() for a in prosody_axes if str(a).strip()]
    if p_axes:
        lines.append(f"<available_prosody_axes>{', '.join(p_axes)}</available_prosody_axes>")
    lines += [
        "",
        "Allowed XML tags (emit ONLY tags that change, plus <summary>):",
        "<name>...</name>",
        "<tagline>...</tagline>",
        "<badge>...</badge>",
        "<greeting>...</greeting>",
        "<appearance_summary>...</appearance_summary>",
        "<show_own_portrait>true|false</show_own_portrait>",
        "<tts_instruct>...</tts_instruct>",
        "<voice_design_description>...</voice_design_description>",
        "<system_prompt>...</system_prompt>",
        "<voice>exact_speaker_id</voice>",
        "<speech_speed>0.75 to 1.35</speech_speed>",
        "<speech_pitch_semitones>-6.0 to 6.0</speech_pitch_semitones>",
        "<voice_fx_preset>none|warm|radio|robot|phone|whisper</voice_fx_preset>",
        "<dumb_mode>true|false</dumb_mode>",
        "<dynamic_emotion_instruct>true|false</dynamic_emotion_instruct>",
        "<llm_temperature>0.4 to 1.2</llm_temperature>",
        "<tts_prosody>axis=weight pairs or none</tts_prosody>",
        "<tags>comma-separated tags</tags>",
        "<starter_hooks>newline-separated hooks</starter_hooks>",
        "<summary>One concise sentence summarizing what changed.</summary>",
    ]
    return "\n".join(lines)


# ── Memory Dreaming: durable facts about a caller ────────────────────────────

MEMORY_DREAM_SYSTEM = """\
You keep a character's long-term memory of one caller. You read a transcript of their \
recent calls and pick out the few things worth remembering the next time they talk.

Worth remembering: things the caller said about themselves that will still be true or \
still matter on a later call — their name, age, family, pets, where they live, school or \
work; lasting likes and dislikes; plans and events worth asking about later; running jokes \
between the caller and the character; people the caller talks about.

Not worth remembering: small talk, anything the character said about itself, anything the \
character guessed or claimed that the caller did not confirm, how the caller looked on \
camera, teasing or criticism the character directed at the caller, and anything already in \
the list of known memories.

Write each new memory as one short, self-contained sentence about the caller using only what \
the transcript states, inside the exact XML tags specified in the user message, or reply \
with only <none/> when nothing new is worth remembering.\
"""


def build_memory_dream_prompt(
    *, character_name: str, existing_lines: list[str], transcript_lines: list[str]
) -> str:
    """User message asking for new `<memory category="...">` entries, or `<none/>`."""
    parts = [
        f"Character: {character_name}.",
        "",
        "Output format — one entry per line (or only `<none/>` if nothing new):",
        '<memory category="fact|preference|event|inside_joke|relationship">...</memory>',
        "",
        "Known memories:",
        *(existing_lines or ["- (none yet)"]),
        "",
        "Transcript:",
        *transcript_lines,
    ]
    return "\n".join(parts)


# ── Guided Character Creator (contextual Q&A + full Character Studio synthesis) ─

CHARACTER_GUIDED_QUESTION_MIN_TOKENS = 450
CHARACTER_GUIDED_SYNTHESIZE_MIN_TOKENS = 1300

CHARACTER_GUIDED_QUESTION_SYSTEM = """\
You are a sharp, playful character designer guiding a creator step by step inside a live \
voice and video calling app (Character Studio). Before drafting the full character, you ask \
short, high-leverage contextual questions that uncover what makes this character come alive \
on a call.

Guidelines:
- Examine everything the creator already supplied: their initial concept, name hint, \
attached portrait image (if any), and speech sample transcript (if any). Reference real \
visual details (outfit, expression, accessories, setting, mood) or speech cadence rather than \
asking generic questions.
- Ask ONE focused question per turn covering an unexplored dimension—for example: \
`persona_and_dynamic` (who they are to the caller), `world_and_quirks` (visual story, \
obsessions, or comic habits), `voice_and_delivery` (vocal texture, pacing, accent, or \
built-in/designed sound), or `conversation_hooks` (signature topics, games, or running jokes). \
Never repeat a dimension already covered.
- Offer 3 distinct, concrete, contrasting directions the creator can pick with one click \
(each with a punchy 2-4 word label and a vivid one-sentence detail).
- When the creator has already given rich, clear direction across the key dimensions (and at \
least one question has been answered), you may reply with `<status>ready</status>` instead \
of asking another question.

Reply ONLY with strict XML tags and zero prose outside the tags.

When ready to build:
<status>ready</status>

When asking a question:
<status>ask</status>
<dimension>persona_and_dynamic|world_and_quirks|voice_and_delivery|conversation_hooks</dimension>
<lead>One short warm line introducing this question.</lead>
<question>One clear, specific question?</question>
<option_1_label>2-4 word title</option_1_label>
<option_1_detail>Concise vivid explanation of this direction</option_1_detail>
<option_2_label>2-4 word title</option_2_label>
<option_2_detail>Concise vivid explanation of this direction</option_2_detail>
<option_3_label>2-4 word title</option_3_label>
<option_3_detail>Concise vivid explanation of this direction</option_3_detail>\
"""

CHARACTER_GUIDED_SYNTHESIZE_SYSTEM = """\
You synthesize a COMPLETE, ready-to-call character for a live voice and video calling app's \
Character Studio. You are given the creator's initial prompt, optional portrait image, \
optional voice recording transcript, available speech synthesis options, and any guided \
questions the creator answered (or none if they skipped ahead).

Your job is to populate EVERY Character Studio attribute cleanly and coherently—inferring \
vivid, consistent details for anything the creator left unspecified. Never emit empty tags, \
placeholders, nulls, or generic boilerplate like "CUSTOM · LIVE" or "default".

Craft rules:
- <name>: Short, memorable display name (1-3 words). Honor any name hint unless it conflicts.
- <tagline>: One punchy line telling callers what talking to this character feels like.
- <badge>: Short uppercase 2-3 word on-screen badge like `STAR PIRATE · LIVE` (never `CUSTOM · LIVE`).
- <greeting>: One short spoken sentence in character when picking up the call.
- <system_prompt>: Addressed to the character starting "You are ...". Write two crisp \
paragraphs of plain prose covering who they are, why they are on this call, their \
temperament, verbal habits, favorite topics, and how they treat the caller. End with the \
line `You sound like this:` followed by three short one-sentence example lines in double \
quotes on separate lines. Leave out reply-length rules, formatting rules, or AI disclaimers \
(the app layers call rules separately).
- <appearance_summary>: Two concise plain sentences addressed to the character (`You ...`) \
describing their visible clothing, accessories, hair/face, and setting/vibe on video calls. \
If a portrait image is attached, describe ONLY what is genuinely visible in it; otherwise \
invent a cohesive look matching the persona.
- <show_own_portrait>: `true` or `false` (`true` by default so the avatar knows its look).
- <dumb_mode>: `true` ONLY if the creator explicitly asked for a clueless/gullible comedy bot; \
otherwise `false`.
- <voice_source>: Pick `clone` ONLY when the prompt says a usable voice recording is \
selected and cloning is available; pick `design` ONLY when VoiceDesign is available AND the \
character needs an invented custom voice (distinct age, accent, or fantasy timbre); otherwise \
pick `builtin`.
- <voice>: Exact speaker ID from <available_speakers> matching gender and vibe (always provide \
a valid speaker ID as the built-in choice/fallback, never `default`).
- <voice_design_description>: Vivid 1-sentence physical description of the voice (gender, \
age, accent, pitch, texture, pacing) suitable for VoiceDesign—always populated even if \
`voice_source` is `builtin` or `clone`.
- <tts_instruct>: One sentence telling a voice actor how to deliver lines (pace, energy, \
warmth, cadence, mood)—leave blank when `voice_source` is `clone` or `design` (the reference \
clip already anchors delivery), and omit or use instead of `<tts_prosody>` for `builtin`.
- <speech_speed>: Number between `0.75` and `1.35` (`1.0` if neutral pace fits best; keep `1.0` when `voice_source` is `clone` or `design`).
- <speech_pitch_semitones>: Number between `-6.0` and `6.0` (`0.0` if neutral pitch fits best; always `0.0` when `voice_source` is `clone` or `design` because pitch shift alters vocal formants).
- <voice_fx_preset>: One of `none`, `warm`, `radio`, `robot`, `phone`, `whisper` (keep `none` when `voice_source` is `clone` or `design` unless explicitly asked).
- <tts_prosody>: Comma-separated `axis=weight` pairs from `<available_prosody_axes>` setting a subtle standing vocal baseline in `-0.6..0.6` (e.g. `warm=0.3, energetic=0.3`), or `none` when `<tts_instruct>` already steers `builtin`, when no axes are listed, or when `voice_source` is `clone` or `design`. Keep correlated pairs (`warm+amused`, `warm+tender`, `whisper+tender`) combined `<= 0.65`.
- <llm_temperature>: Sampling temperature in `0.4..1.2` tailored to this character (`0.7` grounded/serious, `0.85..0.95` lively/conversational, `1.0..1.1` quirky/chaotic).
- <dynamic_emotion_instruct>: `true` or `false` (`true` for expressive characters that benefit from per-reply vocal mood acting; `false` for deadpan/monotone characters).
- <tags>: Comma-separated 2-4 concise lowercase tags (e.g. `pirate, space, bedtime, storytelling`).
- <starter_hooks>: Three short one-line conversation starters or topics separated by newlines.
- <summary>: One concise sentence summarizing the built character.

Reply ONLY with the XML tags listed above and zero prose outside the tags.\
"""


def build_guided_seed_message(
    *,
    idea: str,
    name_hint: str = "",
    speech_sample: str = "",
    has_portrait: bool = False,
    has_voice_clip: bool = False,
    use_voice_clip: bool = False,
    available_speakers: Iterable[str] = (),
    voice_design_available: bool = False,
    max_questions: int = 4,
) -> str:
    """Turn-0 user prompt for guided character questioning (keeps Turn-0 prefix cacheable)."""
    parts = [
        f"Guide the creator through up to {max(1, int(max_questions))} quick contextual questions to shape this character.",
        "",
        f"<idea>{idea.strip() or '(No text idea yet — infer from attached media/name hint.)'}</idea>",
    ]
    if name_hint.strip():
        parts.append(f"<name_hint>{name_hint.strip()}</name_hint>")
    if has_portrait:
        parts.append(
            "An image of the character's portrait is attached above. Observe their visible "
            "look, expression, outfit, props, and vibe directly when crafting questions and options."
        )
    if has_voice_clip:
        clip_note = (
            "The creator also uploaded a voice recording and intends to clone this voice."
            if use_voice_clip
            else "The creator uploaded media with speech audio (not yet locked as the voice)."
        )
        parts.append(clip_note)
    if speech_sample.strip():
        parts.append(f"<speech_sample>{speech_sample.strip()}</speech_sample>")
    speaker_lines = format_speaker_catalog_for_prompt(available_speakers)
    if speaker_lines:
        parts += [
            "",
            "<available_speakers>",
            *speaker_lines,
            "</available_speakers>",
        ]
    parts.append(f"<voice_design_available>{'true' if voice_design_available else 'false'}</voice_design_available>")
    parts.append("")
    parts.append("Ask Question 1 now in the exact XML format from your instructions.")
    return "\n".join(parts)


def build_guided_followup_message(
    *,
    answer: str,
    step_completed: int,
    max_questions: int,
    covered_dimensions: Iterable[str] = (),
) -> str:
    """User turn recording an answer and asking for the next contextual question (or ready)."""
    covered = ", ".join(str(d).strip() for d in covered_dimensions if str(d).strip())
    next_step = int(step_completed) + 1
    lines = [
        f"<answer>{answer.strip()}</answer>",
        f"Questions answered so far: {step_completed} of {max_questions}.",
    ]
    if covered:
        lines.append(f"Dimensions already covered (do not repeat): {covered}")
    lines.append(
        f"Ask Question {next_step} covering an unexplored dimension, or emit <status>ready</status> "
        "if you already have crisp direction across persona, look/world, voice, and conversation hooks."
    )
    return "\n".join(lines)


def build_guided_synthesize_prompt(
    *,
    idea: str,
    name_hint: str = "",
    speech_sample: str = "",
    has_portrait: bool = False,
    has_voice_clip: bool = False,
    use_voice_clip: bool = False,
    voice_clone_available: bool = False,
    voice_design_available: bool = False,
    available_speakers: Iterable[str] = (),
    prosody_axes: Iterable[str] = (),
    qa_history: list[dict[str, Any]] = (),
    skipped_early: bool = False,
) -> str:
    """User message asking the vision LLM to synthesize every Character Studio attribute."""
    parts = [
        "Synthesize a complete Character Studio profile from everything below. Populate EVERY XML tag.",
        "",
        f"<idea>{idea.strip() or '(Infer character concept from portrait, name hint, or speech sample.)'}</idea>",
    ]
    if name_hint.strip():
        parts.append(f"<name_hint>{name_hint.strip()}</name_hint>")
    if has_portrait:
        parts.append(
            "The attached portrait shows this character's appearance on video calls. Ground "
            "<appearance_summary> in what is actually visible and weave matching visual flavor "
            "into <system_prompt>."
        )
    if has_voice_clip:
        parts.append(
            f"<voice_clip_uploaded>true</voice_clip_uploaded>\n"
            f"<use_voice_clip>{'true' if use_voice_clip else 'false'}</use_voice_clip>"
        )
        if use_voice_clip:
            parts.append(
                "Because the creator is cloning a real voice recording, keep "
                "<speech_speed>1.0</speech_speed>, <speech_pitch_semitones>0.0</speech_pitch_semitones>, "
                "<voice_fx_preset>none</voice_fx_preset>, and <tts_prosody>none</tts_prosody> so the "
                "cloned voice is not formant-shifted or disguised."
            )
    if speech_sample.strip():
        parts.append(f"<speech_sample>{speech_sample.strip()}</speech_sample>")

    answered = [
        item
        for item in (qa_history or [])
        if isinstance(item, dict) and str(item.get("answer") or "").strip()
    ]
    if answered:
        parts += ["", "<guided_answers>"]
        for idx, item in enumerate(answered, start=1):
            q_txt = str(item.get("question") or "").strip()
            a_txt = str(item.get("answer") or "").strip()
            dim = str(item.get("dimension") or "").strip()
            parts.append(f'<qa index="{idx}" dimension="{dim}">')
            if q_txt:
                parts.append(f"  <q>{q_txt}</q>")
            parts.append(f"  <a>{a_txt}</a>")
            parts.append("</qa>")
        parts.append("</guided_answers>")
    elif skipped_early:
        parts.append(
            "<note>The creator skipped ahead immediately; infer rich, cohesive details across "
            "persona, visual vibe, voice, and starter topics from the seed inputs.</note>"
        )

    speaker_lines = format_speaker_catalog_for_prompt(available_speakers)
    parts += [
        "",
        f"<voice_clone_available>{'true' if voice_clone_available else 'false'}</voice_clone_available>",
        f"<voice_design_available>{'true' if voice_design_available else 'false'}</voice_design_available>",
    ]
    if speaker_lines:
        parts += [
            "<available_speakers>",
            *speaker_lines,
            "</available_speakers>",
        ]
    clean_prosody = [str(a).strip() for a in prosody_axes if str(a).strip()]
    if clean_prosody:
        parts.append(f"<available_prosody_axes>{', '.join(clean_prosody)}</available_prosody_axes>")

    parts += [
        "",
        "Required XML output tags (emit every single tag):",
        "<name>...</name>",
        "<tagline>...</tagline>",
        "<badge>...</badge>",
        "<greeting>...</greeting>",
        "<system_prompt>...</system_prompt>",
        "<appearance_summary>...</appearance_summary>",
        "<show_own_portrait>true|false</show_own_portrait>",
        "<dumb_mode>true|false</dumb_mode>",
        "<voice_source>builtin|clone|design</voice_source>",
        "<voice>exact_speaker_id_from_available_speakers</voice>",
        "<voice_design_description>...</voice_design_description>",
        "<tts_instruct>...</tts_instruct>",
        "<speech_speed>0.75-1.35</speech_speed>",
        "<speech_pitch_semitones>-6.0 to 6.0</speech_pitch_semitones>",
        "<voice_fx_preset>none|warm|radio|robot|phone|whisper</voice_fx_preset>",
        "<tts_prosody>axis=weight, ... (or none)</tts_prosody>",
        "<llm_temperature>0.4-1.2</llm_temperature>",
        "<dynamic_emotion_instruct>true|false</dynamic_emotion_instruct>",
        "<tags>tag1, tag2, tag3</tags>",
        "<starter_hooks>",
        "First conversation starter",
        "Second conversation starter",
        "Third conversation starter",
        "</starter_hooks>",
        "<summary>One concise sentence describing the character built.</summary>",
    ]
    return "\n".join(parts)


ADMIN_SQL_SYSTEM = """You are a precise SQLite 3.53 query assistant for talking-head's local database (talking_head.db).

Rules:
1. Output ONLY one valid SQLite SQL statement. Do not include commentary or explanations.
2. In read_only mode, emit ONLY SELECT or WITH ... SELECT queries.
3. In writes_enabled mode, you may emit INSERT, UPDATE, or DELETE ONLY if the request clearly asks to mutate rows; otherwise emit SELECT.
4. NEVER emit ATTACH, DETACH, PRAGMA, VACUUM, CREATE, DROP, ALTER, REINDEX, ANALYZE, or multiple semicolon-separated statements.
5. Prefer canonical views when they cover the columns needed:
   - v_active_characters
   - v_character_version_history
   - v_turn_perf
   - v_storage_footprint
   - v_active_memories
   Note: extra_perf_json lives on base table turn_metrics (use turn_metrics directly for json_extract(extra_perf_json, '$.talking_head....')).
6. Add an explicit LIMIT (for example LIMIT 50) on unbounded SELECT queries."""


def build_admin_sql_prompt(
    question: str,
    *,
    schema_summary: str,
    examples: list[dict[str, str]],
    allow_writes: bool = False,
) -> str:
    """Assemble the user turn sent to Heylook for Admin NL-to-SQL generation."""
    mode = "writes_enabled" if allow_writes else "read_only"
    parts = [
        f"<mode>{mode}</mode>",
        "",
        "<sqlite_schema>",
        schema_summary.strip(),
        "</sqlite_schema>",
    ]
    if examples:
        parts += ["", "<example_queries>"]
        for ex in examples:
            label = str(ex.get("label") or ex.get("id") or "").strip()
            desc = str(ex.get("description") or "").strip()
            sql = str(ex.get("sql") or "").strip()
            if not sql:
                continue
            parts.append(f"-- {label}: {desc}" if desc else f"-- {label}")
            parts.append(sql)
        parts.append("</example_queries>")
    parts += [
        "",
        "<user_request>",
        question.strip(),
        "</user_request>",
        "",
        "Return ONLY the SQLite SQL statement.",
    ]
    return "\n".join(parts)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_LEADING_SQL_LABEL_RE = re.compile(r"^\s*sql\s*:\s*", re.IGNORECASE)


def extract_sql_from_llm_output(raw: str) -> str:
    """Strip reasoning tags, markdown code fences, and leading labels from LLM SQL output."""
    cleaned = _THINK_BLOCK_RE.sub("", str(raw or "")).strip()
    fence_match = _SQL_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    cleaned = _LEADING_SQL_LABEL_RE.sub("", cleaned).strip()
    return cleaned
