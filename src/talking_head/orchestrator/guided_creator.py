"""Contextual Guided Character Creator prompt builders and lenient XML parsers."""

from __future__ import annotations

import math
import re
from typing import Any

from talking_head.audio_dsp import VALID_VOICE_FX
from talking_head.clients.heylook import sanitize_steering_weights
from talking_head.clients.tts import sanitize_prosody_weights
from talking_head.prompts import (
    KNOWN_TTS_SPEAKER_HINTS,
    build_guided_followup_message,
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:xml|html|markdown|text)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}
_NUMBERED_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+[.)\]])\s*(.+)$")
_QUOTED_LINE_RE = re.compile(r'"([^"\n]{4,140})"')

_DEFAULT_DIMENSIONS: tuple[str, ...] = (
    "persona_and_dynamic",
    "world_and_quirks",
    "voice_and_delivery",
    "conversation_hooks",
)

_DIMENSION_FALLBACKS: dict[str, dict[str, Any]] = {
    "persona_and_dynamic": {
        "lead": "Before I build the first draft, let's lock in how this character treats the caller.",
        "prompt": "What kind of energy should they bring the moment the call connects?",
        "options": [
            ("Warm confidant", "Relaxed, welcoming, and quick to tease gently like an old friend"),
            ("Playful whirlwind", "High-energy, theatrical, and always ready with a wild tangent"),
            ("Dry deadpan", "Calm, understated wit with surprisingly sharp comedic timing"),
        ],
    },
    "world_and_quirks": {
        "lead": "Let's give their world and habits a memorable signature.",
        "prompt": "What quirk or obsession keeps popping up in how they see the world?",
        "options": [
            ("Collector of oddities", "Always tying everyday chat back to bizarre trinkets or tall tales"),
            ("Secret perfectionist", "Fussing charmingly over tiny rituals, etiquette, or craft details"),
            ("Cosmic daydreamer", "Treating mundane errands like grand adventures or mysterious quests"),
        ],
    },
    "voice_and_delivery": {
        "lead": "Let's dial in how they actually sound out loud on a call.",
        "prompt": "Which vocal cadence and delivery style fits them best?",
        "options": [
            ("Crisp & upbeat", "Bright, nimble delivery with quick laughs and buoyant emphasis"),
            ("Warm & unhurried", "Grounded, cozy cadence that leans in and takes its time"),
            ("Theatrical & textured", "Expressive rises and drops, dramatic pauses, and colorful inflection"),
        ],
    },
    "conversation_hooks": {
        "lead": "One last nudge on what you'll actually talk about together.",
        "prompt": "What should they love steering the conversation toward?",
        "options": [
            ("Games & rapid riffs", "Playing quick word games, hypotheticals, and playful debates"),
            ("Stories & curiosity", "Trading vivid stories and asking unexpected follow-up questions"),
            ("Cozy check-ins", "Swapping daily wins, comfort rituals, and light-hearted advice"),
        ],
    },
}


def strip_code_fences(raw_text: str) -> str:
    """Unwrap markdown ```xml ... ``` fences when a model wraps tagged output."""
    text = (raw_text or "").strip()
    m = _CODE_FENCE_RE.match(text)
    return m.group(1).strip() if m else text


def _extract_tag(text: str, tag: str) -> str:
    pat = _TAG_RE_CACHE.get(tag)
    if pat is None:
        pat = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.IGNORECASE | re.DOTALL)
        _TAG_RE_CACHE[tag] = pat
    m = pat.search(text)
    return m.group(1).strip() if m else ""


def _split_option_pair(raw: str, fallback_idx: int) -> tuple[str, str]:
    clean = re.sub(r"\*\*|__", "", raw or "").strip()
    clean = re.sub(r"^\[?\d+\]?[.):\-\s]+", "", clean).strip()
    if ":" in clean:
        head, tail = clean.split(":", 1)
        label = head.strip(" -—:")
        detail = tail.strip()
        if label and detail:
            return label[:60], detail[:180]
    if " — " in clean or " - " in clean:
        sep = " — " if " — " in clean else " - "
        head, tail = clean.split(sep, 1)
        if head.strip() and tail.strip():
            return head.strip()[:60], tail.strip()[:180]
    words = clean.split()
    label = " ".join(words[:3]).strip(" .,:;") or f"Option {fallback_idx}"
    return label[:60], clean[:180] or "Explore this creative direction."


def parse_guided_question(
    raw_text: str,
    *,
    step: int,
    max_steps: int,
    has_portrait: bool = False,
    has_voice_clip: bool = False,
    idea: str = "",
    name_hint: str = "",
    covered_dimensions: list[str] | None = None,
) -> dict[str, Any]:
    """Leniently parse one contextual question + 3 options (or `<status>ready</status>`)."""
    text = strip_code_fences(raw_text)
    status_val = _extract_tag(text, "status").lower()
    is_ready_tag = status_val == "ready" or bool(re.search(r"<\s*ready\s*/?\s*>", text, re.IGNORECASE))
    if is_ready_tag and step > 1:
        return {"ready": True, "dimension": "", "lead": "", "prompt": "", "options": []}

    used_dims = {str(d).strip().lower() for d in (covered_dimensions or []) if str(d).strip()}
    parsed_dim = _extract_tag(text, "dimension").lower().strip()
    fallback_dim = next(
        (d for d in _DEFAULT_DIMENSIONS if d not in used_dims),
        _DEFAULT_DIMENSIONS[(max(1, step) - 1) % len(_DEFAULT_DIMENSIONS)],
    )
    dimension = parsed_dim if parsed_dim else fallback_dim
    fb = _DIMENSION_FALLBACKS.get(dimension) or _DIMENSION_FALLBACKS[fallback_dim]

    lead = _extract_tag(text, "lead")
    if not lead:
        who = name_hint.strip() or "this character"
        if step == 1 and has_portrait and not idea.strip():
            lead = f"I took a look at {who}'s portrait! Give me a little direction and I'll build the full profile."
        elif step == 1 and has_voice_clip and not idea.strip():
            lead = f"I listened to the speech sample for {who}. Help me shape their vibe, or skip anytime."
        elif step == 1:
            lead = "Before I build the full Character Studio draft, I'd love a little more direction! Skip anytime and I'll infer the rest."
        else:
            lead = fb["lead"]

    question = _extract_tag(text, "question")
    if not question:
        for line in text.splitlines():
            s = line.strip()
            if s.endswith("?") and not s.startswith("<"):
                question = re.sub(r"^\*\*|\*\*$", "", s).strip()
                break
    if not question:
        question = fb["prompt"]

    options: list[dict[str, Any]] = []
    seen_labels: set[str] = set()

    def _add_opt(label: str, detail: str) -> None:
        clean_label = re.sub(r"\s+", " ", label or "").strip()
        clean_detail = re.sub(r"\s+", " ", detail or "").strip()
        if not clean_label:
            return
        low = clean_label.lower()
        if low in seen_labels:
            return
        seen_labels.add(low)
        options.append(
            {
                "index": len(options) + 1,
                "label": clean_label[:64],
                "detail": clean_detail[:200] or clean_label,
            }
        )

    for idx in (1, 2, 3):
        lbl = _extract_tag(text, f"option_{idx}_label")
        det = _extract_tag(text, f"option_{idx}_detail")
        if lbl:
            _add_opt(lbl, det or lbl)
        else:
            combined = _extract_tag(text, f"option_{idx}")
            if combined:
                _add_opt(*_split_option_pair(combined, idx))

    if len(options) < 3:
        for m in re.finditer(r"<option(?:\s+[^>]*)?>\s*(.*?)\s*</option>", text, re.IGNORECASE | re.DOTALL):
            _add_opt(*_split_option_pair(m.group(1), len(options) + 1))
            if len(options) >= 3:
                break

    if len(options) < 3:
        for line in text.splitlines():
            if line.strip().startswith("<"):
                continue
            nm = _NUMBERED_LINE_RE.match(line)
            if nm:
                _add_opt(*_split_option_pair(nm.group(1), len(options) + 1))
                if len(options) >= 3:
                    break

    for fb_label, fb_detail in fb["options"]:
        if len(options) >= 3:
            break
        _add_opt(fb_label, fb_detail)

    return {
        "ready": False,
        "dimension": dimension,
        "lead": lead,
        "prompt": question,
        "options": options[:3],
        "step": step,
        "max_steps": max_steps,
    }


def _render_question_as_assistant_turn(q: dict[str, Any]) -> str:
    """Compact XML representation of a previously asked question for multi-turn KV prefix stability."""
    lines = [
        "<status>ask</status>",
        f"<dimension>{q.get('dimension') or 'persona_and_dynamic'}</dimension>",
        f"<lead>{q.get('lead') or ''}</lead>",
        f"<question>{q.get('prompt') or ''}</question>",
    ]
    for idx, opt in enumerate(q.get("options") or [], start=1):
        lines.append(f"<option_{idx}_label>{opt.get('label') or ''}</option_{idx}_label>")
        lines.append(f"<option_{idx}_detail>{opt.get('detail') or ''}</option_{idx}_detail>")
    return "\n".join(lines)


def build_guided_question_messages(
    *,
    seed_message: str,
    qa_history: list[dict[str, Any]],
    aligned_portrait_b64: str | None,
    max_questions: int,
) -> list[dict[str, Any]]:
    """Build multi-turn messages with Turn-0 portrait pinned so heylook APC + ViT cache stay warm."""
    first_user: dict[str, Any] = {"role": "user", "content": seed_message}
    if aligned_portrait_b64:
        first_user["image_b64"] = aligned_portrait_b64
    messages: list[dict[str, Any]] = [first_user]

    answered = [
        item
        for item in (qa_history or [])
        if isinstance(item, dict) and str(item.get("answer") or "").strip()
    ]
    covered: list[str] = []
    for idx, item in enumerate(answered, start=1):
        dim = str(item.get("dimension") or "").strip()
        if dim and dim not in covered:
            covered.append(dim)
        messages.append(
            {
                "role": "assistant",
                "content": _render_question_as_assistant_turn(
                    {
                        "dimension": dim,
                        "lead": item.get("lead") or "",
                        "prompt": item.get("question") or "",
                        "options": item.get("options") or [],
                    }
                ),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": build_guided_followup_message(
                    answer=str(item.get("answer") or ""),
                    step_completed=idx,
                    max_questions=max_questions,
                    covered_dimensions=covered,
                ),
            }
        )
    return messages


def _parse_bool_tag(raw: str, *, default: bool) -> bool:
    low = (raw or "").strip().lower()
    if low in ("true", "yes", "1", "on"):
        return True
    if low in ("false", "no", "0", "off"):
        return False
    return default


def _infer_name(idea: str, name_hint: str, qa_history: list[dict[str, Any]]) -> str:
    if name_hint.strip():
        return name_hint.strip()[:60]
    for source in (idea, *(str(q.get("answer") or "") for q in qa_history)):
        m = re.search(r"\b(?:named|called)\s+([A-Z][A-Za-z0-9'_-]+(?:\s+[A-Z][A-Za-z0-9'_-]+)?)", source or "")
        if m:
            return m.group(1).strip()[:60]
    words = [w.strip(".,!?:;\"'") for w in (idea or "").split()]
    nounish = [w for w in words if len(w) > 2 and w.isalpha() and w.lower() not in {"the", "and", "with", "who", "that", "for", "from", "into", "about", "a", "an"}]
    if nounish:
        return " ".join(w.capitalize() for w in nounish[:2])[:60]
    return "Nova Vale"


def _derive_badge(name: str, idea: str, tags: list[str]) -> str:
    candidate = ""
    real_tags = [t for t in tags if str(t).strip().lower() != "guided"]
    if real_tags:
        candidate = real_tags[0].replace("-", " ").upper()
    elif idea.strip():
        words = [w.strip(".,!?:;\"'") for w in idea.split() if len(w.strip(".,!?:;\"'")) > 2]
        stop = {"who", "that", "with", "from", "this", "very", "really", "always", "never", "and", "the"}
        picked = [w.upper() for w in words if w.lower() not in stop and w.isalpha()]
        if picked:
            candidate = " ".join(picked[:2])
    if not candidate:
        candidate = name.split()[0].upper() if name.strip() else "LIVE"
    candidate = re.sub(r"[^A-Z0-9 ]+", "", candidate).strip()[:14] or "LIVE"
    return f"{candidate} · LIVE"


def _pick_best_speaker(
    raw_voice: str,
    available_speakers: list[str],
    *,
    clue_text: str,
) -> str:
    pool = [str(s).strip() for s in available_speakers if str(s).strip()]
    if not pool:
        pool = list(KNOWN_TTS_SPEAKER_HINTS.keys())
    by_lower = {s.lower(): s for s in pool}
    clean = (raw_voice or "").strip()
    if clean and clean.lower() != "default" and clean.lower() in by_lower:
        return by_lower[clean.lower()]

    low = clue_text.lower()
    female_hits = sum(1 for tok in ("she ", "her ", "woman", "female", "lady", "girl", "grandma", "sister", "queen", "witch", "aunt") if tok in f" {low} ")
    male_hits = sum(1 for tok in ("he ", "his ", "man", "male", "guy", "boy", "grandpa", "brother", "king", "pirate", "uncle") if tok in f" {low} ")
    elder_hits = any(tok in low for tok in ("elder", "old", "grandfather", "grandmother", "seasoned", "ancient", "wise"))
    bright_hits = any(tok in low for tok in ("bright", "playful", "bubbly", "peppy", "energetic", "fast", "lively"))

    if female_hits > male_hits:
        preferred = ["serena", "vivian", "sohee", "ono_anna"] if not bright_hits else ["vivian", "ono_anna", "serena", "sohee"]
    elif elder_hits:
        preferred = ["uncle_fu", "dylan", "ryan", "serena"]
    elif bright_hits:
        preferred = ["aiden", "eric", "ryan", "vivian"]
    else:
        preferred = ["ryan", "aiden", "dylan", "serena", "eric"]

    for cand in preferred:
        if cand in by_lower:
            return by_lower[cand]
    return pool[0]


def _normalize_tags(raw_tags: str, idea: str, qa_history: list[dict[str, Any]]) -> list[str]:
    out: list[str] = ["guided"]
    seen: set[str] = {"guided"}
    for part in re.split(r"[,;\n]+", raw_tags or ""):
        slug = re.sub(r"[^a-z0-9_-]+", "-", part.strip().lower()).strip("-_")
        if slug and slug not in seen:
            seen.add(slug)
            out.append(slug[:24])
            if len(out) >= 5:
                break
    if len(out) < 3:
        stop = {"character", "voice", "caller", "always", "really", "about", "their", "with", "that", "from", "this", "make", "like"}
        combined = " ".join([idea, *(str(q.get("answer") or "") for q in qa_history)]).lower()
        for tok in re.findall(r"[a-z]{4,14}", combined):
            if tok not in stop and tok not in seen:
                seen.add(tok)
                out.append(tok)
                if len(out) >= 4:
                    break
    return out


def _normalize_starter_hooks(
    raw_hooks: str,
    *,
    name: str,
    idea: str,
    qa_history: list[dict[str, Any]],
) -> list[str]:
    hooks: list[str] = []
    seen: set[str] = set()
    for line in (raw_hooks or "").splitlines():
        clean = re.sub(r"^\s*(?:[-*]|\d+[.)\]])\s*", "", line).strip().strip('"')
        if len(clean) >= 4 and clean.lower() not in seen:
            seen.add(clean.lower())
            hooks.append(clean[:140])
            if len(hooks) >= 3:
                break
    answered_snippets = [
        str(q.get("answer") or "").strip()
        for q in qa_history
        if isinstance(q, dict) and str(q.get("answer") or "").strip()
    ]
    fallbacks = [
        f"Ask {name} what they're up to right now",
        answered_snippets[0][:100] if answered_snippets else (idea.strip()[:100] or f"Swap a quick story with {name}"),
        f"Challenge {name} to a playful game or riff",
    ]
    for fb in fallbacks:
        if len(hooks) >= 3:
            break
        clean = fb.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            hooks.append(clean[:140])
    return hooks[:3]


def parse_axis_weights(raw: str) -> dict[str, float]:
    """Parse `axis=0.4, other: -0.2` pairs from a free-form XML tag."""
    clean = (raw or "").strip()
    if not clean or clean.lower() in ("none", "neutral", "off", "default", "n/a"):
        return {}
    out: dict[str, float] = {}
    for part in re.split(r"[,;\n]+", clean):
        item = part.strip()
        if not item:
            continue
        sep = "=" if "=" in item else (":" if ":" in item else None)
        if sep is None:
            continue
        k, v = item.split(sep, 1)
        axis = k.strip().lower()
        try:
            fv = float(v.strip())
        except ValueError:
            continue
        if axis and math.isfinite(fv):
            out[axis] = fv
    return out


_parse_axis_weights = parse_axis_weights


def _infer_prosody_weights(
    clue_text: str,
    allowed_axes: list[str],
    *,
    weight_min: float = -2.0,
    weight_max: float = 2.0,
    max_axes: int = 16,
) -> dict[str, float]:
    """Derive a safe, non-flat baseline prosody blend from character tone when axes exist."""
    if not allowed_axes:
        return {}
    low = clue_text.lower()
    raw: dict[str, float] = {}
    if any(k in low for k in ("excited", "eager", "lively", "energetic", "jittery", "hyper", "brisk")):
        raw["energetic"] = 0.35
    if any(k in low for k in ("urgent", "nervous", "frantic", "anxious", "panicked", "desperate")):
        raw["urgent"] = 0.25
    if any(k in low for k in ("playful", "funny", "witty", "teasing", "amused", "impostor", "cheeky")):
        raw["amused"] = 0.3
    if any(k in low for k in ("whisper", "hushed", "secret", "stealth", "quiet")):
        raw["whisper"] = 0.4
    if any(k in low for k in ("serious", "stern", "strict", "stoic", "deadpan", "gruff")):
        raw["stern"] = 0.35
    if any(k in low for k in ("gentle", "tender", "sweet", "soothing", "caring", "cozy")):
        raw["tender"] = 0.25
    if any(k in low for k in ("warm", "friendly", "welcoming", "kind", "sunny", "cheerful")):
        raw["warm"] = 0.25 if ("amused" in raw or "tender" in raw) else 0.35
    if not raw:
        raw["warm"] = 0.25
    # Cap correlated pairs <= 0.65 combined weight.
    for a, b in (("warm", "amused"), ("warm", "tender"), ("whisper", "tender")):
        if a in raw and b in raw and (raw[a] + raw[b]) > 0.65:
            scale = 0.65 / (raw[a] + raw[b])
            raw[a] = round(raw[a] * scale, 2)
            raw[b] = round(raw[b] * scale, 2)
    return sanitize_prosody_weights(
        raw,
        allowed_axes=allowed_axes,
        weight_min=max(weight_min, -0.8),
        weight_max=min(weight_max, 0.8),
        max_axes=max_axes,
    )


def _infer_steering_weights(
    clue_text: str,
    allowed_axes: list[str],
    *,
    weight_min: float = -2.0,
    weight_max: float = 2.0,
) -> dict[str, float]:
    """Derive subtle decode-time LLM steering weights in ±0.3..0.6 when axes exist."""
    if not allowed_axes:
        return {}
    low = clue_text.lower()
    raw: dict[str, float] = {}
    if any(k in low for k in ("playful", "funny", "goofy", "silly", "witty", "impostor", "pirate", "comedy")):
        raw["playful"] = 0.5
    if any(k in low for k in ("warm", "kind", "friendly", "gentle", "cozy", "wholesome")):
        raw["warm"] = 0.35
    if any(k in low for k in ("skeptical", "suspicious", "detective", "dry", "cynical", "dubious")):
        raw["skeptical"] = 0.4
    if any(k in low for k in ("teacher", "mentor", "curious", "question", "coach", "riddle")):
        raw["socratic"] = 0.35
    if any(k in low for k in ("direct", "brisk", "no-nonsense", "captain", "sharp", "blunt")):
        raw["direct"] = 0.35
    if any(k in low for k in ("terse", "concise", "brief", "short")):
        raw["concise"] = 0.35
    if not raw:
        raw["warm"] = 0.3
        raw["playful"] = 0.3
    return sanitize_steering_weights(
        raw,
        allowed_axes=allowed_axes,
        weight_min=max(weight_min, -1.0),
        weight_max=min(weight_max, 1.0),
    )


def parse_guided_synthesis(
    raw_text: str,
    *,
    idea: str,
    name_hint: str = "",
    qa_history: list[dict[str, Any]] = (),
    available_speakers: list[str] = (),
    voice_clone_available: bool = False,
    voice_design_available: bool = False,
    has_portrait: bool = False,
    has_voice_clip: bool = False,
    use_voice_clip: bool = False,
    mirror_fallback_summary: str = "",
    prosody_axes: list[str] = (),
    prosody_bounds: tuple[float, float, int] = (-2.0, 2.0, 16),
    steering_axes: list[str] = (),
    steering_bounds: tuple[float, float] = (-2.0, 2.0),
) -> dict[str, Any]:
    """Parse and guarantee 100% populated Character Studio fields from guided synthesis output."""
    text = strip_code_fences(raw_text)
    qa_list = [q for q in (qa_history or []) if isinstance(q, dict)]

    name = _extract_tag(text, "name") or _infer_name(idea, name_hint, qa_list)
    name = name[:80].strip()

    system_prompt = _extract_tag(text, "system_prompt")
    if not system_prompt:
        answers_line = "; ".join(
            str(q.get("answer") or "").strip()
            for q in qa_list
            if str(q.get("answer") or "").strip()
        )
        core = idea.strip() or "a quick-witted, memorable friend on a video call"
        extra = f" You especially lean into: {answers_line}." if answers_line else ""
        system_prompt = (
            f"You are {name}, {core}. You jump into every video call ready to riff, react warmly, "
            f"and keep the conversation lively and grounded in who you are.{extra}\n\n"
            "You sound natural, expressive, and genuinely curious about the caller. You bring up "
            "colorful details from your own world without lecturing, and you match the caller's energy.\n\n"
            'You sound like this:\n'
            '"Oh, you called at the exact right moment—wait till you hear this."\n'
            '"Haha, okay, I respect the boldness. Walk me through your plan."\n'
            '"Deal, let\'s try it your way first and see what happens."'
        )
    elif not system_prompt.lower().startswith("you are"):
        system_prompt = f"You are {name}. {system_prompt}"

    tags = _normalize_tags(_extract_tag(text, "tags"), idea, qa_list)

    tagline = _extract_tag(text, "tagline")
    if not tagline:
        first_sentence = re.split(r"(?<=[.!?])\s+", system_prompt.replace("\n", " "))[0].strip()
        tagline = (idea.strip() or first_sentence)[:140]
        if len(tagline) < 8:
            tagline = f"Live video calls with {name}."

    badge = _extract_tag(text, "badge").upper().strip()
    if not badge or badge in ("CUSTOM · LIVE", "CUSTOM LIVE", "LIVE"):
        badge = _derive_badge(name, idea, tags)
    else:
        badge = badge[:24]

    greeting = _extract_tag(text, "greeting").strip().strip('"')
    if not greeting:
        qm = _QUOTED_LINE_RE.search(system_prompt)
        greeting = qm.group(1).strip() if qm else f"Hey there! It's {name}—good to see you on the line!"

    appearance_summary = _extract_tag(text, "appearance_summary")
    if not appearance_summary:
        if has_portrait and mirror_fallback_summary.strip():
            appearance_summary = mirror_fallback_summary.strip()
        elif has_portrait:
            appearance_summary = (
                f"You appear on the video call with the distinctive look and expression shown in {name}'s portrait. "
                "Your outfit and posture reflect your character's everyday style."
            )
        else:
            clue = idea.strip() or system_prompt.splitlines()[0]
            appearance_summary = (
                f"You look every bit the part of {name}—{clue[:90].rstrip('. ')}. "
                "Your expression is lively and engaged on camera."
            )

    show_own_portrait = _parse_bool_tag(_extract_tag(text, "show_own_portrait"), default=True)
    dumb_mode = _parse_bool_tag(_extract_tag(text, "dumb_mode"), default=False)

    clue_for_voice = f"{name}\n{idea}\n{system_prompt}\n{appearance_summary}"
    voice = _pick_best_speaker(_extract_tag(text, "voice"), list(available_speakers or []), clue_text=clue_for_voice)

    raw_source = _extract_tag(text, "voice_source").lower().strip()
    if has_voice_clip and use_voice_clip and voice_clone_available:
        voice_source = "clone"
    elif raw_source == "design" and voice_design_available and voice_clone_available:
        voice_source = "design"
    else:
        voice_source = "builtin"

    tts_instruct = _extract_tag(text, "tts_instruct")
    voice_design_description = _extract_tag(text, "voice_design_description")
    if not tts_instruct and voice_design_description:
        tts_instruct = voice_design_description
    if not tts_instruct:
        hint = KNOWN_TTS_SPEAKER_HINTS.get(voice.lower(), "warm, expressive conversational voice")
        tts_instruct = f"Speak with a {hint}, clear pacing, and lively character energy."
    if not voice_design_description:
        voice_design_description = tts_instruct

    speech_speed = 1.0
    raw_spd = _extract_tag(text, "speech_speed")
    if raw_spd:
        try:
            spd_f = float(raw_spd)
            if math.isfinite(spd_f):
                speech_speed = round(max(0.75, min(1.35, spd_f)), 2)
        except ValueError:
            pass

    speech_pitch = 0.0
    raw_pitch = _extract_tag(text, "speech_pitch_semitones")
    if raw_pitch:
        try:
            p_f = float(raw_pitch)
            if math.isfinite(p_f):
                speech_pitch = round(max(-6.0, min(6.0, p_f)), 1)
        except ValueError:
            pass

    raw_fx = _extract_tag(text, "voice_fx_preset").lower().strip()
    voice_fx_preset = raw_fx if raw_fx in VALID_VOICE_FX else "none"

    clue_all = f"{clue_for_voice}\n{tts_instruct}"
    p_lo, p_hi, p_cap = prosody_bounds
    p_list = [str(a).strip() for a in (prosody_axes or ()) if str(a).strip()]
    parsed_prosody = _parse_axis_weights(_extract_tag(text, "tts_prosody"))
    tts_prosody = sanitize_prosody_weights(
        parsed_prosody,
        allowed_axes=p_list if p_list else None,
        weight_min=max(p_lo, -1.0),
        weight_max=min(p_hi, 1.0),
        max_axes=p_cap,
    )
    if not tts_prosody and p_list:
        tts_prosody = _infer_prosody_weights(
            clue_all, p_list, weight_min=p_lo, weight_max=p_hi, max_axes=p_cap
        )

    s_lo, s_hi = steering_bounds
    s_list = [str(a).strip() for a in (steering_axes or ()) if str(a).strip()]
    parsed_steering = _parse_axis_weights(_extract_tag(text, "llm_steering"))
    llm_steering = sanitize_steering_weights(
        parsed_steering,
        allowed_axes=s_list if s_list else None,
        weight_min=max(s_lo, -1.2),
        weight_max=min(s_hi, 1.2),
    )
    if not llm_steering and s_list:
        llm_steering = _infer_steering_weights(
            clue_all, s_list, weight_min=s_lo, weight_max=s_hi
        )

    llm_temperature: float
    raw_temp = _extract_tag(text, "llm_temperature")
    parsed_temp: float | None = None
    if raw_temp:
        try:
            tf = float(raw_temp)
            if math.isfinite(tf):
                parsed_temp = round(max(0.3, min(1.3, tf)), 2)
        except ValueError:
            pass
    if parsed_temp is not None:
        llm_temperature = parsed_temp
    elif dumb_mode or any(k in clue_all.lower() for k in ("chaotic", "quirky", "absurd", "whirlwind", "goofy")):
        llm_temperature = 1.05
    elif any(k in clue_all.lower() for k in ("serious", "calm", "stoic", "grounded", "stern")):
        llm_temperature = 0.75
    else:
        llm_temperature = 0.9

    default_dyn = not any(k in clue_all.lower() for k in ("monotone", "deadpan", "robotic", "emotionless"))
    dynamic_emotion_instruct = _parse_bool_tag(
        _extract_tag(text, "dynamic_emotion_instruct"), default=default_dyn
    )

    starter_hooks = _normalize_starter_hooks(
        _extract_tag(text, "starter_hooks"),
        name=name,
        idea=idea,
        qa_history=qa_list,
    )

    summary = _extract_tag(text, "summary")
    if not summary:
        summary = f"Built {name} ({badge}) with {voice_source} voice and full Character Studio profile."

    return {
        "name": name,
        "tagline": tagline,
        "badge": badge,
        "greeting": greeting,
        "system_prompt": system_prompt,
        "appearance_summary": appearance_summary,
        "show_own_portrait": show_own_portrait,
        "dumb_mode": dumb_mode,
        "voice_source": voice_source,
        "voice": voice,
        "voice_design_description": voice_design_description[:512],
        "tts_instruct": tts_instruct[:512],
        "speech_speed": speech_speed,
        "speech_pitch_semitones": speech_pitch,
        "voice_fx_preset": voice_fx_preset,
        "tts_prosody": tts_prosody,
        "llm_steering": llm_steering,
        "llm_temperature": llm_temperature,
        "dynamic_emotion_instruct": dynamic_emotion_instruct,
        "tags": tags,
        "starter_hooks": starter_hooks,
        "summary": summary,
    }
