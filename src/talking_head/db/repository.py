"""Relational repository for profiles, versioned characters, memories, bundles, and turn telemetry."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import tomllib

from talking_head.audio_dsp import VALID_VOICE_FX
from talking_head.db.blobs import BlobStore
from talking_head.db.bundles import safe_bundle_path
from talking_head.db.database import Database, utc_now_iso
from talking_head.prompts import is_app_system_preset_name
from talking_head.protocol import DEFAULT_PERSONAS, Persona, TurnMetrics
from talking_head.telemetry import latency_summary

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_UNSET = object()

VALID_VERSION_ORIGINS = frozenset(
    {
        "builtin_seed",
        "builtin_update",
        "builtin_update_kept_other",
        "builtin_update_kept_style",
        "user_edit",
        "voice_clone",
        "voice_design",
        "bundle_import",
        "preset_sync",
        "mirror_pass",
        "voice_repair",
    }
)

VALID_VOICE_SOURCES = frozenset({"builtin", "recorded_clone", "voice_design", "external"})

# Keys promoted out of `extras_json` into first-class `character_versions` columns.
_PROMOTED_EXTRAS_KEYS = frozenset(
    {
        "appearance_summary",
        "show_own_portrait",
        "dumb_mode",
        "voice_source",
        "voice_design_description",
        "voice_design_prompt",
        "dynamic_emotion_instruct",
        "dynamic_mood_enabled",
    }
)

# Change notes that mark a character version as a shipped built-in sheet (kept for UX & bundle compat).
_SEED_NOTE = "Seeded built-in persona"
_SHEET_UPDATE_NOTE = "Updated built-in character sheet"
_SHIPPED_SHEET_NOTES = frozenset({_SEED_NOTE, _SHEET_UPDATE_NOTE})
_SHEET_UPDATE_KEPT_NOTE = "Updated built-in character sheet, kept your other changes"
_PERSONA_UPDATE_KEPT_NOTE = "Updated built-in character instructions, kept your speaking style"

# Structured v2 origin sets for built-in baseline tracking.
_SHIPPED_SHEET_ORIGINS = frozenset({"builtin_seed", "builtin_update"})
_SHEET_BASELINE_ORIGINS = _SHIPPED_SHEET_ORIGINS | frozenset({"builtin_update_kept_other"})
_PERSONA_BASELINE_ORIGINS = _SHEET_BASELINE_ORIGINS | frozenset({"builtin_update_kept_style"})

_ALLOWED_INPUT_KINDS = frozenset(
    {
        "manual",
        "text",
        "photo",
        "video",
        "audio",
        "mixed",
        "webcam_snap",
        "mp4_clip",
        "fork",
        "toml_import",
        "builtin",
    }
)


def _voice_mode_for_source(voice_source: str) -> str:
    src = str(voice_source or "builtin")
    if src == "builtin":
        return "custom_voice"
    if src == "external":
        return "external"
    return "cloned_voice"


def _resolve_voice_source(
    *,
    voice_mode: str | None = None,
    raw_voice_source: Any = None,
    voice_design_prompt: str = "",
) -> str:
    raw_src = str(raw_voice_source or "").strip().lower()
    if raw_src in VALID_VOICE_SOURCES:
        return raw_src
    mode = str(voice_mode or "").strip().lower()
    if mode == "external":
        return "external"
    if mode == "custom_voice":
        return "builtin"
    if mode == "cloned_voice":
        if raw_src in ("description", "voice_design"):
            return "voice_design"
        if raw_src in ("recording", "recorded_clone"):
            return "recorded_clone"
        if str(voice_design_prompt or "").strip():
            return "voice_design"
        return "recorded_clone"
    if raw_src == "description":
        return "voice_design"
    if raw_src == "recording":
        return "recorded_clone"
    return "builtin"


def _sheet_of(row: Any) -> tuple[str, str, str, str, str]:
    """The fields a shipped sheet owns: name, tagline, badge, instructions and speaking style."""
    return (
        str(row["name"] or "").strip(),
        str(row["tagline"] or "").strip(),
        str(row["badge"] or "").strip(),
        str(row["system_prompt"] or "").strip(),
        str(row["tts_instruct"] or "").strip(),
    )


def _newest_version_with_origins(
    conn: Any, character_id: str, origins: frozenset[str]
) -> Any:
    ordered = sorted(origins)
    marks = ",".join("?" for _ in ordered)
    return conn.execute(
        f"""
        SELECT name, tagline, badge, system_prompt, tts_instruct
        FROM character_versions
        WHERE character_id = ? AND origin IN ({marks})
        ORDER BY version_num DESC LIMIT 1
        """,
        (character_id, *ordered),
    ).fetchone()


def _builtin_sheet_state(conn: Any, character_id: str, active: Any) -> tuple[bool, bool]:
    """Whether a built-in's persona, and its speaking style, are still what the app wrote."""
    if str(active["origin"] or "") in _SHIPPED_SHEET_ORIGINS:
        return True, True
    sheet = _sheet_of(active)
    persona_base = _newest_version_with_origins(conn, character_id, _PERSONA_BASELINE_ORIGINS)
    persona_unedited = persona_base is not None and sheet[:4] == _sheet_of(persona_base)[:4]
    style_base = _newest_version_with_origins(conn, character_id, _SHEET_BASELINE_ORIGINS)
    style_unedited = (
        persona_unedited and style_base is not None and sheet[4] == _sheet_of(style_base)[4]
    )
    return persona_unedited, style_unedited


class ConflictError(RuntimeError):
    """Raised on optimistic-concurrency row_version mismatch (HTTP 409)."""


class NotFoundError(KeyError):
    """Raised when a requested entity does not exist (HTTP 404)."""


def _slugify(raw: str) -> str:
    slug = _SLUG_RE.sub("-", raw.strip().lower()).strip("-_")
    return slug or f"char-{uuid.uuid4().hex[:6]}"


def _parse_bundle_finite_float(
    raw: Any, *, field: str, default: float, lo: float, hi: float
) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Invalid {field}: expected a finite number")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Invalid {field}: must be a finite number")
    return max(lo, min(hi, val))


def _build_fts_prefix_query(query: str) -> str | None:
    """Convert arbitrary search text into a safe FTS5 prefix expression."""
    tokens = re.findall(r"[0-9A-Za-z_]+", query.strip())
    if not tokens:
        return None
    return " ".join(f'"{tok}"*' for tok in tokens[:8])


def _json_loads_safe(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _clean_tts_prosody(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for k, val in raw.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            out[str(k)] = round(float(val), 4)
    return out


def _clean_tts_sampling(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    from talking_head.clients.tts import TTS_OVERRIDE_KEYS

    out: dict[str, Any] = {}
    for k in TTS_OVERRIDE_KEYS:
        if k in raw and raw[k] is not None:
            out[k] = raw[k]
    return out


def _clean_float_or_none(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return float(raw)
    return None


def _clean_custom_extras(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): v
        for k, v in raw.items()
        if k not in _PROMOTED_EXTRAS_KEYS and v is not None
    }


def canonical_version_content_sha256(
    *,
    name: str,
    tagline: str,
    badge: str,
    greeting: str,
    system_prompt: str,
    appearance_summary: str,
    show_own_portrait: bool,
    dumb_mode: bool,
    llm_temperature: float | None,
    primary_portrait_sha256: str | None,
    voice_source: str,
    voice_id: str,
    voice_ref_sha256: str | None,
    voice_ref_text: str,
    voice_design_prompt: str,
    tts_instruct: str,
    tts_prosody: dict[str, float],
    tts_sampling: dict[str, Any],
    dynamic_mood_enabled: bool | None,
    speech_speed: float,
    speech_pitch_semitones: float,
    voice_fx_preset: str,
    starter_hooks: list[str],
    custom_extras: dict[str, Any],
    poses: list[tuple[str, str, dict[str, Any] | str, int]],
) -> str:
    """Compute a deterministic SHA-256 over all version-owned character fields and poses."""
    norm_poses: list[list[Any]] = []
    for pkey, bsha, crop, sorder in poses:
        crop_obj = _json_loads_safe(crop, {}) if isinstance(crop, str) else (crop or {})
        norm_poses.append(
            [
                int(sorder),
                str(pkey),
                str(bsha),
                json.dumps(crop_obj if isinstance(crop_obj, dict) else {}, sort_keys=True, ensure_ascii=False),
            ]
        )
    norm_poses.sort(key=lambda item: (item[0], item[1]))
    payload = {
        "name": str(name).strip(),
        "tagline": str(tagline).strip(),
        "badge": str(badge).strip(),
        "greeting": str(greeting).strip(),
        "system_prompt": str(system_prompt),
        "appearance_summary": str(appearance_summary).strip(),
        "show_own_portrait": bool(show_own_portrait),
        "dumb_mode": bool(dumb_mode),
        "llm_temperature": round(float(llm_temperature), 4) if llm_temperature is not None else None,
        "primary_portrait_sha256": primary_portrait_sha256 or None,
        "voice_source": str(voice_source),
        "voice_id": str(voice_id or "default").strip() or "default",
        "voice_ref_sha256": voice_ref_sha256 or None,
        "voice_ref_text": str(voice_ref_text),
        "voice_design_prompt": str(voice_design_prompt).strip(),
        "tts_instruct": str(tts_instruct).strip(),
        "tts_prosody": {str(k): round(float(v), 4) for k, v in sorted(tts_prosody.items())},
        "tts_sampling": tts_sampling,
        "dynamic_mood_enabled": (
            bool(dynamic_mood_enabled) if isinstance(dynamic_mood_enabled, bool) else None
        ),
        "speech_speed": round(float(speech_speed), 6),
        "speech_pitch_semitones": round(float(speech_pitch_semitones), 6),
        "voice_fx_preset": str(voice_fx_preset or "none"),
        "starter_hooks": [str(h) for h in starter_hooks],
        "custom_extras": custom_extras,
        "poses": norm_poses,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_TOML_SHORT_ESCAPES = {"\\": "\\\\", '"': '\\"', "\r": "\\r", "\n": "\\n", "\t": "\\t"}
_TOML_BASIC_UNSAFE = re.compile(r'[\\"\x00-\x1f\x7f]')
_TOML_MULTILINE_UNSAFE = re.compile(r'"+|[\\\x00-\x08\x0b-\x1f\x7f]')


def _toml_char_escape(ch: str) -> str:
    return _TOML_SHORT_ESCAPES.get(ch) or f"\\u{ord(ch):04x}"


def _toml_escape(text: str) -> str:
    escaped = _TOML_BASIC_UNSAFE.sub(lambda m: _toml_char_escape(m.group(0)), text)
    return f'"{escaped}"'


def _toml_multiline(text: str) -> str:
    """Write `text` so that a TOML reader gets back exactly `text`."""
    if "\n" not in text:
        return _toml_escape(text)

    def _fix(m: re.Match[str]) -> str:
        run = m.group(0)
        if run[0] != '"':
            return _toml_char_escape(run)
        if m.end() == len(text):
            return '\\"' * len(run)
        return "".join('\\"' if i % 3 == 2 else '"' for i in range(len(run)))

    return f'"""\n{_TOML_MULTILINE_UNSAFE.sub(_fix, text)}"""'


def _extract_version_fields_from_inputs(
    *,
    cur_ver: dict[str, Any] | None,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Resolve v2 promoted columns + non-promoted custom extras from legacy or direct inputs."""
    cur = cur_ver or {}

    name = str(updates.get("name", cur.get("name", ""))).strip()
    tagline = str(updates.get("tagline", cur.get("tagline", ""))).strip()
    badge = str(updates.get("badge", cur.get("badge", "LIVE"))).strip() or "CUSTOM · LIVE"
    greeting = str(updates.get("greeting", cur.get("greeting", ""))).strip()
    system_prompt = str(updates.get("system_prompt", cur.get("system_prompt", "")))

    primary_portrait = (
        updates["primary_portrait_sha256"]
        if "primary_portrait_sha256" in updates
        else cur.get("primary_portrait_sha256")
    )
    voice_id = str(updates.get("voice_id", cur.get("voice_id", "default"))).strip() or "default"
    voice_ref = (
        updates["voice_ref_sha256"]
        if "voice_ref_sha256" in updates
        else cur.get("voice_ref_sha256")
    )
    voice_ref_text = str(updates.get("voice_ref_text", cur.get("voice_ref_text", "")))
    speech_speed = float(updates.get("speech_speed", cur.get("speech_speed", 1.0)))
    speech_pitch = float(
        updates.get("speech_pitch_semitones", cur.get("speech_pitch_semitones", 0.0))
    )
    voice_fx = str(updates.get("voice_fx_preset", cur.get("voice_fx_preset", "none")))
    starter_hooks = list(updates.get("starter_hooks", cur.get("starter_hooks", [])) or [])

    # Promoted extras / engine_overrides merged cleanly.
    cur_extras = dict(cur.get("extras") or {})
    upd_extras = updates.get("extras") if isinstance(updates.get("extras"), dict) else {}
    merged_extras = dict(cur_extras)
    for k, val in upd_extras.items():
        if val is None:
            merged_extras.pop(k, None)
        else:
            merged_extras[k] = val

    appearance_summary = str(
        updates.get(
            "appearance_summary",
            upd_extras.get("appearance_summary", cur.get("appearance_summary", "")),
        )
        or ""
    ).strip()

    if "show_own_portrait" in updates and updates["show_own_portrait"] is not None:
        show_own_portrait = bool(updates["show_own_portrait"])
    elif "show_own_portrait" in upd_extras:
        raw_show = upd_extras["show_own_portrait"]
        show_own_portrait = True if raw_show is None else bool(raw_show)
    else:
        show_own_portrait = bool(cur.get("show_own_portrait", True))

    if "dumb_mode" in updates and updates["dumb_mode"] is not None:
        dumb_mode = bool(updates["dumb_mode"])
    elif "dumb_mode" in upd_extras:
        dumb_mode = bool(upd_extras["dumb_mode"])
    else:
        dumb_mode = bool(merged_extras.get("dumb_mode", cur.get("dumb_mode", False)))

    if "dynamic_mood_enabled" in updates:
        raw_dyn = updates["dynamic_mood_enabled"]
    elif "dynamic_emotion_instruct" in updates:
        raw_dyn = updates["dynamic_emotion_instruct"]
    elif "dynamic_mood_enabled" in upd_extras:
        raw_dyn = upd_extras["dynamic_mood_enabled"]
    elif "dynamic_emotion_instruct" in upd_extras:
        raw_dyn = upd_extras["dynamic_emotion_instruct"]
    else:
        raw_dyn = cur.get("dynamic_emotion_instruct")
    dynamic_mood_enabled: bool | None = raw_dyn if isinstance(raw_dyn, bool) else None

    if "voice_design_prompt" in updates:
        voice_design_prompt = str(updates["voice_design_prompt"] or "").strip()
    elif "voice_design_description" in updates:
        voice_design_prompt = str(updates["voice_design_description"] or "").strip()
    elif "voice_design_description" in upd_extras:
        voice_design_prompt = str(upd_extras["voice_design_description"] or "").strip()
    else:
        voice_design_prompt = str(
            merged_extras.get("voice_design_description", cur.get("voice_design_description", ""))
            or ""
        ).strip()

    # Engine overrides -> promoted tts_instruct, tts_prosody, tts_sampling, llm_temperature
    cur_ov = dict(cur.get("engine_overrides") or {})
    upd_ov = updates.get("engine_overrides") if isinstance(updates.get("engine_overrides"), dict) else {}
    merged_ov = dict(cur_ov)
    for k, val in upd_ov.items():
        if val is None:
            merged_ov.pop(k, None)
        else:
            merged_ov[k] = val

    qtts = dict(merged_ov.get("qwen3_tts") or {}) if isinstance(merged_ov.get("qwen3_tts"), dict) else {}
    if "tts_instruct" in updates:
        tts_instruct = str(updates["tts_instruct"] or "").strip()
    elif "qwen3_tts" in upd_ov:
        tts_instruct = str(qtts.get("instruct") or "").strip()
    else:
        tts_instruct = str(cur.get("tts_instruct") or "").strip()

    if "tts_prosody" in updates:
        tts_prosody = _clean_tts_prosody(updates["tts_prosody"])
    elif "tts_prosody" in upd_ov:
        tts_prosody = _clean_tts_prosody(upd_ov.get("tts_prosody"))
    else:
        tts_prosody = _clean_tts_prosody(merged_ov.get("tts_prosody", cur.get("tts_prosody")))

    if "tts_sampling" in updates:
        tts_sampling = _clean_tts_sampling(updates["tts_sampling"])
    else:
        tts_sampling = _clean_tts_sampling(qtts)

    if "llm_temperature" in updates:
        llm_temperature = _clean_float_or_none(updates["llm_temperature"])
    elif "llm" in upd_ov:
        llm_ov = upd_ov.get("llm")
        llm_temperature = _clean_float_or_none(llm_ov.get("temperature") if isinstance(llm_ov, dict) else None)
    else:
        llm_ov = merged_ov.get("llm") if isinstance(merged_ov.get("llm"), dict) else {}
        llm_temperature = _clean_float_or_none(
            llm_ov.get("temperature") if llm_ov else cur.get("llm_temperature")
        )

    cur_voice_mode = str(cur.get("voice_mode") or "").strip() or None
    voice_mode = str(updates.get("voice_mode") or cur_voice_mode or "").strip() or None

    # Voice source resolution: inherit existing voice_source whenever effective voice_mode is unchanged.
    explicit_voice_source = (
        updates.get("voice_source")
        or upd_extras.get("voice_source")
    )
    if "voice_source" in upd_extras and upd_extras["voice_source"] is None:
        explicit_voice_source = None
    elif explicit_voice_source is None and (
        "voice_mode" not in updates or voice_mode == cur_voice_mode
    ):
        explicit_voice_source = cur.get("voice_source") or merged_extras.get("voice_source")

    voice_source = _resolve_voice_source(
        voice_mode=voice_mode,
        raw_voice_source=explicit_voice_source,
        voice_design_prompt=voice_design_prompt,
    )
    if voice_source in ("builtin", "external"):
        # Clearing clone-only annotations when switching to built-in/external unless re-set explicitly.
        if (
            "voice_design_prompt" not in updates
            and "voice_design_description" not in updates
            and "voice_design_description" not in upd_extras
            and (
                updates.get("voice_source") in ("builtin", "external")
                or upd_extras.get("voice_source") in ("builtin", "external")
                or updates.get("voice_mode") == "custom_voice"
            )
        ):
            voice_design_prompt = ""

    custom_extras = _clean_custom_extras(merged_extras)

    return {
        "name": name,
        "tagline": tagline,
        "badge": badge,
        "greeting": greeting,
        "system_prompt": system_prompt,
        "appearance_summary": appearance_summary,
        "show_own_portrait": show_own_portrait,
        "dumb_mode": dumb_mode,
        "llm_temperature": llm_temperature,
        "primary_portrait_sha256": primary_portrait,
        "voice_source": voice_source,
        "voice_id": voice_id,
        "voice_ref_sha256": voice_ref,
        "voice_ref_text": voice_ref_text,
        "voice_design_prompt": voice_design_prompt,
        "tts_instruct": tts_instruct,
        "tts_prosody": tts_prosody,
        "tts_sampling": tts_sampling,
        "dynamic_mood_enabled": dynamic_mood_enabled,
        "speech_speed": speech_speed,
        "speech_pitch_semitones": speech_pitch,
        "voice_fx_preset": voice_fx,
        "starter_hooks": starter_hooks,
        "custom_extras": custom_extras,
    }


def _hydrate_version_row(row: sqlite3.Row | dict[str, Any], *, is_active: bool | None = None) -> dict[str, Any]:
    """Hydrate one `character_versions` row into the public API/test dict shape."""
    keys = set(row.keys())
    voice_source = str(row["voice_source"] or "builtin")
    voice_mode = _voice_mode_for_source(voice_source)
    tts_instruct = str(row["tts_instruct"] or "")
    tts_prosody = _clean_tts_prosody(_json_loads_safe(row["tts_prosody_json"], {}))
    tts_sampling = _clean_tts_sampling(_json_loads_safe(row["tts_sampling_json"], {}))
    llm_temperature = _clean_float_or_none(row["llm_temperature"])
    raw_dyn = row["dynamic_mood_enabled"]
    dynamic_emotion = bool(raw_dyn) if raw_dyn is not None else None
    appearance_summary = str(row["appearance_summary"] or "").strip()
    show_own_portrait = bool(row["show_own_portrait"])
    dumb_mode = bool(row["dumb_mode"])
    voice_design_prompt = str(row["voice_design_prompt"] or "").strip()

    # Synthesize backwards-compatible `engine_overrides` for callers/tests/UI.
    engine_overrides: dict[str, Any] = {}
    qtts: dict[str, Any] = dict(tts_sampling)
    if tts_instruct:
        qtts["instruct"] = tts_instruct
    if qtts:
        engine_overrides["qwen3_tts"] = qtts
    if tts_prosody:
        engine_overrides["tts_prosody"] = dict(tts_prosody)
    if llm_temperature is not None:
        engine_overrides["llm"] = {"temperature": llm_temperature}

    # Synthesize backwards-compatible `extras` from promoted columns + custom extension keys.
    custom_extras = _clean_custom_extras(_json_loads_safe(row["extras_json"], {}))
    extras: dict[str, Any] = dict(custom_extras)
    if dumb_mode:
        extras["dumb_mode"] = True
    if appearance_summary:
        extras["appearance_summary"] = appearance_summary
    if not show_own_portrait:
        extras["show_own_portrait"] = False
    if voice_source == "recorded_clone":
        extras["voice_source"] = "recording"
    elif voice_source == "voice_design":
        extras["voice_source"] = "description"
    if voice_design_prompt:
        extras["voice_design_description"] = voice_design_prompt
    if dynamic_emotion is not None:
        extras["dynamic_emotion_instruct"] = dynamic_emotion

    ver_id = row["v_id"] if "v_id" in keys else row["id"]
    out: dict[str, Any] = {
        "id": ver_id,
        "version_num": row["version_num"],
        "parent_version_id": row["parent_version_id"] if "parent_version_id" in keys else None,
        "origin": row["origin"] if "origin" in keys else "user_edit",
        "change_note": row["change_note"] if "change_note" in keys else None,
        "content_sha256": row["content_sha256"] if "content_sha256" in keys else "",
        "generator_model": row["generator_model"] if "generator_model" in keys else None,
        "created_at": (
            row["v_created_at"]
            if "v_created_at" in keys
            else (row["created_at"] if "created_at" in keys else None)
        ),
        "name": row["v_name"] if "v_name" in keys else row["name"],
        "tagline": row["v_tagline"] if "v_tagline" in keys else row["tagline"],
        "badge": row["v_badge"] if "v_badge" in keys else row["badge"],
        "greeting": row["v_greeting"] if "v_greeting" in keys else row["greeting"],
        "system_prompt": row["v_system_prompt"] if "v_system_prompt" in keys else row["system_prompt"],
        "primary_portrait_sha256": row["primary_portrait_sha256"],
        "voice_source": voice_source,
        "voice_mode": voice_mode,
        "voice_id": row["voice_id"],
        "tts_instruct": tts_instruct,
        "voice_ref_sha256": row["voice_ref_sha256"],
        "voice_ref_text": row["voice_ref_text"],
        "speech_speed": row["speech_speed"],
        "speech_pitch_semitones": row["speech_pitch_semitones"],
        "voice_fx_preset": row["voice_fx_preset"],
        "engine_overrides": engine_overrides,
        "starter_hooks": _json_loads_safe(row["starter_hooks_json"], []),
        "extras": extras,
        "appearance_summary": appearance_summary,
        "show_own_portrait": show_own_portrait,
        "dumb_mode": dumb_mode,
        "voice_design_description": voice_design_prompt,
        "tts_prosody": tts_prosody,
        "tts_sampling": tts_sampling,
        "llm_temperature": llm_temperature,
        "dynamic_emotion_instruct": dynamic_emotion,
        "dynamic_mood_enabled": dynamic_emotion,
    }
    if "character_id" in keys and "slug" not in keys:
        out["character_id"] = row["character_id"]
    if is_active is not None:
        out["is_active"] = is_active
    return out


class Repository:
    def __init__(self, db: Database, blobs: BlobStore) -> None:
        self._db = db
        self._blobs = blobs
        # Monotonic counter bumped on any memory or character memory_enabled mutation so live
        # CallSessions can cache per-turn memory lists with zero SQLite reads and zero staleness.
        self.memories_revision: int = 0

    # ── Profiles ──────────────────────────────────────────────────────────

    def ensure_default_profile(self) -> dict[str, Any]:
        existing = self.get_profile("family")
        if existing is not None:
            return existing
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO profiles(id, display_name, role, prefs_json, created_at, updated_at)
                VALUES ('family', 'Family', 'admin', '{}', ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                (now, now),
            )
        return self.get_profile("family") or {
            "id": "family",
            "display_name": "Family",
            "role": "admin",
            "prefs": {},
        }

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._db.read_conn() as conn:
            rows = conn.execute(
                "SELECT id, display_name, role, external_sub, email, prefs_json, created_at, updated_at "
                "FROM profiles ORDER BY CASE WHEN id='family' THEN 0 ELSE 1 END, created_at ASC"
            ).fetchall()
        return [self._hydrate_profile(r) for r in rows]

    def get_profile(self, profile_id: str) -> dict[str, Any] | None:
        with self._db.read_conn() as conn:
            row = conn.execute(
                "SELECT id, display_name, role, external_sub, email, prefs_json, created_at, updated_at "
                "FROM profiles WHERE id = ?",
                (profile_id,),
            ).fetchone()
        return self._hydrate_profile(row) if row is not None else None

    def create_profile(
        self,
        *,
        display_name: str,
        role: str = "member",
        profile_id: str | None = None,
        prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pid = _slugify(profile_id or display_name)
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            if (
                profile_id is None
                and conn.execute("SELECT 1 FROM profiles WHERE id = ?", (pid,)).fetchone()
            ):
                pid = f"{pid}-{uuid.uuid4().hex[:4]}"
            conn.execute(
                """
                INSERT INTO profiles(id, display_name, role, prefs_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pid, display_name.strip() or pid, role, json.dumps(prefs or {}), now, now),
            )
        return self.get_profile(pid)  # type: ignore[return-value]

    def resolve_or_create_sso_profile(
        self,
        *,
        external_sub: str,
        display_name: str,
        email: str | None = None,
        role: str = "member",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            existing = conn.execute(
                "SELECT id FROM profiles WHERE external_sub = ?", (external_sub,)
            ).fetchone()
            if existing is not None:
                pid = str(existing["id"])
                conn.execute(
                    "UPDATE profiles SET display_name = ?, email = ?, role = ?, updated_at = ? WHERE id = ?",
                    (display_name, email, role, now, pid),
                )
            else:
                pid = _slugify(external_sub)
                if conn.execute("SELECT 1 FROM profiles WHERE id = ?", (pid,)).fetchone():
                    pid = f"{pid}-{uuid.uuid4().hex[:4]}"
                conn.execute(
                    """
                    INSERT INTO profiles(id, display_name, role, external_sub, email, prefs_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, '{}', ?, ?)
                    """,
                    (pid, display_name, role, external_sub, email, now, now),
                )
        return self.get_profile(pid)  # type: ignore[return-value]

    @staticmethod
    def _hydrate_profile(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "display_name": row["display_name"],
            "role": row["role"],
            "external_sub": row["external_sub"],
            "email": row["email"],
            "prefs": _json_loads_safe(row["prefs_json"], {}),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ── Built-in Seeding ──────────────────────────────────────────────────

    def seed_defaults(self) -> None:
        self.ensure_default_profile()
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            for slug, p in DEFAULT_PERSONAS.items():
                exists = conn.execute(
                    "SELECT id FROM characters WHERE id = ? OR slug = ?", (slug, slug)
                ).fetchone()
                if exists is not None:
                    continue
                ver_id = f"ver-{slug}-1"
                voice_id = p.voice or "default"
                tts_instruct = (p.tts_instruct or "").strip()
                csha = canonical_version_content_sha256(
                    name=p.name,
                    tagline=p.tagline,
                    badge=p.badge,
                    greeting="",
                    system_prompt=p.system_prompt,
                    appearance_summary="",
                    show_own_portrait=True,
                    dumb_mode=False,
                    llm_temperature=None,
                    primary_portrait_sha256=None,
                    voice_source="builtin",
                    voice_id=voice_id,
                    voice_ref_sha256=None,
                    voice_ref_text="",
                    voice_design_prompt="",
                    tts_instruct=tts_instruct,
                    tts_prosody={},
                    tts_sampling={},
                    dynamic_mood_enabled=None,
                    speech_speed=1.0,
                    speech_pitch_semitones=0.0,
                    voice_fx_preset="none",
                    starter_hooks=[],
                    custom_extras={},
                    poses=[],
                )
                conn.execute(
                    """
                    INSERT INTO characters(
                        id, slug, display_name, active_version_id,
                        is_builtin, input_kind, raw_idea_text,
                        tags_json, memory_enabled, row_version,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 1, 'builtin', ?, '["builtin"]', 1, 1, ?, ?)
                    """,
                    (slug, slug, p.name, ver_id, p.tagline, now, now),
                )
                conn.execute(
                    """
                    INSERT INTO character_versions(
                        id, character_id, version_num, origin, change_note, content_sha256,
                        name, tagline, badge, system_prompt,
                        voice_source, voice_id, tts_instruct, created_at
                    ) VALUES (?, ?, 1, 'builtin_seed', ?, ?, ?, ?, ?, ?, 'builtin', ?, ?, ?)
                    """,
                    (
                        ver_id,
                        slug,
                        _SEED_NOTE,
                        csha,
                        p.name,
                        p.tagline,
                        p.badge,
                        p.system_prompt,
                        voice_id,
                        tts_instruct,
                        now,
                    ),
                )

        with self._db.read_conn() as conn:
            shipped_rows = conn.execute(
                """
                SELECT c.id, c.slug, c.row_version, c.heylook_preset_id, c.heylook_preset_name,
                       v.origin, v.change_note, v.name, v.tagline, v.badge, v.system_prompt,
                       v.voice_source, v.voice_id, v.tts_instruct
                FROM characters c
                JOIN character_versions v ON v.id = c.active_version_id
                WHERE c.is_builtin = 1 AND c.archived_at IS NULL
                """
            ).fetchall()
            states = {row["id"]: _builtin_sheet_state(conn, row["id"], row) for row in shipped_rows}

        for row in shipped_rows:
            p = DEFAULT_PERSONAS.get(row["slug"])
            untouched = str(row["origin"] or "") in _SHIPPED_SHEET_ORIGINS
            persona_unedited, style_unedited = states[row["id"]]
            if p is None:
                if persona_unedited and untouched:
                    try:
                        self.archive_character(row["id"], row_version=int(row["row_version"]))
                    except (ConflictError, NotFoundError):
                        pass
                continue
            needs_default_voice = bool(
                p.voice
                and p.voice != "default"
                and row["voice_source"] == "builtin"
                and (row["voice_id"] or "default") == "default"
            )
            updates: dict[str, Any] = {}
            if needs_default_voice:
                updates["voice_id"] = p.voice
            follow_sheet = persona_unedited and not (
                row["heylook_preset_id"] or row["heylook_preset_name"]
            )
            if follow_sheet:
                active_sheet = _sheet_of(row)
                shipped_persona = (
                    p.name.strip(),
                    p.tagline.strip(),
                    p.badge.strip(),
                    p.system_prompt.strip(),
                )
                if active_sheet[:4] != shipped_persona:
                    updates.update(
                        name=p.name,
                        tagline=p.tagline,
                        badge=p.badge,
                        system_prompt=p.system_prompt,
                    )
                if style_unedited and active_sheet[4] != (p.tts_instruct or "").strip():
                    updates["tts_instruct"] = p.tts_instruct
            if not updates:
                continue
            if not follow_sheet:
                note = "Updated built-in default voice"
                next_origin = "voice_repair"
            elif untouched:
                note = _SHEET_UPDATE_NOTE
                next_origin = "builtin_update"
            elif style_unedited:
                note = _SHEET_UPDATE_KEPT_NOTE
                next_origin = "builtin_update_kept_other"
            else:
                note = _PERSONA_UPDATE_KEPT_NOTE
                next_origin = "builtin_update_kept_style"
            try:
                self.patch_character(
                    row["id"],
                    row_version=int(row["row_version"]),
                    updates=updates,
                    change_note=note,
                    origin=next_origin,
                )
            except ConflictError:
                continue

    # ── Characters & Versioning ───────────────────────────────────────────

    def list_characters(self, *, include_archived: bool = False) -> list[dict[str, Any]]:
        where = "" if include_archived else "WHERE c.archived_at IS NULL"
        sql = f"""
            SELECT c.*,
                   v.id AS v_id, v.version_num, v.parent_version_id, v.origin, v.change_note,
                   v.content_sha256, v.generator_model,
                   v.name AS v_name, v.tagline AS v_tagline, v.badge AS v_badge,
                   v.greeting AS v_greeting, v.system_prompt AS v_system_prompt,
                   v.appearance_summary, v.show_own_portrait, v.dumb_mode, v.llm_temperature,
                   v.primary_portrait_sha256, v.voice_source, v.voice_id,
                   v.voice_ref_sha256, v.voice_ref_text, v.voice_design_prompt,
                   v.tts_instruct, v.tts_prosody_json, v.tts_sampling_json,
                   v.dynamic_mood_enabled, v.speech_speed, v.speech_pitch_semitones,
                   v.voice_fx_preset, v.starter_hooks_json, v.extras_json,
                   v.created_at AS v_created_at
            FROM characters c
            LEFT JOIN character_versions v ON v.id = c.active_version_id
            {where}
            ORDER BY c.is_builtin DESC, c.updated_at DESC
        """
        with self._db.read_conn() as conn:
            rows = conn.execute(sql).fetchall()
        return [self._hydrate_character_summary(r) for r in rows]

    def get_character(
        self, character_id: str, *, profile_id: str | None = None
    ) -> dict[str, Any] | None:
        sql = """
            SELECT c.*,
                   v.id AS v_id, v.version_num, v.parent_version_id, v.origin, v.change_note,
                   v.content_sha256, v.generator_model,
                   v.name AS v_name, v.tagline AS v_tagline, v.badge AS v_badge,
                   v.greeting AS v_greeting, v.system_prompt AS v_system_prompt,
                   v.appearance_summary, v.show_own_portrait, v.dumb_mode, v.llm_temperature,
                   v.primary_portrait_sha256, v.voice_source, v.voice_id,
                   v.voice_ref_sha256, v.voice_ref_text, v.voice_design_prompt,
                   v.tts_instruct, v.tts_prosody_json, v.tts_sampling_json,
                   v.dynamic_mood_enabled, v.speech_speed, v.speech_pitch_semitones,
                   v.voice_fx_preset, v.starter_hooks_json, v.extras_json,
                   v.created_at AS v_created_at
            FROM characters c
            LEFT JOIN character_versions v ON v.id = c.active_version_id
            WHERE c.id = ? OR c.slug = ?
        """
        with self._db.read_conn() as conn:
            row = conn.execute(sql, (character_id, character_id)).fetchone()
            if row is None:
                return None
            poses: list[dict[str, Any]] = []
            if row["active_version_id"]:
                poses = [
                    {
                        "pose_key": pr["pose_key"],
                        "blob_sha256": pr["blob_sha256"],
                        "crop": _json_loads_safe(pr["crop_json"], {}),
                        "sort_order": pr["sort_order"],
                        "url": f"/api/blobs/{pr['blob_sha256']}",
                    }
                    for pr in conn.execute(
                        "SELECT * FROM character_poses WHERE version_id = ? ORDER BY sort_order ASC, pose_key ASC",
                        (row["active_version_id"],),
                    ).fetchall()
                ]
            if profile_id:
                mem_cnt_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM character_memories WHERE character_id = ? AND profile_id = ? AND active = 1",
                    (row["id"], profile_id),
                ).fetchone()
            else:
                mem_cnt_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM character_memories WHERE character_id = ? AND active = 1",
                    (row["id"],),
                ).fetchone()
            ver_cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM character_versions WHERE character_id = ?",
                (row["id"],),
            ).fetchone()

        out = self._hydrate_character_summary(row)
        voice_sha = (out.get("active_version") or {}).get("voice_ref_sha256")
        if voice_sha:
            blob_row = self._blobs.get_metadata(voice_sha)
            if blob_row:
                blob_meta = _json_loads_safe(blob_row.get("meta_json"), {})
                if not isinstance(blob_meta, dict):
                    blob_meta = {}
                ref_meta: dict[str, Any] = {}
                if blob_meta.get("duration_s") is not None:
                    ref_meta["duration_s"] = blob_meta["duration_s"]
                elif blob_row.get("duration_ms") is not None:
                    ref_meta["duration_s"] = round(float(blob_row["duration_ms"]) / 1000.0, 2)
                for key in ("source_duration_s", "gain_db", "normalized"):
                    if key in blob_meta and blob_meta[key] is not None:
                        ref_meta[key] = blob_meta[key]
                if ref_meta and out.get("active_version") is not None:
                    out["active_version"]["voice_ref_meta"] = ref_meta
        out["poses"] = poses
        out["memory_count"] = int(mem_cnt_row["cnt"]) if mem_cnt_row else 0
        out["version_count"] = int(ver_cnt_row["cnt"]) if ver_cnt_row else 1
        return out

    def create_character(
        self,
        *,
        name: str,
        system_prompt: str,
        tagline: str = "",
        badge: str = "CUSTOM · LIVE",
        greeting: str = "",
        slug: str | None = None,
        tags: list[str] | None = None,
        voice_mode: str = "custom_voice",
        voice_source: str | None = None,
        voice_id: str = "default",
        tts_instruct: str | None = None,
        voice_ref_sha256: str | None = None,
        voice_ref_text: str = "",
        voice_design_description: str | None = None,
        primary_portrait_sha256: str | None = None,
        portrait_crop: dict[str, Any] | None = None,
        full_frame_sha256: str | None = None,
        speech_speed: float = 1.0,
        speech_pitch_semitones: float = 0.0,
        voice_fx_preset: str = "none",
        engine_overrides: dict[str, Any] | None = None,
        tts_prosody: dict[str, float] | None = None,
        tts_sampling: dict[str, Any] | None = None,
        llm_temperature: float | None = None,
        dynamic_mood_enabled: bool | None = None,
        appearance_summary: str | None = None,
        show_own_portrait: bool | None = None,
        dumb_mode: bool | None = None,
        starter_hooks: list[str] | None = None,
        extras: dict[str, Any] | None = None,
        input_kind: str = "manual",
        input_extras: dict[str, Any] | None = None,
        guided_session_id: str | None = None,
        raw_idea_text: str = "",
        origin: str = "user_edit",
        change_note: str = "Initial version",
        character_id: str | None = None,
        heylook_preset_id: str | None = None,
        heylook_preset_name: str | None = None,
        heylook_preset_synced_sha256: str | None = None,
        memory_enabled: bool = True,
    ) -> dict[str, Any]:
        char_id = character_id or uuid.uuid4().hex[:12]
        chosen_slug = _slugify(slug or name)
        ver_id = f"ver-{uuid.uuid4().hex[:10]}"
        clean_preset_id = (heylook_preset_id or "").strip() or None
        clean_preset_name = (heylook_preset_name or "").strip() or None
        clean_synced_sha = (heylook_preset_synced_sha256 or "").strip() or None
        clean_input_kind = input_kind if input_kind in _ALLOWED_INPUT_KINDS else "manual"
        gs_id = (
            (guided_session_id or "").strip()
            or str((input_extras or {}).get("guided_session_id") or "").strip()
            or None
        )
        eff_origin = origin if origin in VALID_VERSION_ORIGINS else "user_edit"
        now = utc_now_iso()

        updates_like: dict[str, Any] = {
            "name": name,
            "tagline": tagline,
            "badge": badge,
            "greeting": greeting,
            "system_prompt": system_prompt,
            "primary_portrait_sha256": primary_portrait_sha256,
            "voice_mode": voice_mode,
            "voice_id": voice_id,
            "voice_ref_sha256": voice_ref_sha256,
            "voice_ref_text": voice_ref_text,
            "speech_speed": speech_speed,
            "speech_pitch_semitones": speech_pitch_semitones,
            "voice_fx_preset": voice_fx_preset,
            "starter_hooks": starter_hooks or [],
            "engine_overrides": engine_overrides or {},
            "extras": extras or {},
        }
        if tts_instruct is not None:
            updates_like["tts_instruct"] = tts_instruct
        if show_own_portrait is not None:
            updates_like["show_own_portrait"] = show_own_portrait
        if dumb_mode is not None:
            updates_like["dumb_mode"] = dumb_mode
        if voice_source is not None:
            updates_like["voice_source"] = voice_source
        if voice_design_description is not None:
            updates_like["voice_design_description"] = voice_design_description
        if appearance_summary is not None:
            updates_like["appearance_summary"] = appearance_summary
        if tts_prosody is not None:
            updates_like["tts_prosody"] = tts_prosody
        if tts_sampling is not None:
            updates_like["tts_sampling"] = tts_sampling
        if llm_temperature is not None:
            updates_like["llm_temperature"] = llm_temperature
        if dynamic_mood_enabled is not None:
            updates_like["dynamic_mood_enabled"] = dynamic_mood_enabled

        fields = _extract_version_fields_from_inputs(cur_ver=None, updates=updates_like)
        poses: list[tuple[str, str, dict[str, Any] | str, int]] = []
        if primary_portrait_sha256:
            poses.append(("default", primary_portrait_sha256, portrait_crop or {}, 0))
        if full_frame_sha256:
            poses.append(("full_frame", full_frame_sha256, {}, 1))

        csha = canonical_version_content_sha256(
            name=fields["name"],
            tagline=fields["tagline"],
            badge=fields["badge"],
            greeting=fields["greeting"],
            system_prompt=fields["system_prompt"],
            appearance_summary=fields["appearance_summary"],
            show_own_portrait=fields["show_own_portrait"],
            dumb_mode=fields["dumb_mode"],
            llm_temperature=fields["llm_temperature"],
            primary_portrait_sha256=fields["primary_portrait_sha256"],
            voice_source=fields["voice_source"],
            voice_id=fields["voice_id"],
            voice_ref_sha256=fields["voice_ref_sha256"],
            voice_ref_text=fields["voice_ref_text"],
            voice_design_prompt=fields["voice_design_prompt"],
            tts_instruct=fields["tts_instruct"],
            tts_prosody=fields["tts_prosody"],
            tts_sampling=fields["tts_sampling"],
            dynamic_mood_enabled=fields["dynamic_mood_enabled"],
            speech_speed=fields["speech_speed"],
            speech_pitch_semitones=fields["speech_pitch_semitones"],
            voice_fx_preset=fields["voice_fx_preset"],
            starter_hooks=fields["starter_hooks"],
            custom_extras=fields["custom_extras"],
            poses=poses,
        )

        with self._db.write_tx() as conn:
            if conn.execute("SELECT 1 FROM characters WHERE slug = ?", (chosen_slug,)).fetchone():
                chosen_slug = f"{chosen_slug}-{char_id[:4]}"
            conn.execute(
                """
                INSERT INTO characters(
                    id, slug, display_name, active_version_id, is_builtin,
                    input_kind, raw_idea_text, guided_session_id,
                    heylook_preset_id, heylook_preset_name, heylook_preset_synced_sha256,
                    tags_json, memory_enabled, row_version,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    char_id,
                    chosen_slug,
                    fields["name"],
                    ver_id,
                    clean_input_kind,
                    raw_idea_text,
                    gs_id,
                    clean_preset_id,
                    clean_preset_name,
                    clean_synced_sha,
                    json.dumps(tags or []),
                    int(bool(memory_enabled)),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO character_versions(
                    id, character_id, version_num, parent_version_id, origin, change_note,
                    content_sha256, name, tagline, badge, greeting, system_prompt,
                    appearance_summary, show_own_portrait, dumb_mode, llm_temperature,
                    primary_portrait_sha256, voice_source, voice_id, voice_ref_sha256,
                    voice_ref_text, voice_design_prompt, tts_instruct,
                    tts_prosody_json, tts_sampling_json, dynamic_mood_enabled,
                    speech_speed, speech_pitch_semitones, voice_fx_preset,
                    starter_hooks_json, extras_json, created_at
                ) VALUES (?, ?, 1, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ver_id,
                    char_id,
                    eff_origin,
                    change_note,
                    csha,
                    fields["name"],
                    fields["tagline"],
                    fields["badge"],
                    fields["greeting"],
                    fields["system_prompt"],
                    fields["appearance_summary"],
                    1 if fields["show_own_portrait"] else 0,
                    1 if fields["dumb_mode"] else 0,
                    fields["llm_temperature"],
                    fields["primary_portrait_sha256"],
                    fields["voice_source"],
                    fields["voice_id"],
                    fields["voice_ref_sha256"],
                    fields["voice_ref_text"],
                    fields["voice_design_prompt"],
                    fields["tts_instruct"],
                    json.dumps(fields["tts_prosody"]),
                    json.dumps(fields["tts_sampling"]),
                    (1 if fields["dynamic_mood_enabled"] else 0)
                    if isinstance(fields["dynamic_mood_enabled"], bool)
                    else None,
                    float(fields["speech_speed"]),
                    float(fields["speech_pitch_semitones"]),
                    fields["voice_fx_preset"],
                    json.dumps(fields["starter_hooks"]),
                    json.dumps(fields["custom_extras"]),
                    now,
                ),
            )
            for pkey, bsha, crop_obj, sorder in poses:
                crop_str = json.dumps(crop_obj) if isinstance(crop_obj, dict) else str(crop_obj)
                conn.execute(
                    "INSERT INTO character_poses(version_id, pose_key, blob_sha256, crop_json, sort_order) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (ver_id, pkey, bsha, crop_str, sorder),
                )
        return self.get_character(char_id)  # type: ignore[return-value]

    def patch_character(
        self,
        character_id: str,
        *,
        row_version: int,
        updates: dict[str, Any],
        change_note: str = "Updated in Workshop",
        origin: str = "user_edit",
        portrait_crop: dict[str, Any] | None = None,
        full_frame_sha256: str | None = None,
        replace_poses: list[tuple[str, str, int]] | None = None,
        force_new_version: bool = False,
    ) -> dict[str, Any]:
        """Field-scoped character update producing a new immutable character_version when content changes."""
        current = self.get_character(character_id)
        if current is None:
            raise NotFoundError(f"Character not found: {character_id}")

        char_pk = current["id"]
        now = utc_now_iso()
        cur_ver = current.get("active_version") or {}
        eff_origin = origin if origin in VALID_VERSION_ORIGINS else "user_edit"

        # Character-level metadata
        next_tags = updates.get("tags", current.get("tags", []))
        next_memory_enabled = int(bool(updates.get("memory_enabled", current.get("memory_enabled", True))))
        has_preset_id = "heylook_preset_id" in updates
        if has_preset_id:
            raw_pid = updates["heylook_preset_id"]
            next_preset_id = (str(raw_pid).strip() or None) if raw_pid is not None else None
        else:
            next_preset_id = current.get("heylook_preset_id")
        has_preset_name = "heylook_preset_name" in updates
        if has_preset_name:
            raw_pname = updates["heylook_preset_name"]
            next_preset_name = (str(raw_pname).strip() or None) if raw_pname is not None else None
        else:
            next_preset_name = current.get("heylook_preset_name")
        has_preset_sha = "heylook_preset_synced_sha256" in updates
        if has_preset_sha:
            raw_psha = updates["heylook_preset_synced_sha256"]
            next_preset_sha = (str(raw_psha).strip() or None) if raw_psha is not None else None
        else:
            next_preset_sha = current.get("heylook_preset_synced_sha256")

        fields = _extract_version_fields_from_inputs(cur_ver=cur_ver, updates=updates)
        cur_fields = _extract_version_fields_from_inputs(cur_ver=cur_ver, updates={})

        # Compute current & next poses deterministically.
        cur_poses_raw: list[tuple[str, str, dict[str, Any] | str, int]] = [
            (
                str(p["pose_key"]),
                str(p["blob_sha256"]),
                p.get("crop") if isinstance(p.get("crop"), dict) else {},
                int(p.get("sort_order") or 0),
            )
            for p in (current.get("poses") or [])
        ]
        next_portrait = fields["primary_portrait_sha256"]
        portrait_changed = next_portrait != cur_ver.get("primary_portrait_sha256")
        next_poses_map: dict[str, tuple[str, dict[str, Any] | str, int]] = {}
        if replace_poses is None:
            for pkey, bsha, crop_obj, sorder in cur_poses_raw:
                if not next_portrait and pkey == "default":
                    continue
                if pkey == "full_frame" and portrait_changed and not full_frame_sha256:
                    continue
                next_poses_map[pkey] = (bsha, crop_obj, sorder)
        else:
            cur_poses_by_key = {pkey: (bsha, crop_obj, sorder) for pkey, bsha, crop_obj, sorder in cur_poses_raw}
            if next_portrait and "default" in cur_poses_by_key:
                next_poses_map["default"] = cur_poses_by_key["default"]
            for pkey, psha, sorder in replace_poses:
                if pkey == "default":
                    continue
                prev = cur_poses_by_key.get(pkey)
                crop_obj = prev[1] if (prev is not None and prev[0] == psha) else {}
                next_poses_map[pkey] = (psha, crop_obj, sorder)

        if next_portrait:
            if portrait_crop:
                next_poses_map["default"] = (next_portrait, dict(portrait_crop), 0)
            elif portrait_changed:
                next_poses_map["default"] = (next_portrait, {}, 0)
            else:
                existing_def = next_poses_map.get("default")
                next_poses_map["default"] = (
                    next_portrait,
                    existing_def[1] if existing_def else {},
                    0,
                )
        if full_frame_sha256:
            next_poses_map["full_frame"] = (full_frame_sha256, {}, 1)

        next_poses: list[tuple[str, str, dict[str, Any] | str, int]] = [
            (pkey, val[0], val[1], val[2]) for pkey, val in next_poses_map.items()
        ]

        cur_sha = canonical_version_content_sha256(
            name=cur_fields["name"],
            tagline=cur_fields["tagline"],
            badge=cur_fields["badge"],
            greeting=cur_fields["greeting"],
            system_prompt=cur_fields["system_prompt"],
            appearance_summary=cur_fields["appearance_summary"],
            show_own_portrait=cur_fields["show_own_portrait"],
            dumb_mode=cur_fields["dumb_mode"],
            llm_temperature=cur_fields["llm_temperature"],
            primary_portrait_sha256=cur_fields["primary_portrait_sha256"],
            voice_source=cur_fields["voice_source"],
            voice_id=cur_fields["voice_id"],
            voice_ref_sha256=cur_fields["voice_ref_sha256"],
            voice_ref_text=cur_fields["voice_ref_text"],
            voice_design_prompt=cur_fields["voice_design_prompt"],
            tts_instruct=cur_fields["tts_instruct"],
            tts_prosody=cur_fields["tts_prosody"],
            tts_sampling=cur_fields["tts_sampling"],
            dynamic_mood_enabled=cur_fields["dynamic_mood_enabled"],
            speech_speed=cur_fields["speech_speed"],
            speech_pitch_semitones=cur_fields["speech_pitch_semitones"],
            voice_fx_preset=cur_fields["voice_fx_preset"],
            starter_hooks=cur_fields["starter_hooks"],
            custom_extras=cur_fields["custom_extras"],
            poses=cur_poses_raw,
        )
        next_sha = canonical_version_content_sha256(
            name=fields["name"],
            tagline=fields["tagline"],
            badge=fields["badge"],
            greeting=fields["greeting"],
            system_prompt=fields["system_prompt"],
            appearance_summary=fields["appearance_summary"],
            show_own_portrait=fields["show_own_portrait"],
            dumb_mode=fields["dumb_mode"],
            llm_temperature=fields["llm_temperature"],
            primary_portrait_sha256=fields["primary_portrait_sha256"],
            voice_source=fields["voice_source"],
            voice_id=fields["voice_id"],
            voice_ref_sha256=fields["voice_ref_sha256"],
            voice_ref_text=fields["voice_ref_text"],
            voice_design_prompt=fields["voice_design_prompt"],
            tts_instruct=fields["tts_instruct"],
            tts_prosody=fields["tts_prosody"],
            tts_sampling=fields["tts_sampling"],
            dynamic_mood_enabled=fields["dynamic_mood_enabled"],
            speech_speed=fields["speech_speed"],
            speech_pitch_semitones=fields["speech_pitch_semitones"],
            voice_fx_preset=fields["voice_fx_preset"],
            starter_hooks=fields["starter_hooks"],
            custom_extras=fields["custom_extras"],
            poses=next_poses,
        )

        baseline_upgrade = (
            eff_origin in _PERSONA_BASELINE_ORIGINS
            and eff_origin != str(cur_ver.get("origin") or "")
        )
        content_changed = (next_sha != cur_sha) or force_new_version or baseline_upgrade
        char_meta_changed = (
            list(next_tags or []) != list(current.get("tags") or [])
            or next_memory_enabled != int(bool(current.get("memory_enabled", True)))
            or (has_preset_id and next_preset_id != current.get("heylook_preset_id"))
            or (has_preset_name and next_preset_name != current.get("heylook_preset_name"))
            or (has_preset_sha and next_preset_sha != current.get("heylook_preset_synced_sha256"))
        )

        no_op = not content_changed and not char_meta_changed
        with self._db.write_tx() as conn:
            lock_row = conn.execute(
                """
                SELECT row_version, heylook_preset_id, heylook_preset_name, heylook_preset_synced_sha256
                FROM characters
                WHERE id = ?
                """,
                (char_pk,),
            ).fetchone()
            if lock_row is None:
                raise NotFoundError(f"Character not found: {character_id}")
            if int(lock_row["row_version"]) != int(row_version):
                raise ConflictError(
                    f"Character {char_pk} modified concurrently (expected row_version={row_version})"
                )

            eff_preset_id = next_preset_id if has_preset_id else lock_row["heylook_preset_id"]
            eff_preset_name = next_preset_name if has_preset_name else lock_row["heylook_preset_name"]
            eff_preset_sha = next_preset_sha if has_preset_sha else lock_row["heylook_preset_synced_sha256"]

            if no_op:
                pass
            elif not content_changed:
                updated = conn.execute(
                    """
                    UPDATE characters
                    SET heylook_preset_id = ?,
                        heylook_preset_name = ?,
                        heylook_preset_synced_sha256 = ?,
                        tags_json = ?,
                        memory_enabled = ?,
                        row_version = row_version + 1,
                        updated_at = ?
                    WHERE id = ? AND row_version = ?
                    RETURNING *
                    """,
                    (
                        eff_preset_id,
                        eff_preset_name,
                        eff_preset_sha,
                        json.dumps(next_tags),
                        next_memory_enabled,
                        now,
                        char_pk,
                        row_version,
                    ),
                ).fetchone()
                if updated is None:
                    raise ConflictError(
                        f"Character {char_pk} modified concurrently (expected row_version={row_version})"
                    )
            else:
                max_row = conn.execute(
                    "SELECT COALESCE(MAX(version_num), 0) AS max_v FROM character_versions WHERE character_id = ?",
                    (char_pk,),
                ).fetchone()
                next_vnum = int(max_row["max_v"]) + 1
                new_ver_id = f"ver-{uuid.uuid4().hex[:10]}"

                conn.execute(
                    """
                    INSERT INTO character_versions(
                        id, character_id, version_num, parent_version_id, origin, change_note,
                        content_sha256, name, tagline, badge, greeting, system_prompt,
                        appearance_summary, show_own_portrait, dumb_mode, llm_temperature,
                        primary_portrait_sha256, voice_source, voice_id, voice_ref_sha256,
                        voice_ref_text, voice_design_prompt, tts_instruct,
                        tts_prosody_json, tts_sampling_json, dynamic_mood_enabled,
                        speech_speed, speech_pitch_semitones, voice_fx_preset,
                        starter_hooks_json, extras_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_ver_id,
                        char_pk,
                        next_vnum,
                        cur_ver.get("id"),
                        eff_origin,
                        change_note,
                        next_sha,
                        fields["name"],
                        fields["tagline"],
                        fields["badge"],
                        fields["greeting"],
                        fields["system_prompt"],
                        fields["appearance_summary"],
                        1 if fields["show_own_portrait"] else 0,
                        1 if fields["dumb_mode"] else 0,
                        fields["llm_temperature"],
                        fields["primary_portrait_sha256"],
                        fields["voice_source"],
                        fields["voice_id"],
                        fields["voice_ref_sha256"],
                        fields["voice_ref_text"],
                        fields["voice_design_prompt"],
                        fields["tts_instruct"],
                        json.dumps(fields["tts_prosody"]),
                        json.dumps(fields["tts_sampling"]),
                        (1 if fields["dynamic_mood_enabled"] else 0)
                        if isinstance(fields["dynamic_mood_enabled"], bool)
                        else None,
                        float(fields["speech_speed"]),
                        float(fields["speech_pitch_semitones"]),
                        fields["voice_fx_preset"],
                        json.dumps(fields["starter_hooks"]),
                        json.dumps(fields["custom_extras"]),
                        now,
                    ),
                )
                for pkey, bsha, crop_obj, sorder in next_poses:
                    crop_str = json.dumps(crop_obj) if isinstance(crop_obj, dict) else str(crop_obj)
                    conn.execute(
                        "INSERT INTO character_poses(version_id, pose_key, blob_sha256, crop_json, sort_order) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (new_ver_id, pkey, bsha, crop_str, sorder),
                    )
                updated = conn.execute(
                    """
                    UPDATE characters
                    SET display_name = ?,
                        active_version_id = ?,
                        heylook_preset_id = ?,
                        heylook_preset_name = ?,
                        heylook_preset_synced_sha256 = ?,
                        tags_json = ?,
                        memory_enabled = ?,
                        row_version = row_version + 1,
                        updated_at = ?
                    WHERE id = ? AND row_version = ?
                    RETURNING *
                    """,
                    (
                        fields["name"],
                        new_ver_id,
                        eff_preset_id,
                        eff_preset_name,
                        eff_preset_sha,
                        json.dumps(next_tags),
                        next_memory_enabled,
                        now,
                        char_pk,
                        row_version,
                    ),
                ).fetchone()
                if updated is None:
                    raise ConflictError(
                        f"Character {char_pk} modified concurrently (expected row_version={row_version})"
                    )

        if "memory_enabled" in updates:
            self.memories_revision += 1
        return self.get_character(char_pk)  # type: ignore[return-value]

    def update_character_preset_link(
        self,
        character_id: str,
        *,
        preset_id: Any = _UNSET,
        preset_name: Any = _UNSET,
        synced_sha256: Any = _UNSET,
    ) -> dict[str, Any] | None:
        """Silently refresh linked heylook preset metadata without creating a character version."""
        cols: list[str] = []
        vals: list[Any] = []
        if preset_id is not _UNSET:
            cols.append("heylook_preset_id = ?")
            vals.append((str(preset_id).strip() or None) if preset_id is not None else None)
        if preset_name is not _UNSET:
            cols.append("heylook_preset_name = ?")
            vals.append((str(preset_name).strip() or None) if preset_name is not None else None)
        if synced_sha256 is not _UNSET:
            cols.append("heylook_preset_synced_sha256 = ?")
            vals.append((str(synced_sha256).strip() or None) if synced_sha256 is not None else None)
        if not cols:
            return self.get_character(character_id)
        now = utc_now_iso()
        cols.append("updated_at = ?")
        vals.append(now)
        with self._db.write_tx() as conn:
            row = conn.execute(
                "SELECT id FROM characters WHERE id = ? OR slug = ?",
                (character_id, character_id),
            ).fetchone()
            if row is None:
                return None
            vals.append(row["id"])
            conn.execute(
                f"UPDATE characters SET {', '.join(cols)} WHERE id = ?",
                tuple(vals),
            )
        return self.get_character(row["id"])

    def list_versions(self, character_id: str) -> list[dict[str, Any]]:
        char = self.get_character(character_id)
        if char is None:
            raise NotFoundError(f"Character not found: {character_id}")
        with self._db.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM character_versions WHERE character_id = ? ORDER BY version_num DESC",
                (char["id"],),
            ).fetchall()
        return [_hydrate_version_row(r, is_active=(r["id"] == char["active_version_id"])) for r in rows]

    def activate_version(self, character_id: str, version_id: str, *, row_version: int) -> dict[str, Any]:
        char = self.get_character(character_id)
        if char is None:
            raise NotFoundError(f"Character not found: {character_id}")
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            vrow = conn.execute(
                "SELECT id, name FROM character_versions WHERE id = ? AND character_id = ?",
                (version_id, char["id"]),
            ).fetchone()
            if vrow is None:
                raise NotFoundError(f"Version {version_id} not found for {character_id}")
            updated = conn.execute(
                """
                UPDATE characters
                SET active_version_id = ?, display_name = ?, row_version = row_version + 1, updated_at = ?
                WHERE id = ? AND row_version = ?
                RETURNING id
                """,
                (version_id, vrow["name"], now, char["id"], row_version),
            ).fetchone()
            if updated is None:
                raise ConflictError(f"Conflict activating version for {character_id}")
        return self.get_character(char["id"])  # type: ignore[return-value]

    @staticmethod
    def _collect_and_delete_orphaned_registered_voices_in_tx(
        conn: sqlite3.Connection, candidate_voice_names: set[str]
    ) -> list[tuple[str, str]]:
        """Remove `registered_voices` rows no longer referenced by ANY surviving character version."""
        clean = {
            str(v).strip().lower()
            for v in candidate_voice_names
            if str(v or "").strip() and str(v).strip().lower() != "default"
        }
        if not clean:
            return []
        surviving = {
            str(r["vlow"])
            for r in conn.execute(
                """
                SELECT DISTINCT LOWER(voice_id) AS vlow
                FROM character_versions
                WHERE voice_source IN ('recorded_clone', 'voice_design')
                  AND trim(voice_id) != ''
                """
            ).fetchall()
        }
        orphan_lowers = sorted(clean - surviving)
        if not orphan_lowers:
            return []
        ph = ", ".join("?" for _ in orphan_lowers)
        rows = conn.execute(
            f"SELECT tts_model, voice_name FROM registered_voices WHERE LOWER(voice_name) IN ({ph})",
            orphan_lowers,
        ).fetchall()
        orphaned = [(str(r["tts_model"]), str(r["voice_name"])) for r in rows]
        if orphaned:
            conn.execute(
                f"DELETE FROM registered_voices WHERE LOWER(voice_name) IN ({ph})",
                orphan_lowers,
            )
        return orphaned

    def delete_version(
        self,
        character_id: str,
        version_id: str,
        *,
        protected_version_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Delete a non-active, unpinned character version and report orphaned remote voices."""
        char = self.get_character(character_id)
        if char is None:
            raise NotFoundError(f"Character not found: {character_id}")
        char_pk = str(char["id"])
        protected = {str(v) for v in (protected_version_ids or set()) if v}
        with self._db.write_tx() as conn:
            crow = conn.execute(
                "SELECT active_version_id FROM characters WHERE id = ?",
                (char_pk,),
            ).fetchone()
            if crow is None:
                raise NotFoundError(f"Character not found: {character_id}")
            active_vid = str(crow["active_version_id"] or "")
            vrow = conn.execute(
                "SELECT id, voice_source, voice_id FROM character_versions WHERE id = ? AND character_id = ?",
                (version_id, char_pk),
            ).fetchone()
            if vrow is None:
                raise NotFoundError(f"Version {version_id} not found for {character_id}")
            total_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM character_versions WHERE character_id = ?",
                    (char_pk,),
                ).fetchone()[0]
            )
            if total_count <= 1:
                raise ConflictError("Cannot delete the only version of a character.")
            if version_id == active_vid:
                raise ConflictError("Cannot delete the active version; restore another version first.")
            if version_id in protected:
                raise ConflictError("Cannot delete a version currently in use by an active call.")

            candidates: set[str] = set()
            if str(vrow["voice_source"] or "") in ("recorded_clone", "voice_design") and vrow["voice_id"]:
                candidates.add(str(vrow["voice_id"]))
            conn.execute(
                "DELETE FROM character_versions WHERE id = ? AND character_id = ?",
                (version_id, char_pk),
            )
            orphaned = self._collect_and_delete_orphaned_registered_voices_in_tx(conn, candidates)
        return {
            "deleted": True,
            "version_id": version_id,
            "remaining_versions": total_count - 1,
            "orphaned_remote_voices": orphaned,
        }

    def prune_versions(
        self,
        character_id: str,
        *,
        max_versions: int,
        protected_version_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Trim oldest unprotected versions past `max_versions` (`<= 0` disables pruning)."""
        limit = int(max_versions)
        if limit <= 0:
            return {"pruned_version_ids": [], "orphaned_remote_voices": []}
        with self._db.write_tx() as conn:
            crow = conn.execute(
                "SELECT id, active_version_id, is_builtin FROM characters WHERE id = ? OR slug = ?",
                (character_id, character_id),
            ).fetchone()
            if crow is None:
                return {"pruned_version_ids": [], "orphaned_remote_voices": []}
            char_pk = str(crow["id"])
            rows = conn.execute(
                """
                SELECT id, version_num, origin, voice_source, voice_id
                FROM character_versions
                WHERE character_id = ?
                ORDER BY version_num DESC, rowid DESC
                """,
                (char_pk,),
            ).fetchall()
            if len(rows) <= limit:
                return {"pruned_version_ids": [], "orphaned_remote_voices": []}

            protected = {str(v) for v in (protected_version_ids or set()) if v}
            if crow["active_version_id"]:
                protected.add(str(crow["active_version_id"]))
            if int(crow["is_builtin"] or 0):
                for r in reversed(rows):
                    if str(r["origin"] or "") == "builtin_seed":
                        protected.add(str(r["id"]))
                        break

            excess = len(rows) - limit
            to_delete: list[sqlite3.Row] = []
            for r in reversed(rows):
                if len(to_delete) >= excess:
                    break
                if str(r["id"]) in protected:
                    continue
                to_delete.append(r)
            if not to_delete:
                return {"pruned_version_ids": [], "orphaned_remote_voices": []}

            pruned_ids = [str(r["id"]) for r in to_delete]
            candidates = {
                str(r["voice_id"])
                for r in to_delete
                if str(r["voice_source"] or "") in ("recorded_clone", "voice_design") and r["voice_id"]
            }
            ph = ", ".join("?" for _ in pruned_ids)
            conn.execute(f"DELETE FROM character_versions WHERE id IN ({ph})", pruned_ids)
            orphaned = self._collect_and_delete_orphaned_registered_voices_in_tx(conn, candidates)
        return {"pruned_version_ids": pruned_ids, "orphaned_remote_voices": orphaned}

    def archive_character(self, character_id: str, *, row_version: int) -> None:
        char = self.get_character(character_id)
        if char is None:
            raise NotFoundError(f"Character not found: {character_id}")
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            updated = conn.execute(
                """
                UPDATE characters
                SET archived_at = ?, row_version = row_version + 1, updated_at = ?
                WHERE id = ? AND row_version = ?
                RETURNING id
                """,
                (now, now, char["id"], row_version),
            ).fetchone()
            if updated is None:
                raise ConflictError(f"Conflict archiving {character_id}")

    def to_persona(self, character_id: str) -> Persona | None:
        char = self.get_character(character_id)
        if char is None or not char.get("active_version"):
            return None
        v = char["active_version"]
        return Persona(
            id=char["id"],
            name=v["name"],
            tagline=v["tagline"],
            system_prompt=v["system_prompt"],
            voice_mode=str(v.get("voice_mode") or "custom_voice"),
            voice=v["voice_id"] or "default",
            voice_ref_sha256=v.get("voice_ref_sha256"),
            voice_ref_text=str(v.get("voice_ref_text") or ""),
            tts_instruct=str(v.get("tts_instruct") or ""),
            tts_overrides=dict(v.get("tts_sampling") or {}),
            tts_prosody=dict(v.get("tts_prosody") or {}),
            llm_temperature=v.get("llm_temperature"),
            dynamic_emotion_instruct=v.get("dynamic_emotion_instruct"),
            speech_speed=float(v.get("speech_speed") or 1.0),
            speech_pitch_semitones=float(v.get("speech_pitch_semitones") or 0.0),
            voice_fx_preset=str(v.get("voice_fx_preset") or "none"),
            badge=v["badge"] or "LIVE",
            greeting=str(v.get("greeting") or ""),
            starter_hooks=[str(h) for h in (v.get("starter_hooks") or []) if str(h).strip()],
            dumb_mode=bool(v.get("dumb_mode", False)),
            appearance_summary=str(v.get("appearance_summary") or "").strip(),
            show_own_portrait=bool(v.get("show_own_portrait", True)),
        )

    @staticmethod
    def _hydrate_character_summary(row: sqlite3.Row) -> dict[str, Any]:
        row_keys = set(row.keys())
        portrait_sha = row["primary_portrait_sha256"] if "primary_portrait_sha256" in row_keys else None
        active_ver = (
            _hydrate_version_row(row) if row["active_version_id"] else None
        )
        return {
            "id": row["id"],
            "slug": row["slug"],
            "display_name": row["display_name"],
            "active_version_id": row["active_version_id"],
            "is_builtin": bool(row["is_builtin"]),
            "input_kind": row["input_kind"] if "input_kind" in row_keys else "manual",
            "raw_idea_text": row["raw_idea_text"] if "raw_idea_text" in row_keys else "",
            "guided_session_id": row["guided_session_id"] if "guided_session_id" in row_keys else None,
            "heylook_preset_id": row["heylook_preset_id"] if "heylook_preset_id" in row_keys else None,
            "heylook_preset_name": row["heylook_preset_name"] if "heylook_preset_name" in row_keys else None,
            "heylook_preset_synced_sha256": (
                row["heylook_preset_synced_sha256"]
                if "heylook_preset_synced_sha256" in row_keys
                else None
            ),
            "tags": _json_loads_safe(row["tags_json"], []),
            "memory_enabled": bool(row["memory_enabled"]),
            "row_version": int(row["row_version"]),
            "archived_at": row["archived_at"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "portrait_url": f"/api/blobs/{portrait_sha}" if portrait_sha else None,
            "active_version": active_ver,
        }

    # ── Memories & FTS5 Search ────────────────────────────────────────────

    def list_memories(
        self, character_id: str, *, profile_id: str = "family", active_only: bool = True
    ) -> list[dict[str, Any]]:
        char = self.get_character(character_id)
        if char is None:
            return []
        where_active = "AND active = 1" if active_only else ""
        with self._db.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM character_memories
                WHERE character_id = ? AND profile_id = ? {where_active}
                ORDER BY pinned DESC, created_at ASC, id ASC
                """,
                (char["id"], profile_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_memory(
        self,
        character_id: str,
        *,
        fact_text: str,
        profile_id: str = "family",
        category: str = "fact",
        pinned: bool = False,
        source_session_id: str | None = None,
        source_turn_id: str | None = None,
    ) -> dict[str, Any]:
        char = self.get_character(character_id)
        if char is None:
            raise NotFoundError(f"Character not found: {character_id}")
        mem_id = f"mem-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            row = conn.execute(
                """
                INSERT INTO character_memories(
                    id, character_id, profile_id, category, fact_text,
                    pinned, active, source_session_id, source_turn_id,
                    row_version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, 1, ?, ?)
                RETURNING *
                """,
                (
                    mem_id,
                    char["id"],
                    profile_id,
                    category,
                    fact_text.strip(),
                    1 if pinned else 0,
                    source_session_id,
                    source_turn_id,
                    now,
                    now,
                ),
            ).fetchone()
        self.memories_revision += 1
        return dict(row)

    def update_memory(
        self,
        memory_id: str,
        *,
        row_version: int,
        fact_text: str | None = None,
        pinned: bool | None = None,
        active: bool | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            cur = conn.execute("SELECT * FROM character_memories WHERE id = ?", (memory_id,)).fetchone()
            if cur is None:
                raise NotFoundError(f"Memory not found: {memory_id}")
            row = conn.execute(
                """
                UPDATE character_memories
                SET fact_text = ?, pinned = ?, active = ?,
                    row_version = row_version + 1, updated_at = ?
                WHERE id = ? AND row_version = ?
                RETURNING *
                """,
                (
                    fact_text.strip() if fact_text is not None else cur["fact_text"],
                    (1 if pinned else 0) if pinned is not None else cur["pinned"],
                    (1 if active else 0) if active is not None else cur["active"],
                    now,
                    memory_id,
                    row_version,
                ),
            ).fetchone()
            if row is None:
                raise ConflictError(f"Memory {memory_id} conflict (expected row_version={row_version})")
        self.memories_revision += 1
        return dict(row)

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        with self._db.read_conn() as conn:
            row = conn.execute("SELECT * FROM character_memories WHERE id = ?", (memory_id,)).fetchone()
        return dict(row) if row is not None else None

    def delete_memory(self, memory_id: str, *, profile_id: str | None = None) -> bool:
        """Permanently delete a memory and rebuild `memories_fts` to purge inverted tombstones."""
        with self._db.write_tx() as conn:
            if profile_id is not None:
                cur = conn.execute(
                    "DELETE FROM character_memories WHERE id = ? AND profile_id = ?",
                    (memory_id, profile_id),
                )
            else:
                cur = conn.execute("DELETE FROM character_memories WHERE id = ?", (memory_id,))
            deleted = int(cur.rowcount or 0) > 0
            if deleted:
                conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild');")
        if deleted:
            self.memories_revision += 1
        return deleted

    def supersede_memory(
        self, old_memory_id: str, new_memory_id: str
    ) -> dict[str, Any] | None:
        """Mark an unpinned active memory superseded by `new_memory_id` (`active=0`)."""
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            row = conn.execute(
                """
                UPDATE character_memories
                SET active = 0,
                    superseded_by_id = ?,
                    row_version = row_version + 1,
                    updated_at = ?
                WHERE id = ? AND active = 1 AND pinned = 0
                RETURNING *
                """,
                (new_memory_id, now, old_memory_id),
            ).fetchone()
        if row is not None:
            self.memories_revision += 1
        return dict(row) if row is not None else None

    def upsert_memory_embedding(
        self,
        memory_id: str,
        *,
        model_id: str,
        runtime: str,
        dimensions: int,
        fact_text: str,
        vector_blob: bytes,
    ) -> None:
        """Store an L2-normalized float32 vector for `memory_id` in `(model_id, runtime, dimensions)`."""
        fact_sha = hashlib.sha256(fact_text.strip().encode("utf-8")).hexdigest()
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO memory_embeddings(
                    memory_id, model_id, runtime, dimensions, fact_sha256, vector_blob, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id, model_id, runtime, dimensions) DO UPDATE SET
                    fact_sha256 = excluded.fact_sha256,
                    vector_blob = excluded.vector_blob,
                    created_at = excluded.created_at
                """,
                (memory_id, model_id, runtime, int(dimensions), fact_sha, vector_blob, now),
            )

    def list_memory_embeddings(
        self,
        character_id: str,
        *,
        profile_id: str = "family",
        model_id: str,
        runtime: str,
        dimensions: int,
        active_only: bool = True,
    ) -> dict[str, tuple[str, bytes]]:
        """Return `{memory_id: (fact_sha256, vector_blob)}` for a character's memories in one space."""
        char = self.get_character(character_id)
        if char is None:
            return {}
        where_active = "AND m.active = 1" if active_only else ""
        with self._db.read_conn() as conn:
            rows = conn.execute(
                f"""
                SELECT e.memory_id, e.fact_sha256, e.vector_blob
                FROM memory_embeddings e
                JOIN character_memories m ON m.id = e.memory_id
                WHERE m.character_id = ?
                  AND m.profile_id = ?
                  {where_active}
                  AND e.model_id = ?
                  AND e.runtime = ?
                  AND e.dimensions = ?
                """,
                (char["id"], profile_id, model_id, runtime, int(dimensions)),
            ).fetchall()
        return {str(r["memory_id"]): (str(r["fact_sha256"]), bytes(r["vector_blob"])) for r in rows}

    # ── Voice Ownership & Remote Projection Helpers ───────────────────────

    def is_voice_owned_by_other_character(
        self, voice_id: str, *, exclude_character_id: str
    ) -> bool:
        with self._db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM characters c
                JOIN character_versions cv ON cv.id = c.active_version_id
                WHERE c.archived_at IS NULL
                  AND c.id != ?
                  AND LOWER(cv.voice_id) = LOWER(?)
                  AND cv.voice_source IN ('recorded_clone', 'voice_design')
                LIMIT 1
                """,
                (exclude_character_id, voice_id),
            ).fetchone()
        return row is not None

    def _unique_cloned_voice_id(
        self,
        preferred_voice_id: str,
        *,
        slug_hint: str,
        exclude_character_id: str = "",
    ) -> str:
        """Ensure imported cloned voice_id never collides with another character's clone."""
        if preferred_voice_id == "default" or not self._is_foreign_clone_voice(
            preferred_voice_id, exclude_character_id=exclude_character_id
        ):
            return preferred_voice_id

        base = re.sub(r"[^a-zA-Z0-9._-]+", "_", preferred_voice_id).strip("._-")[:48]
        if not base or not base[0].isalnum():
            base = re.sub(r"[^a-zA-Z0-9_-]+", "_", slug_hint).strip("._-")[:48] or "voice"
            if not base[0].isalnum():
                base = f"v_{base}"[:48]

        while True:
            candidate = f"{base}_{uuid.uuid4().hex[:6]}"
            if not self._is_foreign_clone_voice(
                candidate, exclude_character_id=exclude_character_id
            ) and not self.is_known_clone_name(candidate):
                return candidate

    def _is_foreign_clone_voice(
        self, voice_id: str, *, exclude_character_id: str = ""
    ) -> bool:
        """True when `voice_id` belongs to another character's active or historical clone."""
        with self._db.read_conn() as conn:
            hist = conn.execute(
                """
                SELECT 1 FROM character_versions
                WHERE character_id != ?
                  AND voice_source IN ('recorded_clone', 'voice_design')
                  AND LOWER(voice_id) = LOWER(?)
                LIMIT 1
                """,
                (exclude_character_id, voice_id),
            ).fetchone()
        if hist is not None:
            return True
        return self.is_known_clone_name(voice_id) and (
            not exclude_character_id
            or self.find_character_clone(exclude_character_id, voice_id) is None
        )

    def find_character_clone(self, character_id: str, voice_id: str) -> dict[str, Any] | None:
        """The cloned voice this character holds under `voice_id`, or None."""
        with self._db.read_conn() as conn:
            ver = conn.execute(
                """
                SELECT voice_ref_sha256, voice_ref_text
                FROM character_versions
                WHERE character_id = ?
                  AND voice_source IN ('recorded_clone', 'voice_design')
                  AND LOWER(voice_id) = LOWER(?)
                ORDER BY version_num DESC
                LIMIT 1
                """,
                (character_id, voice_id),
            ).fetchone()
            if ver is not None:
                return {
                    "voice_ref_sha256": ver["voice_ref_sha256"],
                    "voice_ref_text": ver["voice_ref_text"] or "",
                }
            reg = conn.execute(
                """
                SELECT rv.source_blob_sha256, rv.ref_text
                FROM registered_voices rv
                WHERE LOWER(rv.voice_name) = LOWER(?)
                  AND rv.source_blob_sha256 IN (
                      SELECT voice_ref_sha256 FROM character_versions
                      WHERE character_id = ? AND voice_ref_sha256 IS NOT NULL
                  )
                ORDER BY rv.last_used_at DESC
                LIMIT 1
                """,
                (voice_id, character_id),
            ).fetchone()
        if reg is None:
            return None
        return {
            "voice_ref_sha256": reg["source_blob_sha256"],
            "voice_ref_text": str(reg["ref_text"] or ""),
        }

    def find_clone_name_for_ref(self, character_id: str, voice_ref_sha256: str) -> str | None:
        """The voice name this character's reference recording was last registered under."""
        with self._db.read_conn() as conn:
            ver = conn.execute(
                """
                SELECT voice_id
                FROM character_versions
                WHERE character_id = ?
                  AND voice_source IN ('recorded_clone', 'voice_design')
                  AND voice_ref_sha256 = ?
                ORDER BY version_num DESC
                LIMIT 1
                """,
                (character_id, voice_ref_sha256),
            ).fetchone()
            if ver is not None and ver["voice_id"] and ver["voice_id"] != "default":
                return str(ver["voice_id"])
            reg = conn.execute(
                """
                SELECT voice_name
                FROM registered_voices
                WHERE source_blob_sha256 = ?
                ORDER BY last_used_at DESC
                LIMIT 1
                """,
                (voice_ref_sha256,),
            ).fetchone()
        if reg is not None and reg["voice_name"]:
            return str(reg["voice_name"])
        return None

    def is_known_clone_name(self, voice_id: str) -> bool:
        """True when any character version or backend registration used `voice_id` as a clone."""
        with self._db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM character_versions
                WHERE voice_source IN ('recorded_clone', 'voice_design') AND LOWER(voice_id) = LOWER(?)
                UNION ALL
                SELECT 1 FROM registered_voices
                WHERE LOWER(voice_name) = LOWER(?)
                LIMIT 1
                """,
                (voice_id, voice_id),
            ).fetchone()
        return row is not None

    def list_character_voice_refs(self, character_id: str) -> list[str]:
        """Every reference recording any version of this character has pointed at."""
        with self._db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT voice_ref_sha256 FROM character_versions
                WHERE character_id = ? AND voice_ref_sha256 IS NOT NULL
                """,
                (character_id,),
            ).fetchall()
        return [str(r["voice_ref_sha256"]) for r in rows]

    def search_memories(
        self,
        query: str,
        *,
        character_id: str | None = None,
        profile_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        clean = query.strip()
        if not clean:
            return []
        clauses = ["m.active = 1"]
        params: list[Any] = []
        fts_expr = _build_fts_prefix_query(clean)
        if fts_expr:
            clauses.append(
                "m.rowid IN (SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?)"
            )
            params.append(fts_expr)
        else:
            clauses.append("m.fact_text LIKE ?")
            params.append(f"%{clean}%")
        if character_id:
            clauses.append("m.character_id = ?")
            params.append(character_id)
        if profile_id:
            clauses.append("m.profile_id = ?")
            params.append(profile_id)
        sql = f"""
            SELECT m.* FROM character_memories m
            WHERE {' AND '.join(clauses)}
            ORDER BY m.pinned DESC, m.created_at ASC, m.id ASC
            LIMIT ?
        """
        with self._db.read_conn() as conn:
            rows = conn.execute(sql, (*params, limit)).fetchall()
        return [dict(r) for r in rows]

    def search_turns(
        self, query: str, *, profile_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        clean = query.strip()
        if not clean:
            return []
        joins: list[str] = []
        clauses: list[str] = ["t.ephemeral = 0"]
        params: list[Any] = []
        if profile_id:
            joins.append("JOIN sessions s ON s.id = t.session_id")
            clauses.append("s.profile_id = ?")
            clauses.append("s.ephemeral = 0")
            params.append(profile_id)
        fts_expr = _build_fts_prefix_query(clean)
        if fts_expr:
            clauses.append(
                "t.rowid IN (SELECT rowid FROM turns_fts WHERE turns_fts MATCH ?)"
            )
            params.append(fts_expr)
        else:
            like_pat = f"%{clean}%"
            clauses.append("(t.user_text LIKE ? OR t.assistant_text LIKE ?)")
            params.extend([like_pat, like_pat])
        join_sql = "\n            ".join(joins)
        where = "WHERE " + " AND ".join(clauses)
        sql = f"""
            SELECT t.* FROM turns t
            {join_sql}
            {where}
            ORDER BY t.created_at DESC
            LIMIT ?
        """
        with self._db.read_conn() as conn:
            rows = conn.execute(sql, (*params, limit)).fetchall()
        return [dict(r) for r in rows]

    # ── Sessions & Decoupled Turn Telemetry ───────────────────────────────

    def create_session(
        self,
        *,
        session_id: str,
        profile_id: str = "family",
        character_id: str | None = None,
        character_version_id: str | None = None,
        ephemeral: bool = False,
        audio_env_preset: str = "speakers",
        vision_mode: str = "off",
        transport_mode: str = "ws_pts",
        active_llm_model: str = "",
        active_tts_model: str = "",
        active_stt_model: str = "",
        active_renderer: str = "",
        conversation_engine: str | None = None,
    ) -> None:
        del conversation_engine
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO sessions(
                    id, profile_id, character_id, character_version_id, ephemeral,
                    audio_env_preset, vision_mode, transport_mode,
                    active_llm_model, active_tts_model, active_stt_model,
                    active_renderer, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                (
                    session_id,
                    profile_id,
                    character_id,
                    character_version_id,
                    1 if ephemeral else 0,
                    audio_env_preset,
                    vision_mode,
                    transport_mode,
                    active_llm_model,
                    active_tts_model,
                    active_stt_model,
                    active_renderer,
                    now,
                ),
            )

    def reopen_session(self, session_id: str) -> bool:
        """Clear `ended_at` when a live call reconnects and resumes an already-closed session."""
        with self._db.write_tx() as conn:
            row = conn.execute(
                "UPDATE sessions SET ended_at = NULL WHERE id = ? AND ended_at IS NOT NULL RETURNING id",
                (session_id,),
            ).fetchone()
        return row is not None

    def close_orphaned_sessions(self) -> int:
        """Stamp `ended_at` on any saved sessions left open across a crash/SIGKILL."""
        with self._db.write_tx() as conn:
            cur = conn.execute(
                "UPDATE sessions SET ended_at = ? WHERE ended_at IS NULL",
                (utc_now_iso(),),
            )
        return int(cur.rowcount or 0)

    def end_session(self, session_id: str) -> None:
        with self._db.write_tx() as conn:
            conn.execute(
                "UPDATE sessions SET ended_at = ? WHERE id = ? AND ended_at IS NULL",
                (utc_now_iso(), session_id),
            )

    def update_session(self, session_id: str, **fields: Any) -> None:
        allowed = {
            "character_id",
            "character_version_id",
            "audio_env_preset",
            "vision_mode",
            "transport_mode",
            "active_llm_model",
            "active_tts_model",
            "active_stt_model",
            "active_renderer",
        }
        updates = [(k, v) for k, v in fields.items() if k in allowed]
        if not updates:
            return
        set_clause = ", ".join(f"{k} = ?" for k, _ in updates)
        params = [v for _, v in updates] + [session_id]
        with self._db.write_tx() as conn:
            conn.execute(f"UPDATE sessions SET {set_clause} WHERE id = ?", params)

    def promote_session_to_saved(self, session_id: str) -> bool:
        """Convert an ephemeral session + its turns into a saved (FTS5-indexed) conversation."""
        with self._db.write_tx() as conn:
            row = conn.execute(
                "UPDATE sessions SET ephemeral = 0 WHERE id = ? AND ephemeral = 1 RETURNING id",
                (session_id,),
            ).fetchone()
            conn.execute(
                "UPDATE turns SET ephemeral = 0 WHERE session_id = ? AND ephemeral = 1",
                (session_id,),
            )
            conn.execute(
                "UPDATE turn_metrics SET session_ephemeral = 0 WHERE session_id = ? AND session_ephemeral = 1",
                (session_id,),
            )
        return row is not None

    def demote_session_to_ephemeral(self, session_id: str) -> bool:
        """Convert a saved session + its turns back to ephemeral (and compact FTS5 tombstones)."""
        with self._db.write_tx() as conn:
            row = conn.execute(
                "UPDATE sessions SET ephemeral = 1 WHERE id = ? AND ephemeral = 0 RETURNING id",
                (session_id,),
            ).fetchone()
            conn.execute(
                "UPDATE turns SET ephemeral = 1 WHERE session_id = ? AND ephemeral = 0",
                (session_id,),
            )
            conn.execute(
                "UPDATE turn_metrics SET session_ephemeral = 1 WHERE session_id = ? AND session_ephemeral = 0",
                (session_id,),
            )
            if row is not None:
                conn.execute("INSERT INTO turns_fts(turns_fts) VALUES('optimize');")
        return row is not None

    def list_session_turns(
        self, session_id: str, *, completed_only: bool = False
    ) -> list[dict[str, Any]]:
        """Ordered turns for one session (both saved and ephemeral)."""
        clauses = ["session_id = ?"]
        if completed_only:
            clauses.extend(
                [
                    "status = 'completed'",
                    "trigger_kind IN ('voice', 'text', 'ptt')",
                    "trim(user_text) != ''",
                ]
            )
        sql = f"""
            SELECT id, session_id, seq_num, ephemeral, character_version_id, trigger_kind,
                   user_text, assistant_text, thinking_text, status, abort_reason,
                   vocal_cues_json, created_at
            FROM turns
            WHERE {' AND '.join(clauses)}
            ORDER BY seq_num ASC, rowid ASC
        """
        with self._db.read_conn() as conn:
            rows = conn.execute(sql, (session_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_ephemeral_session(self, session_id: str) -> list[str]:
        """Delete one unresumable `ephemeral = 1` session + its turns; returns deleted turn IDs."""
        clean_id = str(session_id or "").strip()
        if not clean_id:
            return []
        with self._db.write_tx() as conn:
            turn_rows = conn.execute(
                "SELECT id FROM turns WHERE session_id = ? AND ephemeral = 1",
                (clean_id,),
            ).fetchall()
            turn_ids = [str(r["id"]) for r in turn_rows]
            conn.execute(
                "DELETE FROM sessions WHERE id = ? AND ephemeral = 1",
                (clean_id,),
            )
        return turn_ids

    def purge_ephemeral_sessions(
        self,
        *,
        exclude_session_ids: set[str] | None = None,
        older_than_iso: str | None = None,
        only_session_ids: set[str] | None = None,
    ) -> dict[str, int]:
        """Delete matching `ephemeral = 1` sessions/turns while keeping anonymous `turn_metrics`, then TRUNCATE WAL."""
        clauses = ["ephemeral = 1"]
        params: list[Any] = []
        if only_session_ids is not None:
            clean_only = sorted(s for s in only_session_ids if s)
            if not clean_only:
                return {
                    "purged_sessions": 0,
                    "purged_turns": 0,
                    "wal_busy": 0,
                    "wal_log_frames": 0,
                    "wal_checkpointed": 0,
                }
            marks = ", ".join("?" for _ in clean_only)
            clauses.append(f"id IN ({marks})")
            params.extend(clean_only)
        clean_excl = sorted(s for s in (exclude_session_ids or set()) if s)
        if clean_excl:
            marks = ", ".join("?" for _ in clean_excl)
            clauses.append(f"id NOT IN ({marks})")
            params.extend(clean_excl)
        if older_than_iso is not None:
            clauses.append("ended_at IS NOT NULL AND ended_at < ?")
            params.append(older_than_iso)
        where = " AND ".join(clauses)

        deleted_sessions = 0
        deleted_turns = 0
        with self._db.write_tx() as conn:
            target_rows = conn.execute(f"SELECT id FROM sessions WHERE {where}", params).fetchall()
            target_ids = [str(r["id"]) for r in target_rows]
            if target_ids:
                ph = ", ".join("?" for _ in target_ids)
                deleted_turns = int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM turns WHERE session_id IN ({ph})",
                        target_ids,
                    ).fetchone()[0]
                )
                deleted_sessions = len(target_ids)
                conn.execute(f"DELETE FROM sessions WHERE id IN ({ph})", target_ids)
        busy, log_frames, checkpointed = self._db.wal_checkpoint_truncate()
        return {
            "purged_sessions": deleted_sessions,
            "purged_turns": deleted_turns,
            "wal_busy": busy,
            "wal_log_frames": log_frames,
            "wal_checkpointed": checkpointed,
        }

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._db.read_conn() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_sessions(
        self,
        *,
        profile_id: str | None = None,
        character_id: str | None = None,
        include_empty: bool = False,
        include_ephemeral: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List saved conversations newest-first with turn counts and first-message snippet."""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_ephemeral:
            clauses.append("s.ephemeral = 0")
        if profile_id is not None:
            clauses.append("s.profile_id = ?")
            params.append(profile_id)
        if character_id is not None:
            char = self.get_character(character_id)
            resolved_cid = str(char["id"]) if char is not None else str(character_id)
            clauses.append("s.character_id = ?")
            params.append(resolved_cid)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        having = "" if include_empty else "HAVING COUNT(t.id) > 0"
        sql = f"""
            SELECT s.id,
                   s.profile_id,
                   s.character_id,
                   c.display_name AS character_name,
                   c.slug AS character_slug,
                   s.ephemeral,
                   s.started_at,
                   s.ended_at,
                   COUNT(t.id) AS turn_count,
                   MAX(t.created_at) AS last_turn_at,
                   COALESCE(
                       (
                           SELECT CASE
                               WHEN trim(t2.user_text) != '' THEN t2.user_text
                               ELSE t2.assistant_text
                           END
                           FROM turns t2
                           WHERE t2.session_id = s.id
                             AND (trim(t2.user_text) != '' OR trim(t2.assistant_text) != '')
                           ORDER BY t2.seq_num ASC, t2.rowid ASC
                           LIMIT 1
                       ),
                       ''
                   ) AS preview_text
            FROM sessions s
            LEFT JOIN characters c ON c.id = s.character_id
            LEFT JOIN turns t ON t.session_id = s.id
            {where}
            GROUP BY s.id
            {having}
            ORDER BY COALESCE(MAX(t.created_at), s.started_at) DESC
            LIMIT ?
        """
        capped = max(1, min(200, int(limit)))
        with self._db.read_conn() as conn:
            rows = conn.execute(sql, (*params, capped)).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            preview = " ".join(str(item.get("preview_text") or "").split())
            item["preview_text"] = (preview[:117] + "...") if len(preview) > 120 else preview
            out.append(item)
        return out

    def delete_sessions(
        self,
        *,
        session_ids: list[str] | None = None,
        profile_id: str | None = None,
        character_id: str | None = None,
        include_ephemeral: bool = False,
    ) -> dict[str, Any]:
        """Permanently delete matching conversations (cascades turns, optimizes turns_fts without touching ephemeral rows, preserves anonymous turn_metrics)."""
        if session_ids is None and profile_id is None and character_id is None:
            raise ValueError("delete_sessions requires session_ids, profile_id, or character_id")

        clauses: list[str] = []
        params: list[Any] = []
        if session_ids is not None:
            clean_ids = [str(sid).strip() for sid in session_ids if str(sid).strip()]
            if not clean_ids:
                return {
                    "deleted_sessions": 0,
                    "deleted_turns": 0,
                    "deleted_session_ids": [],
                    "purged_blob_paths": [],
                }
            placeholders = ", ".join("?" for _ in clean_ids)
            clauses.append(f"id IN ({placeholders})")
            params.extend(clean_ids)
        elif not include_ephemeral:
            clauses.append("ephemeral = 0")
        if profile_id is not None:
            clauses.append("profile_id = ?")
            params.append(profile_id)
        if character_id is not None:
            char = self.get_character(character_id)
            resolved_cid = str(char["id"]) if char is not None else str(character_id)
            clauses.append("character_id = ?")
            params.append(resolved_cid)

        where = " AND ".join(clauses)
        with self._db.write_tx() as conn:
            target_rows = conn.execute(
                f"SELECT id FROM sessions WHERE {where}",
                params,
            ).fetchall()
            target_ids = [str(r["id"]) for r in target_rows]
            if not target_ids:
                return {
                    "deleted_sessions": 0,
                    "deleted_turns": 0,
                    "deleted_session_ids": [],
                    "purged_blob_paths": [],
                }
            ph = ", ".join("?" for _ in target_ids)
            turn_count = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM turns WHERE session_id IN ({ph})",
                    target_ids,
                ).fetchone()[0]
            )
            conn.execute(f"DELETE FROM sessions WHERE id IN ({ph})", target_ids)
            # Use 'optimize' (never 'rebuild') so external content='turns' does not index ephemeral=1 rows.
            conn.execute("INSERT INTO turns_fts(turns_fts) VALUES('optimize');")

        return {
            "deleted_sessions": len(target_ids),
            "deleted_turns": turn_count,
            "deleted_session_ids": target_ids,
            "purged_blob_paths": [],
        }

    def record_turn(
        self,
        *,
        turn_id: str,
        session_id: str,
        seq_num: int,
        character_version_id: str | None,
        trigger_kind: str,
        user_text: str,
        assistant_text: str,
        thinking_text: str,
        status: str,
        abort_reason: str | None,
        metrics: TurnMetrics,
        vision_blob_sha256: str | None = None,
        vocal_cues: dict[str, Any] | None = None,
    ) -> None:
        del vision_blob_sha256  # Privacy invariant: webcam frames are never stored on turns.
        now = utc_now_iso()
        vc = vocal_cues or {}
        vocal_cues_json = json.dumps(vc, ensure_ascii=False)
        tts_mood_tag = (str(vc.get("mood") or "").strip() or None) if isinstance(vc, dict) else None
        tts_prosody_active = 1 if (isinstance(vc, dict) and bool(vc.get("prosody"))) else 0

        with self._db.write_tx() as conn:
            sess_row = conn.execute(
                """
                SELECT ephemeral, profile_id, character_id,
                       active_llm_model, active_tts_model, active_stt_model,
                       active_renderer, transport_mode
                FROM sessions WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
            sess_ephemeral = int(sess_row["ephemeral"]) if sess_row is not None else 1
            profile_id = str(sess_row["profile_id"]) if sess_row is not None else None
            char_id = sess_row["character_id"] if sess_row is not None else None
            active_llm = str(sess_row["active_llm_model"] or "") if sess_row is not None else ""
            active_tts = str(sess_row["active_tts_model"] or "") if sess_row is not None else ""
            active_stt = str(sess_row["active_stt_model"] or "") if sess_row is not None else ""
            active_renderer = str(sess_row["active_renderer"] or "") if sess_row is not None else ""
            transport_mode = str(sess_row["transport_mode"] or "ws_pts") if sess_row is not None else "ws_pts"

            tts_voice_source: str | None = None
            if character_version_id:
                vrow = conn.execute(
                    "SELECT character_id, voice_source FROM character_versions WHERE id = ?",
                    (character_version_id,),
                ).fetchone()
                if vrow is not None:
                    char_id = char_id or vrow["character_id"]
                    tts_voice_source = str(vrow["voice_source"] or "builtin")

            conn.execute(
                """
                INSERT INTO turns(
                    id, session_id, seq_num, ephemeral, character_version_id, trigger_kind,
                    user_text, assistant_text, thinking_text,
                    vocal_cues_json, status, abort_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    assistant_text = excluded.assistant_text,
                    thinking_text = excluded.thinking_text,
                    vocal_cues_json = excluded.vocal_cues_json,
                    status = excluded.status,
                    abort_reason = excluded.abort_reason
                """,
                (
                    turn_id,
                    session_id,
                    seq_num,
                    sess_ephemeral,
                    character_version_id,
                    trigger_kind,
                    user_text,
                    assistant_text,
                    thinking_text,
                    vocal_cues_json,
                    status,
                    abort_reason,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO turn_metrics(
                    turn_id, session_id, profile_id, character_id, character_version_id,
                    seq_num, trigger_kind, status, abort_reason, session_ephemeral,
                    active_llm_model, active_tts_model, active_stt_model, active_renderer,
                    transport_mode, tts_voice_source, tts_voice_cache, tts_prosody_active,
                    tts_mood_tag, stt_ms, vad_endpoint_ms, llm_ttft_ms, llm_total_ms,
                    tts_first_audio_ms, tts_chunks, renderer_first_frame_ms,
                    renderer_avg_frame_ms, renderer_fps, renderer_vram_mb,
                    e2e_first_frame_ms, e2e_turn_ms, delivery_first_frame_ms,
                    delivery_playback_end_ms, client_first_frame_ms,
                    client_playback_end_ms, client_rtc_audio_jitter_ms,
                    client_rtc_video_jitter_ms, vision_attached, llm_tok_per_sec,
                    llm_prompt_tokens, llm_output_tokens, llm_cache_read_tokens,
                    llm_cache_outcome, llm_cache_cause, heylook_stt_req_id,
                    heylook_llm_req_id, heylook_tts_req_ids_json, extra_perf_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(turn_id) DO UPDATE SET
                    status = excluded.status,
                    abort_reason = excluded.abort_reason,
                    llm_total_ms = excluded.llm_total_ms,
                    e2e_turn_ms = excluded.e2e_turn_ms,
                    extra_perf_json = excluded.extra_perf_json
                """,
                (
                    turn_id,
                    session_id,
                    profile_id,
                    char_id,
                    character_version_id,
                    int(seq_num),
                    trigger_kind,
                    status,
                    abort_reason,
                    sess_ephemeral,
                    active_llm,
                    active_tts,
                    active_stt,
                    active_renderer,
                    transport_mode,
                    tts_voice_source,
                    metrics.tts_voice_cache,
                    tts_prosody_active,
                    tts_mood_tag,
                    metrics.stt_ms,
                    metrics.vad_endpoint_ms,
                    metrics.llm_ttft_ms,
                    metrics.llm_total_ms,
                    metrics.tts_first_audio_ms,
                    metrics.tts_chunks,
                    metrics.renderer_first_frame_ms,
                    metrics.renderer_avg_frame_ms,
                    metrics.renderer_fps,
                    metrics.renderer_vram_mb,
                    metrics.e2e_first_frame_ms,
                    metrics.e2e_turn_ms,
                    metrics.delivery_first_frame_ms,
                    metrics.delivery_playback_end_ms,
                    metrics.client_first_frame_ms,
                    metrics.client_playback_end_ms,
                    metrics.client_rtc_audio_jitter_ms,
                    metrics.client_rtc_video_jitter_ms,
                    1 if metrics.vision_attached else 0,
                    metrics.llm_tok_per_sec,
                    metrics.llm_prompt_tokens,
                    metrics.llm_output_tokens,
                    metrics.llm_cache_read_tokens,
                    metrics.llm_cache_outcome,
                    metrics.llm_cache_cause,
                    metrics.heylook_stt_req_id,
                    metrics.heylook_request_id,
                    json.dumps(metrics.heylook_tts_req_ids),
                    json.dumps(metrics.heylook_perf or {}),
                    now,
                ),
            )

    LATE_TURN_METRIC_COLUMNS: frozenset[str] = frozenset(
        {
            "delivery_first_frame_ms",
            "delivery_playback_end_ms",
            "client_first_frame_ms",
            "client_playback_end_ms",
            "client_rtc_audio_jitter_ms",
            "client_rtc_video_jitter_ms",
        }
    )

    def update_turn_delivery(self, turn_id: str, values: dict[str, float]) -> None:
        """Fill late delivery timings on a saved turn; a value already set is kept."""
        cols = [c for c in values if c in self.LATE_TURN_METRIC_COLUMNS]
        if not cols:
            return
        assignments = ", ".join(f"{c} = COALESCE({c}, ?)" for c in cols)
        with self._db.write_tx() as conn:
            conn.execute(
                f"UPDATE turn_metrics SET {assignments} WHERE turn_id = ?",
                (*[float(values[c]) for c in cols], turn_id),
            )

    def list_recent_turns(
        self,
        *,
        limit: int = 50,
        session_id: str | None = None,
        profile_id: str | None = None,
        query: str | None = None,
        trigger_kind: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if profile_id:
            clauses.append("m.profile_id = ?")
            params.append(profile_id)
        if session_id:
            clauses.append("m.session_id = ?")
            params.append(session_id)
        if trigger_kind and trigger_kind in ("voice", "text", "ptt", "proactive_vision", "banter"):
            clauses.append("m.trigger_kind = ?")
            params.append(trigger_kind)

        clean_q = (query or "").strip()
        join_kw = "LEFT JOIN"
        if clean_q:
            join_kw = "INNER JOIN"
            clauses.append("t.id IS NOT NULL")
            clauses.append("t.ephemeral = 0")
            fts_expr = _build_fts_prefix_query(clean_q)
            if fts_expr:
                clauses.append(
                    "t.rowid IN (SELECT rowid FROM turns_fts WHERE turns_fts MATCH ?)"
                )
                params.append(fts_expr)
            else:
                like_pat = f"%{clean_q}%"
                clauses.append("(t.user_text LIKE ? OR t.assistant_text LIKE ?)")
                params.extend([like_pat, like_pat])

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT COALESCE(t.id, m.turn_id, printf('metric-%d', m.id)) AS id,
                   CASE WHEN m.session_ephemeral = 0 THEN m.session_id ELSE NULL END AS session_id,
                   m.profile_id,
                   m.character_id,
                   m.seq_num,
                   m.trigger_kind,
                   CASE WHEN t.id IS NOT NULL AND t.ephemeral = 0 THEN t.user_text ELSE '' END AS user_text,
                   CASE WHEN t.id IS NOT NULL AND t.ephemeral = 0 THEN t.assistant_text ELSE '' END AS assistant_text,
                   CASE WHEN t.id IS NOT NULL AND t.ephemeral = 0 THEN t.vocal_cues_json ELSE '{{}}' END AS vocal_cues_json,
                   m.status,
                   m.abort_reason,
                   m.session_ephemeral,
                   m.created_at,
                   m.stt_ms,
                   m.llm_ttft_ms,
                   m.llm_total_ms,
                   m.tts_first_audio_ms,
                   m.tts_chunks,
                   m.renderer_first_frame_ms,
                   m.renderer_avg_frame_ms,
                   m.renderer_fps,
                   m.e2e_first_frame_ms,
                   m.e2e_turn_ms,
                   m.vision_attached,
                   m.llm_tok_per_sec,
                   m.llm_cache_outcome,
                   m.llm_cache_cause,
                   m.llm_cache_read_tokens,
                   m.heylook_stt_req_id,
                   m.heylook_llm_req_id,
                   m.vad_endpoint_ms,
                   m.delivery_first_frame_ms,
                   m.delivery_playback_end_ms,
                   m.client_first_frame_ms,
                   m.client_playback_end_ms,
                   m.client_rtc_audio_jitter_ms,
                   m.client_rtc_video_jitter_ms,
                   m.tts_voice_source,
                   m.tts_voice_cache,
                   m.tts_mood_tag
            FROM turn_metrics m
            {join_kw} turns t ON t.id = m.turn_id AND t.ephemeral = 0
            {where}
            ORDER BY m.created_at DESC, m.id DESC
            LIMIT ?
        """
        with self._db.read_conn() as conn:
            rows = conn.execute(sql, (*params, limit)).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def summarize_turns(rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute aggregate latency & KV cache summary over a list of turn rows."""

        def _avg(key: str) -> float | None:
            vals = [float(r[key]) for r in rows if r.get(key) is not None]
            return round(sum(vals) / len(vals), 1) if vals else None

        cache_outcomes = [
            str(r["llm_cache_outcome"]).lower() for r in rows if r.get("llm_cache_outcome")
        ]
        hits = sum(1 for o in cache_outcomes if o in ("hit", "reused"))
        return {
            "count": len(rows),
            "avg_ttft_ms": _avg("llm_ttft_ms"),
            "avg_tts_ms": _avg("tts_first_audio_ms"),
            "avg_e2e_first_frame_ms": _avg("e2e_first_frame_ms"),
            "cache_hit_rate": round(hits / len(cache_outcomes), 3) if cache_outcomes else None,
            "passed_count": sum(1 for r in rows if r.get("status") == "passed"),
            "banter_count": sum(1 for r in rows if r.get("trigger_kind") == "banter"),
            "latency": latency_summary(rows),
        }

    # ── Portable character.toml Bundle Export / Import ────────────────────

    def _builtin_sheet_marks(self, character_id: str) -> tuple[bool, bool]:
        """(persona unedited, speaking style unedited) for a built-in; both False otherwise."""
        with self._db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT c.id, c.is_builtin, v.origin, v.change_note, v.name, v.tagline, v.badge,
                       v.system_prompt, v.tts_instruct
                FROM characters c
                JOIN character_versions v ON v.id = c.active_version_id
                WHERE c.id = ?
                """,
                (character_id,),
            ).fetchone()
            if row is None or not row["is_builtin"]:
                return False, False
            return _builtin_sheet_state(conn, row["id"], row)

    def _is_builtin_sheet_unedited(self, character_id: str) -> bool:
        """True when a built-in's whole sheet, speaking style included, is still the app's."""
        return all(self._builtin_sheet_marks(character_id))

    def _list_all_active_memories(self, character_id: str) -> list[dict[str, Any]]:
        char = self.get_character(character_id)
        if char is None:
            return []
        with self._db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT m.*, p.display_name AS profile_name
                FROM character_memories m
                LEFT JOIN profiles p ON p.id = m.profile_id
                WHERE m.character_id = ? AND m.active = 1
                ORDER BY m.profile_id ASC, m.pinned DESC, m.created_at ASC, m.id ASC
                """,
                (char["id"],),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_character_bundle(
        self,
        character_id: str,
        dest_dir: str | Path,
        *,
        profile_id: str = "family",
        all_profiles: bool = False,
        include_memories: bool = True,
    ) -> Path:
        char = self.get_character(character_id)
        if char is None or not char.get("active_version"):
            raise NotFoundError(f"Character not found: {character_id}")
        v = char["active_version"]
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        portrait_rel = ""
        if v.get("primary_portrait_sha256"):
            meta = self._blobs.get_metadata(v["primary_portrait_sha256"])
            raw = self._blobs.read_bytes(v["primary_portrait_sha256"])
            if meta and raw is not None:
                portrait_rel = f"portrait.{meta['ext']}"
                (out_dir / portrait_rel).write_bytes(raw)

        voice_rel = ""
        if v.get("voice_ref_sha256"):
            v_meta = self._blobs.get_metadata(v["voice_ref_sha256"])
            raw = self._blobs.read_bytes(v["voice_ref_sha256"])
            if raw is not None:
                v_ext = (str((v_meta or {}).get("ext") or "wav").strip().lower() or "wav")
                voice_rel = "voice_ref.wav" if v_ext == "wav" else f"voice_ref.{v_ext}"
                (out_dir / voice_rel).write_bytes(raw)

        poses_dir = out_dir / "poses"
        for pose in char.get("poses") or []:
            if pose["pose_key"] == "default":
                continue
            meta = self._blobs.get_metadata(pose["blob_sha256"])
            raw = self._blobs.read_bytes(pose["blob_sha256"])
            if meta and raw is not None:
                poses_dir.mkdir(parents=True, exist_ok=True)
                (poses_dir / f"{pose['pose_key']}.{meta['ext']}").write_bytes(raw)

        if include_memories:
            memories = self.list_memories(char["id"], profile_id=profile_id, active_only=True)
            if memories:
                lines = [f"- [{m['category']}] {m['fact_text']}" for m in memories]
                (out_dir / "memory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            if all_profiles:
                all_mem = self._list_all_active_memories(char["id"])
                if all_mem:
                    prof_seen: dict[str, str] = {}
                    mem_items: list[dict[str, Any]] = []
                    for m in all_mem:
                        pid = str(m["profile_id"] or "family")
                        prof_seen.setdefault(pid, str(m.get("profile_name") or pid))
                        mem_items.append(
                            {
                                "profile_id": pid,
                                "category": str(m.get("category") or "fact"),
                                "fact_text": str(m.get("fact_text") or ""),
                                "pinned": bool(m.get("pinned")),
                            }
                        )
                    payload = {
                        "profiles": [
                            {"id": pid, "display_name": name} for pid, name in prof_seen.items()
                        ],
                        "memories": mem_items,
                    }
                    (out_dir / "memories.json").write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

        extras = v.get("extras") or {}
        tags = [str(t) for t in (char.get("tags") or []) if str(t).strip()]
        starter_hooks = [str(h) for h in (v.get("starter_hooks") or []) if str(h).strip()]
        dumb_val = "true" if v.get("dumb_mode") else "false"
        mem_enabled_val = "true" if char.get("memory_enabled", True) else "false"
        show_own_val = "true" if v.get("show_own_portrait", True) else "false"
        appearance_summary = str(v.get("appearance_summary") or "").strip()

        toml_lines = [
            f"slug = {_toml_escape(char['slug'])}",
            f"name = {_toml_escape(v['name'])}",
            f"tagline = {_toml_escape(v.get('tagline', ''))}",
            f"badge = {_toml_escape(v.get('badge', 'LIVE'))}",
            f"greeting = {_toml_escape(v.get('greeting', ''))}",
            f"system_prompt = {_toml_multiline(v.get('system_prompt', ''))}",
            f"appearance_summary = {_toml_escape(appearance_summary)}",
            f"show_own_portrait = {show_own_val}",
            f"portrait = {_toml_escape(portrait_rel)}",
            f"memory_enabled = {mem_enabled_val}",
            f"dumb_mode = {dumb_val}",
            f"tags = [{', '.join(_toml_escape(t) for t in tags)}]",
            f"starter_hooks = [{', '.join(_toml_escape(h) for h in starter_hooks)}]",
        ]
        if char.get("is_builtin"):
            persona_unedited, style_unedited = self._builtin_sheet_marks(char["id"])
            toml_lines.append(
                f"sheet_unedited = {'true' if persona_unedited and style_unedited else 'false'}"
            )
            toml_lines.append(f"persona_unedited = {'true' if persona_unedited else 'false'}")
        if char.get("heylook_preset_id"):
            toml_lines.append(f"heylook_preset_id = {_toml_escape(str(char['heylook_preset_id']))}")
        if char.get("heylook_preset_name"):
            toml_lines.append(
                f"heylook_preset_name = {_toml_escape(str(char['heylook_preset_name']))}"
            )
        toml_lines += [
            "",
            "[voice]",
            f"mode = {_toml_escape(v.get('voice_mode', 'custom_voice'))}",
            f"voice_id = {_toml_escape(v.get('voice_id', 'default'))}",
            f"tts_instruct = {_toml_escape(v.get('tts_instruct', ''))}",
            f"ref_audio = {_toml_escape(voice_rel)}",
            f"ref_text = {_toml_escape(v.get('voice_ref_text', ''))}",
            f"speed = {float(v.get('speech_speed', 1.0))}",
            f"pitch_semitones = {float(v.get('speech_pitch_semitones', 0.0))}",
            f"fx_preset = {_toml_escape(v.get('voice_fx_preset', 'none'))}",
        ]
        if extras.get("voice_source") in ("recording", "description"):
            toml_lines.append(f"source = {_toml_escape(str(extras['voice_source']))}")
        design_desc = str(v.get("voice_design_description") or "").strip()
        if design_desc:
            toml_lines.append(f"design_description = {_toml_escape(design_desc)}")
        if isinstance(v.get("dynamic_emotion_instruct"), bool):
            toml_lines.append(
                f"dynamic_emotion_instruct = {'true' if v['dynamic_emotion_instruct'] else 'false'}"
            )
        from talking_head.clients.tts import TTS_OVERRIDE_KEYS

        tts_prosody = v.get("tts_prosody") or {}
        if isinstance(tts_prosody, dict) and tts_prosody:
            toml_lines += ["", "[voice.prosody]"]
            for ax in sorted(tts_prosody.keys()):
                val = tts_prosody[ax]
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    toml_lines.append(f"{ax} = {float(val)}")
        qtts = v.get("tts_sampling") or (v.get("engine_overrides") or {}).get("qwen3_tts") or {}
        if isinstance(qtts, dict):
            export_qtts = {
                k: qtts[k]
                for k in TTS_OVERRIDE_KEYS
                if k in qtts and qtts[k] is not None
            }
            if export_qtts:
                toml_lines += ["", "[voice.overrides]"]
                for k in TTS_OVERRIDE_KEYS:
                    if k not in export_qtts:
                        continue
                    val = export_qtts[k]
                    if isinstance(val, str):
                        toml_lines.append(f"{k} = {_toml_escape(val)}")
                    elif isinstance(val, bool):
                        continue
                    elif isinstance(val, int):
                        toml_lines.append(f"{k} = {int(val)}")
                    elif isinstance(val, float) and math.isfinite(val):
                        toml_lines.append(f"{k} = {val}")
        llm_temp = v.get("llm_temperature")
        if isinstance(llm_temp, (int, float)) and not isinstance(llm_temp, bool) and math.isfinite(float(llm_temp)):
            toml_lines += ["", "[llm]", f"temperature = {float(llm_temp)}"]
        (out_dir / "character.toml").write_text("\n".join(toml_lines) + "\n", encoding="utf-8")
        return out_dir

    def _restore_bundle_memories(
        self,
        char_id: str,
        root: Path,
        *,
        default_profile_id: str,
        warnings: list[str] | None = None,
    ) -> int:
        added = 0
        norm_cache: dict[str, set[str]] = {}

        def _warn(msg: str) -> None:
            logger.warning("Bundle memory restore warning for %s: %s", char_id, msg)
            if warnings is not None:
                warnings.append(msg)

        def _seen_for(pid: str) -> set[str]:
            if pid not in norm_cache:
                existing = self.list_memories(char_id, profile_id=pid, active_only=True)
                norm_cache[pid] = {
                    " ".join(str(m.get("fact_text") or "").strip().lower().split())
                    for m in existing
                }
            return norm_cache[pid]

        def _ensure_profile(pid: str, display_name: str = "") -> str:
            clean = _slugify(pid) if pid != "family" else "family"
            if self.get_profile(clean) is None:
                self.create_profile(
                    display_name=(display_name or clean).strip(),
                    role="member",
                    profile_id=clean,
                )
            return clean

        mem_json_file = safe_bundle_path(root, "memories.json")
        if mem_json_file is not None:
            try:
                parsed = json.loads(mem_json_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                _warn(f"Skipped unreadable memories.json: {exc}")
                return 0
            if not isinstance(parsed, dict):
                _warn("Skipped malformed memories.json: root must be a JSON object")
                return 0
            prof_names = {
                str(p.get("id") or ""): str(p.get("display_name") or "")
                for p in (parsed.get("profiles") or [])
                if isinstance(p, dict) and p.get("id")
            }
            for item in parsed.get("memories") or []:
                if not isinstance(item, dict):
                    continue
                fact = str(item.get("fact_text") or "").strip()
                if not fact:
                    continue
                raw_pid = str(item.get("profile_id") or default_profile_id).strip() or "family"
                pid = _ensure_profile(raw_pid, prof_names.get(raw_pid, ""))
                cat = str(item.get("category") or "fact").strip()
                if cat not in ("fact", "preference", "event", "inside_joke", "relationship"):
                    cat = "fact"
                norm = " ".join(fact.lower().split())
                seen = _seen_for(pid)
                if norm in seen:
                    continue
                self.add_memory(
                    char_id,
                    fact_text=fact,
                    profile_id=pid,
                    category=cat,
                    pinned=bool(item.get("pinned", False)),
                )
                seen.add(norm)
                added += 1
            return added

        mem_file = safe_bundle_path(root, "memory.md")
        if mem_file is not None:
            try:
                lines = mem_file.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError) as exc:
                _warn(f"Skipped unreadable memory.md: {exc}")
                return 0
            pid = _ensure_profile(default_profile_id)
            seen = _seen_for(pid)
            for line in lines:
                txt = line.strip().lstrip("-").strip()
                if not txt:
                    continue
                cat = "fact"
                if txt.startswith("[") and "]" in txt:
                    tag, rest = txt[1:].split("]", 1)
                    if tag.strip() in ("fact", "preference", "event", "inside_joke", "relationship"):
                        cat = tag.strip()
                        txt = rest.strip()
                if not txt:
                    continue
                norm = " ".join(txt.lower().split())
                if norm in seen:
                    continue
                self.add_memory(char_id, fact_text=txt, profile_id=pid, category=cat)
                seen.add(norm)
                added += 1
        return added

    @staticmethod
    def _discover_bundle_dirs(root: Path) -> list[Path]:
        if (root / "character.toml").is_file():
            return [root]
        if (root / "characters").is_dir():
            return sorted(
                d
                for d in (root / "characters").iterdir()
                if d.is_dir() and not d.is_symlink() and (d / "character.toml").is_file()
            )
        return sorted(
            d
            for d in root.iterdir()
            if d.is_dir() and not d.is_symlink() and (d / "character.toml").is_file()
        )

    def import_character_bundle(
        self,
        src_dir: str | Path,
        *,
        on_conflict: str = "create",
        profile_id: str = "family",
        include_memories: bool = True,
        allow_builtin_overwrite: bool = True,
        reserved_preset_ids: set[str] | frozenset[str] | None = None,
    ) -> dict[str, Any]:
        if on_conflict not in ("create", "update", "skip"):
            raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")

        root = Path(src_dir)
        manifest_path = root / "character.toml"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing character.toml in {root}")
        raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        voice_sec = raw.get("voice") if isinstance(raw.get("voice"), dict) else {}

        slug = _slugify(str(raw.get("slug") or root.name))
        name = str(raw.get("name") or root.name).strip() or root.name
        tagline = str(raw.get("tagline") or "")
        badge = str(raw.get("badge") or "CUSTOM · LIVE")
        greeting = str(raw.get("greeting") or "")
        system_prompt = str(raw.get("system_prompt") or "")
        memory_enabled = bool(raw.get("memory_enabled", True))
        raw_tags = raw.get("tags")
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        raw_hooks = raw.get("starter_hooks")
        starter_hooks = (
            [str(h).strip() for h in raw_hooks if str(h).strip()]
            if isinstance(raw_hooks, list)
            else []
        )
        llm_sec = raw.get("llm") if isinstance(raw.get("llm"), dict) else {}
        sheet_unedited = bool(raw.get("sheet_unedited", False))
        persona_unedited = sheet_unedited or bool(raw.get("persona_unedited", False))

        speech_speed = _parse_bundle_finite_float(
            voice_sec.get("speed"), field="voice.speed", default=1.0, lo=0.75, hi=1.35
        )
        speech_pitch = _parse_bundle_finite_float(
            voice_sec.get("pitch_semitones"),
            field="voice.pitch_semitones",
            default=0.0,
            lo=-6.0,
            hi=6.0,
        )
        voice_fx = str(voice_sec.get("fx_preset") or "none").strip().lower()
        if voice_fx not in VALID_VOICE_FX:
            voice_fx = "none"

        voice_mode = str(voice_sec.get("mode") or "custom_voice").strip()
        if voice_mode not in ("custom_voice", "cloned_voice", "external"):
            voice_mode = "custom_voice"
        voice_id = str(voice_sec.get("voice_id") or "default").strip() or "default"
        tts_instruct = str(voice_sec.get("tts_instruct") or "")
        voice_ref_text = str(voice_sec.get("ref_text") or "")

        extras: dict[str, Any] = {}
        if "dumb_mode" in raw:
            extras["dumb_mode"] = bool(raw["dumb_mode"])
        if "appearance_summary" in raw:
            clean_app = str(raw.get("appearance_summary") or "").strip()
            extras["appearance_summary"] = clean_app or None
        if "show_own_portrait" in raw:
            extras["show_own_portrait"] = bool(raw["show_own_portrait"])
        raw_vsrc = str(voice_sec.get("source") or "").strip()
        if raw_vsrc in ("recording", "description") and voice_mode != "custom_voice":
            extras["voice_source"] = raw_vsrc
        elif voice_mode == "custom_voice":
            extras["voice_source"] = None
            extras["voice_design_description"] = None
        if "design_description" in voice_sec:
            clean_dd = str(voice_sec.get("design_description") or "").strip()
            extras["voice_design_description"] = clean_dd or None
        if isinstance(voice_sec.get("dynamic_emotion_instruct"), bool):
            extras["dynamic_emotion_instruct"] = bool(voice_sec["dynamic_emotion_instruct"])

        from talking_head.clients.tts import TTS_OVERRIDE_KEYS, sanitize_tts_overrides

        imported_overrides: dict[str, Any] = {}
        raw_prosody_sec = voice_sec.get("prosody")
        imported_prosody: dict[str, float] = {}
        if isinstance(raw_prosody_sec, dict):
            for ak, av in raw_prosody_sec.items():
                clean_ax = str(ak or "").strip().lower()
                if clean_ax and isinstance(av, (int, float)) and not isinstance(av, bool) and math.isfinite(float(av)):
                    clamped = round(max(-2.0, min(2.0, float(av))), 3)
                    if abs(clamped) >= 1e-3:
                        imported_prosody[clean_ax] = clamped
        imported_overrides["tts_prosody"] = imported_prosody or None
        raw_voice_ov = voice_sec.get("overrides")
        imported_tts_overrides: dict[str, Any] = {}
        if isinstance(raw_voice_ov, dict) and raw_voice_ov:
            imported_tts_overrides = sanitize_tts_overrides(raw_voice_ov)
        imported_overrides["qwen3_tts"] = dict(imported_tts_overrides) if imported_tts_overrides else None

        imported_temp: float | None = None
        if "temperature" in llm_sec and llm_sec.get("temperature") is not None:
            imported_temp = round(
                _parse_bundle_finite_float(
                    llm_sec.get("temperature"),
                    field="llm.temperature",
                    default=0.9,
                    lo=0.0,
                    hi=2.0,
                ),
                2,
            )
            imported_overrides["llm"] = {"temperature": imported_temp}
        else:
            imported_overrides["llm"] = None

        raw_preset_id = str(raw.get("heylook_preset_id") or "").strip() or None
        raw_preset_name = str(raw.get("heylook_preset_name") or "").strip() or None
        blocked_preset_ids: set[str] = set()
        if reserved_preset_ids:
            blocked_preset_ids.update(
                str(pid).strip() for pid in reserved_preset_ids if str(pid or "").strip()
            )
        if is_app_system_preset_name(raw_preset_name) or (
            raw_preset_id is not None and raw_preset_id in blocked_preset_ids
        ):
            raw_preset_id = None
            raw_preset_name = None

        existing = self.get_character(slug)
        active_existing = existing if (existing is not None and existing.get("archived_at") is None) else None

        if on_conflict == "skip" and active_existing is not None:
            return {**active_existing, "import_action": "skipped", "import_warnings": []}

        if on_conflict == "update" and active_existing is not None:
            if active_existing.get("is_builtin") and not allow_builtin_overwrite:
                return {
                    **active_existing,
                    "import_action": "skipped",
                    "skip_reason": "builtin_requires_admin",
                    "import_warnings": [],
                }

        is_update = on_conflict == "update" and active_existing is not None
        exclude_id = str(active_existing["id"]) if is_update else ""
        warnings: list[str] = []

        portrait_bytes: bytes | None = None
        portrait_ext = "png"
        portrait_mime = "image/png"
        portrait_digest: str | None = None
        portrait_rel = str(raw.get("portrait") or "").strip()
        pfile = safe_bundle_path(root, portrait_rel) if portrait_rel else None
        if portrait_rel and pfile is None:
            warnings.append(f"Portrait file {portrait_rel!r} missing in bundle")
        elif pfile is not None:
            portrait_ext = pfile.suffix.lstrip(".").lower() or "png"
            portrait_mime = "image/jpeg" if portrait_ext in ("jpg", "jpeg") else f"image/{portrait_ext}"
            try:
                portrait_bytes = pfile.read_bytes()
                portrait_digest = hashlib.sha256(portrait_bytes).hexdigest()
            except OSError as exc:
                warnings.append(f"Portrait file {portrait_rel!r} unreadable: {exc}")

        voice_bytes: bytes | None = None
        voice_digest: str | None = None
        voice_ext = "wav"
        voice_mime = "audio/wav"
        voice_rel = str(voice_sec.get("ref_audio") or "").strip()
        vfile = safe_bundle_path(root, voice_rel) if voice_rel else None
        missing_voice_ref = False
        if voice_rel and vfile is None:
            missing_voice_ref = True
            warnings.append(f"Voice sample file {voice_rel!r} missing in bundle")
        elif vfile is not None:
            voice_ext = vfile.suffix.lstrip(".").lower() or "wav"
            voice_mime = {
                "wav": "audio/wav",
                "mp3": "audio/mpeg",
                "flac": "audio/flac",
                "ogg": "audio/ogg",
                "m4a": "audio/mp4",
                "webm": "audio/webm",
            }.get(voice_ext, "audio/wav")
            try:
                voice_bytes = vfile.read_bytes()
                voice_digest = hashlib.sha256(voice_bytes).hexdigest()
            except OSError as exc:
                missing_voice_ref = True
                warnings.append(f"Voice sample file {voice_rel!r} unreadable: {exc}")

        pose_entries: list[tuple[str, bytes, str, str]] = []
        poses_dir = root / "poses"
        if poses_dir.is_dir() and not poses_dir.is_symlink():
            for pose_cand in sorted(poses_dir.iterdir()):
                if pose_cand.stem == "default":
                    continue
                if pose_cand.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                    continue
                safe_pose = safe_bundle_path(root, f"poses/{pose_cand.name}")
                if safe_pose is None:
                    continue
                ext = safe_pose.suffix.lstrip(".").lower() or "png"
                mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
                try:
                    pose_entries.append((safe_pose.stem, safe_pose.read_bytes(), mime, ext))
                except OSError as exc:
                    warnings.append(f"Skipped unreadable pose {pose_cand.name}: {exc}")

        existing_ver = (active_existing.get("active_version") or {}) if is_update else {}
        if is_update and missing_voice_ref and existing_ver.get("voice_ref_sha256"):
            voice_ref_text = str(existing_ver.get("voice_ref_text") or "")
            if (
                voice_mode == "cloned_voice"
                and existing_ver.get("voice_mode") == "cloned_voice"
                and existing_ver.get("voice_id")
            ):
                voice_id = str(existing_ver["voice_id"])

        effective_voice_ref = voice_digest if voice_digest is not None else existing_ver.get("voice_ref_sha256")
        if voice_mode == "cloned_voice":
            if effective_voice_ref is None:
                voice_mode = "custom_voice"
                voice_id = "default"
                extras["voice_source"] = None
                extras["voice_design_description"] = None
                warnings.append("Cloned voice sample missing in bundle; defaulted to built-in voice")
            elif voice_id != "default":
                voice_id = self._unique_cloned_voice_id(
                    voice_id, slug_hint=slug, exclude_character_id=exclude_id
                )
        elif voice_mode == "external" and voice_id != "default":
            if self._is_foreign_clone_voice(voice_id, exclude_character_id=exclude_id):
                raise ValueError(f"Voice name {voice_id!r} belongs to another character")
        elif voice_mode == "custom_voice" and voice_id != "default":
            if self._is_foreign_clone_voice(voice_id, exclude_character_id=exclude_id):
                warnings.append(
                    f"Voice name {voice_id!r} belongs to another character's clone; defaulted to built-in voice"
                )
                voice_id = "default"

        change_note = f"Imported bundle ({slug})"
        ver_origin = "bundle_import"
        if (
            is_update
            and active_existing.get("is_builtin")
            and persona_unedited
            and not raw_preset_id
            and not raw_preset_name
            and slug in DEFAULT_PERSONAS
        ):
            shipped = DEFAULT_PERSONAS[slug]
            name = shipped.name
            tagline = shipped.tagline
            badge = shipped.badge
            system_prompt = shipped.system_prompt
            if sheet_unedited:
                tts_instruct = shipped.tts_instruct
                change_note = _SHEET_UPDATE_KEPT_NOTE
                ver_origin = "builtin_update_kept_other"
            else:
                change_note = _PERSONA_UPDATE_KEPT_NOTE
                ver_origin = "builtin_update_kept_style"

        if is_update:
            assert active_existing is not None
            eff_portrait_sha = (
                portrait_digest
                if portrait_digest is not None
                else existing_ver.get("primary_portrait_sha256")
            )
            eff_voice_sha = (
                voice_digest
                if voice_digest is not None
                else existing_ver.get("voice_ref_sha256")
            )
            eff_voice_ref_text = (
                voice_ref_text
                if (voice_digest is not None or voice_ref_text or not existing_ver.get("voice_ref_sha256"))
                else str(existing_ver.get("voice_ref_text") or "")
            )
            cur_extras = {
                k: v
                for k, v in (existing_ver.get("extras") or {}).items()
                if not (k == "dumb_mode" and not v)
                and not (k == "show_own_portrait" and bool(v))
                and not (k == "appearance_summary" and not str(v or "").strip())
            }
            next_extras = {
                k: v
                for k, v in {**cur_extras, **extras}.items()
                if v is not None
                and not (k == "dumb_mode" and not v)
                and not (k == "show_own_portrait" and bool(v))
                and not (k == "appearance_summary" and not str(v or "").strip())
            }
            existing_hooks = [
                str(h).strip()
                for h in (existing_ver.get("starter_hooks") or [])
                if str(h).strip()
            ]
            existing_prosody = dict(existing_ver.get("tts_prosody") or {})
            existing_qtts = (existing_ver.get("engine_overrides") or {}).get("qwen3_tts") or {}
            existing_tts_overrides = (
                {
                    k: existing_qtts[k]
                    for k in TTS_OVERRIDE_KEYS
                    if k in existing_qtts and existing_qtts[k] is not None
                }
                if isinstance(existing_qtts, dict)
                else {}
            )
            tts_overrides_match = set(imported_tts_overrides.keys()) == set(
                existing_tts_overrides.keys()
            ) and all(
                (
                    abs(float(imported_tts_overrides[k]) - float(existing_tts_overrides[k])) <= 1e-6
                    if isinstance(imported_tts_overrides[k], float)
                    or isinstance(existing_tts_overrides[k], float)
                    else imported_tts_overrides[k] == existing_tts_overrides[k]
                )
                for k in imported_tts_overrides
            )
            existing_temp = existing_ver.get("llm_temperature")
            temp_matches = (
                (imported_temp is None and existing_temp is None)
                or (
                    imported_temp is not None
                    and isinstance(existing_temp, (int, float))
                    and abs(float(imported_temp) - float(existing_temp)) <= 1e-6
                )
            )
            hooks_match = (
                (not raw_hooks and not existing_hooks)
                if "starter_hooks" not in raw
                else (starter_hooks == existing_hooks)
            )
            existing_poses = {
                str(p["pose_key"]): str(p["blob_sha256"])
                for p in (active_existing.get("poses") or [])
            }
            existing_non_default = {k: v for k, v in existing_poses.items() if k != "default"}
            imported_non_default = {
                pkey: hashlib.sha256(pbytes).hexdigest()
                for pkey, pbytes, _, _ in pose_entries
            }
            poses_match = imported_non_default == existing_non_default
            unchanged = (
                poses_match
                and name.strip() == str(existing_ver.get("name") or "").strip()
                and tagline.strip() == str(existing_ver.get("tagline") or "").strip()
                and badge.strip() == str(existing_ver.get("badge") or "").strip()
                and greeting.strip() == str(existing_ver.get("greeting") or "").strip()
                and system_prompt == str(existing_ver.get("system_prompt") or "")
                and eff_portrait_sha == existing_ver.get("primary_portrait_sha256")
                and voice_mode == str(existing_ver.get("voice_mode") or "custom_voice")
                and voice_id == (str(existing_ver.get("voice_id") or "default").strip() or "default")
                and tts_instruct.strip() == str(existing_ver.get("tts_instruct") or "").strip()
                and eff_voice_sha == existing_ver.get("voice_ref_sha256")
                and eff_voice_ref_text == str(existing_ver.get("voice_ref_text") or "")
                and abs(speech_speed - float(existing_ver.get("speech_speed") or 1.0)) <= 1e-6
                and abs(speech_pitch - float(existing_ver.get("speech_pitch_semitones") or 0.0)) <= 1e-6
                and voice_fx == str(existing_ver.get("voice_fx_preset") or "none")
                and tags == list(active_existing.get("tags") or [])
                and hooks_match
                and imported_prosody == existing_prosody
                and tts_overrides_match
                and temp_matches
                and bool(memory_enabled) == bool(active_existing.get("memory_enabled", True))
                and raw_preset_id == active_existing.get("heylook_preset_id")
                and raw_preset_name == active_existing.get("heylook_preset_name")
                and active_existing.get("heylook_preset_synced_sha256") is None
                and next_extras == cur_extras
                and (
                    ver_origin not in _PERSONA_BASELINE_ORIGINS
                    or str(existing_ver.get("origin") or "") in _SHEET_BASELINE_ORIGINS
                    or ver_origin == str(existing_ver.get("origin") or "")
                )
            )
            if unchanged:
                added_memories = 0
                if include_memories:
                    try:
                        added_memories = self._restore_bundle_memories(
                            active_existing["id"],
                            root,
                            default_profile_id=profile_id,
                            warnings=warnings,
                        )
                    except Exception as exc:
                        msg = f"Memories restore failed: {exc}"
                        logger.warning("Bundle memory restore warning for %s: %s", slug, msg)
                        warnings.append(msg)
                refreshed = self.get_character(active_existing["id"]) or active_existing
                if added_memories > 0:
                    return {**refreshed, "import_action": "updated", "import_warnings": warnings}
                return {
                    **refreshed,
                    "import_action": "skipped",
                    "skip_reason": "unchanged",
                    "import_warnings": warnings,
                }

        portrait_sha: str | None = None
        if portrait_bytes is not None:
            portrait_sha = self._blobs.put_bytes(
                portrait_bytes, kind="portrait", mime_type=portrait_mime, ext=portrait_ext
            )

        voice_sha: str | None = None
        if voice_bytes is not None:
            voice_sha = self._blobs.put_bytes(
                voice_bytes, kind="audio_isolated", mime_type=voice_mime, ext=voice_ext
            )

        if is_update:
            assert active_existing is not None
            updates: dict[str, Any] = {
                "name": name,
                "tagline": tagline,
                "badge": badge,
                "greeting": greeting,
                "system_prompt": system_prompt,
                "voice_mode": voice_mode,
                "voice_id": voice_id,
                "tts_instruct": tts_instruct,
                "speech_speed": speech_speed,
                "speech_pitch_semitones": speech_pitch,
                "voice_fx_preset": voice_fx,
                "tags": tags,
                "engine_overrides": imported_overrides,
                "memory_enabled": memory_enabled,
                "heylook_preset_id": raw_preset_id,
                "heylook_preset_name": raw_preset_name,
                "heylook_preset_synced_sha256": None,
            }
            if "starter_hooks" in raw:
                updates["starter_hooks"] = starter_hooks
            if portrait_sha is not None:
                updates["primary_portrait_sha256"] = portrait_sha
            if voice_sha is not None:
                updates["voice_ref_sha256"] = voice_sha
                updates["voice_ref_text"] = voice_ref_text
            elif missing_voice_ref and existing_ver.get("voice_ref_sha256"):
                updates["voice_ref_text"] = str(existing_ver.get("voice_ref_text") or "")
            elif voice_ref_text or not existing_ver.get("voice_ref_sha256"):
                updates["voice_ref_text"] = voice_ref_text
            if extras:
                updates["extras"] = extras
            persisted_poses: list[tuple[str, str, int]] = []
            for idx, (pose_key, pose_bytes, mime, ext) in enumerate(pose_entries, start=1):
                try:
                    pose_sha = self._blobs.put_bytes(pose_bytes, kind="pose", mime_type=mime, ext=ext)
                    persisted_poses.append((pose_key, pose_sha, idx))
                except Exception as exc:
                    msg = f"Pose restore failed for {pose_key}: {exc}"
                    logger.warning("Bundle pose warning for %s: %s", slug, msg)
                    warnings.append(msg)
            char = self.patch_character(
                active_existing["id"],
                row_version=int(active_existing["row_version"]),
                updates=updates,
                change_note=change_note,
                origin=ver_origin,
                replace_poses=persisted_poses,
            )
            action = "updated"
        else:
            clean_create_extras = {k: v for k, v in extras.items() if v is not None}
            clean_create_overrides = {k: v for k, v in imported_overrides.items() if v is not None}
            char = self.create_character(
                name=name,
                slug=slug,
                tagline=tagline,
                badge=badge,
                greeting=greeting,
                system_prompt=system_prompt,
                tags=tags,
                starter_hooks=starter_hooks,
                primary_portrait_sha256=portrait_sha,
                voice_mode=voice_mode,
                voice_id=voice_id,
                tts_instruct=tts_instruct,
                voice_ref_sha256=voice_sha,
                voice_ref_text=voice_ref_text,
                speech_speed=speech_speed,
                speech_pitch_semitones=speech_pitch,
                voice_fx_preset=voice_fx,
                engine_overrides=clean_create_overrides,
                extras=clean_create_extras,
                heylook_preset_id=raw_preset_id,
                heylook_preset_name=raw_preset_name,
                heylook_preset_synced_sha256=None,
                memory_enabled=memory_enabled,
                input_kind="toml_import",
                origin="bundle_import",
                change_note=change_note,
            )
            action = "created"

            ver_id = char.get("active_version_id")
            if ver_id and pose_entries:
                for idx, (pose_key, pose_bytes, mime, ext) in enumerate(pose_entries, start=1):
                    try:
                        pose_sha = self._blobs.put_bytes(pose_bytes, kind="pose", mime_type=mime, ext=ext)
                        self.upsert_character_pose(ver_id, pose_key, pose_sha, sort_order=idx)
                    except Exception as exc:
                        msg = f"Pose restore failed for {pose_key}: {exc}"
                        logger.warning("Bundle pose warning for %s: %s", slug, msg)
                        warnings.append(msg)

        if include_memories:
            try:
                self._restore_bundle_memories(
                    char["id"], root, default_profile_id=profile_id, warnings=warnings
                )
            except Exception as exc:
                msg = f"Memories restore failed: {exc}"
                logger.warning("Bundle memory restore warning for %s: %s", slug, msg)
                warnings.append(msg)

        refreshed = self.get_character(char["id"]) or char
        return {**refreshed, "import_action": action, "import_warnings": warnings}

    def export_all_characters_bundle(
        self,
        dest_dir: str | Path,
        *,
        include_builtins: bool = True,
        include_memories: bool = True,
        profile_id: str = "family",
        all_profiles: bool = True,
    ) -> dict[str, Any]:
        """Export active characters into `<dest_dir>/characters/<slug>/` + `bundle.json`."""
        out_dir = Path(dest_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        chars_root = out_dir / "characters"
        chars_root.mkdir(parents=True, exist_ok=True)

        rows = self.list_characters(include_archived=False)
        if not include_builtins:
            rows = [r for r in rows if not r.get("is_builtin")]
        rows.sort(key=lambda r: (0 if r.get("is_builtin") else 1, str(r.get("slug") or "")))

        manifest_items: list[dict[str, Any]] = []
        slugs: list[str] = []
        for row in rows:
            slug = str(row["slug"])
            self.export_character_bundle(
                row["id"],
                chars_root / slug,
                profile_id=profile_id,
                all_profiles=all_profiles,
                include_memories=include_memories,
            )
            slugs.append(slug)
            manifest_items.append(
                {
                    "slug": slug,
                    "display_name": str(row.get("display_name") or slug),
                    "is_builtin": bool(row.get("is_builtin")),
                    "path": f"characters/{slug}",
                }
            )

        manifest = {
            "format": "talking-head-characters-v1",
            "exported_at": utc_now_iso(),
            "count": len(manifest_items),
            "characters": manifest_items,
        }
        (out_dir / "bundle.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return {"exported_dir": str(out_dir), "count": len(slugs), "slugs": slugs}

    @staticmethod
    def _extract_and_claim_bundle_slug(
        bdir: Path,
        *,
        dir_label: str,
        on_conflict: str,
        seen_slugs: dict[str, str],
    ) -> tuple[dict[str, Any], str]:
        """Parse `character.toml` and reject duplicate slugs within an archive under update/skip."""
        raw = tomllib.loads((bdir / "character.toml").read_text(encoding="utf-8"))
        slug = _slugify(str(raw.get("slug") or bdir.name))
        if on_conflict != "create":
            prior = seen_slugs.get(slug)
            if prior is not None:
                raise ValueError(
                    f"Duplicate slug {slug!r} in archive (already defined by {prior})"
                )
            seen_slugs[slug] = dir_label
        return raw, slug

    def preview_characters_bundle(
        self,
        src_dir: str | Path,
        *,
        on_conflict: str = "update",
        allow_builtin_overwrite: bool = True,
    ) -> dict[str, Any]:
        """Inspect a character bundle or directory without mutating blobs or database state."""
        if on_conflict not in ("create", "update", "skip"):
            raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")
        root = Path(src_dir)
        bundle_dirs = self._discover_bundle_dirs(root)
        if not bundle_dirs:
            raise FileNotFoundError(f"No character.toml bundles found in {root}")

        will_create: list[dict[str, Any]] = []
        will_update: list[dict[str, Any]] = []
        will_skip: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        seen_slugs: dict[str, str] = {}

        for bdir in bundle_dirs:
            dir_label = bdir.name if bdir != root else "character.toml"
            try:
                raw, slug = self._extract_and_claim_bundle_slug(
                    bdir, dir_label=dir_label, on_conflict=on_conflict, seen_slugs=seen_slugs
                )
                voice_sec = raw.get("voice") if isinstance(raw.get("voice"), dict) else {}
                name = str(raw.get("name") or bdir.name).strip() or bdir.name
                _parse_bundle_finite_float(
                    voice_sec.get("speed"), field="voice.speed", default=1.0, lo=0.75, hi=1.35
                )
                _parse_bundle_finite_float(
                    voice_sec.get("pitch_semitones"),
                    field="voice.pitch_semitones",
                    default=0.0,
                    lo=-6.0,
                    hi=6.0,
                )
                existing = self.get_character(slug)
                active_existing = (
                    existing if (existing is not None and existing.get("archived_at") is None) else None
                )
                is_update = on_conflict == "update" and active_existing is not None
                exclude_id = str(active_existing["id"]) if is_update else ""
                voice_mode = str(voice_sec.get("mode") or "custom_voice").strip()
                voice_id = str(voice_sec.get("voice_id") or "default").strip() or "default"
                if voice_mode == "external" and voice_id != "default":
                    if self._is_foreign_clone_voice(voice_id, exclude_character_id=exclude_id):
                        raise ValueError(f"Voice name {voice_id!r} belongs to another character")

                if on_conflict == "skip" and active_existing is not None:
                    will_skip.append({"slug": slug, "name": name, "reason": "conflict_skip"})
                elif is_update and active_existing is not None:
                    if active_existing.get("is_builtin") and not allow_builtin_overwrite:
                        will_skip.append(
                            {"slug": slug, "name": name, "reason": "builtin_requires_admin"}
                        )
                    else:
                        will_update.append(
                            {
                                "slug": slug,
                                "name": name,
                                "existing_name": str(active_existing.get("display_name") or slug),
                                "is_builtin": bool(active_existing.get("is_builtin")),
                            }
                        )
                else:
                    will_create.append({"slug": slug, "name": name})
            except Exception as exc:
                errors.append({"dir": dir_label, "error": str(exc)})

        return {
            "dry_run": True,
            "will_create": will_create,
            "will_update": will_update,
            "will_skip": will_skip,
            "errors": errors,
            "total": len(will_create) + len(will_update) + len(will_skip),
        }

    def import_characters_bundle(
        self,
        src_dir: str | Path,
        *,
        on_conflict: str = "update",
        profile_id: str = "family",
        include_memories: bool = True,
        allow_builtin_overwrite: bool = True,
        reserved_preset_ids: set[str] | frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Import one character bundle or a bulk directory of character bundles."""
        root = Path(src_dir)
        bundle_dirs = self._discover_bundle_dirs(root)
        if not bundle_dirs:
            raise FileNotFoundError(f"No character.toml bundles found in {root}")

        created = 0
        updated = 0
        skipped = 0
        characters: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        seen_slugs: dict[str, str] = {}

        for bdir in bundle_dirs:
            dir_label = bdir.name if bdir != root else "character.toml"
            try:
                self._extract_and_claim_bundle_slug(
                    bdir, dir_label=dir_label, on_conflict=on_conflict, seen_slugs=seen_slugs
                )
                res = self.import_character_bundle(
                    bdir,
                    on_conflict=on_conflict,
                    profile_id=profile_id,
                    include_memories=include_memories,
                    allow_builtin_overwrite=allow_builtin_overwrite,
                    reserved_preset_ids=reserved_preset_ids,
                )
            except Exception as exc:
                errors.append({"dir": dir_label, "error": str(exc)})
                continue
            action = str(res.get("import_action") or "created")
            if action == "created":
                created += 1
            elif action == "updated":
                updated += 1
            else:
                skipped += 1
            entry: dict[str, Any] = {
                "id": res["id"],
                "slug": res["slug"],
                "display_name": res["display_name"],
                "action": action,
            }
            item_warnings = res.get("import_warnings") or []
            if item_warnings:
                entry["warnings"] = list(item_warnings)
            characters.append(entry)

        return {
            "created": created,
            "updated": updated,
            "skipped": skipped,
            "errors": errors,
            "characters": characters,
        }

    # ── Multi-Pose, Ingest Jobs & Remote Heylook Projections ──────────────

    def _refresh_version_content_sha(self, conn: sqlite3.Connection, version_id: str) -> None:
        vrow = conn.execute("SELECT * FROM character_versions WHERE id = ?", (version_id,)).fetchone()
        if vrow is None:
            return
        pose_rows = conn.execute(
            "SELECT pose_key, blob_sha256, crop_json, sort_order FROM character_poses WHERE version_id = ?",
            (version_id,),
        ).fetchall()
        poses = [
            (str(pr["pose_key"]), str(pr["blob_sha256"]), pr["crop_json"], int(pr["sort_order"]))
            for pr in pose_rows
        ]
        hyd = _hydrate_version_row(vrow)
        csha = canonical_version_content_sha256(
            name=hyd["name"],
            tagline=hyd["tagline"],
            badge=hyd["badge"],
            greeting=hyd["greeting"],
            system_prompt=hyd["system_prompt"],
            appearance_summary=hyd["appearance_summary"],
            show_own_portrait=hyd["show_own_portrait"],
            dumb_mode=hyd["dumb_mode"],
            llm_temperature=hyd["llm_temperature"],
            primary_portrait_sha256=hyd["primary_portrait_sha256"],
            voice_source=hyd["voice_source"],
            voice_id=hyd["voice_id"],
            voice_ref_sha256=hyd["voice_ref_sha256"],
            voice_ref_text=hyd["voice_ref_text"],
            voice_design_prompt=hyd["voice_design_description"],
            tts_instruct=hyd["tts_instruct"],
            tts_prosody=hyd["tts_prosody"],
            tts_sampling=hyd["tts_sampling"],
            dynamic_mood_enabled=hyd["dynamic_mood_enabled"],
            speech_speed=hyd["speech_speed"],
            speech_pitch_semitones=hyd["speech_pitch_semitones"],
            voice_fx_preset=hyd["voice_fx_preset"],
            starter_hooks=hyd["starter_hooks"],
            custom_extras=_clean_custom_extras(_json_loads_safe(vrow["extras_json"], {})),
            poses=poses,
        )
        conn.execute(
            "UPDATE character_versions SET content_sha256 = ? WHERE id = ?",
            (csha, version_id),
        )

    def upsert_character_pose(
        self,
        version_id: str,
        pose_key: str,
        blob_sha256: str,
        *,
        crop: dict[str, Any] | None = None,
        sort_order: int = 0,
    ) -> None:
        crop_json = json.dumps(crop or {})
        with self._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO character_poses(version_id, pose_key, blob_sha256, crop_json, sort_order)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(version_id, pose_key) DO UPDATE SET
                    blob_sha256 = excluded.blob_sha256,
                    crop_json = excluded.crop_json,
                    sort_order = excluded.sort_order
                """,
                (version_id, pose_key.strip(), blob_sha256, crop_json, int(sort_order)),
            )
            self._refresh_version_content_sha(conn, version_id)

    def record_ingest_job(
        self,
        *,
        source_blob_sha256: str,
        stage: str,
        params_hash: str,
        status: str = "succeeded",
        duration_ms: float | None = None,
        error_text: str | None = None,
    ) -> str:
        now = utc_now_iso()
        job_id = f"ing-{uuid.uuid4().hex[:10]}"
        finished = now if status in ("succeeded", "failed") else None
        with self._db.write_tx() as conn:
            existing = conn.execute(
                "SELECT id FROM ingest_jobs WHERE source_blob_sha256 = ? AND stage = ? AND params_hash = ?",
                (source_blob_sha256, stage, params_hash),
            ).fetchone()
            if existing is not None:
                job_id = str(existing["id"])
                conn.execute(
                    """
                    UPDATE ingest_jobs
                    SET status = ?, duration_ms = ?, error_text = ?, finished_at = ?
                    WHERE id = ?
                    """,
                    (status, duration_ms, error_text, finished, job_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO ingest_jobs(
                        id, source_blob_sha256, stage, params_hash, status,
                        error_text, duration_ms, created_at, finished_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        source_blob_sha256,
                        stage,
                        params_hash,
                        status,
                        error_text,
                        duration_ms,
                        now,
                        finished,
                    ),
                )
        return job_id

    def add_ingest_artifact(
        self,
        job_id: str,
        artifact_key: str,
        *,
        blob_sha256: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        with self._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO ingest_artifacts(job_id, artifact_key, blob_sha256, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id, artifact_key) DO UPDATE SET
                    blob_sha256 = excluded.blob_sha256,
                    payload_json = excluded.payload_json
                """,
                (job_id, artifact_key, blob_sha256, json.dumps(payload or {})),
            )

    def upsert_registered_voice(
        self,
        tts_model: str,
        voice_name: str,
        *,
        source_blob_sha256: str,
        ref_text: str = "",
        origin: str = "upload",
        status: str = "ready",
    ) -> None:
        now = utc_now_iso()
        eff_origin = origin if origin in ("upload", "voice_design", "auto_sync") else "upload"
        eff_status = status if status in ("ready", "stale", "failed") else "ready"
        with self._db.write_tx() as conn:
            conn.execute(
                """
                DELETE FROM registered_voices
                WHERE tts_model = ? AND LOWER(voice_name) = LOWER(?) AND voice_name != ?
                """,
                (tts_model, voice_name, voice_name),
            )
            conn.execute(
                """
                INSERT INTO registered_voices(
                    tts_model, voice_name, source_blob_sha256, ref_text,
                    origin, status, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tts_model, voice_name) DO UPDATE SET
                    source_blob_sha256 = excluded.source_blob_sha256,
                    ref_text = excluded.ref_text,
                    origin = excluded.origin,
                    status = excluded.status,
                    last_used_at = excluded.last_used_at
                """,
                (tts_model, voice_name, source_blob_sha256, ref_text, eff_origin, eff_status, now, now),
            )

    def list_registered_voices(
        self,
        *,
        source_blob_sha256: str | None = None,
        tts_model: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if source_blob_sha256:
            clauses.append("source_blob_sha256 = ?")
            params.append(source_blob_sha256)
        if tts_model:
            clauses.append("tts_model = ?")
            params.append(tts_model)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._db.read_conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM registered_voices {where} ORDER BY last_used_at DESC",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_registered_voice(self, tts_model: str, voice_name: str) -> bool:
        with self._db.write_tx() as conn:
            cur = conn.execute(
                "DELETE FROM registered_voices WHERE tts_model = ? AND LOWER(voice_name) = LOWER(?)",
                (tts_model, voice_name),
            )
        return int(cur.rowcount or 0) > 0

    def upsert_portrait_mirror(
        self,
        portrait_sha256: str,
        model_id: str,
        *,
        appearance_summary: str,
        width: int | None = None,
        height: int | None = None,
        est_tokens: int | None = None,
        status: str = "ready",
    ) -> None:
        now = utc_now_iso()
        eff_status = status if status in ("ready", "stale", "failed") else "ready"
        with self._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO portrait_mirrors(
                    portrait_sha256, model_id, appearance_summary,
                    width, height, est_tokens, status, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(portrait_sha256, model_id) DO UPDATE SET
                    appearance_summary = excluded.appearance_summary,
                    width = COALESCE(excluded.width, portrait_mirrors.width),
                    height = COALESCE(excluded.height, portrait_mirrors.height),
                    est_tokens = COALESCE(excluded.est_tokens, portrait_mirrors.est_tokens),
                    status = excluded.status,
                    last_used_at = excluded.last_used_at
                """,
                (
                    portrait_sha256,
                    model_id,
                    appearance_summary,
                    width,
                    height,
                    est_tokens,
                    eff_status,
                    now,
                    now,
                ),
            )

    def get_portrait_mirror(self, portrait_sha256: str, model_id: str) -> dict[str, Any] | None:
        with self._db.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM portrait_mirrors WHERE portrait_sha256 = ? AND model_id = ?",
                (portrait_sha256, model_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def find_portrait_mirror_for_blob(
        self,
        portrait_sha256: str,
        *,
        preferred_model_id: str = "",
    ) -> dict[str, Any] | None:
        """Find a ready cached portrait mirror description for `portrait_sha256`."""
        if not portrait_sha256:
            return None
        with self._db.read_conn() as conn:
            if preferred_model_id:
                row = conn.execute(
                    """
                    SELECT * FROM portrait_mirrors
                    WHERE portrait_sha256 = ? AND model_id = ? AND status = 'ready'
                    ORDER BY last_used_at DESC LIMIT 1
                    """,
                    (portrait_sha256, preferred_model_id),
                ).fetchone()
                if row is not None:
                    return dict(row)
            row = conn.execute(
                """
                SELECT * FROM portrait_mirrors
                WHERE portrait_sha256 = ? AND status = 'ready'
                ORDER BY last_used_at DESC LIMIT 1
                """,
                (portrait_sha256,),
            ).fetchone()
        return dict(row) if row is not None else None

    # ── Dream Jobs, Undreamed Cursors & Workflow Reaper ───────────────────

    def get_last_dream_cursor(self, character_id: str, profile_id: str) -> str | None:
        char = self.get_character(character_id)
        if char is None:
            return None
        with self._db.read_conn() as conn:
            row = conn.execute(
                """
                SELECT cursor_turn_id FROM dream_jobs
                WHERE character_id = ? AND profile_id = ?
                  AND cursor_turn_id IS NOT NULL
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (char["id"], profile_id),
            ).fetchone()
        return str(row["cursor_turn_id"]) if row and row["cursor_turn_id"] else None

    def list_undreamed_turns(
        self,
        character_id: str,
        profile_id: str,
        *,
        after_turn_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        char = self.get_character(character_id)
        if char is None:
            return []
        clauses = [
            "s.profile_id = ?",
            "s.ephemeral = 0",
            "t.ephemeral = 0",
            "COALESCE(cv.character_id, s.character_id) = ?",
            "t.status = 'completed'",
            "t.trigger_kind IN ('voice', 'text', 'ptt')",
            "trim(t.user_text) != ''",
        ]
        params: list[Any] = [profile_id, char["id"]]
        with self._db.read_conn() as conn:
            if after_turn_id:
                row_ref = conn.execute(
                    "SELECT rowid FROM turns WHERE id = ?", (after_turn_id,)
                ).fetchone()
                if row_ref is not None:
                    clauses.append("t.rowid > ?")
                    params.append(int(row_ref["rowid"]))
            limit_sql = "\n                LIMIT ?" if limit is not None else ""
            if limit is not None:
                params.append(int(limit))
            sql = f"""
                SELECT t.id, t.session_id, t.seq_num, t.user_text, t.assistant_text, t.created_at
                FROM turns t
                JOIN sessions s ON s.id = t.session_id
                LEFT JOIN character_versions cv ON cv.id = t.character_version_id
                WHERE {' AND '.join(clauses)}
                ORDER BY t.rowid ASC{limit_sql}
            """
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def create_dream_job(
        self,
        *,
        character_id: str,
        profile_id: str,
        job_type: str = "extract_memories",
        model_id: str | None = None,
        cursor_turn_id: str | None = None,
    ) -> dict[str, Any]:
        char = self.get_character(character_id)
        if char is None:
            raise NotFoundError(f"Character not found: {character_id}")
        job_id = f"drm-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            row = conn.execute(
                """
                INSERT INTO dream_jobs(
                    id, job_type, character_id, profile_id, cursor_turn_id,
                    status, model_id, started_at
                ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?)
                RETURNING *
                """,
                (job_id, job_type, char["id"], profile_id, cursor_turn_id, model_id, now),
            ).fetchone()
        return dict(row)

    def finish_dream_job(
        self,
        job_id: str,
        *,
        status: str,
        cursor_turn_id: str | None = None,
        error_text: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._db.write_tx() as conn:
            row = conn.execute(
                """
                UPDATE dream_jobs
                SET status = ?,
                    cursor_turn_id = COALESCE(?, cursor_turn_id),
                    finished_at = ?,
                    error_text = ?
                WHERE id = ?
                RETURNING *
                """,
                (status, cursor_turn_id, now, error_text, job_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_dream_jobs(
        self, character_id: str, profile_id: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        char = self.get_character(character_id)
        if char is None:
            return []
        with self._db.read_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM dream_jobs
                WHERE character_id = ? AND profile_id = ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (char["id"], profile_id, int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def reap_stale_workflows(
        self, *, now: datetime | None = None, stale_hours: float = 24.0
    ) -> dict[str, int]:
        """Recover orphaned `running` dream_jobs and stale unfinished guided_sessions on startup."""
        cur_now = now or datetime.now(timezone.utc)
        now_iso = cur_now.isoformat()
        cutoff = (cur_now - timedelta(hours=stale_hours)).isoformat()
        with self._db.write_tx() as conn:
            dcur = conn.execute(
                """
                UPDATE dream_jobs
                SET status = 'failed',
                    finished_at = ?,
                    error_text = COALESCE(NULLIF(error_text, ''), 'Interrupted by server restart')
                WHERE status = 'running'
                """,
                (now_iso,),
            )
            gcur = conn.execute(
                """
                UPDATE guided_sessions
                SET status = 'abandoned',
                    updated_at = ?
                WHERE status IN ('in_progress', 'synthesized')
                  AND COALESCE(updated_at, created_at) < ?
                """,
                (now_iso, cutoff),
            )
        return {
            "reaped_dream_jobs": int(dcur.rowcount or 0),
            "abandoned_guided_sessions": int(gcur.rowcount or 0),
        }

    # ── Guided Character Creator Sessions ─────────────────────────────────

    @staticmethod
    def _hydrate_guided_session(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "profile_id": row["profile_id"],
            "target_character_id": row["target_character_id"],
            "seed_idea": row["seed_idea"],
            "name_hint": row["name_hint"],
            "portrait_sha256": row["portrait_sha256"],
            "full_frame_sha256": row["full_frame_sha256"],
            "portrait_crop": _json_loads_safe(row["portrait_crop_json"], {}),
            "voice_ref_sha256": row["voice_ref_sha256"],
            "voice_transcript": row["voice_transcript"],
            "use_voice_clip": bool(row["use_voice_clip"]),
            "max_questions": int(row["max_questions"]),
            "qa": _json_loads_safe(row["qa_json"], []),
            "draft": _json_loads_safe(row["draft_json"], {}),
            "status": row["status"],
            "model_id": row["model_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_guided_session(
        self,
        *,
        profile_id: str = "family",
        target_character_id: str | None = None,
        seed_idea: str = "",
        name_hint: str = "",
        portrait_sha256: str | None = None,
        full_frame_sha256: str | None = None,
        portrait_crop: dict[str, Any] | None = None,
        voice_ref_sha256: str | None = None,
        voice_transcript: str = "",
        use_voice_clip: bool = False,
        max_questions: int = 4,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a new guided character creation session."""
        session_id = f"gs-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        clamped_max = max(1, min(6, int(max_questions)))
        with self._db.write_tx() as conn:
            row = conn.execute(
                """
                INSERT INTO guided_sessions(
                    id, profile_id, target_character_id, seed_idea, name_hint,
                    portrait_sha256, full_frame_sha256, portrait_crop_json,
                    voice_ref_sha256, voice_transcript, use_voice_clip,
                    max_questions, qa_json, draft_json, status, model_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', '{}', 'in_progress', ?, ?, ?)
                RETURNING *
                """,
                (
                    session_id,
                    profile_id or "family",
                    (target_character_id or "").strip() or None,
                    seed_idea,
                    name_hint,
                    portrait_sha256,
                    full_frame_sha256,
                    json.dumps(portrait_crop or {}),
                    voice_ref_sha256,
                    voice_transcript,
                    int(bool(use_voice_clip)),
                    clamped_max,
                    model_id,
                    now,
                    now,
                ),
            ).fetchone()
        return self._hydrate_guided_session(row)

    def get_guided_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch a persisted guided character creation session by ID."""
        with self._db.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM guided_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        return self._hydrate_guided_session(row) if row is not None else None

    def update_guided_session(
        self,
        session_id: str,
        *,
        qa: Any = _UNSET,
        draft: Any = _UNSET,
        status: Any = _UNSET,
        target_character_id: Any = _UNSET,
        model_id: Any = _UNSET,
        portrait_sha256: Any = _UNSET,
        full_frame_sha256: Any = _UNSET,
        portrait_crop: Any = _UNSET,
        voice_ref_sha256: Any = _UNSET,
        voice_transcript: Any = _UNSET,
        use_voice_clip: Any = _UNSET,
    ) -> dict[str, Any] | None:
        """Update mutable fields on a guided character creation session."""
        cols: list[str] = []
        vals: list[Any] = []
        if qa is not _UNSET:
            cols.append("qa_json = ?")
            vals.append(json.dumps(qa if isinstance(qa, list) else []))
        if draft is not _UNSET:
            cols.append("draft_json = ?")
            vals.append(json.dumps(draft if isinstance(draft, dict) else {}))
        if status is not _UNSET:
            cols.append("status = ?")
            vals.append(str(status))
        if target_character_id is not _UNSET:
            cols.append("target_character_id = ?")
            vals.append((str(target_character_id).strip() or None) if target_character_id is not None else None)
        if model_id is not _UNSET:
            cols.append("model_id = ?")
            vals.append(model_id)
        if portrait_sha256 is not _UNSET:
            cols.append("portrait_sha256 = ?")
            vals.append(portrait_sha256)
        if full_frame_sha256 is not _UNSET:
            cols.append("full_frame_sha256 = ?")
            vals.append(full_frame_sha256)
        if portrait_crop is not _UNSET:
            cols.append("portrait_crop_json = ?")
            vals.append(json.dumps(portrait_crop or {}))
        if voice_ref_sha256 is not _UNSET:
            cols.append("voice_ref_sha256 = ?")
            vals.append(voice_ref_sha256)
        if voice_transcript is not _UNSET:
            cols.append("voice_transcript = ?")
            vals.append(str(voice_transcript or ""))
        if use_voice_clip is not _UNSET:
            cols.append("use_voice_clip = ?")
            vals.append(int(bool(use_voice_clip)))
        if not cols:
            return self.get_guided_session(session_id)
        cols.append("updated_at = ?")
        vals.append(utc_now_iso())
        vals.append(session_id)
        with self._db.write_tx() as conn:
            row = conn.execute(
                f"UPDATE guided_sessions SET {', '.join(cols)} WHERE id = ? RETURNING *",
                tuple(vals),
            ).fetchone()
        return self._hydrate_guided_session(row) if row is not None else None
