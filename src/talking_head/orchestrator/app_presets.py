"""One-way registry for app-level system presets stored on heylook (/v1/presets).

Talking Head's internal system prompts (such as Workshop Character Draft and Memory
Dreaming) have no local Character Studio editor, so they flow strictly one way:
heylook `/v1/presets` is the editable runtime override when present, while
`talking_head.prompts` provides the initial seed text, schema/tag safety, and
offline/oversized fallback.

Tracking `app_preset_seeds(preset_key, seeded_sha256)` ensures:
- Repo updates to `prompts.py` automatically update presets the user has never edited.
- User edits in heylook (or pre-existing manually created system presets) are never
  overwritten on restart or reload.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any

from talking_head.clients.heylook import HeylookHTTPStatusError, HeylookMessagesClient
from talking_head.db.repository import Repository
from talking_head.prompts import CHARACTER_DRAFT_SYSTEM, MEMORY_DREAM_SYSTEM

logger = logging.getLogger(__name__)

APP_PRESET_PREFIX = "Talking Head System: "
MAX_APP_PRESET_CHARS = 16_000

_FLOAT_ALLOWLIST_KEYS = ("top_p", "min_p", "presence_penalty", "layer_contrast")
_ALLOWED_PRESET_PARAM_KEYS = frozenset(
    {
        "enable_thinking",
        "thinking_budget_tokens",
        "reasoning_effort",
        "max_tokens",
        "temperature",
        "top_k",
        *_FLOAT_ALLOWLIST_KEYS,
    }
)


def is_app_system_preset_name(name: str | None) -> bool:
    """True when `name` uses the reserved prefix for app-level system presets."""
    return str(name or "").strip().startswith(APP_PRESET_PREFIX)


def normalize_preset_prompt(text: str | None) -> str:
    """Normalize line endings and trailing whitespace before hashing/comparing prompts."""
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def preset_prompt_sha256(text: str | None) -> str:
    """Stable SHA-256 digest matching normalized preset prompt text."""
    return hashlib.sha256(normalize_preset_prompt(text).encode("utf-8")).hexdigest()


def translate_preset_params_for_stream_turn(
    params: dict[str, Any] | None,
    *,
    preset_label: str = "",
    default_thinking_enabled: bool = False,
    default_max_tokens: int | None = None,
    default_temperature: float | None = None,
    min_max_tokens: int | None = None,
    max_max_tokens: int | None = None,
) -> dict[str, Any]:
    """Translate heylook store `preset["params"]` into `LLMClient.stream_turn()` kwargs.

    Uses a strict allowlist so internal preset-store keys (like `enable_thinking`,
    `seed`, `repetition_penalty`, `repetition_context_size`, or `loop_contrast`) are
    never forwarded verbatim into `/v1/messages` (which would HTTP 422). All mapped
    values then pass through `build_messages_payload()` and its capability guards.
    """
    src = params if isinstance(params, dict) else {}

    unknown = [k for k in src.keys() if k not in _ALLOWED_PRESET_PARAM_KEYS]
    if unknown:
        logger.info(
            "Ignoring unsupported heylook preset param(s) for %s: %s",
            preset_label or "app preset",
            ", ".join(sorted(str(k) for k in unknown)),
        )

    raw_enable = src.get("enable_thinking")
    thinking_enabled = (
        raw_enable if isinstance(raw_enable, bool) else bool(default_thinking_enabled)
    )

    eff_max_tokens = default_max_tokens
    raw_max = src.get("max_tokens")
    if isinstance(raw_max, int) and not isinstance(raw_max, bool) and raw_max > 0:
        eff_max_tokens = raw_max
    if eff_max_tokens is not None:
        if min_max_tokens is not None:
            eff_max_tokens = max(min_max_tokens, eff_max_tokens)
        if max_max_tokens is not None:
            eff_max_tokens = min(max_max_tokens, eff_max_tokens)

    eff_temp = default_temperature
    raw_temp = src.get("temperature")
    if isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool):
        eff_temp = float(raw_temp)

    out: dict[str, Any] = {
        "thinking_enabled": thinking_enabled,
        "max_tokens": eff_max_tokens,
        "temperature": eff_temp,
    }

    if thinking_enabled:
        raw_budget = src.get("thinking_budget_tokens")
        if isinstance(raw_budget, int) and not isinstance(raw_budget, bool) and raw_budget > 0:
            out["thinking_budget_tokens"] = raw_budget
        raw_effort = src.get("reasoning_effort")
        if isinstance(raw_effort, str) and raw_effort.strip():
            out["reasoning_effort"] = raw_effort.strip()
    else:
        out["reasoning_effort"] = None

    raw_top_k = src.get("top_k")
    if isinstance(raw_top_k, int) and not isinstance(raw_top_k, bool):
        out["top_k"] = raw_top_k

    for key in _FLOAT_ALLOWLIST_KEYS:
        val = src.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[key] = float(val)

    return out


@dataclass(frozen=True)
class AppPresetSpec:
    key: str
    name: str
    default_text: str
    allow_params: bool = True


APP_PRESET_SPECS: tuple[AppPresetSpec, ...] = (
    AppPresetSpec(
        key="character_draft",
        name=f"{APP_PRESET_PREFIX}Character Draft",
        default_text=CHARACTER_DRAFT_SYSTEM,
        allow_params=True,
    ),
    AppPresetSpec(
        key="memory_dream",
        name=f"{APP_PRESET_PREFIX}Memory Dream",
        default_text=MEMORY_DREAM_SYSTEM,
        allow_params=True,
    ),
)


class AppPresetRegistry:
    """In-memory resolved cache + 1-way sync engine for Talking Head system presets."""

    def __init__(self, repo: Repository) -> None:
        self._repo = repo
        self._specs: dict[str, AppPresetSpec] = {s.key: s for s in APP_PRESET_SPECS}
        self._state: dict[str, dict[str, Any]] = {
            s.key: {
                "key": s.key,
                "name": s.name,
                "source": "builtin",
                "preset_id": None,
                "text": s.default_text,
                "params": {},
            }
            for s in APP_PRESET_SPECS
        }
        self.available: bool = False
        self.last_error: str | None = None

    def get_prompt_and_params(self, key: str) -> tuple[str, dict[str, Any]]:
        entry = self._state.get(key)
        if entry is None:
            spec = self._specs.get(key)
            return (spec.default_text if spec else ""), {}
        return str(entry["text"]), dict(entry.get("params") or {})

    def status_list(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for spec in APP_PRESET_SPECS:
            entry = self._state[spec.key]
            params = entry.get("params") or {}
            rows.append(
                {
                    "key": spec.key,
                    "name": spec.name,
                    "source": entry["source"],
                    "preset_id": entry.get("preset_id"),
                    "has_params": bool(spec.allow_params and params),
                    "char_count": len(str(entry["text"])),
                }
            )
        return rows

    async def sync_all(
        self,
        llm: Any,
        *,
        seed_missing: bool = True,
        timeout_seconds: float = 5.0,
    ) -> list[dict[str, Any]]:
        """Synchronize system presets with heylook once (non-fatal when heylook is down)."""
        if not isinstance(llm, HeylookMessagesClient):
            self.available = False
            self.last_error = "heylook backend is not active."
            return self.status_list()

        try:
            plist = await llm.list_presets(timeout_seconds=timeout_seconds)
        except Exception as exc:
            self.available = False
            self.last_error = str(exc)
            logger.warning("Could not load Talking Head system presets from heylook: %s", exc)
            return self.status_list()

        self.available = True
        self.last_error = None

        for spec in APP_PRESET_SPECS:
            code_text = spec.default_text
            code_hash = preset_prompt_sha256(code_text)
            stored = self._repo.get_app_preset_seed(spec.key)
            stored_pid = str(stored.get("preset_id") or "").strip() if stored else ""

            preset = next(
                (p for p in plist if stored_pid and str(p.get("id") or "") == stored_pid),
                None,
            )
            if preset is None:
                preset = next(
                    (p for p in plist if str(p.get("name") or "").strip() == spec.name),
                    None,
                )

            if preset is None:
                if not seed_missing:
                    self._state[spec.key] = {
                        "key": spec.key,
                        "name": spec.name,
                        "source": "builtin",
                        "preset_id": None,
                        "text": code_text,
                        "params": {},
                    }
                    continue
                try:
                    created = await llm.create_preset(
                        name=spec.name,
                        system_prompt=code_text,
                        params={},
                        timeout_seconds=timeout_seconds,
                    )
                    created_id = str(created.get("id") or "").strip() or None
                    self._repo.upsert_app_preset_seed(
                        spec.key,
                        preset_name=spec.name,
                        preset_id=created_id,
                        seeded_sha256=code_hash,
                    )
                    self._state[spec.key] = {
                        "key": spec.key,
                        "name": spec.name,
                        "source": "heylook_seeded",
                        "preset_id": created_id,
                        "text": code_text,
                        "params": dict(created.get("params") or {}) if spec.allow_params else {},
                    }
                    continue
                except HeylookHTTPStatusError as exc:
                    if exc.status_code == 409:
                        try:
                            plist = await llm.list_presets(timeout_seconds=timeout_seconds)
                            preset = next(
                                (p for p in plist if str(p.get("name") or "").strip() == spec.name),
                                None,
                            )
                        except Exception:
                            preset = None
                    if preset is None:
                        logger.warning("Failed to seed system preset %r: %s", spec.name, exc)
                        self.last_error = str(exc)
                        self._state[spec.key] = {
                            "key": spec.key,
                            "name": spec.name,
                            "source": "builtin",
                            "preset_id": None,
                            "text": code_text,
                            "params": {},
                        }
                        continue
                except Exception as exc:
                    logger.warning("Failed to seed system preset %r: %s", spec.name, exc)
                    self.last_error = str(exc)
                    self._state[spec.key] = {
                        "key": spec.key,
                        "name": spec.name,
                        "source": "builtin",
                        "preset_id": None,
                        "text": code_text,
                        "params": {},
                    }
                    continue

            pid = str(preset.get("id") or "").strip() or None
            raw_params = dict(preset.get("params") or {}) if spec.allow_params else {}
            remote_raw = preset.get("system_prompt")
            has_remote = isinstance(remote_raw, str) and remote_raw.strip() != ""

            if not has_remote:
                self._state[spec.key] = {
                    "key": spec.key,
                    "name": spec.name,
                    "source": "builtin_fallback_empty",
                    "preset_id": pid,
                    "text": code_text,
                    "params": raw_params,
                }
                continue

            assert isinstance(remote_raw, str)
            if len(remote_raw) > MAX_APP_PRESET_CHARS:
                logger.warning(
                    "System preset %r on heylook exceeds %d chars (%d); falling back to built-in.",
                    spec.name,
                    MAX_APP_PRESET_CHARS,
                    len(remote_raw),
                )
                self._state[spec.key] = {
                    "key": spec.key,
                    "name": spec.name,
                    "source": "builtin_fallback_oversized",
                    "preset_id": pid,
                    "text": code_text,
                    "params": raw_params,
                }
                continue

            remote_hash = preset_prompt_sha256(remote_raw)
            if remote_hash == code_hash:
                self._repo.upsert_app_preset_seed(
                    spec.key,
                    preset_name=spec.name,
                    preset_id=pid,
                    seeded_sha256=code_hash,
                )
                self._state[spec.key] = {
                    "key": spec.key,
                    "name": spec.name,
                    "source": "heylook_seeded",
                    "preset_id": pid,
                    "text": code_text,
                    "params": raw_params,
                }
            elif (
                stored is not None
                and pid is not None
                and remote_hash == str(stored.get("seeded_sha256") or "")
                and code_hash != str(stored.get("seeded_sha256") or "")
            ):
                # Preset still matches what the app last seeded while repo prompt updated: push new code default.
                try:
                    await llm.update_preset(
                        pid,
                        system_prompt=code_text,
                        timeout_seconds=timeout_seconds,
                    )
                    self._repo.upsert_app_preset_seed(
                        spec.key,
                        preset_name=spec.name,
                        preset_id=pid,
                        seeded_sha256=code_hash,
                    )
                    self._state[spec.key] = {
                        "key": spec.key,
                        "name": spec.name,
                        "source": "heylook_seeded",
                        "preset_id": pid,
                        "text": code_text,
                        "params": raw_params,
                    }
                except Exception as exc:
                    logger.warning("Failed to update seeded system preset %r: %s", spec.name, exc)
                    self.last_error = str(exc)
                    self._state[spec.key] = {
                        "key": spec.key,
                        "name": spec.name,
                        "source": "builtin",
                        "preset_id": pid,
                        "text": code_text,
                        "params": raw_params,
                    }
            else:
                # User edited preset in heylook or pre-existing manual preset: preserve user prompt & lock baseline.
                baseline = (
                    str(stored.get("seeded_sha256") or code_hash)
                    if stored is not None
                    else code_hash
                )
                self._repo.upsert_app_preset_seed(
                    spec.key,
                    preset_name=spec.name,
                    preset_id=pid,
                    seeded_sha256=baseline,
                )
                self._state[spec.key] = {
                    "key": spec.key,
                    "name": spec.name,
                    "source": "heylook_custom",
                    "preset_id": pid,
                    "text": remote_raw,
                    "params": raw_params,
                }

        return self.status_list()
