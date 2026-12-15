"""One-way registry for app-level system presets stored on heylook (`POST /v1/presets/sync`).

Talking Head's internal system prompts (such as Workshop Character Draft and Memory
Dreaming) flow strictly one way using heylook's server-side `external_key` + `seeded_sha256`
3-way sync (`heylook v2.0.419+`):
- `talking_head.prompts` provides the canonical seed text and offline/oversized fallback.
- `POST /v1/presets/sync` (`mode="apply"`, `auto_update=True`, `sync_params=False`) updates
  unedited presets automatically when repo prompts change, while preserving user edits and
  server-side sampler parameters even across local DB wipes or preset renames.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from dataclasses import dataclass
from typing import Any

from talking_head.clients.heylook import (
    HEYLOOK_V2_458_MIN_VERSION,
    HeylookHTTPStatusError,
    server_version_at_least,
)
from talking_head.prompts import (
    APP_PRESET_EXTERNAL_KEY_PREFIX,
    APP_PRESET_PREFIX,
    CHARACTER_DRAFT_SYSTEM,
    CHARACTER_EDIT_SYSTEM,
    CHARACTER_GUIDED_QUESTION_SYSTEM,
    CHARACTER_GUIDED_SYNTHESIZE_SYSTEM,
    MEMORY_DREAM_SYSTEM,
    is_app_system_preset_external_key,
    is_app_system_preset_name,
)

logger = logging.getLogger(__name__)

MAX_APP_PRESET_CHARS = 16_000

_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "top_p": (0.0, 1.0),
    "min_p": (0.0, 1.0),
    "presence_penalty": (0.0, 2.0),
    "layer_contrast": (0.0, 2.0),
}
_FLOAT_ALLOWLIST_KEYS = tuple(_FLOAT_BOUNDS.keys())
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


def normalize_preset_prompt(text: str | None) -> str:
    """Normalize line endings and trailing whitespace before hashing/comparing prompts."""
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def preset_prompt_sha256(text: str | None) -> str:
    """Stable SHA-256 digest matching normalized preset prompt text."""
    return hashlib.sha256(normalize_preset_prompt(text).encode("utf-8")).hexdigest()


def _in_float_bounds(
    val: Any, lo: float, hi: float, *, key: str, label: str
) -> float | None:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None
    fval = float(val)
    if not math.isfinite(fval) or fval < lo or fval > hi:
        logger.warning(
            "Ignoring out-of-range preset param %s=%r for %s (expected [%s, %s])",
            key,
            val,
            label or "app preset",
            lo,
            hi,
        )
        return None
    return fval


def _in_int_bounds(val: Any, lo: int, hi: int, *, key: str, label: str) -> int | None:
    if not isinstance(val, int) or isinstance(val, bool):
        return None
    if val < lo or val > hi:
        logger.warning(
            "Ignoring out-of-range preset param %s=%r for %s (expected [%d, %d])",
            key,
            val,
            label or "app preset",
            lo,
            hi,
        )
        return None
    return val


def translate_preset_params_for_stream_turn(
    params: dict[str, Any] | None,
    *,
    preset_label: str = "",
    default_thinking_enabled: bool = False,
    default_thinking_budget: int = 0,
    default_max_tokens: int | None = None,
    default_temperature: float | None = None,
    min_max_tokens: int | None = None,
    max_max_tokens: int | None = None,
) -> dict[str, Any]:
    """Translate heylook store `preset["params"]` into `LLMClient.stream_turn()` kwargs."""
    src = params if isinstance(params, dict) else {}
    label = preset_label or "app preset"

    unknown = [k for k in src.keys() if k not in _ALLOWED_PRESET_PARAM_KEYS]
    if unknown:
        logger.info(
            "Ignoring unsupported heylook preset param(s) for %s: %s",
            label,
            ", ".join(sorted(str(k) for k in unknown)),
        )

    raw_enable = src.get("enable_thinking")
    thinking_enabled = (
        raw_enable if isinstance(raw_enable, bool) else bool(default_thinking_enabled)
    )

    eff_max_tokens = default_max_tokens
    raw_max = src.get("max_tokens")
    if isinstance(raw_max, int) and not isinstance(raw_max, bool):
        if raw_max > 0:
            eff_max_tokens = raw_max
        else:
            logger.warning(
                "Ignoring non-positive preset param max_tokens=%r for %s", raw_max, label
            )
    if eff_max_tokens is not None:
        if min_max_tokens is not None:
            eff_max_tokens = max(min_max_tokens, eff_max_tokens)
        if max_max_tokens is not None:
            eff_max_tokens = min(max_max_tokens, eff_max_tokens)

    eff_temp = default_temperature
    if "temperature" in src and src.get("temperature") is not None:
        v_temp = _in_float_bounds(src.get("temperature"), 0.0, 2.0, key="temperature", label=label)
        if v_temp is not None:
            eff_temp = v_temp

    out: dict[str, Any] = {
        "thinking_enabled": thinking_enabled,
        "max_tokens": eff_max_tokens,
        "temperature": eff_temp,
    }

    if thinking_enabled:
        validated_budget: int | None = None
        if "thinking_budget_tokens" in src and src.get("thinking_budget_tokens") is not None:
            validated_budget = _in_int_bounds(
                src.get("thinking_budget_tokens"),
                0,
                8192,
                key="thinking_budget_tokens",
                label=label,
            )
            if validated_budget is not None:
                out["thinking_budget_tokens"] = validated_budget
        raw_effort = src.get("reasoning_effort")
        if isinstance(raw_effort, str) and raw_effort.strip():
            out["reasoning_effort"] = raw_effort.strip()

        active_budget = (
            validated_budget
            if validated_budget is not None
            else max(0, int(default_thinking_budget or 0))
        )
        if eff_max_tokens is not None and active_budget > 0:
            output_headroom = max(int(min_max_tokens or 0), int(default_max_tokens or 0), 128)
            eff_max_tokens = min(16384, max(eff_max_tokens, output_headroom + active_budget))
            out["max_tokens"] = eff_max_tokens
    else:
        out["reasoning_effort"] = None

    if "top_k" in src and src.get("top_k") is not None:
        v_topk = _in_int_bounds(src.get("top_k"), 0, 1000, key="top_k", label=label)
        if v_topk is not None:
            out["top_k"] = v_topk

    for key, (lo, hi) in _FLOAT_BOUNDS.items():
        if key in src and src.get(key) is not None:
            v_f = _in_float_bounds(src.get(key), lo, hi, key=key, label=label)
            if v_f is not None:
                out[key] = v_f

    return out


def resolve_xml_default_max_tokens(
    llm: Any,
    model_id: str | None,
    *,
    config_max_tokens: int | None,
    min_tokens: int,
    preset_params: dict[str, Any] | None = None,
    default_thinking_budget: int = 0,
) -> int | None:
    """Resolve `default_max_tokens` for structured XML calls without clipping when config omits a cap."""
    if config_max_tokens is not None:
        return max(min_tokens, int(config_max_tokens))
    if isinstance(preset_params, dict) and preset_params.get("enable_thinking") is True:
        raw_budget = preset_params.get("thinking_budget_tokens")
        if isinstance(raw_budget, int) and not isinstance(raw_budget, bool) and 0 <= raw_budget <= 8192:
            eff_budget = raw_budget
        else:
            eff_budget = max(0, int(default_thinking_budget or 0))
        if eff_budget > 0:
            return min_tokens
    get_fn = getattr(llm, "get_cached_model_info", None)
    if callable(get_fn) and model_id:
        info = get_fn(model_id)
        sd = getattr(info, "sampler_defaults", None) or {}
        model_max = sd.get("max_tokens") if isinstance(sd, dict) else None
        if isinstance(model_max, int) and not isinstance(model_max, bool) and 0 < model_max < min_tokens:
            return min_tokens
    return None


@dataclass(frozen=True)
class AppPresetSpec:
    key: str
    name: str
    default_text: str
    allow_params: bool = True
    tags: tuple[str, ...] = ()

    @property
    def external_key(self) -> str:
        return f"{APP_PRESET_EXTERNAL_KEY_PREFIX}{self.key}"


APP_PRESET_SPECS: tuple[AppPresetSpec, ...] = (
    AppPresetSpec(
        key="character_draft",
        name=f"{APP_PRESET_PREFIX}Character Draft",
        default_text=CHARACTER_DRAFT_SYSTEM,
        allow_params=True,
        tags=("talking-head", "system", "workshop"),
    ),
    AppPresetSpec(
        key="character_edit",
        name=f"{APP_PRESET_PREFIX}Character Edit",
        default_text=CHARACTER_EDIT_SYSTEM,
        allow_params=True,
        tags=("talking-head", "system", "workshop"),
    ),
    AppPresetSpec(
        key="character_guided_question",
        name=f"{APP_PRESET_PREFIX}Character Guided Question",
        default_text=CHARACTER_GUIDED_QUESTION_SYSTEM,
        allow_params=True,
        tags=("talking-head", "system", "workshop"),
    ),
    AppPresetSpec(
        key="character_guided_synthesize",
        name=f"{APP_PRESET_PREFIX}Character Guided Synthesize",
        default_text=CHARACTER_GUIDED_SYNTHESIZE_SYSTEM,
        allow_params=True,
        tags=("talking-head", "system", "workshop"),
    ),
    AppPresetSpec(
        key="memory_dream",
        name=f"{APP_PRESET_PREFIX}Memory Dream",
        default_text=MEMORY_DREAM_SYSTEM,
        allow_params=True,
        tags=("talking-head", "system", "memory"),
    ),
)


class AppPresetRegistry:
    """In-memory resolved cache + server-first sync engine for Talking Head system presets."""

    def __init__(self) -> None:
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
        self.has_synced: bool = False
        self.last_error: str | None = None
        self._sync_lock = asyncio.Lock()

    def reserved_preset_ids(self) -> set[str]:
        """IDs currently bound to Talking Head system presets on heylook."""
        ids: set[str] = set()
        for entry in self._state.values():
            pid = str(entry.get("preset_id") or "").strip()
            if pid:
                ids.add(pid)
        return ids

    def is_reserved_preset(
        self,
        *,
        preset_id: str | None = None,
        name: str | None = None,
        external_key: str | None = None,
        reserved_ids: set[str] | frozenset[str] | None = None,
    ) -> bool:
        """True when preset uses reserved `external_key` namespace, system prefix, or synced ID."""
        if is_app_system_preset_external_key(external_key) or is_app_system_preset_name(name):
            return True
        clean_id = str(preset_id or "").strip()
        if not clean_id:
            return False
        ids = self.reserved_preset_ids() if reserved_ids is None else reserved_ids
        return clean_id in ids

    async def ensure_synced(
        self,
        llm: Any,
        *,
        seed_missing: bool = True,
        allow_seed_updates: bool = True,
        timeout_seconds: float = 3.0,
    ) -> None:
        """Retry initial system-preset sync on first Draft/Dream if startup was offline."""
        if self.has_synced or not getattr(llm, "supports_presets", False):
            return
        async with self._sync_lock:
            if self.has_synced:
                return
            await self.sync_all(
                llm,
                seed_missing=seed_missing,
                allow_seed_updates=allow_seed_updates,
                timeout_seconds=timeout_seconds,
            )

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

    async def _fallback_seed_missing(
        self,
        llm: Any,
        *,
        timeout_seconds: float,
    ) -> None:
        """Create missing system presets via legacy POST /v1/presets on older heylook builds."""
        plist = await llm.list_presets(timeout_seconds=timeout_seconds)
        existing_names = {str(p.get("name") or "").strip() for p in plist}
        for spec in APP_PRESET_SPECS:
            if spec.name in existing_names:
                continue
            try:
                await llm.create_preset(
                    name=spec.name,
                    system_prompt=spec.default_text,
                    params={},
                    timeout_seconds=timeout_seconds,
                )
            except HeylookHTTPStatusError as exc:
                if exc.status_code != 409:
                    raise

    async def sync_all(
        self,
        llm: Any,
        *,
        seed_missing: bool = True,
        allow_seed_updates: bool = True,
        timeout_seconds: float = 5.0,
    ) -> list[dict[str, Any]]:
        """Synchronize system presets with heylook via `POST /v1/presets/sync` (non-fatal when offline)."""
        if not getattr(llm, "supports_presets", False):
            self.available = False
            self.last_error = "heylook backend is not active."
            return self.status_list()

        sync_error: str | None = None
        if seed_missing:
            if getattr(llm, "server_version", None) is None and callable(
                getattr(llm, "get_capabilities", None)
            ):
                try:
                    await llm.get_capabilities()
                except Exception:
                    pass
            include_tags = server_version_at_least(
                getattr(llm, "server_version", None), HEYLOOK_V2_458_MIN_VERSION
            )
            sync_payload = []
            for spec in APP_PRESET_SPECS:
                item: dict[str, Any] = {
                    "external_key": spec.external_key,
                    "name": spec.name,
                    "system_prompt": spec.default_text,
                }
                if include_tags and spec.tags:
                    item["tags"] = list(spec.tags)
                sync_payload.append(item)
            try:
                await llm.sync_presets(
                    sync_payload,
                    mode="apply",
                    overwrite=False,
                    auto_update=bool(allow_seed_updates),
                    sync_params=False,
                    reset_params=False,
                    timeout_seconds=timeout_seconds,
                )
            except HeylookHTTPStatusError as exc:
                if exc.status_code in (404, 405, 501):
                    try:
                        await self._fallback_seed_missing(llm, timeout_seconds=timeout_seconds)
                    except Exception as fb_exc:
                        logger.warning("Fallback system preset seeding failed: %s", fb_exc)
                        sync_error = str(fb_exc)
                else:
                    logger.warning("heylook /v1/presets/sync returned error: %s", exc)
                    sync_error = str(exc)
            except Exception as exc:
                self.available = False
                self.last_error = str(exc)
                logger.warning("Could not sync Talking Head system presets with heylook: %s", exc)
                return self.status_list()

        try:
            plist = await llm.list_presets(timeout_seconds=timeout_seconds)
        except Exception as exc:
            self.available = False
            self.last_error = str(exc)
            logger.warning("Could not load Talking Head system presets from heylook: %s", exc)
            return self.status_list()

        self.available = True
        self.has_synced = sync_error is None
        self.last_error = sync_error

        for spec in APP_PRESET_SPECS:
            code_text = spec.default_text
            code_hash = preset_prompt_sha256(code_text)

            preset = next(
                (p for p in plist if str(p.get("external_key") or "").strip() == spec.external_key),
                None,
            )
            if preset is None:
                preset = next(
                    (p for p in plist if str(p.get("name") or "").strip() == spec.name),
                    None,
                )

            if preset is None:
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
                self._state[spec.key] = {
                    "key": spec.key,
                    "name": spec.name,
                    "source": "heylook_seeded",
                    "preset_id": pid,
                    "text": code_text,
                    "params": raw_params,
                }
            else:
                self._state[spec.key] = {
                    "key": spec.key,
                    "name": spec.name,
                    "source": "heylook_custom",
                    "preset_id": pid,
                    "text": remote_raw,
                    "params": raw_params,
                }

        return self.status_list()
