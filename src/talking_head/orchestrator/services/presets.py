"""Linking characters to heylook system-prompt presets."""

from __future__ import annotations

import hashlib
import logging
from types import SimpleNamespace
from typing import Any

from talking_head.clients.heylook import HeylookHTTPStatusError
from talking_head.db import ConflictError
from talking_head.orchestrator.services import AppServices

logger = logging.getLogger(__name__)


def build(s: AppServices) -> SimpleNamespace:
    """The helpers, bound to one app's services."""
    repo = s.repo
    llm = s.llm
    _sync_live_sessions_for_character = s.live_sessions._sync_live_sessions_for_character

    def _normalize_prompt_for_sync(text: str | None) -> str:
        return (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()

    def _prompt_sha256(text: str | None) -> str:
        return hashlib.sha256(_normalize_prompt_for_sync(text).encode("utf-8")).hexdigest()

    def _public_preset_sync(info: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in info.items()
            if k not in ("remote_prompt", "local_prompt", "local_hash", "remote_hash", "name_changed")
        }

    async def _inspect_linked_preset_for_character(
        character_id: str,
        *,
        timeout_seconds: float = 3.0,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Read-only 3-way inspection of local vs linked heylook preset state (never writes DB)."""
        char = repo.get_character(character_id)
        if char is None:
            return None, {"status": "not_found", "synced": False, "changed": False}
        pid = str(char.get("heylook_preset_id") or "").strip()
        pname = str(char.get("heylook_preset_name") or "").strip()
        synced_sha = str(char.get("heylook_preset_synced_sha256") or "").strip()
        if not pid and not pname:
            return char, {"status": "unlinked", "synced": False, "changed": False}
        if not llm.supports_presets:
            return char, {
                "status": "unavailable",
                "synced": False,
                "changed": False,
                "preset_id": pid or None,
                "preset_name": pname or None,
                "warning": "heylook presets are not available in this backend mode.",
            }
        try:
            plist = await llm.list_presets(timeout_seconds=timeout_seconds)
        except Exception as exc:
            logger.warning("Failed to inspect heylook presets for %s: %s", char["id"], exc)
            return char, {
                "status": "offline",
                "synced": False,
                "changed": False,
                "preset_id": pid or None,
                "preset_name": pname or None,
                "warning": f"Could not reach heylook presets; using cached prompt ({exc})",
            }

        preset = next((p for p in plist if pid and str(p.get("id") or "") == pid), None)
        if preset is None:
            cand = next((p for p in plist if pname and str(p.get("name") or "") == pname), None)
            suggested = (
                {"id": str(cand.get("id") or ""), "name": str(cand.get("name") or "")}
                if cand is not None
                else None
            )
            return char, {
                "status": "missing",
                "synced": False,
                "changed": False,
                "preset_id": pid or None,
                "preset_name": pname or None,
                "suggested_preset": suggested,
                "warning": (
                    "Linked heylook preset was not found on heylook. "
                    + (
                        f'A preset named "{suggested["name"]}" exists if you want to relink it.'
                        if suggested
                        else "You can unlink it or save as a new preset."
                    )
                ),
            }

        resolved_name = str(preset.get("name") or pid).strip()
        remote_prompt = preset.get("system_prompt")
        local_prompt = str((char.get("active_version") or {}).get("system_prompt") or "")
        local_hash = _prompt_sha256(local_prompt)
        has_remote_prompt = isinstance(remote_prompt, str) and remote_prompt.strip() != ""
        remote_hash = _prompt_sha256(remote_prompt) if has_remote_prompt else local_hash

        # Follow heylook's override-box rule: null/empty remote system_prompt makes no claim.
        warning: str | None = None
        if not has_remote_prompt or _normalize_prompt_for_sync(remote_prompt) == _normalize_prompt_for_sync(local_prompt):
            status = "in_sync"
        elif not synced_sha:
            status = "conflict"
            warning = (
                "Local instructions differ from the heylook preset and no shared sync baseline is "
                "recorded. Choose Pull or Push."
            )
        elif local_hash == synced_sha and remote_hash != synced_sha:
            status = "remote_ahead"
        elif local_hash != synced_sha and remote_hash == synced_sha:
            status = "local_ahead"
        else:
            status = "conflict"
            warning = (
                "Both local instructions and the heylook preset changed since the last sync. "
                "Choose Pull or Push."
            )

        info: dict[str, Any] = {
            "status": status,
            "synced": status == "in_sync",
            "changed": False,
            "preset_id": pid,
            "preset_name": resolved_name,
            "remote_prompt": remote_prompt,
            "local_prompt": local_prompt,
            "local_hash": local_hash,
            "remote_hash": remote_hash,
            "name_changed": resolved_name != pname,
        }
        if warning:
            info["warning"] = warning
        return char, info

    async def _apply_preset_sync(
        character_id: str,
        *,
        direction: str = "auto",
        timeout_seconds: float = 5.0,
        notify_sessions: bool = True,
        preinspected: tuple[dict[str, Any] | None, dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if preinspected is not None:
            char, info = preinspected
        else:
            char, info = await _inspect_linked_preset_for_character(
                character_id, timeout_seconds=timeout_seconds
            )
        if char is None:
            return None, _public_preset_sync(info)
        status = info["status"]
        if status in ("not_found", "unlinked", "unavailable", "offline", "missing"):
            return char, _public_preset_sync(info)

        pid = str(info["preset_id"])
        resolved_name = str(info["preset_name"])
        if status == "in_sync":
            cur_sha = str(char.get("heylook_preset_synced_sha256") or "").strip()
            if info.get("name_changed") or cur_sha != str(info["local_hash"]):
                refreshed = repo.update_character_preset_link(
                    char["id"],
                    preset_name=resolved_name,
                    synced_sha256=info["local_hash"],
                )
                if refreshed is not None:
                    char = refreshed
            return char, _public_preset_sync(info)

        eff_dir = direction
        if eff_dir == "auto":
            if status == "remote_ahead":
                eff_dir = "pull"
            elif status == "local_ahead":
                eff_dir = "push"
            else:
                # Conflict on auto: never clobber either side silently.
                return char, _public_preset_sync(info)

        if eff_dir == "pull":
            remote_prompt = info.get("remote_prompt")
            if not (isinstance(remote_prompt, str) and remote_prompt.strip() != ""):
                return char, _public_preset_sync(info)
            try:
                updated = repo.patch_character(
                    char["id"],
                    row_version=int(char["row_version"]),
                    updates={
                        "system_prompt": remote_prompt,
                        "heylook_preset_name": resolved_name,
                        "heylook_preset_synced_sha256": info["remote_hash"],
                    },
                    change_note=f"Synced prompt from heylook preset ({resolved_name})",
                    origin="preset_sync",
                )
            except ConflictError:
                fresh = repo.get_character(char["id"]) or char
                return fresh, {
                    "status": "conflict",
                    "synced": False,
                    "changed": False,
                    "preset_id": pid,
                    "preset_name": resolved_name,
                    "warning": "Character changed locally while pulling; reload and try again.",
                }
            if notify_sessions:
                await _sync_live_sessions_for_character(char["id"])
            await s.characters._prune_character_versions(updated["id"])
            return updated, {
                "status": "in_sync",
                "synced": True,
                "changed": True,
                "action": "pulled",
                "preset_id": pid,
                "preset_name": resolved_name,
            }

        if eff_dir == "push":
            if not llm.supports_presets:
                return char, _public_preset_sync(info)
            local_prompt = str(info["local_prompt"])
            try:
                await llm.update_preset(
                    pid, system_prompt=local_prompt, timeout_seconds=timeout_seconds
                )
            except HeylookHTTPStatusError as exc:
                if exc.status_code == 404:
                    return char, {
                        "status": "missing",
                        "synced": False,
                        "changed": False,
                        "preset_id": pid,
                        "preset_name": resolved_name,
                        "warning": "Linked heylook preset was not found on heylook.",
                    }
                return char, {
                    "status": "offline",
                    "synced": False,
                    "changed": False,
                    "preset_id": pid,
                    "preset_name": resolved_name,
                    "warning": f"Could not push to heylook preset: {exc}",
                }
            except Exception as exc:
                return char, {
                    "status": "offline",
                    "synced": False,
                    "changed": False,
                    "preset_id": pid,
                    "preset_name": resolved_name,
                    "warning": f"Could not push to heylook preset: {exc}",
                }
            updated = (
                repo.update_character_preset_link(
                    char["id"],
                    preset_name=resolved_name,
                    synced_sha256=info["local_hash"],
                )
                or char
            )
            return updated, {
                "status": "in_sync",
                "synced": True,
                "changed": True,
                "action": "pushed",
                "preset_id": pid,
                "preset_name": resolved_name,
            }

        return char, _public_preset_sync(info)

    async def _push_character_edit_to_preset(
        updated: dict[str, Any],
        *,
        prev_prompt: str,
        prev_synced_sha: str,
        out: dict[str, Any],
    ) -> None:
        """Push a saved local prompt edit to its linked heylook preset unless remote diverged."""
        linked_preset_id = str(updated.get("heylook_preset_id") or "").strip()
        linked_preset_name = str(updated.get("heylook_preset_name") or "").strip()
        new_prompt = str((updated.get("active_version") or {}).get("system_prompt") or "")
        new_hash = _prompt_sha256(new_prompt)
        should_push = bool(
            (linked_preset_id or linked_preset_name)
            and llm.supports_presets
            and (
                _normalize_prompt_for_sync(new_prompt) != _normalize_prompt_for_sync(prev_prompt)
                or (prev_synced_sha and new_hash != prev_synced_sha)
            )
        )
        if not should_push:
            return
        try:
            presets = await llm.list_presets(timeout_seconds=5.0)
        except Exception as exc:
            presets = []
            if not linked_preset_id:
                cand = None
            else:
                out["preset_notice"] = f"Saved locally, but could not sync to heylook preset: {exc}"
                return
        if not linked_preset_id:
            cand = next(
                (p for p in presets if linked_preset_name and str(p.get("name") or "") == linked_preset_name),
                None,
            )
            out["preset_missing"] = True
            if cand is not None:
                out["suggested_preset"] = {
                    "id": str(cand.get("id") or ""),
                    "name": str(cand.get("name") or ""),
                }
            out["preset_notice"] = (
                "Saved locally, but the linked heylook preset was not found on heylook. "
                "Use Relink, Unlink, or Save as new preset."
            )
            return
        preset = next((p for p in presets if str(p.get("id") or "") == linked_preset_id), None)
        if preset is None:
            cand = next(
                (p for p in presets if linked_preset_name and str(p.get("name") or "") == linked_preset_name),
                None,
            )
            suggested = (
                {"id": str(cand.get("id") or ""), "name": str(cand.get("name") or "")}
                if cand is not None
                else None
            )
            out["preset_missing"] = True
            if suggested:
                out["suggested_preset"] = suggested
            out["preset_notice"] = (
                "Saved locally, but the linked heylook preset was not found on heylook. "
                + (
                    f'A preset named "{suggested["name"]}" exists if you want to relink it.'
                    if suggested
                    else "Unlink it or save as a new preset."
                )
            )
            return
        remote_prompt = preset.get("system_prompt")
        has_remote = isinstance(remote_prompt, str) and remote_prompt.strip() != ""
        remote_changed = (
            has_remote
            and _normalize_prompt_for_sync(remote_prompt) != _normalize_prompt_for_sync(prev_prompt)
            and _normalize_prompt_for_sync(remote_prompt) != _normalize_prompt_for_sync(new_prompt)
            and (not prev_synced_sha or _prompt_sha256(remote_prompt) != prev_synced_sha)
        )
        if remote_changed:
            out["preset_conflict"] = True
            out["preset_notice"] = (
                "Saved locally, but the heylook preset also changed since the last sync. "
                "Use Pull or Push in the preset box to choose which version to keep."
            )
            return
        try:
            await llm.update_preset(linked_preset_id, system_prompt=new_prompt, timeout_seconds=5.0)
            target_name = str(preset.get("name") or linked_preset_name).strip()
            healed = repo.update_character_preset_link(
                updated["id"],
                preset_name=target_name or None,
                synced_sha256=new_hash,
            )
            if healed is not None:
                out["heylook_preset_name"] = healed["heylook_preset_name"]
                out["heylook_preset_synced_sha256"] = healed["heylook_preset_synced_sha256"]
            else:
                out["heylook_preset_synced_sha256"] = new_hash
        except HeylookHTTPStatusError as exc:
            if exc.status_code == 404:
                out["preset_missing"] = True
                out["preset_notice"] = (
                    "Saved locally, but the linked heylook preset was not found on heylook. "
                    "Unlink it or save as a new preset."
                )
            else:
                out["preset_notice"] = f"Saved locally, but could not sync to heylook preset: {exc}"
        except Exception as exc:
            out["preset_notice"] = f"Saved locally, but could not sync to heylook preset: {exc}"

    return SimpleNamespace(
        _normalize_prompt_for_sync=_normalize_prompt_for_sync,
        _prompt_sha256=_prompt_sha256,
        _public_preset_sync=_public_preset_sync,
        _inspect_linked_preset_for_character=_inspect_linked_preset_for_character,
        _apply_preset_sync=_apply_preset_sync,
        _push_character_edit_to_preset=_push_character_edit_to_preset,
    )
