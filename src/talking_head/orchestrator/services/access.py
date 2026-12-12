"""Who is calling, and which profile they may act on."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi import HTTPException, Request

from talking_head.orchestrator.services import AppServices


def build(s: AppServices) -> SimpleNamespace:
    """The helpers, bound to one app's services."""
    config = s.config
    auth_resolver = s.auth_resolver

    def _request_profile(request: Request) -> dict[str, Any]:
        return getattr(request.state, "profile", None) or auth_resolver.resolve_profile(request)

    def _is_admin_profile(prof: dict[str, Any]) -> bool:
        if config.auth.mode != "trusted_proxy":
            return True
        return str(prof.get("role") or "member") == "admin"

    def _scoped_profile_id(request: Request, requested: str | None) -> str:
        caller = _request_profile(request)
        if config.auth.mode == "trusted_proxy" and not _is_admin_profile(caller):
            return str(caller["id"])
        clean = (requested or "").strip()
        return clean or str(caller["id"])

    def _require_admin(request: Request, detail: str = "Admin role required for this action") -> None:
        if config.auth.mode != "trusted_proxy":
            return
        prof = _request_profile(request)
        if str(prof.get("role") or "member") != "admin":
            raise HTTPException(status_code=403, detail=detail)

    return SimpleNamespace(
        _request_profile=_request_profile,
        _is_admin_profile=_is_admin_profile,
        _scoped_profile_id=_scoped_profile_id,
        _require_admin=_require_admin,
    )
