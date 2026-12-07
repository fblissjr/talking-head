"""Request profile / SSO identity resolution (none vs. trusted reverse-proxy headers)."""

from __future__ import annotations

from typing import Any

from starlette.requests import HTTPConnection

from talking_head.config import AuthConfig
from talking_head.db.repository import Repository


class RequestAuthResolver:
    """Resolve the caller's active profile for both local family mode and Caddy forward_auth SSO."""

    def __init__(self, config: AuthConfig, repo: Repository) -> None:
        self._cfg = config
        self._repo = repo

    def resolve_profile(
        self, conn: HTTPConnection | None = None, *, explicit_profile_id: str | None = None
    ) -> dict[str, Any]:
        if self._cfg.mode == "trusted_proxy" and conn is not None:
            sub = (conn.headers.get(self._cfg.user_header) or "").strip()
            if sub:
                email = (conn.headers.get(self._cfg.email_header) or "").strip() or None
                name = (conn.headers.get(self._cfg.name_header) or "").strip() or sub
                groups_raw = (conn.headers.get(self._cfg.groups_header) or "").strip()
                groups = {g.strip() for g in groups_raw.split(",") if g.strip()}
                role = "admin" if self._cfg.admin_group in groups else "member"
                return self._repo.resolve_or_create_sso_profile(
                    external_sub=sub,
                    display_name=name,
                    email=email,
                    role=role,
                )

        candidate = (explicit_profile_id or "").strip()
        if not candidate and conn is not None:
            candidate = (
                conn.headers.get("X-Profile-Id")
                or conn.query_params.get("profile_id")
                or ""
            ).strip()
        if candidate:
            found = self._repo.get_profile(candidate)
            if found is not None:
                return found
        return self._repo.ensure_default_profile()
