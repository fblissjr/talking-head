"""Request profile / SSO identity resolution (none vs. fail-closed trusted reverse-proxy headers)."""

from __future__ import annotations

import hmac
import ipaddress
import os
from pathlib import Path
from typing import Any

from starlette.requests import HTTPConnection

from talking_head.config import AuthConfig
from talking_head.db.repository import Repository


class AuthError(PermissionError):
    """Raised when trusted_proxy verification fails (HTTP 401 / WS 4401)."""


def resolve_proxy_secret(config: AuthConfig) -> str:
    """Resolve the shared proxy secret from TOML, env, or a root-readable secret file."""
    direct = (config.proxy_secret or "").strip()
    if direct:
        return direct
    env_val = os.environ.get("TALKING_HEAD_PROXY_SECRET", "").strip()
    if env_val:
        return env_val
    for candidate in (
        (config.proxy_secret_file or "").strip(),
        os.environ.get("TALKING_HEAD_PROXY_SECRET_FILE", "").strip(),
    ):
        if candidate:
            p = Path(candidate).expanduser()
            if p.is_file():
                secret = p.read_text(encoding="utf-8").strip()
                if secret:
                    return secret
    return ""


def _parse_trusted_proxies(
    entries: list[str],
) -> tuple[list[ipaddress.IPv4Network | ipaddress.IPv6Network], set[str]]:
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    literals: set[str] = set()
    for raw in entries:
        item = (raw or "").strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            literals.add(item)
    return networks, literals


class RequestAuthResolver:
    """Resolve the caller's active profile for both local family mode and Caddy/Authelia forward_auth."""

    def __init__(self, config: AuthConfig, repo: Repository) -> None:
        self._cfg = config
        self._repo = repo
        self._proxy_secret = resolve_proxy_secret(config)
        self._networks, self._literals = _parse_trusted_proxies(config.trusted_proxy_ips)

    def validate_startup(self) -> None:
        """Fail fast at app startup if trusted_proxy mode lacks an IP allowlist or shared secret."""
        if self._cfg.mode != "trusted_proxy":
            return
        if not self._proxy_secret:
            raise ValueError(
                "auth.mode='trusted_proxy' requires a non-empty proxy secret "
                "(auth.proxy_secret, auth.proxy_secret_file, TALKING_HEAD_PROXY_SECRET, "
                "or TALKING_HEAD_PROXY_SECRET_FILE)"
            )
        if not self._networks and not self._literals:
            raise ValueError(
                "auth.mode='trusted_proxy' requires non-empty auth.trusted_proxy_ips"
            )

    def _is_trusted_client(self, conn: HTTPConnection) -> bool:
        client = getattr(conn, "client", None)
        host = (getattr(client, "host", None) or "").strip() if client is not None else ""
        if not host:
            return False
        if host in self._literals:
            return True
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return False
        candidates = [ip]
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        return any(cand in net for cand in candidates for net in self._networks)

    def _verify_proxy_secret(self, conn: HTTPConnection) -> bool:
        if not self._proxy_secret:
            return False
        provided = (conn.headers.get(self._cfg.proxy_secret_header) or "").strip()
        if not provided:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), self._proxy_secret.encode("utf-8"))

    def resolve_profile(
        self, conn: HTTPConnection | None = None, *, explicit_profile_id: str | None = None
    ) -> dict[str, Any]:
        if self._cfg.mode == "trusted_proxy":
            if conn is None:
                raise AuthError("Missing request connection in trusted_proxy mode")
            if not self._is_trusted_client(conn):
                host = getattr(getattr(conn, "client", None), "host", None) or "unknown"
                raise AuthError(f"Untrusted proxy source IP: {host}")
            if not self._verify_proxy_secret(conn):
                raise AuthError("Invalid or missing proxy secret header")
            sub = (conn.headers.get(self._cfg.user_header) or "").strip()
            if not sub:
                raise AuthError(f"Missing required identity header: {self._cfg.user_header}")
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
