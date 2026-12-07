"""Unified console + rotating file logging setup for talking-head and talking-head-renderer."""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_LOG_FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-5s [%(name)s] %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def normalize_log_level(level: str | None) -> str:
    raw = (level or os.environ.get("TALKING_HEAD_LOG_LEVEL") or "INFO").strip().upper()
    if raw == "WARN":
        raw = "WARNING"
    return raw if raw in _VALID_LEVELS else "INFO"


def uvicorn_log_level(level: str | None) -> str:
    return normalize_log_level(level).lower()


def configure_logging(
    *,
    level: str | None = None,
    log_file: str | Path | None = None,
    component: str = "talking-head",
) -> logging.Logger:
    """Configure root `talking_head` logger with console + optional rotating file output."""
    lvl_name = normalize_log_level(level)
    lvl = getattr(logging, lvl_name, logging.INFO)

    env_file = os.environ.get("TALKING_HEAD_LOG_FILE", "").strip()
    chosen_file = str(log_file).strip() if log_file else env_file

    root_pkg = logging.getLogger("talking_head")
    root_pkg.setLevel(lvl)
    root_pkg.propagate = False

    # Clear previously attached talking-head handlers so repeated calls don't duplicate lines.
    for existing in list(root_pkg.handlers):
        root_pkg.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(lvl)
    console.setFormatter(formatter)
    root_pkg.addHandler(console)

    if chosen_file:
        path = Path(chosen_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path,
            maxBytes=20 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(lvl)
        file_handler.setFormatter(formatter)
        root_pkg.addHandler(file_handler)

    logger = logging.getLogger(f"talking_head.{component}")
    logger.info(
        "Logging configured (component=%s, level=%s, file=%s)",
        component,
        lvl_name,
        chosen_file or "none",
    )
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
