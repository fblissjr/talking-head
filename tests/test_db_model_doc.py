"""Tests for scripts/build_db_model_doc.py, docs/DATABASE_MODEL.md, and prompt traceability artifacts."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

from talking_head.db import BlobStore, Database, Repository

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_db_model_doc.py"
DB_DOC_PATH = REPO_ROOT / "docs" / "DATABASE_MODEL.md"
PROMPT_DOC_PATH = REPO_ROOT / "docs" / "PROMPT_TRACEABILITY.md"
PROMPT_HTML_PATH = REPO_ROOT / "docs" / "prompt_traceability.html"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_db_model_doc as db_doc  # noqa: E402


class _PromptDataHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._capture = False
        self.prompt_json_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "script" and attr_map.get("id") == "prompt-data":
            self._capture = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._capture:
            self._capture = False

    def handle_data(self, data: str) -> None:
        if self._capture:
            self.prompt_json_chunks.append(data)


def test_database_model_doc_check_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "up to date" in proc.stdout


def test_schema_diff_versions_0_to_200() -> None:
    diff_md = db_doc.format_version_diff(0, 200)
    for expected in (
        "registered_voices",
        "portrait_mirrors",
        "v_active_characters",
        "turn_metrics",
        "memory_embeddings",
    ):
        assert expected in diff_md


def test_diff_character_detects_real_changes_and_noop(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()
    repo.seed_defaults()

    created = repo.create_character(
        name="Atlas",
        tagline="Mapmaker",
        system_prompt="You are Atlas.\nLine 2.",
        voice_id="ryan",
        tts_instruct="Calm and clear.",
    )
    v2 = repo.patch_character(
        created["id"],
        row_version=1,
        updates={"tagline": "Star cartographer", "system_prompt": "You are Atlas.\nUpdated line 2."},
        change_note="Refine bio",
    )
    # Identical no-op save (explicitly forced to verify diff report flags no-op versions)
    repo.patch_character(
        created["id"],
        row_version=v2["row_version"],
        updates={"tagline": "Star cartographer", "system_prompt": "You are Atlas.\nUpdated line 2."},
        change_note="Workshop save",
        force_new_version=True,
    )
    db.close()

    report = db_doc.diff_character_versions(tmp_path / "th.db", "atlas", limit=5)
    assert "v1 -> v2" in report
    assert "Star cartographer" in report
    assert "v2 -> v3" in report
    assert "[NO-OP SAVE]" in report


def test_inspect_db_closed_wal_and_authorizer_enforced(tmp_path: Path) -> None:
    db_file = tmp_path / "closed_wal.db"
    db = Database(db_file)
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()
    repo.seed_defaults()
    db.close()

    # Closed WAL database has no -shm sidecar; inspect_live_db must still succeed read-only.
    assert not (tmp_path / "closed_wal.db-shm").exists()
    report = db_doc.inspect_live_db(db_file)
    assert "Table Row Counts" in report
    assert "`characters` | 5 | user" in report

    # Authorizer must block writes and PRAGMA query_only bypasses.
    conn = db_doc.open_readonly_db(db_file)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("PRAGMA query_only = OFF;")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM profiles;")
    finally:
        conn.close()


def test_prompt_traceability_html_parses_and_covers_categories() -> None:
    html_text = PROMPT_HTML_PATH.read_text(encoding="utf-8")
    parser = _PromptDataHTMLParser()
    parser.feed(html_text)
    raw_json = "".join(parser.prompt_json_chunks).strip()
    assert raw_json, "Missing <script id='prompt-data'> payload"
    payload = json.loads(raw_json)
    prompts = payload["prompts"]
    endpoints = payload["endpoints"]

    assert len(prompts) >= 35
    assert len(endpoints) >= 12
    statuses = {p["status"] for p in prompts}
    assert {"active", "dead", "shadowed", "gated_off", "mock_only"}.issubset(statuses)
    categories = {p["category"] for p in prompts}
    assert {
        "System Prompt",
        "Built-in Personas",
        "User-Turn Cues",
        "Assistant Prefills",
        "Background / Utility LLM",
        "Heylook Presets",
        "TTS Instruct / Prosody",
        "Embedding Probes",
        "Frontend & Mocks",
    }.issubset(categories)


def test_docs_and_scripts_have_no_path_or_privacy_leaks() -> None:
    leak_patterns = (
        re.compile(r"/home/[a-zA-Z0-9._-]+"),
        re.compile(r"/Users/[a-zA-Z0-9._-]+"),
        re.compile(r"\b192\.168\.\d+\.\d+\b"),
        re.compile(r"grathias\.com"),
    )
    for path in (SCRIPT_PATH, DB_DOC_PATH, PROMPT_DOC_PATH, PROMPT_HTML_PATH):
        content = path.read_text(encoding="utf-8")
        for pat in leak_patterns:
            assert pat.search(content) is None, f"Privacy leak pattern {pat.pattern!r} matched in {path.name}"
