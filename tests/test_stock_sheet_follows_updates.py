"""A stock character keeps getting shipped sheet improvements until its sheet is edited."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from talking_head.db import BlobStore, Database, Repository
from talking_head.db.repository import _SHEET_UPDATE_KEPT_NOTE
from talking_head.protocol import DEFAULT_PERSONAS


def _repo(data_dir: Path) -> Repository:
    db = Database(data_dir / "talking_head.db")
    db.migrate()
    repo = Repository(db, BlobStore(data_dir, db))
    repo.seed_defaults()
    return repo


def _ship(monkeypatch: pytest.MonkeyPatch, slug: str, prompt: str) -> None:
    """Pretend a new release changed one stock character's instructions."""
    monkeypatch.setitem(
        DEFAULT_PERSONAS, slug, DEFAULT_PERSONAS[slug].model_copy(update={"system_prompt": prompt})
    )


def _save(repo: Repository, slug: str, **updates: Any) -> None:
    char = repo.get_character(slug)
    repo.patch_character(char["id"], row_version=char["row_version"], updates=updates)


def _active_note(repo: Repository, slug: str) -> str:
    char = repo.get_character(slug)
    active = next(v for v in repo.list_versions(slug) if v["id"] == char["active_version_id"])
    return str(active["change_note"])


def test_changing_only_the_voice_keeps_a_stock_character_on_shipped_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _save(repo, "dirk", voice_id="aiden", speech_speed=1.1)

    _ship(monkeypatch, "dirk", "Dirk, second edition.")
    repo.seed_defaults()

    dirk = repo.get_character("dirk")["active_version"]
    assert dirk["system_prompt"] == "Dirk, second edition."
    assert (dirk["voice_id"], dirk["speech_speed"]) == ("aiden", 1.1)
    assert _active_note(repo, "dirk") == _SHEET_UPDATE_KEPT_NOTE

    # It keeps following: one update must not be the last one it ever gets.
    _ship(monkeypatch, "dirk", "Dirk, third edition.")
    repo.seed_defaults()
    dirk = repo.get_character("dirk")["active_version"]
    assert dirk["system_prompt"] == "Dirk, third edition."
    assert dirk["voice_id"] == "aiden"

    # Idempotent: a start with nothing new adds no version.
    count = repo.get_character("dirk")["version_count"]
    repo.seed_defaults()
    assert repo.get_character("dirk")["version_count"] == count


def test_an_edited_sheet_is_left_alone_whichever_part_was_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    first_edition = DEFAULT_PERSONAS["babushka"].system_prompt
    _save(repo, "dirk", system_prompt="my own Dirk")
    _save(repo, "babushka", tts_instruct="my own speaking style")
    # A later save that does not touch the sheet does not hand it back to the app.
    _save(repo, "dirk", voice_id="aiden")

    _ship(monkeypatch, "dirk", "Dirk, second edition.")
    _ship(monkeypatch, "babushka", "Babushka, second edition.")
    repo.seed_defaults()

    assert repo.get_character("dirk")["active_version"]["system_prompt"] == "my own Dirk"
    babushka = repo.get_character("babushka")["active_version"]
    assert babushka["system_prompt"] == first_edition
    assert babushka["tts_instruct"] == "my own speaking style"


def test_a_stock_character_restored_from_a_backup_still_follows_shipped_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_machine, new_machine = _repo(tmp_path / "old"), _repo(tmp_path / "new")
    _save(old_machine, "dirk", voice_id="aiden")
    old_machine.export_all_characters_bundle(tmp_path / "backup")
    summary = new_machine.import_characters_bundle(tmp_path / "backup", on_conflict="update")
    assert summary["errors"] == []
    assert new_machine.get_character("dirk")["active_version"]["voice_id"] == "aiden"

    for slug in ("dirk", "skeptic"):
        _ship(monkeypatch, slug, f"{slug}, second edition.")
    new_machine.seed_defaults()

    for slug in ("dirk", "skeptic"):
        assert new_machine.get_character(slug)["active_version"]["system_prompt"] == f"{slug}, second edition."
    assert new_machine.get_character("dirk")["active_version"]["voice_id"] == "aiden"


def test_only_an_untouched_stock_character_is_retired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _save(repo, "dirk", voice_id="aiden")                     # the user gave it a voice
    _save(repo, "babushka", voice_id="serena")
    _ship(monkeypatch, "babushka", "Babushka, second edition.")
    repo.seed_defaults()                                      # sheet updated, voice kept

    for slug in ("dirk", "babushka", "skeptic"):
        monkeypatch.delitem(DEFAULT_PERSONAS, slug)           # a release drops all three
    repo.seed_defaults()

    active = {c["slug"] for c in repo.list_characters(include_archived=False)}
    assert "skeptic" not in active
    assert {"dirk", "babushka"} <= active
