"""A stock character keeps getting shipped sheet improvements until its sheet is edited."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from talking_head.db import BlobStore, Database, Repository
from talking_head.db.repository import _PERSONA_UPDATE_KEPT_NOTE, _SHEET_UPDATE_KEPT_NOTE
from talking_head.protocol import DEFAULT_PERSONAS


def _repo(data_dir: Path) -> Repository:
    db = Database(data_dir / "talking_head.db")
    db.migrate()
    repo = Repository(db, BlobStore(data_dir, db))
    repo.seed_defaults()
    return repo


def _ship(monkeypatch: pytest.MonkeyPatch, slug: str, prompt: str, style: str | None = None) -> None:
    """Pretend a new release changed one stock character's instructions (and speaking style)."""
    update: dict[str, Any] = {"system_prompt": prompt}
    if style is not None:
        update["tts_instruct"] = style
    monkeypatch.setitem(DEFAULT_PERSONAS, slug, DEFAULT_PERSONAS[slug].model_copy(update=update))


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


def test_edited_instructions_are_left_alone_and_keep_their_speaking_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    first_style = DEFAULT_PERSONAS["dirk"].tts_instruct
    _save(repo, "dirk", system_prompt="my own Dirk")
    # A later save that does not touch the sheet does not hand it back to the app.
    _save(repo, "dirk", voice_id="aiden")

    _ship(monkeypatch, "dirk", "Dirk, second edition.", style="A new shipped style.")
    repo.seed_defaults()

    dirk = repo.get_character("dirk")["active_version"]
    assert dirk["system_prompt"] == "my own Dirk"
    # A rewritten character is not handed a new speaking style either.
    assert dirk["tts_instruct"] == first_style


def test_a_designed_voice_keeps_its_description_and_still_gets_new_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "Design a voice" stores the voice description as the speaking style. That is the
    # user's, but it says nothing about the instructions.
    repo = _repo(tmp_path)
    description = "An elderly woman, soft and slow, with a strong Slavic accent."
    _save(repo, "babushka", voice_mode="cloned_voice", voice_id="babushka_vd_1", tts_instruct=description)

    _ship(monkeypatch, "babushka", "Babushka, second edition.", style="A shipped style, v2.")
    repo.seed_defaults()

    babushka = repo.get_character("babushka")["active_version"]
    assert babushka["system_prompt"] == "Babushka, second edition."
    assert babushka["tts_instruct"] == description
    assert (babushka["voice_mode"], babushka["voice_id"]) == ("cloned_voice", "babushka_vd_1")
    assert _active_note(repo, "babushka") == _PERSONA_UPDATE_KEPT_NOTE

    # The next release must not take the description for an app-written style and replace it.
    _ship(monkeypatch, "babushka", "Babushka, third edition.", style="A shipped style, v3.")
    repo.seed_defaults()
    babushka = repo.get_character("babushka")["active_version"]
    assert babushka["system_prompt"] == "Babushka, third edition."
    assert babushka["tts_instruct"] == description

    count = repo.get_character("babushka")["version_count"]
    repo.seed_defaults()
    assert repo.get_character("babushka")["version_count"] == count


def test_a_new_shipped_speaking_style_reaches_a_character_that_only_changed_speaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    _save(repo, "skeptic", voice_id="aiden")
    _ship(monkeypatch, "skeptic", DEFAULT_PERSONAS["skeptic"].system_prompt, style="A shipped style, v2.")
    repo.seed_defaults()
    skeptic = repo.get_character("skeptic")["active_version"]
    assert skeptic["tts_instruct"] == "A shipped style, v2."
    assert skeptic["voice_id"] == "aiden"
    assert _active_note(repo, "skeptic") == _SHEET_UPDATE_KEPT_NOTE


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


def test_an_old_backup_of_a_designed_voice_character_takes_the_installed_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The backup is older than the install it is restored onto. Its instructions were the
    # stock ones of their day, so they must not come back as if the user had written them;
    # the designed voice and its description are the user's and must.
    description = "An elderly woman, soft and slow, with a strong Slavic accent."
    old_machine = _repo(tmp_path / "old")
    sample = old_machine._blobs.put_bytes(
        b"RIFF" + b"\x00" * 64, kind="audio_isolated", mime_type="audio/wav", ext="wav"
    )
    _save(
        old_machine,
        "babushka",
        voice_mode="cloned_voice",
        voice_id="babushka_vd_1",
        voice_ref_sha256=sample,
        voice_ref_text="Eat, eat.",
        tts_instruct=description,
    )
    _save(old_machine, "skeptic", system_prompt="my own Sam")
    old_machine.export_all_characters_bundle(tmp_path / "backup")

    _ship(monkeypatch, "babushka", "Babushka, second edition.", style="A shipped style, v2.")
    _ship(monkeypatch, "skeptic", "Sam, second edition.")
    new_machine = _repo(tmp_path / "new")
    summary = new_machine.import_characters_bundle(tmp_path / "backup", on_conflict="update")
    assert summary["errors"] == []

    babushka = new_machine.get_character("babushka")["active_version"]
    assert babushka["system_prompt"] == "Babushka, second edition."
    assert babushka["tts_instruct"] == description
    assert (babushka["voice_mode"], babushka["voice_id"]) == ("cloned_voice", "babushka_vd_1")
    # Instructions the user wrote come back as written.
    assert new_machine.get_character("skeptic")["active_version"]["system_prompt"] == "my own Sam"

    _ship(monkeypatch, "babushka", "Babushka, third edition.", style="A shipped style, v3.")
    _ship(monkeypatch, "skeptic", "Sam, third edition.")
    new_machine.seed_defaults()
    babushka = new_machine.get_character("babushka")["active_version"]
    assert babushka["system_prompt"] == "Babushka, third edition."
    assert babushka["tts_instruct"] == description
    assert new_machine.get_character("skeptic")["active_version"]["system_prompt"] == "my own Sam"


def test_a_backup_from_before_the_persona_mark_restores_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_machine = _repo(tmp_path / "old")
    _save(old_machine, "dirk", voice_id="aiden")
    old_machine.export_all_characters_bundle(tmp_path / "backup")
    sheet = tmp_path / "backup" / "characters" / "dirk" / "character.toml"
    lines = sheet.read_text().splitlines()
    assert "persona_unedited = true" in lines and "sheet_unedited = true" in lines
    sheet.write_text("\n".join(line for line in lines if not line.startswith("persona_unedited")) + "\n")

    _ship(monkeypatch, "dirk", "Dirk, second edition.")
    new_machine = _repo(tmp_path / "new")
    assert new_machine.import_characters_bundle(tmp_path / "backup", on_conflict="update")["errors"] == []
    dirk = new_machine.get_character("dirk")["active_version"]
    assert (dirk["system_prompt"], dirk["voice_id"]) == ("Dirk, second edition.", "aiden")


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
