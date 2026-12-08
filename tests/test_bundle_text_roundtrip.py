"""A character bundle is the backup format: text has to come back exactly as it went in."""

from __future__ import annotations

import random
import tomllib
from pathlib import Path

import pytest

from talking_head.db import BlobStore, Database, Repository
from talking_head.db.bundles import safe_extract_zip, zip_directory_bytes
from talking_head.db.repository import _toml_escape, _toml_multiline


def _repo(data_dir: Path) -> Repository:
    db = Database(data_dir / "talking_head.db")
    db.migrate()
    repo = Repository(db, BlobStore(data_dir, db))
    repo.ensure_default_profile()
    return repo


AWKWARD_SHEETS = {
    "two paragraphs": "You are Ana.\n\nYou speak plainly.",
    "shrug emoticon": "You are Ana.\nYou often shrug: ¯\\_(ツ)_/¯\nKeep it short.",
    "windows path": "You are Ana.\nYour notes live in C:\\Users\\ana\\notes.",
    "backslash-n written out": "You are Ana.\nNever say the letters \\n aloud.",
    "line ending in a backslash": "You are Ana, who trails off \\\nand then continues.",
    "triple quotes": 'You are Ana.\nYou say """quote""" a lot.',
    "ends with a quote": 'You are Ana.\nYour catchphrase is "well, well"',
    "ends with many quotes": 'You are Ana.\nShe said ""'
    + '"' * 5,
    "blank lines around": "\nYou are Ana.\n",
    "windows line endings": "You are Ana.\r\nSecond line.\r\n",
    "one line, quote and backslash": 'Ana says "hi" \\o/',
}


@pytest.mark.parametrize("label", sorted(AWKWARD_SHEETS))
def test_sheet_survives_export_zip_and_import_unchanged(label: str, tmp_path: Path) -> None:
    sheet = AWKWARD_SHEETS[label]
    greeting = 'Say "hello"\tthere \\o/'
    src, dst = _repo(tmp_path / "src"), _repo(tmp_path / "dst")
    made = src.create_character(name="Ana", slug="ana", system_prompt=sheet, greeting=greeting)
    src.export_character_bundle(made["id"], tmp_path / "bundle")

    root = safe_extract_zip(zip_directory_bytes(tmp_path / "bundle"), tmp_path / "unpacked")
    summary = dst.import_characters_bundle(root, on_conflict="update")

    assert summary["errors"] == []
    got = dst.get_character("ana")["active_version"]
    assert got["system_prompt"] == sheet
    assert got["greeting"] == greeting


def test_importing_the_same_sheet_twice_does_not_grow_it(tmp_path: Path) -> None:
    # Each export used to add a newline after the sheet, so a backup restored and exported
    # again drifted further from the original every time.
    sheet = "You are Ana.\n\nYou speak plainly."
    a, b, c = _repo(tmp_path / "a"), _repo(tmp_path / "b"), _repo(tmp_path / "c")
    made = a.create_character(name="Ana", slug="ana", system_prompt=sheet)
    a.export_character_bundle(made["id"], tmp_path / "one")
    b.import_characters_bundle(tmp_path / "one", on_conflict="update")
    b.export_character_bundle("ana", tmp_path / "two")
    c.import_characters_bundle(tmp_path / "two", on_conflict="update")
    assert c.get_character("ana")["active_version"]["system_prompt"] == sheet


def test_toml_writers_read_back_exactly_for_arbitrary_text() -> None:
    rng = random.Random(20261208)
    alphabet = ['"', "\\", "\n", "\r", "\t", " ", "a", "é", "ツ", "#", "=", "'", "\x00", "\x07", "\x1f", "\x7f", "u", "n"]
    for _ in range(4000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 24)))
        assert tomllib.loads(f"x = {_toml_escape(text)}\n")["x"] == text
        assert tomllib.loads(f"x = {_toml_multiline(text)}\n")["x"] == text
