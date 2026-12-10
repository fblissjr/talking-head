"""CLI utility for exporting and importing portable talking-head character bundles."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from talking_head.config import StorageConfig, load_config
from talking_head.db import BlobStore, Database, NotFoundError, Repository
from talking_head.db.bundles import BundleError, safe_extract_zip, zip_directory_to_file


def _resolve_data_dir(config_path: str | None, explicit_data_dir: str | None) -> Path:
    if explicit_data_dir:
        return Path(explicit_data_dir)
    cfg = load_config(config_path)
    env_data_dir = os.environ.get("TALKING_HEAD_DATA_DIR", "").strip()
    default_data_dir = StorageConfig.model_fields["data_dir"].default
    if (
        env_data_dir
        and cfg.storage.data_dir == default_data_dir
        and not cfg.is_explicit("storage", "data_dir")
    ):
        return Path(env_data_dir)
    return Path(cfg.storage.data_dir)


def _open_repo(data_dir: Path, *, seed_defaults: bool = False) -> tuple[Database, Repository]:
    db = Database(data_dir / "talking_head.db")
    db.migrate()
    blobs = BlobStore(data_dir, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()
    if seed_defaults:
        repo.seed_defaults()
    return db, repo


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="talking-head-characters",
        description="Export or import portable talking-head character bundles (.zip or directory).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export one character or all characters.")
    p_exp.add_argument("--config", default=None, help="Path to talking-head.toml")
    p_exp.add_argument("--data-dir", default=None, help="Override data directory")
    p_exp.add_argument("--out", required=True, help="Output .zip path or directory")
    p_exp.add_argument("--slug", default=None, help="Export only one character (by slug or ID)")
    p_exp.add_argument(
        "--custom-only",
        action="store_true",
        help="Bulk export only custom (non-built-in) characters",
    )
    p_exp.add_argument("--no-memories", action="store_true", help="Omit caller memories")

    p_imp = sub.add_parser("import", help="Import a single or bulk .zip or unpacked bundle directory.")
    p_imp.add_argument("bundle", help="Path to a .zip bundle or unpacked directory")
    p_imp.add_argument("--config", default=None, help="Path to talking-head.toml")
    p_imp.add_argument("--data-dir", default=None, help="Override data directory")
    p_imp.add_argument(
        "--on-conflict",
        choices=("update", "create", "skip"),
        default="update",
        help="How to handle matching existing slugs (default: update)",
    )
    p_imp.add_argument("--no-memories", action="store_true", help="Skip restoring memories")

    args = parser.parse_args(list(argv) if argv is not None else None)
    data_dir = _resolve_data_dir(args.config, args.data_dir)

    if args.cmd == "export":
        db, repo = _open_repo(data_dir, seed_defaults=False)
        try:
            out_path = Path(args.out)
            is_zip = out_path.suffix.lower() == ".zip"
            include_memories = not args.no_memories
            if args.slug:
                exported_char = repo.get_character(args.slug)
                resolved_slug = exported_char["slug"] if exported_char else args.slug
                if is_zip:
                    with tempfile.TemporaryDirectory(prefix="th_cli_exp_") as tmpdir:
                        repo.export_character_bundle(
                            args.slug,
                            tmpdir,
                            all_profiles=True,
                            include_memories=include_memories,
                        )
                        zip_directory_to_file(Path(tmpdir), out_path)
                else:
                    repo.export_character_bundle(
                        args.slug,
                        out_path,
                        all_profiles=True,
                        include_memories=include_memories,
                    )
                res: dict[str, Any] = {"exported": str(out_path), "slugs": [resolved_slug], "count": 1}
            else:
                if is_zip:
                    with tempfile.TemporaryDirectory(prefix="th_cli_expall_") as tmpdir:
                        summary = repo.export_all_characters_bundle(
                            tmpdir,
                            include_builtins=not args.custom_only,
                            include_memories=include_memories,
                            all_profiles=True,
                        )
                        zip_directory_to_file(Path(tmpdir), out_path)
                        summary["exported_dir"] = str(out_path)
                        res = summary
                else:
                    res = repo.export_all_characters_bundle(
                        out_path,
                        include_builtins=not args.custom_only,
                        include_memories=include_memories,
                        all_profiles=True,
                    )
            print(json.dumps(res, indent=2))
            return 0
        except NotFoundError as exc:
            print(f"Error: character not found: {exc}", file=sys.stderr)
            return 1
        except OSError as exc:
            print(f"Error: failed to export bundle: {exc}", file=sys.stderr)
            return 1
        finally:
            db.close()

    if args.cmd == "import":
        src = Path(args.bundle)
        if not src.exists():
            print(f"Error: bundle path does not exist: {src}", file=sys.stderr)
            return 1
        db, repo = _open_repo(data_dir, seed_defaults=True)
        try:
            reserved_ids = {
                str(r.get("preset_id") or "").strip()
                for r in repo.list_app_preset_seeds()
                if r.get("preset_id")
            }
            if src.is_file() and src.suffix.lower() == ".zip":
                with tempfile.TemporaryDirectory(prefix="th_cli_imp_") as tmpdir:
                    extracted = safe_extract_zip(src, Path(tmpdir))
                    summary = repo.import_characters_bundle(
                        extracted,
                        on_conflict=args.on_conflict,
                        include_memories=not args.no_memories,
                        allow_builtin_overwrite=True,
                        reserved_preset_ids=reserved_ids,
                    )
            else:
                summary = repo.import_characters_bundle(
                    src,
                    on_conflict=args.on_conflict,
                    include_memories=not args.no_memories,
                    allow_builtin_overwrite=True,
                    reserved_preset_ids=reserved_ids,
                )
            print(json.dumps(summary, indent=2))
            return 1 if summary.get("errors") else 0
        except (BundleError, FileNotFoundError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        finally:
            db.close()


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
