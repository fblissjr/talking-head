"""Safe zip archive helpers and path guards for portable character bundles."""

from __future__ import annotations

import io
import stat
import struct
import zipfile
import zlib
from pathlib import Path, PurePosixPath

MAX_IMPORT_ZIP_BYTES = 200 * 1024 * 1024
MAX_EXTRACT_FILES = 500
MAX_EXTRACT_BYTES = 256 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024


class BundleError(ValueError):
    """Raised when an uploaded or unpacked character bundle is invalid or unsafe."""


def safe_bundle_path(root: Path, rel_path: str) -> Path | None:
    """Resolve `rel_path` strictly inside `root`, rejecting traversal and escaping symlinks."""
    raw = str(rel_path or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        return None
    posix = PurePosixPath(raw)
    if posix.is_absolute() or (len(raw) >= 2 and raw[1] == ":"):
        return None
    if any(part in ("", ".", "..") for part in posix.parts):
        return None

    root_res = root.resolve()
    cand = root_res.joinpath(*posix.parts)
    if not cand.exists() or cand.is_symlink() or not cand.is_file():
        return None
    try:
        cand_res = cand.resolve()
        if not cand_res.is_relative_to(root_res):
            return None
    except OSError:
        return None
    return cand_res


def _iter_bundle_files(src_dir: Path) -> list[tuple[Path, str]]:
    root = src_dir.resolve()
    out: list[tuple[Path, str]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        out.append((path, rel))
    return out


def zip_directory_bytes(src_dir: Path) -> bytes:
    """Archive `src_dir` deterministically into an in-memory `.zip` byte string."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in _iter_bundle_files(src_dir):
            zf.write(file_path, arcname=arcname)
    return buf.getvalue()


def zip_directory_to_file(src_dir: Path, dest_zip: Path) -> Path:
    """Archive `src_dir` deterministically into `dest_zip` and return its path."""
    out = Path(dest_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in _iter_bundle_files(src_dir):
            zf.write(file_path, arcname=arcname)
    return out


def safe_extract_zip(
    src: bytes | Path,
    dest_dir: Path,
    *,
    max_files: int = MAX_EXTRACT_FILES,
    max_bytes: int = MAX_EXTRACT_BYTES,
) -> Path:
    """Extract a zip safely into `dest_dir`, blocking zip-slips, symlinks, and zip bombs."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    stream: io.BytesIO | Path
    if isinstance(src, (bytes, bytearray, memoryview)):
        stream = io.BytesIO(bytes(src))
    else:
        stream = Path(src)

    try:
        zf_ctx = zipfile.ZipFile(stream, mode="r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise BundleError(f"Invalid .zip bundle: {exc}") from exc

    file_count = 0
    total_bytes = 0
    _zip_corrupt_errors = (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
        EOFError,
        RuntimeError,
        NotImplementedError,
        struct.error,
    )
    with zf_ctx as zf:
        try:
            infos = zf.infolist()
        except _zip_corrupt_errors as exc:
            raise BundleError(f"Corrupted or unreadable .zip bundle: {exc}") from exc

        for info in infos:
            raw_name = info.filename
            if "\x00" in raw_name or "\\" in raw_name:
                raise BundleError(f"Unsafe entry path in zip: {raw_name!r}")
            if raw_name.startswith("/") or (len(raw_name) >= 2 and raw_name[1] == ":"):
                raise BundleError(f"Absolute entry path in zip is not allowed: {raw_name!r}")

            mode = (info.external_attr >> 16) & 0o170000
            if stat.S_ISLNK(mode):
                raise BundleError(f"Symlink entry in zip is not allowed: {raw_name!r}")

            parts = [p for p in raw_name.split("/") if p]
            if not parts:
                continue
            if any(p in (".", "..") for p in parts):
                raise BundleError(f"Path traversal entry in zip is not allowed: {raw_name!r}")
            if parts[0] == "__MACOSX":
                continue

            target = dest_root.joinpath(*parts)
            if not target.resolve().is_relative_to(dest_root):
                raise BundleError(f"Entry escapes extraction directory: {raw_name!r}")

            if info.is_dir() or raw_name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue

            file_count += 1
            if file_count > max_files:
                raise BundleError(f"Zip exceeds maximum file count ({max_files})")
            if info.file_size > max_bytes or total_bytes + info.file_size > max_bytes:
                raise BundleError(f"Zip exceeds maximum extracted size ({max_bytes} bytes)")

            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                src_ctx = zf.open(info, mode="r")
            except _zip_corrupt_errors as exc:
                raise BundleError(f"Corrupted or unreadable .zip bundle: {exc}") from exc

            with src_ctx as src_f, open(target, "wb") as out_f:
                while True:
                    try:
                        chunk = src_f.read(_CHUNK_BYTES)
                    except _zip_corrupt_errors as exc:
                        raise BundleError(f"Corrupted or unreadable .zip bundle: {exc}") from exc
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise BundleError(f"Zip exceeds maximum extracted size ({max_bytes} bytes)")
                    out_f.write(chunk)

    # Unwrap a single top-level wrapper folder (common from Finder / `zip -r`).
    if not (dest_root / "character.toml").is_file() and not (dest_root / "characters").is_dir():
        visible_dirs = [
            p
            for p in dest_root.iterdir()
            if p.is_dir() and not p.name.startswith(".") and p.name != "__MACOSX"
        ]
        visible_files = [
            p for p in dest_root.iterdir() if p.is_file() and not p.name.startswith(".")
        ]
        if len(visible_dirs) == 1 and not visible_files:
            return visible_dirs[0]
    return dest_root
