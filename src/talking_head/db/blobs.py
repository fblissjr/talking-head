"""Content-addressed SHA-256 binary store (`data/blobs/<sha[:2]>/<sha>.<ext>`)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import wave
from pathlib import Path
from typing import Any

from PIL import Image

from talking_head.db.database import Database, utc_now_iso

_IMAGE_FORMAT_MIME = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}


def _probe_media_headers(
    *,
    data: bytes | None = None,
    src_path: Path | None = None,
    kind: str,
    mime_type: str,
    ext: str,
    width: int | None,
    height: int | None,
    duration_ms: int | None,
    sample_rate: int | None,
) -> tuple[str, int | None, int | None, int | None, int | None]:
    """Best-effort header-only inspection for image dimensions, WAV timing, and generic MIME."""
    eff_mime = (mime_type or "").strip() or "application/octet-stream"
    eff_w = width
    eff_h = height
    eff_dur = duration_ms
    eff_sr = sample_rate
    low_ext = ext.lstrip(".").lower()

    is_image = (
        kind in ("portrait", "pose")
        or eff_mime.startswith("image/")
        or low_ext in ("png", "jpg", "jpeg", "webp", "gif")
    )
    if is_image and (eff_w is None or eff_h is None or eff_mime == "application/octet-stream"):
        try:
            ctx = (
                Image.open(io.BytesIO(data))
                if data is not None
                else Image.open(src_path)  # type: ignore[arg-type]
            )
            with ctx as img:
                w, h = img.size
                if eff_w is None and w > 0:
                    eff_w = int(w)
                if eff_h is None and h > 0:
                    eff_h = int(h)
                if eff_mime == "application/octet-stream" and img.format:
                    mapped = _IMAGE_FORMAT_MIME.get(str(img.format).upper())
                    if mapped:
                        eff_mime = mapped
        except Exception:
            pass

    is_wav = (
        kind in ("audio_raw", "audio_isolated")
        or eff_mime in ("audio/wav", "audio/x-wav")
        or low_ext == "wav"
    )
    if is_wav and (eff_dur is None or eff_sr is None or eff_mime == "application/octet-stream"):
        try:
            wctx = (
                wave.open(io.BytesIO(data), "rb")
                if data is not None
                else wave.open(str(src_path), "rb")
            )
            with wctx as wf:
                sr = int(wf.getframerate())
                frames = int(wf.getnframes())
                if sr > 0:
                    if eff_sr is None:
                        eff_sr = sr
                    if eff_dur is None and frames >= 0:
                        eff_dur = int(round((frames * 1000.0) / float(sr)))
                if eff_mime == "application/octet-stream":
                    eff_mime = "audio/wav"
        except Exception:
            pass

    return eff_mime, eff_w, eff_h, eff_dur, eff_sr


class BlobStore:
    def __init__(self, data_dir: str | Path, db: Database) -> None:
        self.data_dir = Path(data_dir)
        self.blobs_dir = self.data_dir / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self._db = db

    def _record_blob(
        self,
        *,
        digest: str,
        kind: str,
        mime_type: str,
        clean_ext: str,
        byte_size: int,
        width: int | None,
        height: int | None,
        duration_ms: int | None,
        sample_rate: int | None,
        rel_path: str,
        meta: dict[str, Any] | None,
        allow_rel_path_repair: bool = False,
    ) -> None:
        now = utc_now_iso()
        meta_json = json.dumps(meta or {})
        with self._db.write_tx() as conn:
            rel_update = (
                "rel_path = excluded.rel_path, ext = excluded.ext,"
                if allow_rel_path_repair
                else ""
            )
            conn.execute(
                f"""
                INSERT INTO media_blobs(
                    sha256, kind, mime_type, ext, byte_size,
                    width, height, duration_ms, sample_rate,
                    rel_path, meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha256) DO UPDATE SET
                    {rel_update}
                    mime_type = CASE
                        WHEN (media_blobs.mime_type = '' OR media_blobs.mime_type = 'application/octet-stream')
                             AND excluded.mime_type NOT IN ('', 'application/octet-stream')
                        THEN excluded.mime_type
                        ELSE media_blobs.mime_type
                    END,
                    width       = COALESCE(media_blobs.width, excluded.width),
                    height      = COALESCE(media_blobs.height, excluded.height),
                    duration_ms = COALESCE(media_blobs.duration_ms, excluded.duration_ms),
                    sample_rate = COALESCE(media_blobs.sample_rate, excluded.sample_rate)
                """,
                (
                    digest,
                    kind,
                    mime_type,
                    clean_ext,
                    byte_size,
                    width,
                    height,
                    duration_ms,
                    sample_rate,
                    rel_path,
                    meta_json,
                    now,
                ),
            )

    def _existing_blob_on_disk(self, digest: str) -> tuple[bool, bool]:
        """Return `(row_exists, backing_file_exists)` for `digest`."""
        meta = self.get_metadata(digest)
        if meta is None:
            return False, False
        path = self.data_dir / str(meta["rel_path"])
        return True, path.is_file()

    def put_bytes(
        self,
        data: bytes,
        *,
        kind: str,
        mime_type: str,
        ext: str,
        width: int | None = None,
        height: int | None = None,
        duration_ms: int | None = None,
        sample_rate: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Persist immutable bytes by SHA-256 and upsert metadata row in `media_blobs`."""
        clean_ext = ext.lstrip(".").lower() or "bin"
        digest = hashlib.sha256(data).hexdigest()
        eff_mime, eff_w, eff_h, eff_dur, eff_sr = _probe_media_headers(
            data=data,
            kind=kind,
            mime_type=mime_type,
            ext=clean_ext,
            width=width,
            height=height,
            duration_ms=duration_ms,
            sample_rate=sample_rate,
        )
        row_exists, on_disk = self._existing_blob_on_disk(digest)
        rel_path = f"blobs/{digest[:2]}/{digest}.{clean_ext}"
        target = self.data_dir / rel_path

        if not on_disk:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                fd, tmp_name = tempfile.mkstemp(prefix=f".{digest[:8]}_", dir=str(target.parent))
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(data)
                    os.replace(tmp_name, target)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise

        self._record_blob(
            digest=digest,
            kind=kind,
            mime_type=eff_mime,
            clean_ext=clean_ext,
            byte_size=len(data),
            width=eff_w,
            height=eff_h,
            duration_ms=eff_dur,
            sample_rate=eff_sr,
            rel_path=rel_path,
            meta=meta,
            allow_rel_path_repair=row_exists and not on_disk,
        )
        return digest

    def put_file(
        self,
        src_path: str | Path,
        *,
        kind: str,
        mime_type: str,
        ext: str,
        width: int | None = None,
        height: int | None = None,
        duration_ms: int | None = None,
        sample_rate: int | None = None,
        meta: dict[str, Any] | None = None,
        chunk_bytes: int = 1024 * 1024,
    ) -> str:
        """Stream-hash and persist a file by SHA-256 without buffering the full file in RAM."""
        clean_ext = ext.lstrip(".").lower() or "bin"
        src = Path(src_path)
        hasher = hashlib.sha256()
        byte_size = 0
        with src.open("rb") as f:
            while True:
                buf = f.read(chunk_bytes)
                if not buf:
                    break
                hasher.update(buf)
                byte_size += len(buf)

        digest = hasher.hexdigest()
        eff_mime, eff_w, eff_h, eff_dur, eff_sr = _probe_media_headers(
            src_path=src,
            kind=kind,
            mime_type=mime_type,
            ext=clean_ext,
            width=width,
            height=height,
            duration_ms=duration_ms,
            sample_rate=sample_rate,
        )
        row_exists, on_disk = self._existing_blob_on_disk(digest)
        rel_path = f"blobs/{digest[:2]}/{digest}.{clean_ext}"
        target = self.data_dir / rel_path

        if not on_disk:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                fd, tmp_name = tempfile.mkstemp(prefix=f".{digest[:8]}_", dir=str(target.parent))
                try:
                    with os.fdopen(fd, "wb") as out_f, src.open("rb") as in_f:
                        while True:
                            buf = in_f.read(chunk_bytes)
                            if not buf:
                                break
                            out_f.write(buf)
                    os.replace(tmp_name, target)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise

        self._record_blob(
            digest=digest,
            kind=kind,
            mime_type=eff_mime,
            clean_ext=clean_ext,
            byte_size=byte_size,
            width=eff_w,
            height=eff_h,
            duration_ms=eff_dur,
            sample_rate=eff_sr,
            rel_path=rel_path,
            meta=meta,
            allow_rel_path_repair=row_exists and not on_disk,
        )
        return digest

    def get_metadata(self, sha256: str) -> dict[str, Any] | None:
        with self._db.read_conn() as conn:
            row = conn.execute("SELECT * FROM media_blobs WHERE sha256 = ?", (sha256,)).fetchone()
        return dict(row) if row is not None else None

    def get_path(self, sha256: str) -> Path | None:
        meta = self.get_metadata(sha256)
        if meta is None:
            return None
        path = self.data_dir / str(meta["rel_path"])
        return path if path.is_file() else None

    def read_bytes(self, sha256: str) -> bytes | None:
        path = self.get_path(sha256)
        return path.read_bytes() if path is not None else None
