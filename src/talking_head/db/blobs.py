"""Content-addressed SHA-256 binary store (`data/blobs/<sha[:2]>/<sha>.<ext>`)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from talking_head.db.database import Database, utc_now_iso


class BlobStore:
    def __init__(self, data_dir: str | Path, db: Database) -> None:
        self.data_dir = Path(data_dir)
        self.blobs_dir = self.data_dir / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self._db = db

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
        rel_path = f"blobs/{digest[:2]}/{digest}.{clean_ext}"
        target = self.data_dir / rel_path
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

        now = utc_now_iso()
        meta_json = json.dumps(meta or {})
        with self._db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO media_blobs(
                    sha256, kind, mime_type, ext, byte_size,
                    width, height, duration_ms, sample_rate,
                    rel_path, meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sha256) DO NOTHING
                """,
                (
                    digest,
                    kind,
                    mime_type,
                    clean_ext,
                    len(data),
                    width,
                    height,
                    duration_ms,
                    sample_rate,
                    rel_path,
                    meta_json,
                    now,
                ),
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
