"""SQLite3 persistence layer (WAL, STRICT, FTS5, SHA-256 blob store, character versioning)."""

from talking_head.db.blobs import BlobStore
from talking_head.db.database import Database, IncompatibleSchemaError
from talking_head.db.repository import ConflictError, NotFoundError, Repository

__all__ = [
    "BlobStore",
    "ConflictError",
    "Database",
    "IncompatibleSchemaError",
    "NotFoundError",
    "Repository",
]
