-- Migration 007: EmbeddingGemma 2 vector index for semantic memory deduplication and consolidation.
-- Vectors are keyed by (memory_id, model_id, runtime, dimensions) so runtimes never mix.
CREATE TABLE memory_embeddings (
    memory_id   TEXT NOT NULL REFERENCES character_memories(id) ON DELETE CASCADE,
    model_id    TEXT NOT NULL,
    runtime     TEXT NOT NULL,
    dimensions  INTEGER NOT NULL,
    fact_sha256 TEXT NOT NULL,
    vector_blob BLOB NOT NULL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (memory_id, model_id, runtime, dimensions)
) STRICT;

CREATE INDEX idx_memory_embeddings_space
    ON memory_embeddings(model_id, runtime, dimensions);
