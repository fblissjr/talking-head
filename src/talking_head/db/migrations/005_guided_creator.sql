-- Migration 005: Persisted guided character creation sessions (prompt, media, Q&A, synthesis).
CREATE TABLE IF NOT EXISTS guided_sessions (
    id                  TEXT PRIMARY KEY,
    profile_id          TEXT NOT NULL DEFAULT 'family' REFERENCES profiles(id),
    target_character_id TEXT REFERENCES characters(id) ON DELETE SET NULL,
    seed_idea           TEXT NOT NULL DEFAULT '',
    name_hint           TEXT NOT NULL DEFAULT '',
    portrait_sha256     TEXT REFERENCES media_blobs(sha256),
    full_frame_sha256   TEXT REFERENCES media_blobs(sha256),
    portrait_crop_json  TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(portrait_crop_json)),
    voice_ref_sha256    TEXT REFERENCES media_blobs(sha256),
    voice_transcript    TEXT NOT NULL DEFAULT '',
    use_voice_clip      INTEGER NOT NULL DEFAULT 0 CHECK(use_voice_clip IN (0,1)),
    max_questions       INTEGER NOT NULL DEFAULT 4,
    qa_json             TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(qa_json)),
    draft_json          TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(draft_json)),
    status              TEXT NOT NULL DEFAULT 'in_progress' CHECK(status IN ('in_progress','synthesized','completed','abandoned')),
    model_id            TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_guided_sessions_created ON guided_sessions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_guided_sessions_target  ON guided_sessions(target_character_id);
