-- 201_index_cleanup.sql
-- Additive index cleanup on top of v2 schema (`200_v2_schema.sql`):
-- - Drop `idx_char_versions_char` (redundant with `UNIQUE(character_id, version_num)` autoindex)
-- - Replace `idx_registered_voices_name` (defeated by `LOWER(voice_name)` lookups) with
--   an expression index matching all repo/cleanup/admin_sql queries
-- - Add `idx_dream_jobs_lookup` for `get_last_dream_cursor()` and `list_dream_jobs()`
--   (avoids full-table scan + temp B-tree sort, and indexes `ON DELETE CASCADE`)

DROP INDEX IF EXISTS idx_char_versions_char;
DROP INDEX IF EXISTS idx_registered_voices_name;

CREATE INDEX IF NOT EXISTS idx_registered_voices_name_lower
    ON registered_voices(LOWER(voice_name));

CREATE INDEX IF NOT EXISTS idx_dream_jobs_lookup
    ON dream_jobs(character_id, profile_id, started_at DESC);
