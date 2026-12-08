-- Migration 004: Track seeded hashes for 1-way Talking Head system presets on heylook.
CREATE TABLE IF NOT EXISTS app_preset_seeds (
    preset_key    TEXT PRIMARY KEY,
    preset_name   TEXT NOT NULL,
    preset_id     TEXT,
    seeded_sha256 TEXT NOT NULL,
    updated_at    TEXT NOT NULL
) STRICT;
