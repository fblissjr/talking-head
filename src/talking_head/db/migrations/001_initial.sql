-- Migration 001: Core STRICT SQLite schema for talking-head
-- 14 STRICT tables + secondary indexes + external-content FTS5 search indexes.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
) STRICT;

-- 1. Caller profiles (supports zero-login family switcher and future trusted-proxy SSO)
CREATE TABLE profiles (
    id           TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    role         TEXT NOT NULL DEFAULT 'member' CHECK(role IN ('admin','member','kid')),
    external_sub TEXT UNIQUE,
    email        TEXT,
    prefs_json   TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(prefs_json)),
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
) STRICT;

-- 2. Content-addressed immutable binary media store
CREATE TABLE media_blobs (
    sha256      TEXT PRIMARY KEY,
    kind        TEXT NOT NULL CHECK(kind IN ('portrait','pose','video_mp4','audio_raw','audio_isolated','webcam_snap','clip')),
    mime_type   TEXT NOT NULL,
    ext         TEXT NOT NULL,
    byte_size   INTEGER NOT NULL,
    width       INTEGER,
    height      INTEGER,
    duration_ms INTEGER,
    sample_rate INTEGER,
    rel_path    TEXT NOT NULL,
    meta_json   TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(meta_json)),
    created_at  TEXT NOT NULL
) STRICT;

-- 3. Stable character identity pointing to active version (deferred FK for atomic create)
CREATE TABLE characters (
    id                TEXT PRIMARY KEY,
    slug              TEXT NOT NULL UNIQUE,
    display_name      TEXT NOT NULL,
    active_version_id TEXT REFERENCES character_versions(id) ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED,
    is_builtin        INTEGER NOT NULL DEFAULT 0 CHECK(is_builtin IN (0,1)),
    tags_json         TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(tags_json)),
    memory_enabled    INTEGER NOT NULL DEFAULT 1 CHECK(memory_enabled IN (0,1)),
    row_version       INTEGER NOT NULL DEFAULT 1,
    archived_at       TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
) STRICT;

-- 4. Immutable raw character inputs (for regeneration & lineage)
CREATE TABLE character_inputs (
    id                   TEXT PRIMARY KEY,
    character_id         TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    input_kind           TEXT NOT NULL CHECK(input_kind IN ('manual','photo','webcam_snap','mp4_clip','fork','toml_import','builtin')),
    source_blob_sha256   TEXT REFERENCES media_blobs(sha256),
    voice_blob_sha256    TEXT REFERENCES media_blobs(sha256),
    raw_idea_text        TEXT NOT NULL DEFAULT '',
    extracted_transcript TEXT NOT NULL DEFAULT '',
    voice_transcript     TEXT NOT NULL DEFAULT '',
    extras_json          TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(extras_json)),
    created_at           TEXT NOT NULL
) STRICT;

-- 5. Immutable character version snapshots (engine-agnostic primitives + typed JSON extensions)
CREATE TABLE character_versions (
    id                      TEXT PRIMARY KEY,
    character_id            TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    version_num             INTEGER NOT NULL,
    parent_version_id       TEXT REFERENCES character_versions(id),
    source_input_id         TEXT REFERENCES character_inputs(id),
    change_note             TEXT NOT NULL DEFAULT '',
    generator_model         TEXT,
    generator_prompt_sha256 TEXT,
    name                    TEXT NOT NULL,
    tagline                 TEXT NOT NULL DEFAULT '',
    badge                   TEXT NOT NULL DEFAULT 'LIVE',
    greeting                TEXT NOT NULL DEFAULT '',
    system_prompt           TEXT NOT NULL,
    primary_portrait_sha256 TEXT REFERENCES media_blobs(sha256),
    voice_mode              TEXT NOT NULL DEFAULT 'custom_voice' CHECK(voice_mode IN ('custom_voice','cloned_voice','external')),
    voice_id                TEXT NOT NULL DEFAULT 'default',
    voice_ref_sha256        TEXT REFERENCES media_blobs(sha256),
    voice_ref_text          TEXT NOT NULL DEFAULT '',
    speech_speed            REAL NOT NULL DEFAULT 1.0,
    speech_pitch_semitones  REAL NOT NULL DEFAULT 0.0,
    voice_fx_preset         TEXT NOT NULL DEFAULT 'none',
    engine_overrides_json   TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(engine_overrides_json)),
    vision_policy_json      TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(vision_policy_json)),
    starter_hooks_json      TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(starter_hooks_json)),
    extras_json             TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(extras_json)),
    created_at              TEXT NOT NULL,
    UNIQUE(character_id, version_num)
) STRICT;

-- 6. Multi-pose / expression portrait pack per character version
CREATE TABLE character_poses (
    version_id  TEXT NOT NULL REFERENCES character_versions(id) ON DELETE CASCADE,
    pose_key    TEXT NOT NULL,
    blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256),
    crop_json   TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(crop_json)),
    sort_order  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (version_id, pose_key)
) STRICT;

-- 7. Sessions
CREATE TABLE sessions (
    id                   TEXT PRIMARY KEY,
    profile_id           TEXT NOT NULL DEFAULT 'family' REFERENCES profiles(id),
    character_id         TEXT REFERENCES characters(id) ON DELETE SET NULL,
    character_version_id TEXT REFERENCES character_versions(id) ON DELETE SET NULL,
    conversation_engine  TEXT NOT NULL DEFAULT 'cascade',
    audio_env_preset     TEXT NOT NULL DEFAULT 'speakers',
    vision_mode          TEXT NOT NULL DEFAULT 'off',
    transport_mode       TEXT NOT NULL DEFAULT 'ws_pts',
    active_llm_model     TEXT NOT NULL DEFAULT '',
    active_tts_model     TEXT NOT NULL DEFAULT '',
    active_renderer      TEXT NOT NULL DEFAULT '',
    started_at           TEXT NOT NULL,
    ended_at             TEXT,
    meta_json            TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(meta_json))
) STRICT;

-- 8. Conversational turns (correlated via id == <turn_id> in X-Request-ID: th-<turn_id>-*)
CREATE TABLE turns (
    id                   TEXT PRIMARY KEY,
    session_id           TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq_num              INTEGER NOT NULL,
    character_version_id TEXT REFERENCES character_versions(id) ON DELETE SET NULL,
    trigger_kind         TEXT NOT NULL CHECK(trigger_kind IN ('voice','text','ptt','proactive_vision','banter')),
    user_text            TEXT NOT NULL DEFAULT '',
    assistant_text       TEXT NOT NULL DEFAULT '',
    thinking_text        TEXT NOT NULL DEFAULT '',
    vision_blob_sha256   TEXT REFERENCES media_blobs(sha256),
    vocal_cues_json      TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(vocal_cues_json)),
    status               TEXT NOT NULL CHECK(status IN ('completed','aborted','soft_duck_resumed','error','passed')),
    abort_reason         TEXT,
    created_at           TEXT NOT NULL,
    UNIQUE(session_id, seq_num)
) STRICT;

-- 9. Wide analytical per-turn metrics
CREATE TABLE turn_metrics (
    turn_id                  TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
    stt_ms                   REAL,
    llm_ttft_ms              REAL,
    llm_total_ms             REAL,
    tts_first_audio_ms       REAL,
    tts_chunks               INTEGER NOT NULL DEFAULT 0,
    dsp_avg_ms               REAL,
    renderer_first_frame_ms  REAL,
    renderer_avg_frame_ms    REAL,
    renderer_fps             REAL,
    renderer_vram_mb         REAL,
    e2e_first_frame_ms       REAL,
    e2e_turn_ms              REAL,
    vision_attached          INTEGER NOT NULL DEFAULT 0 CHECK(vision_attached IN (0,1)),
    llm_tok_per_sec          REAL,
    llm_prompt_tokens        INTEGER,
    llm_output_tokens        INTEGER,
    llm_cache_read_tokens    INTEGER,
    llm_cache_outcome        TEXT,
    llm_cache_cause          TEXT,
    heylook_stt_req_id       TEXT,
    heylook_llm_req_id       TEXT,
    heylook_tts_req_ids_json TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(heylook_tts_req_ids_json)),
    extra_perf_json          TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(extra_perf_json))
) STRICT;

-- 10. Profile-scoped character memory book (Dreaming-ready w/ provenance & supersession)
CREATE TABLE character_memories (
    id                TEXT PRIMARY KEY,
    character_id      TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    profile_id        TEXT NOT NULL DEFAULT 'family' REFERENCES profiles(id) ON DELETE CASCADE,
    category          TEXT NOT NULL DEFAULT 'fact' CHECK(category IN ('fact','preference','event','inside_joke','relationship')),
    fact_text         TEXT NOT NULL,
    confidence        REAL NOT NULL DEFAULT 1.0,
    pinned            INTEGER NOT NULL DEFAULT 0 CHECK(pinned IN (0,1)),
    active            INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0,1)),
    source_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    source_turn_id    TEXT REFERENCES turns(id) ON DELETE SET NULL,
    superseded_by_id  TEXT REFERENCES character_memories(id) ON DELETE SET NULL,
    row_version       INTEGER NOT NULL DEFAULT 1,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
) STRICT;

-- 11. Watermarked memory consolidation / Dreaming job tracker
CREATE TABLE dream_jobs (
    id             TEXT PRIMARY KEY,
    job_type       TEXT NOT NULL,
    character_id   TEXT REFERENCES characters(id) ON DELETE CASCADE,
    profile_id     TEXT REFERENCES profiles(id) ON DELETE SET NULL,
    cursor_turn_id TEXT REFERENCES turns(id) ON DELETE SET NULL,
    status         TEXT NOT NULL CHECK(status IN ('pending','running','succeeded','failed')),
    model_id       TEXT,
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    error_text     TEXT
) STRICT;

-- 12. Hash-keyed media ingest stage cache
CREATE TABLE ingest_jobs (
    id                 TEXT PRIMARY KEY,
    source_blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256),
    stage              TEXT NOT NULL CHECK(stage IN ('demux','voice_isolate','vad_clip_pick','stt','frame_score','vlm_draft')),
    params_hash        TEXT NOT NULL,
    status             TEXT NOT NULL CHECK(status IN ('pending','running','succeeded','failed')),
    error_text         TEXT,
    duration_ms        REAL,
    created_at         TEXT NOT NULL,
    finished_at        TEXT,
    UNIQUE(source_blob_sha256, stage, params_hash)
) STRICT;

-- 13. Artifacts produced by ingest stages
CREATE TABLE ingest_artifacts (
    job_id       TEXT NOT NULL REFERENCES ingest_jobs(id) ON DELETE CASCADE,
    artifact_key TEXT NOT NULL,
    blob_sha256  TEXT REFERENCES media_blobs(sha256),
    payload_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(payload_json)),
    PRIMARY KEY (job_id, artifact_key)
) STRICT;

-- 14. Derived backend cache registry (heylook named voices, FlashHead latents, MuseTalk kits)
CREATE TABLE derived_caches (
    cache_key          TEXT PRIMARY KEY,
    source_blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256),
    backend_id         TEXT NOT NULL,
    backend_version    TEXT NOT NULL,
    external_ref       TEXT NOT NULL,
    status             TEXT NOT NULL DEFAULT 'ready' CHECK(status IN ('ready','stale','failed')),
    meta_json          TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(meta_json)),
    created_at         TEXT NOT NULL,
    last_used_at       TEXT NOT NULL
) STRICT;

-- Secondary indexes
CREATE INDEX idx_characters_updated    ON characters(updated_at DESC);
CREATE INDEX idx_characters_archived   ON characters(archived_at);
CREATE INDEX idx_char_versions_char    ON character_versions(character_id, version_num DESC);
CREATE INDEX idx_memories_lookup       ON character_memories(character_id, profile_id, active, pinned DESC, updated_at DESC);
CREATE INDEX idx_sessions_char         ON sessions(character_id, started_at DESC);
CREATE INDEX idx_turns_session_created ON turns(session_id, created_at DESC);
CREATE INDEX idx_derived_caches_blob   ON derived_caches(source_blob_sha256, backend_id);

-- External-content FTS5 virtual tables + triggers
CREATE VIRTUAL TABLE turns_fts USING fts5(
    user_text,
    assistant_text,
    content='turns',
    content_rowid='rowid'
);

CREATE TRIGGER turns_fts_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, user_text, assistant_text)
    VALUES (new.rowid, new.user_text, new.assistant_text);
END;
CREATE TRIGGER turns_fts_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, user_text, assistant_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text);
END;
CREATE TRIGGER turns_fts_au AFTER UPDATE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, user_text, assistant_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text);
    INSERT INTO turns_fts(rowid, user_text, assistant_text)
    VALUES (new.rowid, new.user_text, new.assistant_text);
END;

CREATE VIRTUAL TABLE memories_fts USING fts5(
    fact_text,
    content='character_memories',
    content_rowid='rowid'
);

CREATE TRIGGER memories_fts_ai AFTER INSERT ON character_memories BEGIN
    INSERT INTO memories_fts(rowid, fact_text)
    VALUES (new.rowid, new.fact_text);
END;
CREATE TRIGGER memories_fts_ad AFTER DELETE ON character_memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, fact_text)
    VALUES ('delete', old.rowid, old.fact_text);
END;
CREATE TRIGGER memories_fts_au AFTER UPDATE ON character_memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, fact_text)
    VALUES ('delete', old.rowid, old.fact_text);
    INSERT INTO memories_fts(rowid, fact_text)
    VALUES (new.rowid, new.fact_text);
END;
