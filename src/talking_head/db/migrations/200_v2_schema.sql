-- Migration 200: Clean-slate v2 STRICT SQLite schema for talking-head.
-- Organized around 5 ownership boundaries:
--   1. Authoritative Local Domain (profiles, media_blobs, characters, character_versions,
--      character_poses, character_memories + memories_fts)
--   2. Privacy-Gated Transcripts (sessions, turns + 5-trigger turns_fts)
--   3. Anonymous Telemetry (turn_metrics, decoupled from turns)
--   4. Disposable Local Workflows (dream_jobs, ingest_jobs, ingest_artifacts, guided_sessions,
--      memory_embeddings)
--   5. Remote Heylook Projection (registered_voices, portrait_mirrors)
--   + 5 Canonical SQL Views (v_active_characters, v_character_version_history, v_turn_perf,
--     v_storage_footprint, v_active_memories)

CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
) STRICT;

-- ── 1. Authoritative Local Domain ──────────────────────────────────────────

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

CREATE TABLE media_blobs (
    sha256      TEXT PRIMARY KEY,
    kind        TEXT NOT NULL CHECK(kind IN ('portrait','pose','video_mp4','audio_raw','audio_isolated')),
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

CREATE TABLE characters (
    id                           TEXT PRIMARY KEY,
    slug                         TEXT NOT NULL UNIQUE,
    display_name                 TEXT NOT NULL,
    active_version_id            TEXT REFERENCES character_versions(id) ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED,
    is_builtin                   INTEGER NOT NULL DEFAULT 0 CHECK(is_builtin IN (0,1)),
    input_kind                   TEXT NOT NULL DEFAULT 'manual' CHECK(input_kind IN ('manual','text','photo','video','audio','mixed','webcam_snap','mp4_clip','fork','toml_import','builtin')),
    raw_idea_text                TEXT NOT NULL DEFAULT '',
    guided_session_id            TEXT,
    heylook_preset_id            TEXT,
    heylook_preset_name          TEXT,
    heylook_preset_synced_sha256 TEXT,
    tags_json                    TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(tags_json)),
    memory_enabled               INTEGER NOT NULL DEFAULT 1 CHECK(memory_enabled IN (0,1)),
    row_version                  INTEGER NOT NULL DEFAULT 1,
    archived_at                  TEXT,
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL
) STRICT;

CREATE TABLE character_versions (
    id                      TEXT PRIMARY KEY,
    character_id            TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    version_num             INTEGER NOT NULL,
    parent_version_id       TEXT REFERENCES character_versions(id) ON DELETE SET NULL,
    origin                  TEXT NOT NULL DEFAULT 'user_edit' CHECK(origin IN ('builtin_seed','builtin_update','builtin_update_kept_other','builtin_update_kept_style','user_edit','voice_clone','voice_design','bundle_import','preset_sync','mirror_pass','voice_repair')),
    change_note             TEXT NOT NULL DEFAULT '',
    content_sha256          TEXT NOT NULL DEFAULT '',
    generator_model         TEXT,
    name                    TEXT NOT NULL,
    tagline                 TEXT NOT NULL DEFAULT '',
    badge                   TEXT NOT NULL DEFAULT 'LIVE',
    greeting                TEXT NOT NULL DEFAULT '',
    system_prompt           TEXT NOT NULL,
    appearance_summary      TEXT NOT NULL DEFAULT '',
    show_own_portrait       INTEGER NOT NULL DEFAULT 1 CHECK(show_own_portrait IN (0,1)),
    dumb_mode               INTEGER NOT NULL DEFAULT 0 CHECK(dumb_mode IN (0,1)),
    llm_temperature         REAL,
    primary_portrait_sha256 TEXT REFERENCES media_blobs(sha256),
    voice_source            TEXT NOT NULL DEFAULT 'builtin' CHECK(voice_source IN ('builtin','recorded_clone','voice_design','external')),
    voice_id                TEXT NOT NULL DEFAULT 'default',
    voice_ref_sha256        TEXT REFERENCES media_blobs(sha256),
    voice_ref_text          TEXT NOT NULL DEFAULT '',
    voice_design_prompt     TEXT NOT NULL DEFAULT '',
    tts_instruct            TEXT NOT NULL DEFAULT '',
    tts_prosody_json        TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(tts_prosody_json)),
    tts_sampling_json       TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(tts_sampling_json)),
    dynamic_mood_enabled    INTEGER CHECK(dynamic_mood_enabled IN (0,1)),
    speech_speed            REAL NOT NULL DEFAULT 1.0,
    speech_pitch_semitones  REAL NOT NULL DEFAULT 0.0,
    voice_fx_preset         TEXT NOT NULL DEFAULT 'none',
    starter_hooks_json      TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(starter_hooks_json)),
    extras_json             TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(extras_json)),
    created_at              TEXT NOT NULL,
    UNIQUE(character_id, version_num)
) STRICT;

CREATE TABLE character_poses (
    version_id  TEXT NOT NULL REFERENCES character_versions(id) ON DELETE CASCADE,
    pose_key    TEXT NOT NULL,
    blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256),
    crop_json   TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(crop_json)),
    sort_order  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (version_id, pose_key)
) STRICT;

-- ── 2. Privacy-Gated Transcripts ───────────────────────────────────────────

CREATE TABLE sessions (
    id                   TEXT PRIMARY KEY,
    profile_id           TEXT NOT NULL DEFAULT 'family' REFERENCES profiles(id),
    character_id         TEXT REFERENCES characters(id) ON DELETE SET NULL,
    character_version_id TEXT REFERENCES character_versions(id) ON DELETE SET NULL,
    ephemeral            INTEGER NOT NULL DEFAULT 1 CHECK(ephemeral IN (0,1)),
    audio_env_preset     TEXT NOT NULL DEFAULT 'speakers',
    vision_mode          TEXT NOT NULL DEFAULT 'off',
    transport_mode       TEXT NOT NULL DEFAULT 'ws_pts',
    active_llm_model     TEXT NOT NULL DEFAULT '',
    active_tts_model     TEXT NOT NULL DEFAULT '',
    active_stt_model     TEXT NOT NULL DEFAULT '',
    active_renderer      TEXT NOT NULL DEFAULT '',
    started_at           TEXT NOT NULL,
    ended_at             TEXT
) STRICT;

CREATE TABLE turns (
    id                   TEXT PRIMARY KEY,
    session_id           TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq_num              INTEGER NOT NULL,
    ephemeral            INTEGER NOT NULL DEFAULT 1 CHECK(ephemeral IN (0,1)),
    character_version_id TEXT REFERENCES character_versions(id) ON DELETE SET NULL,
    trigger_kind         TEXT NOT NULL CHECK(trigger_kind IN ('voice','text','ptt','proactive_vision','banter')),
    user_text            TEXT NOT NULL DEFAULT '',
    assistant_text       TEXT NOT NULL DEFAULT '',
    thinking_text        TEXT NOT NULL DEFAULT '',
    vocal_cues_json      TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(vocal_cues_json)),
    status               TEXT NOT NULL CHECK(status IN ('completed','aborted','error','passed')),
    abort_reason         TEXT,
    created_at           TEXT NOT NULL,
    UNIQUE(session_id, seq_num)
) STRICT;

-- ── 3. Anonymous Telemetry (decoupled from turns) ──────────────────────────

CREATE TABLE turn_metrics (
    id                         INTEGER PRIMARY KEY,
    turn_id                    TEXT UNIQUE REFERENCES turns(id) ON DELETE SET NULL,
    session_id                 TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    profile_id                 TEXT REFERENCES profiles(id) ON DELETE SET NULL,
    character_id               TEXT REFERENCES characters(id) ON DELETE SET NULL,
    character_version_id       TEXT REFERENCES character_versions(id) ON DELETE SET NULL,
    seq_num                    INTEGER NOT NULL DEFAULT 0,
    trigger_kind               TEXT NOT NULL DEFAULT 'voice' CHECK(trigger_kind IN ('voice','text','ptt','proactive_vision','banter')),
    status                     TEXT NOT NULL DEFAULT 'completed' CHECK(status IN ('completed','aborted','error','passed')),
    abort_reason               TEXT,
    session_ephemeral          INTEGER NOT NULL DEFAULT 1 CHECK(session_ephemeral IN (0,1)),
    active_llm_model           TEXT NOT NULL DEFAULT '',
    active_tts_model           TEXT NOT NULL DEFAULT '',
    active_stt_model           TEXT NOT NULL DEFAULT '',
    active_renderer            TEXT NOT NULL DEFAULT '',
    transport_mode             TEXT NOT NULL DEFAULT 'ws_pts',
    tts_voice_source           TEXT,
    tts_voice_cache            TEXT,
    tts_prosody_active         INTEGER NOT NULL DEFAULT 0 CHECK(tts_prosody_active IN (0,1)),
    tts_mood_tag               TEXT,
    stt_ms                     REAL,
    vad_endpoint_ms            REAL,
    llm_ttft_ms                REAL,
    llm_total_ms               REAL,
    tts_first_audio_ms         REAL,
    tts_chunks                 INTEGER NOT NULL DEFAULT 0,
    renderer_first_frame_ms    REAL,
    renderer_avg_frame_ms      REAL,
    renderer_fps               REAL,
    renderer_vram_mb           REAL,
    e2e_first_frame_ms         REAL,
    e2e_turn_ms                REAL,
    delivery_first_frame_ms    REAL,
    delivery_playback_end_ms   REAL,
    client_first_frame_ms      REAL,
    client_playback_end_ms     REAL,
    client_rtc_audio_jitter_ms REAL,
    client_rtc_video_jitter_ms REAL,
    vision_attached            INTEGER NOT NULL DEFAULT 0 CHECK(vision_attached IN (0,1)),
    llm_tok_per_sec            REAL,
    llm_prompt_tokens          INTEGER,
    llm_output_tokens          INTEGER,
    llm_cache_read_tokens      INTEGER,
    llm_cache_outcome          TEXT,
    llm_cache_cause            TEXT,
    heylook_stt_req_id         TEXT,
    heylook_llm_req_id         TEXT,
    heylook_tts_req_ids_json   TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(heylook_tts_req_ids_json)),
    extra_perf_json            TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(extra_perf_json)),
    created_at                 TEXT NOT NULL DEFAULT ''
) STRICT;

-- ── Authoritative Domain (Memories) ────────────────────────────────────────

CREATE TABLE character_memories (
    id                TEXT PRIMARY KEY,
    character_id      TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    profile_id        TEXT NOT NULL DEFAULT 'family' REFERENCES profiles(id) ON DELETE CASCADE,
    category          TEXT NOT NULL DEFAULT 'fact' CHECK(category IN ('fact','preference','event','inside_joke','relationship')),
    fact_text         TEXT NOT NULL,
    pinned            INTEGER NOT NULL DEFAULT 0 CHECK(pinned IN (0,1)),
    active            INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0,1)),
    source_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    source_turn_id    TEXT REFERENCES turns(id) ON DELETE SET NULL,
    superseded_by_id  TEXT REFERENCES character_memories(id) ON DELETE SET NULL,
    row_version       INTEGER NOT NULL DEFAULT 1,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
) STRICT;

-- ── 4. Disposable Local Workflows ──────────────────────────────────────────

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

CREATE TABLE ingest_jobs (
    id                 TEXT PRIMARY KEY,
    source_blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256),
    stage              TEXT NOT NULL CHECK(stage IN ('demux')),
    params_hash        TEXT NOT NULL,
    status             TEXT NOT NULL CHECK(status IN ('pending','running','succeeded','failed')),
    error_text         TEXT,
    duration_ms        REAL,
    created_at         TEXT NOT NULL,
    finished_at        TEXT,
    UNIQUE(source_blob_sha256, stage, params_hash)
) STRICT;

CREATE TABLE ingest_artifacts (
    job_id       TEXT NOT NULL REFERENCES ingest_jobs(id) ON DELETE CASCADE,
    artifact_key TEXT NOT NULL,
    blob_sha256  TEXT REFERENCES media_blobs(sha256),
    payload_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(payload_json)),
    PRIMARY KEY (job_id, artifact_key)
) STRICT;

CREATE TABLE guided_sessions (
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

-- ── 5. Remote Heylook Projection ───────────────────────────────────────────

CREATE TABLE registered_voices (
    tts_model          TEXT NOT NULL,
    voice_name         TEXT NOT NULL,
    source_blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256) ON DELETE CASCADE,
    ref_text           TEXT NOT NULL DEFAULT '',
    origin             TEXT NOT NULL DEFAULT 'upload' CHECK(origin IN ('upload','voice_design','auto_sync')),
    status             TEXT NOT NULL DEFAULT 'ready' CHECK(status IN ('ready','stale','failed')),
    created_at         TEXT NOT NULL,
    last_used_at       TEXT NOT NULL,
    PRIMARY KEY (tts_model, voice_name)
) STRICT;

CREATE TABLE portrait_mirrors (
    portrait_sha256    TEXT NOT NULL REFERENCES media_blobs(sha256) ON DELETE CASCADE,
    model_id           TEXT NOT NULL,
    appearance_summary TEXT NOT NULL,
    width              INTEGER,
    height             INTEGER,
    est_tokens         INTEGER,
    status             TEXT NOT NULL DEFAULT 'ready' CHECK(status IN ('ready','stale','failed')),
    created_at         TEXT NOT NULL,
    last_used_at       TEXT NOT NULL,
    PRIMARY KEY (portrait_sha256, model_id)
) STRICT;

-- ── Secondary Indexes ──────────────────────────────────────────────────────

CREATE INDEX idx_characters_updated         ON characters(updated_at DESC);
CREATE INDEX idx_characters_archived        ON characters(archived_at);
CREATE INDEX idx_char_versions_char         ON character_versions(character_id, version_num DESC);
CREATE INDEX idx_memories_lookup            ON character_memories(character_id, profile_id, active, pinned DESC, created_at ASC, id ASC);
CREATE INDEX idx_sessions_char              ON sessions(character_id, started_at DESC);
CREATE INDEX idx_sessions_ephemeral         ON sessions(ephemeral, started_at DESC);
CREATE INDEX idx_turns_session_created      ON turns(session_id, created_at DESC);
CREATE INDEX idx_turn_metrics_created       ON turn_metrics(created_at DESC);
CREATE INDEX idx_turn_metrics_profile_created ON turn_metrics(profile_id, created_at DESC);
CREATE INDEX idx_turn_metrics_session       ON turn_metrics(session_id);
CREATE INDEX idx_turn_metrics_char          ON turn_metrics(character_id, created_at DESC);
CREATE INDEX idx_guided_sessions_created    ON guided_sessions(created_at DESC);
CREATE INDEX idx_guided_sessions_target     ON guided_sessions(target_character_id);
CREATE INDEX idx_memory_embeddings_space    ON memory_embeddings(model_id, runtime, dimensions);
CREATE INDEX idx_registered_voices_blob     ON registered_voices(source_blob_sha256);
CREATE INDEX idx_registered_voices_name     ON registered_voices(voice_name);

-- ── External-Content FTS5 Virtual Tables & Sync Triggers ───────────────────

CREATE VIRTUAL TABLE turns_fts USING fts5(
    user_text,
    assistant_text,
    content='turns',
    content_rowid='rowid'
);

CREATE TRIGGER turns_fts_ai AFTER INSERT ON turns WHEN new.ephemeral = 0 BEGIN
    INSERT INTO turns_fts(rowid, user_text, assistant_text)
    VALUES (new.rowid, new.user_text, new.assistant_text);
END;

CREATE TRIGGER turns_fts_ad AFTER DELETE ON turns WHEN old.ephemeral = 0 BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, user_text, assistant_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text);
END;

CREATE TRIGGER turns_fts_au_saved AFTER UPDATE ON turns WHEN old.ephemeral = 0 AND new.ephemeral = 0 BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, user_text, assistant_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text);
    INSERT INTO turns_fts(rowid, user_text, assistant_text)
    VALUES (new.rowid, new.user_text, new.assistant_text);
END;

CREATE TRIGGER turns_fts_au_promote AFTER UPDATE ON turns WHEN old.ephemeral = 1 AND new.ephemeral = 0 BEGIN
    INSERT INTO turns_fts(rowid, user_text, assistant_text)
    VALUES (new.rowid, new.user_text, new.assistant_text);
END;

CREATE TRIGGER turns_fts_au_demote AFTER UPDATE ON turns WHEN old.ephemeral = 0 AND new.ephemeral = 1 BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, user_text, assistant_text)
    VALUES ('delete', old.rowid, old.user_text, old.assistant_text);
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

-- ── Canonical SQL Views ────────────────────────────────────────────────────

CREATE VIEW v_active_characters AS
SELECT c.id,
       c.slug,
       c.display_name,
       c.active_version_id,
       c.is_builtin,
       c.input_kind,
       c.tags_json,
       c.memory_enabled,
       c.row_version,
       c.heylook_preset_id,
       c.heylook_preset_name,
       c.heylook_preset_synced_sha256,
       v.version_num,
       v.origin,
       v.change_note,
       v.content_sha256,
       v.name,
       v.tagline,
       v.badge,
       v.greeting,
       v.system_prompt,
       v.appearance_summary,
       v.show_own_portrait,
       v.dumb_mode,
       v.llm_temperature,
       v.primary_portrait_sha256,
       v.voice_source,
       CASE v.voice_source
           WHEN 'builtin' THEN 'custom_voice'
           WHEN 'external' THEN 'external'
           ELSE 'cloned_voice'
       END AS voice_mode,
       v.voice_id,
       v.voice_ref_sha256,
       v.voice_ref_text,
       v.voice_design_prompt,
       v.tts_instruct,
       v.tts_prosody_json,
       v.tts_sampling_json,
       v.dynamic_mood_enabled,
       v.speech_speed,
       v.speech_pitch_semitones,
       v.voice_fx_preset,
       v.starter_hooks_json,
       c.created_at,
       c.updated_at
FROM characters c
LEFT JOIN character_versions v ON v.id = c.active_version_id
WHERE c.archived_at IS NULL;

CREATE VIEW v_character_version_history AS
SELECT v.id AS version_id,
       v.character_id,
       c.slug AS character_slug,
       c.display_name AS character_display_name,
       v.version_num,
       CASE WHEN v.id = c.active_version_id THEN 1 ELSE 0 END AS is_active,
       v.parent_version_id,
       v.origin,
       v.change_note,
       v.content_sha256,
       v.name,
       v.tagline,
       v.badge,
       v.voice_source,
       CASE v.voice_source
           WHEN 'builtin' THEN 'custom_voice'
           WHEN 'external' THEN 'external'
           ELSE 'cloned_voice'
       END AS voice_mode,
       v.voice_id,
       v.primary_portrait_sha256,
       v.voice_ref_sha256,
       (SELECT COUNT(*) FROM character_poses cp WHERE cp.version_id = v.id) AS pose_count,
       v.created_at
FROM character_versions v
JOIN characters c ON c.id = v.character_id;

CREATE VIEW v_turn_perf AS
SELECT m.id,
       m.turn_id,
       m.session_id,
       m.profile_id,
       p.display_name AS profile_name,
       m.character_id,
       c.slug AS character_slug,
       c.display_name AS character_name,
       m.character_version_id,
       m.seq_num,
       m.trigger_kind,
       m.status,
       m.abort_reason,
       m.session_ephemeral,
       m.active_llm_model,
       m.active_tts_model,
       m.active_stt_model,
       m.active_renderer,
       m.transport_mode,
       m.tts_voice_source,
       m.tts_voice_cache,
       m.tts_prosody_active,
       m.tts_mood_tag,
       m.stt_ms,
       m.vad_endpoint_ms,
       m.llm_ttft_ms,
       m.llm_total_ms,
       m.tts_first_audio_ms,
       m.tts_chunks,
       m.renderer_first_frame_ms,
       m.renderer_avg_frame_ms,
       m.renderer_fps,
       m.renderer_vram_mb,
       m.e2e_first_frame_ms,
       m.e2e_turn_ms,
       m.delivery_first_frame_ms,
       m.delivery_playback_end_ms,
       m.client_first_frame_ms,
       m.client_playback_end_ms,
       m.client_rtc_audio_jitter_ms,
       m.client_rtc_video_jitter_ms,
       m.vision_attached,
       m.llm_tok_per_sec,
       m.llm_prompt_tokens,
       m.llm_output_tokens,
       m.llm_cache_read_tokens,
       m.llm_cache_outcome,
       m.llm_cache_cause,
       m.created_at
FROM turn_metrics m
LEFT JOIN characters c ON c.id = m.character_id
LEFT JOIN profiles p ON p.id = m.profile_id;

CREATE VIEW v_storage_footprint AS
SELECT kind,
       COUNT(*) AS file_count,
       COALESCE(SUM(byte_size), 0) AS total_bytes,
       ROUND(AVG(byte_size), 1) AS avg_bytes,
       SUM(CASE WHEN width IS NULL AND kind IN ('portrait','pose') THEN 1 ELSE 0 END) AS missing_dims_count,
       SUM(CASE WHEN (duration_ms IS NULL OR sample_rate IS NULL) AND kind IN ('audio_raw','audio_isolated') THEN 1 ELSE 0 END) AS missing_audio_meta_count,
       MIN(created_at) AS oldest_at,
       MAX(created_at) AS newest_at
FROM media_blobs
GROUP BY kind;

CREATE VIEW v_active_memories AS
SELECT m.id,
       m.character_id,
       c.slug AS character_slug,
       c.display_name AS character_name,
       m.profile_id,
       p.display_name AS profile_name,
       m.category,
       m.fact_text,
       m.pinned,
       m.row_version,
       m.source_session_id,
       m.source_turn_id,
       EXISTS(
           SELECT 1 FROM memory_embeddings me WHERE me.memory_id = m.id
       ) AS has_embedding,
       m.created_at,
       m.updated_at
FROM character_memories m
JOIN characters c ON c.id = m.character_id
JOIN profiles p ON p.id = m.profile_id
WHERE m.active = 1;
