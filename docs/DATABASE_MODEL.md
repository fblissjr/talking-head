# Talking Head SQLite Database Model & Architecture Audit

> **Living schema & architectural reference** for `data/talking_head.db` (`migrations/001`–`007`).  
> Sections inside `<!-- BEGIN AUTO-GENERATED: ... -->` markers are deterministically rebuilt from `src/talking_head/db/migrations/*.sql` via [`scripts/build_db_model_doc.py`](../scripts/build_db_model_doc.py).

<!-- BEGIN AUTO-GENERATED: SCHEMA_OVERVIEW -->
- **Schema version**: `v7` (7 migrations: `001_initial.sql`, `002_heylook_preset_id.sql`, `003_heylook_preset_sync_state.sql`, `004_app_preset_seeds.sql`, `005_guided_creator.sql`, `006_delivery_metrics.sql`, `007_memory_embeddings.sql`)
- **Objects**: **18** `STRICT` tables, **2** FTS5 virtual tables, **10** explicit secondary indexes, **6** triggers, **36** foreign key edges.
- **Rebuild / verify command**: `.venv/bin/python scripts/build_db_model_doc.py --check`
<!-- END AUTO-GENERATED: SCHEMA_OVERVIEW -->

### Rebuild, Diff & Inspection Commands

```bash
# Refresh auto-generated ERD, DDL, FK table, and migration diffs
.venv/bin/python scripts/build_db_model_doc.py --write

# Verify docs/DATABASE_MODEL.md has zero schema drift (CI / pre-commit check)
.venv/bin/python scripts/build_db_model_doc.py --check

# Compare any two schema migration versions (0..7)
.venv/bin/python scripts/build_db_model_doc.py --diff-versions 1 7

# Compare the last N versions of a character (read-only, flags no-op saves)
.venv/bin/python scripts/build_db_model_doc.py --diff-character dirk --limit 5

# Inspect live DB counts, dbstat footprint, FTS5 residue, JSON keys, and blobs/ sync
.venv/bin/python scripts/build_db_model_doc.py --inspect-db
```

---

## 1. Connection, PRAGMA & Concurrency Architecture

Implemented in [`src/talking_head/db/database.py`](../src/talking_head/db/database.py):

- **SQLite Engine & Compiled Features**: Python stdlib `sqlite3` (SQLite `3.53.1` in `.venv`), `STRICT` tables on all 18 core tables, `FTS5` external-content indexes (`turns_fts`, `memories_fts`), native `ENABLE_PERCENTILE` (`median(x)`, `percentile(x, 90)`), `ENABLE_DBSTAT_VTAB` (`dbstat` segment sizing), and JSON arrow operators (`->`, `->>`, `json_valid()`).
- **Dual-Connection WAL Pool (`Database`)**:
  - `_writer` (`_write_lock`): `isolation_level=None`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA journal_size_limit = 67108864` (64 MiB), `PRAGMA secure_delete = ON` (zeroes freed B-tree pages). Every write runs through `write_tx()` using explicit `BEGIN IMMEDIATE;` -> `COMMIT;` / `ROLLBACK;`, avoiding read-to-write lock upgrade deadlocks.
  - `_reader` (`_read_lock`): `isolation_level=None`, `PRAGMA query_only = ON`.
  - **Shared PRAGMAs (`_apply_common_pragmas`)**: `foreign_keys = ON`, `busy_timeout = 10000` (10 s), `temp_store = MEMORY`, `cache_size = -64000` (~64 MiB), `mmap_size = 268435456` (256 MiB).
- **Shutdown (`Database.close()`)**: Closes `_reader`, then runs `PRAGMA optimize;` and `PRAGMA wal_checkpoint(TRUNCATE);` on `_writer` to fold WAL frames and truncate `-wal` to 0 bytes.
- **Operational Concurrency Notes**:
  - `read_conn()` runs in autocommit (no explicit `BEGIN`), so multi-statement reads such as `Repository.get_character()` can observe a concurrent writer commit between statements.
  - Most `Repository` calls in async routes and `CallSession` run on the event loop; long background writes (`cleanup_stored_media()`, bulk bundle import) hold `_write_lock` while executing.
  - Note on WAL `mode=ro`: Opening a cleanly closed WAL database (`write_ver=2, read_ver=2` without a `-shm` file) with `file:...?mode=ro` fails with `OperationalError` because SQLite cannot create `-shm` on a read-only handle. Read-only inspection tools (`scripts/build_db_model_doc.py`) instead open normally with `PRAGMA query_only = ON` + a C-layer `set_authorizer` whitelist.

---

## 2. Entity-Relationship Diagram (Auto-Generated)

Relationship codes: `[C]` = `ON DELETE CASCADE`, `[SN]` = `ON DELETE SET NULL`, `[R]` = `ON DELETE NO ACTION` (restrict), `DEF` = `DEFERRABLE INITIALLY DEFERRED`.

<!-- BEGIN AUTO-GENERATED: ERD -->
```mermaid
erDiagram
    schema_migrations {
        INTEGER version PK
        TEXT applied_at
    }
    profiles {
        TEXT id PK
        TEXT display_name
        TEXT role
        TEXT external_sub UK
        TEXT email
        TEXT prefs_json
        TEXT created_at
        TEXT updated_at
    }
    media_blobs {
        TEXT sha256 PK
        TEXT kind
        TEXT mime_type
        TEXT ext
        INTEGER byte_size
        INTEGER width
        INTEGER height
        INTEGER duration_ms
        INTEGER sample_rate
        TEXT rel_path
        TEXT meta_json
        TEXT created_at
    }
    characters {
        TEXT id PK
        TEXT slug UK
        TEXT display_name
        TEXT active_version_id FK
        INTEGER is_builtin
        TEXT tags_json
        INTEGER memory_enabled
        INTEGER row_version
        TEXT archived_at
        TEXT created_at
        TEXT updated_at
        TEXT heylook_preset_id
        TEXT heylook_preset_name
        TEXT heylook_preset_synced_sha256
    }
    character_inputs {
        TEXT id PK
        TEXT character_id FK
        TEXT input_kind
        TEXT source_blob_sha256 FK
        TEXT voice_blob_sha256 FK
        TEXT raw_idea_text
        TEXT extracted_transcript
        TEXT voice_transcript
        TEXT extras_json
        TEXT created_at
    }
    character_versions {
        TEXT id PK
        TEXT character_id FK
        INTEGER version_num
        TEXT parent_version_id FK
        TEXT source_input_id FK
        TEXT change_note
        TEXT generator_model
        TEXT generator_prompt_sha256
        TEXT name
        TEXT tagline
        TEXT badge
        TEXT greeting
        TEXT system_prompt
        TEXT primary_portrait_sha256 FK
        TEXT voice_mode
        TEXT voice_id
        TEXT voice_ref_sha256 FK
        TEXT voice_ref_text
        REAL speech_speed
        REAL speech_pitch_semitones
        TEXT voice_fx_preset
        TEXT engine_overrides_json
        TEXT vision_policy_json
        TEXT starter_hooks_json
        TEXT extras_json
        TEXT created_at
    }
    character_poses {
        TEXT version_id PK,FK
        TEXT pose_key PK
        TEXT blob_sha256 FK
        TEXT crop_json
        INTEGER sort_order
    }
    sessions {
        TEXT id PK
        TEXT profile_id FK
        TEXT character_id FK
        TEXT character_version_id FK
        TEXT conversation_engine
        TEXT audio_env_preset
        TEXT vision_mode
        TEXT transport_mode
        TEXT active_llm_model
        TEXT active_tts_model
        TEXT active_renderer
        TEXT started_at
        TEXT ended_at
        TEXT meta_json
    }
    turns {
        TEXT id PK
        TEXT session_id FK
        INTEGER seq_num
        TEXT character_version_id FK
        TEXT trigger_kind
        TEXT user_text
        TEXT assistant_text
        TEXT thinking_text
        TEXT vision_blob_sha256 FK
        TEXT vocal_cues_json
        TEXT status
        TEXT abort_reason
        TEXT created_at
    }
    turn_metrics {
        TEXT turn_id PK,FK
        REAL stt_ms
        REAL llm_ttft_ms
        REAL llm_total_ms
        REAL tts_first_audio_ms
        INTEGER tts_chunks
        REAL dsp_avg_ms
        REAL renderer_first_frame_ms
        REAL renderer_avg_frame_ms
        REAL renderer_fps
        REAL renderer_vram_mb
        REAL e2e_first_frame_ms
        REAL e2e_turn_ms
        INTEGER vision_attached
        REAL llm_tok_per_sec
        INTEGER llm_prompt_tokens
        INTEGER llm_output_tokens
        INTEGER llm_cache_read_tokens
        TEXT llm_cache_outcome
        TEXT llm_cache_cause
        TEXT heylook_stt_req_id
        TEXT heylook_llm_req_id
        TEXT heylook_tts_req_ids_json
        TEXT extra_perf_json
        REAL vad_endpoint_ms
        REAL delivery_first_frame_ms
        REAL delivery_playback_end_ms
        REAL client_first_frame_ms
        REAL client_playback_end_ms
        REAL client_rtc_audio_jitter_ms
        REAL client_rtc_video_jitter_ms
    }
    character_memories {
        TEXT id PK
        TEXT character_id FK
        TEXT profile_id FK
        TEXT category
        TEXT fact_text
        REAL confidence
        INTEGER pinned
        INTEGER active
        TEXT source_session_id FK
        TEXT source_turn_id FK
        TEXT superseded_by_id FK
        INTEGER row_version
        TEXT created_at
        TEXT updated_at
    }
    dream_jobs {
        TEXT id PK
        TEXT job_type
        TEXT character_id FK
        TEXT profile_id FK
        TEXT cursor_turn_id FK
        TEXT status
        TEXT model_id
        TEXT started_at
        TEXT finished_at
        TEXT error_text
    }
    ingest_jobs {
        TEXT id PK
        TEXT source_blob_sha256 FK
        TEXT stage
        TEXT params_hash
        TEXT status
        TEXT error_text
        REAL duration_ms
        TEXT created_at
        TEXT finished_at
    }
    ingest_artifacts {
        TEXT job_id PK,FK
        TEXT artifact_key PK
        TEXT blob_sha256 FK
        TEXT payload_json
    }
    derived_caches {
        TEXT cache_key PK
        TEXT source_blob_sha256 FK
        TEXT backend_id
        TEXT backend_version
        TEXT external_ref
        TEXT status
        TEXT meta_json
        TEXT created_at
        TEXT last_used_at
    }
    app_preset_seeds {
        TEXT preset_key PK
        TEXT preset_name
        TEXT preset_id
        TEXT seeded_sha256
        TEXT updated_at
    }
    guided_sessions {
        TEXT id PK
        TEXT profile_id FK
        TEXT target_character_id FK
        TEXT seed_idea
        TEXT name_hint
        TEXT portrait_sha256 FK
        TEXT full_frame_sha256 FK
        TEXT portrait_crop_json
        TEXT voice_ref_sha256 FK
        TEXT voice_transcript
        INTEGER use_voice_clip
        INTEGER max_questions
        TEXT qa_json
        TEXT draft_json
        TEXT status
        TEXT model_id
        TEXT created_at
        TEXT updated_at
    }
    memory_embeddings {
        TEXT memory_id PK,FK
        TEXT model_id PK
        TEXT runtime PK
        INTEGER dimensions PK
        TEXT fact_sha256
        BLOB vector_blob
        TEXT created_at
    }

    character_versions o|--o{ characters : "active_version_id [SN, DEF]"
    media_blobs o|--o{ character_inputs : "voice_blob_sha256 [R]"
    media_blobs o|--o{ character_inputs : "source_blob_sha256 [R]"
    characters ||--o{ character_inputs : "character_id [C]"
    media_blobs o|--o{ character_versions : "voice_ref_sha256 [R]"
    media_blobs o|--o{ character_versions : "primary_portrait_sha256 [R]"
    character_inputs o|--o{ character_versions : "source_input_id [R]"
    character_versions o|--o{ character_versions : "parent_version_id [R]"
    characters ||--o{ character_versions : "character_id [C]"
    media_blobs ||--o{ character_poses : "blob_sha256 [R]"
    character_versions ||--o{ character_poses : "version_id [C]"
    character_versions o|--o{ sessions : "character_version_id [SN]"
    characters o|--o{ sessions : "character_id [SN]"
    profiles ||--o{ sessions : "profile_id [R]"
    media_blobs o|--o{ turns : "vision_blob_sha256 [R]"
    character_versions o|--o{ turns : "character_version_id [SN]"
    sessions ||--o{ turns : "session_id [C]"
    turns ||--o| turn_metrics : "turn_id [C]"
    character_memories o|--o{ character_memories : "superseded_by_id [SN]"
    turns o|--o{ character_memories : "source_turn_id [SN]"
    sessions o|--o{ character_memories : "source_session_id [SN]"
    profiles ||--o{ character_memories : "profile_id [C]"
    characters ||--o{ character_memories : "character_id [C]"
    turns o|--o{ dream_jobs : "cursor_turn_id [SN]"
    profiles o|--o{ dream_jobs : "profile_id [SN]"
    characters o|--o{ dream_jobs : "character_id [C]"
    media_blobs ||--o{ ingest_jobs : "source_blob_sha256 [R]"
    media_blobs o|--o{ ingest_artifacts : "blob_sha256 [R]"
    ingest_jobs ||--o{ ingest_artifacts : "job_id [C]"
    media_blobs ||--o{ derived_caches : "source_blob_sha256 [R]"
    media_blobs o|--o{ guided_sessions : "voice_ref_sha256 [R]"
    media_blobs o|--o{ guided_sessions : "full_frame_sha256 [R]"
    media_blobs o|--o{ guided_sessions : "portrait_sha256 [R]"
    characters o|--o{ guided_sessions : "target_character_id [SN]"
    profiles ||--o{ guided_sessions : "profile_id [R]"
    character_memories ||--o{ memory_embeddings : "memory_id [C]"
```
<!-- END AUTO-GENERATED: ERD -->

---

## 3. Complete Consolidated DDL (Auto-Generated)

<!-- BEGIN AUTO-GENERATED: CONSOLIDATED_DDL -->
```sql
-- STRICT tables
CREATE TABLE schema_migrations (
                version    INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            
) STRICT;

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
    updated_at        TEXT NOT NULL,
    heylook_preset_id TEXT,
    heylook_preset_name TEXT,
    heylook_preset_synced_sha256 TEXT
) STRICT;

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

CREATE TABLE character_poses (
    version_id  TEXT NOT NULL REFERENCES character_versions(id) ON DELETE CASCADE,
    pose_key    TEXT NOT NULL,
    blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256),
    crop_json   TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(crop_json)),
    sort_order  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (version_id, pose_key)
) STRICT;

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
    extra_perf_json          TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(extra_perf_json)),
    vad_endpoint_ms REAL,
    delivery_first_frame_ms REAL,
    delivery_playback_end_ms REAL,
    client_first_frame_ms REAL,
    client_playback_end_ms REAL,
    client_rtc_audio_jitter_ms REAL,
    client_rtc_video_jitter_ms REAL
) STRICT;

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
    stage              TEXT NOT NULL CHECK(stage IN ('demux','voice_isolate','vad_clip_pick','stt','frame_score','vlm_draft')),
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

CREATE TABLE app_preset_seeds (
    preset_key    TEXT PRIMARY KEY,
    preset_name   TEXT NOT NULL,
    preset_id     TEXT,
    seeded_sha256 TEXT NOT NULL,
    updated_at    TEXT NOT NULL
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

-- Explicit secondary indexes
CREATE INDEX idx_characters_updated    ON characters(updated_at DESC);
CREATE INDEX idx_characters_archived   ON characters(archived_at);
CREATE INDEX idx_char_versions_char    ON character_versions(character_id, version_num DESC);
CREATE INDEX idx_memories_lookup       ON character_memories(character_id, profile_id, active, pinned DESC, updated_at DESC);
CREATE INDEX idx_sessions_char         ON sessions(character_id, started_at DESC);
CREATE INDEX idx_turns_session_created ON turns(session_id, created_at DESC);
CREATE INDEX idx_derived_caches_blob   ON derived_caches(source_blob_sha256, backend_id);
CREATE INDEX idx_guided_sessions_created ON guided_sessions(created_at DESC);
CREATE INDEX idx_guided_sessions_target  ON guided_sessions(target_character_id);
CREATE INDEX idx_memory_embeddings_space
    ON memory_embeddings(model_id, runtime, dimensions);

-- FTS5 virtual tables and sync triggers
CREATE VIRTUAL TABLE turns_fts USING fts5(
    user_text,
    assistant_text,
    content='turns',
    content_rowid='rowid'
);

CREATE VIRTUAL TABLE memories_fts USING fts5(
    fact_text,
    content='character_memories',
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
```
<!-- END AUTO-GENERATED: CONSOLIDATED_DDL -->

---

## 4. Complete Foreign Key Graph (Auto-Generated)

<!-- BEGIN AUTO-GENERATED: FOREIGN_KEYS -->
Total foreign key edges: **36** (all `ON UPDATE NO ACTION`).

| # | Child (`table.col`) | Parent (`table.col`) | Nullable | `ON DELETE` | `DEFERRABLE` |
|---:|---|---|---:|---|---|
| 1 | `characters.active_version_id` | `character_versions.id` | Yes | `SET NULL` | Yes |
| 2 | `character_inputs.voice_blob_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 3 | `character_inputs.source_blob_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 4 | `character_inputs.character_id` | `characters.id` | No | `CASCADE` | No |
| 5 | `character_versions.voice_ref_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 6 | `character_versions.primary_portrait_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 7 | `character_versions.source_input_id` | `character_inputs.id` | Yes | `NO ACTION` | No |
| 8 | `character_versions.parent_version_id` | `character_versions.id` | Yes | `NO ACTION` | No |
| 9 | `character_versions.character_id` | `characters.id` | No | `CASCADE` | No |
| 10 | `character_poses.blob_sha256` | `media_blobs.sha256` | No | `NO ACTION` | No |
| 11 | `character_poses.version_id` | `character_versions.id` | No | `CASCADE` | No |
| 12 | `sessions.character_version_id` | `character_versions.id` | Yes | `SET NULL` | No |
| 13 | `sessions.character_id` | `characters.id` | Yes | `SET NULL` | No |
| 14 | `sessions.profile_id` | `profiles.id` | No | `NO ACTION` | No |
| 15 | `turns.vision_blob_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 16 | `turns.character_version_id` | `character_versions.id` | Yes | `SET NULL` | No |
| 17 | `turns.session_id` | `sessions.id` | No | `CASCADE` | No |
| 18 | `turn_metrics.turn_id` | `turns.id` | No | `CASCADE` | No |
| 19 | `character_memories.superseded_by_id` | `character_memories.id` | Yes | `SET NULL` | No |
| 20 | `character_memories.source_turn_id` | `turns.id` | Yes | `SET NULL` | No |
| 21 | `character_memories.source_session_id` | `sessions.id` | Yes | `SET NULL` | No |
| 22 | `character_memories.profile_id` | `profiles.id` | No | `CASCADE` | No |
| 23 | `character_memories.character_id` | `characters.id` | No | `CASCADE` | No |
| 24 | `dream_jobs.cursor_turn_id` | `turns.id` | Yes | `SET NULL` | No |
| 25 | `dream_jobs.profile_id` | `profiles.id` | Yes | `SET NULL` | No |
| 26 | `dream_jobs.character_id` | `characters.id` | Yes | `CASCADE` | No |
| 27 | `ingest_jobs.source_blob_sha256` | `media_blobs.sha256` | No | `NO ACTION` | No |
| 28 | `ingest_artifacts.blob_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 29 | `ingest_artifacts.job_id` | `ingest_jobs.id` | No | `CASCADE` | No |
| 30 | `derived_caches.source_blob_sha256` | `media_blobs.sha256` | No | `NO ACTION` | No |
| 31 | `guided_sessions.voice_ref_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 32 | `guided_sessions.full_frame_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 33 | `guided_sessions.portrait_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 34 | `guided_sessions.target_character_id` | `characters.id` | Yes | `SET NULL` | No |
| 35 | `guided_sessions.profile_id` | `profiles.id` | No | `NO ACTION` | No |
| 36 | `memory_embeddings.memory_id` | `character_memories.id` | No | `CASCADE` | No |
<!-- END AUTO-GENERATED: FOREIGN_KEYS -->

**Critical FK Topology Rules**:
- **Mutual Cycle (`characters` <-> `character_versions`)**: `characters.active_version_id` is `DEFERRABLE INITIALLY DEFERRED`, enabling `Repository.seed_defaults()` and `Repository.create_character()` to insert `characters`, `character_inputs`, and `character_versions` atomically inside one `write_tx()`.
- **Non-Deferrable `NO ACTION` Chains**: `character_versions.parent_version_id` and `character_versions.source_input_id` default to `ON DELETE NO ACTION`. Under `PRAGMA foreign_keys = ON`, deleting any non-leaf `character_versions` row raises `IntegrityError` unless child `parent_version_id` pointers are re-linked or cleared first inside the same transaction.
- **`media_blobs.sha256` Pinning**: 12 FK edges across 8 tables all use `ON DELETE NO ACTION`. `derived_caches.source_blob_sha256` and unfinished `guided_sessions` permanently pin referenced blobs because nothing deletes stale `derived_caches` rows.

---

## 5. Chronological Migration Evolution & Diffs (Auto-Generated)

<!-- BEGIN AUTO-GENERATED: MIGRATION_DIFFS -->
### Migration `001_initial.sql` (`v0` -> `v1`)

- **Added tables**: `character_inputs`, `character_memories`, `character_poses`, `character_versions`, `characters`, `derived_caches`, `dream_jobs`, `ingest_artifacts`, `ingest_jobs`, `media_blobs`, `memories_fts`, `profiles`, `schema_migrations`, `sessions`, `turn_metrics`, `turns`, `turns_fts`
- **Added indexes**: `idx_char_versions_char`, `idx_characters_archived`, `idx_characters_updated`, `idx_derived_caches_blob`, `idx_memories_lookup`, `idx_sessions_char`, `idx_turns_session_created`
- **Added triggers**: `memories_fts_ad`, `memories_fts_ai`, `memories_fts_au`, `turns_fts_ad`, `turns_fts_ai`, `turns_fts_au`

<details>
<summary>SQL in <code>001_initial.sql</code></summary>

```sql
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
```
</details>

### Migration `002_heylook_preset_id.sql` (`v1` -> `v2`)

- **Added columns on `characters`**: `heylook_preset_id`

<details>
<summary>SQL in <code>002_heylook_preset_id.sql</code></summary>

```sql
ALTER TABLE characters ADD COLUMN heylook_preset_id TEXT;
```
</details>

### Migration `003_heylook_preset_sync_state.sql` (`v2` -> `v3`)

- **Added columns on `characters`**: `heylook_preset_name`, `heylook_preset_synced_sha256`

<details>
<summary>SQL in <code>003_heylook_preset_sync_state.sql</code></summary>

```sql
ALTER TABLE characters ADD COLUMN heylook_preset_name TEXT;
ALTER TABLE characters ADD COLUMN heylook_preset_synced_sha256 TEXT;
```
</details>

### Migration `004_app_preset_seeds.sql` (`v3` -> `v4`)

- **Added tables**: `app_preset_seeds`

<details>
<summary>SQL in <code>004_app_preset_seeds.sql</code></summary>

```sql
-- Migration 004: Track seeded hashes for 1-way Talking Head system presets on heylook.
CREATE TABLE IF NOT EXISTS app_preset_seeds (
    preset_key    TEXT PRIMARY KEY,
    preset_name   TEXT NOT NULL,
    preset_id     TEXT,
    seeded_sha256 TEXT NOT NULL,
    updated_at    TEXT NOT NULL
) STRICT;
```
</details>

### Migration `005_guided_creator.sql` (`v4` -> `v5`)

- **Added tables**: `guided_sessions`
- **Added indexes**: `idx_guided_sessions_created`, `idx_guided_sessions_target`

<details>
<summary>SQL in <code>005_guided_creator.sql</code></summary>

```sql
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
```
</details>

### Migration `006_delivery_metrics.sql` (`v5` -> `v6`)

- **Added columns on `turn_metrics`**: `vad_endpoint_ms`, `delivery_first_frame_ms`, `delivery_playback_end_ms`, `client_first_frame_ms`, `client_playback_end_ms`, `client_rtc_audio_jitter_ms`, `client_rtc_video_jitter_ms`

<details>
<summary>SQL in <code>006_delivery_metrics.sql</code></summary>

```sql
-- Migration 006: end-of-turn wait and delivery timings per turn (docs/FOUNDATION_PLAN.md,
-- section M). Delivery and client fields may be filled after the row is written.
ALTER TABLE turn_metrics ADD COLUMN vad_endpoint_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN delivery_first_frame_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN delivery_playback_end_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_first_frame_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_playback_end_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_rtc_audio_jitter_ms REAL;
ALTER TABLE turn_metrics ADD COLUMN client_rtc_video_jitter_ms REAL;
```
</details>

### Migration `007_memory_embeddings.sql` (`v6` -> `v7`)

- **Added tables**: `memory_embeddings`
- **Added indexes**: `idx_memory_embeddings_space`

<details>
<summary>SQL in <code>007_memory_embeddings.sql</code></summary>

```sql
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
```
</details>
<!-- END AUTO-GENERATED: MIGRATION_DIFFS -->

### How Product Assumptions Evolved (`001` -> `007`)

1. **Always-Persisted Calls & Snapshots -> Ephemeral-by-Default Privacy (`8e1bffa`)**: `001_initial.sql` assumed every call wrote `sessions`, `turns`, `turn_metrics`, `turns_fts`, and optional `media_blobs(kind='webcam_snap')` linked via `turns.vision_blob_sha256`. Now `[storage] save_conversations = False` by default, `vision_blob_sha256` is hardcoded `None`, webcam/audio/video frames never touch disk, and `MemoryDreamer` consumes RAM turn lists directly (`turns_override`).
2. **Multi-Stage Ingest Cache -> Single-Stage `'demux'` Scratch**: `ingest_jobs.stage` defined 6 resumable stages (`demux`, `voice_isolate`, `vad_clip_pick`, `stt`, `frame_score`, `vlm_draft`), yet only `'demux'` is ever written and neither `ingest_jobs` nor `ingest_artifacts` is read back as a cache.
3. **Unused v1 Enum Variants & Renderer Registry**: `media_blobs.kind='clip'`, `character_inputs.input_kind` `'mp4_clip'`/`'fork'`, and `turns.status='soft_duck_resumed'` have zero writes; `derived_caches` comment anticipated `FlashHead latents, MuseTalk kits`, whereas MuseTalk was retired and `derived_caches` instead stores remote `heylook_audio` voices and `heylook_mirror` captions.
4. **Local-Only Prompts -> Split with Remote Heylook Presets (`002`–`004`)**: Migrations `002`/`003` added 3-way character preset sync (`heylook_preset_id`, `heylook_preset_name`, `heylook_preset_synced_sha256`), and `004` added `app_preset_seeds` for 1-way app system prompt sync.
5. **Rapid Studio Feature Growth -> Untyped JSON Bags**: Post-v1 character capabilities (`tts_instruct`, `tts_prosody`, decoupled `qwen3_tts` sampling/seed overrides, `llm.temperature`, `dumb_mode`, `appearance_summary`, `show_own_portrait`, `voice_source`, `voice_design_description`, `dynamic_emotion_instruct`) were placed inside `character_versions.{extras_json, engine_overrides_json}`, while `media_blobs.meta_json` absorbed voice ingest gain/duration receipts.
6. **Stateful Subsystems That Got Real Schema Homes (`005`–`007`)**: Guided Creator (`005`), end-to-end WebRTC/client delivery metrics (`006`), and runtime-isolated EmbeddingGemma 2 memory vectors (`007`).

---

## 6. All 13 SQL Join Paths Used in the Codebase

Every multi-table `JOIN` across `src/talking_head/` and `scripts/` (verified against [`src/talking_head/db/repository.py`](../src/talking_head/db/repository.py), [`src/talking_head/db/cleanup.py`](../src/talking_head/db/cleanup.py), and [`scripts/export_turn_telemetry.py`](../scripts/export_turn_telemetry.py)):

| # | Tables & Join Columns | Join Type | Purpose | Code Location |
|---:|---|---|---|---|
| 1 | `characters c` -> `character_versions v` (`v.id = c.active_version_id`) | `INNER` | Inspect active non-archived built-ins for retirement or shipped-sheet updates | `src/talking_head/db/repository.py:350-359` (`seed_defaults`) |
| 2 | `characters c` -> `character_versions v` (`v.id = c.active_version_id`) | `LEFT` | List catalog characters hydrated with active version (`tolerates NULL active_version_id`) | `src/talking_head/db/repository.py:417-433` (`list_characters`) |
| 3 | `characters c` -> `character_versions v` (`v.id = c.active_version_id`) | `LEFT` | Hydrate single character by `id` or `slug` (+ poses, counts, blob metadata) | `src/talking_head/db/repository.py:435-452` (`get_character`) |
| 4 | `memory_embeddings e` -> `character_memories m` (`m.id = e.memory_id`) | `INNER` | Load cached float32 vectors scoped to `(model_id, runtime, dimensions)` for dedup | `src/talking_head/db/repository.py:1286-1299` (`list_memory_embeddings`) |
| 5 | `characters c` -> `character_versions cv` (`cv.id = c.active_version_id`) | `INNER` | Check whether another non-archived character owns `cv.voice_id` (`cloned_voice`) | `src/talking_head/db/repository.py:1306-1318` (`is_voice_owned_by_other_character`) |
| 6 | `turns t` -> `sessions s` (`s.id = t.session_id`) + `turns_fts` semi-join | Cond. `INNER` | Profile-scoped FTS5 turn search *(library/test only; no HTTP route caller)* | `src/talking_head/db/repository.py:1508-1542` (`search_turns`) |
| 7 | `sessions s` -> `characters c` -> `turns t` (+ correlated `turns t2` preview) | `LEFT`, `LEFT` | List saved conversations newest-first with turn count and first utterance snippet | `src/talking_head/db/repository.py:1641-1673` (`list_sessions`) |
| 8 | `turns t` -> `turn_metrics m` (`m.turn_id = t.id`) + cond. `sessions s` + `turns_fts` | `LEFT` (+ `INNER`) | X-Ray SQLite Turn History + per-profile RBAC scoping | `src/talking_head/db/repository.py:1911-1969` (`list_recent_turns`) |
| 9 | `characters c` -> `character_versions v` (`v.id = c.active_version_id`) | `INNER` | Compute `(persona_unedited, style_unedited)` for built-in bundle exports | `src/talking_head/db/repository.py:1993-2009` (`_builtin_sheet_marks`) |
| 10 | `character_memories m` -> `profiles p` (`p.id = m.profile_id`) | `LEFT` | Export active memories across all profiles alongside `p.display_name` | `src/talking_head/db/repository.py:2014-2029` (`_list_all_active_memories`) |
| 11 | `turns t` -> `sessions s` (`s.id = t.session_id`) -> `character_versions cv` (`cv.id = t.character_version_id`) | `INNER`, `LEFT` | Fetch undreamed caller turns attributed via `COALESCE(cv.character_id, s.character_id)` | `src/talking_head/db/repository.py:3270-3307` (`list_undreamed_turns`) |
| 12 | 3-branch `UNION ALL`: `character_versions`/`character_poses`/`character_inputs` -> `characters` | `INNER` (x4) | Suppress startup missing-file warnings when blob belongs solely to archived characters | `src/talking_head/db/cleanup.py:112-133` (`_only_archived_characters_use`) |
| 13 | `turn_metrics m` -> `turns t` (`t.id = m.turn_id`) | `INNER` | Read-only telemetry export (no conversation text) to `bench/results/` | `scripts/export_turn_telemetry.py:73-83` |

*(Plus cross-table subquery in `Repository.find_character_clone()` at `src/talking_head/db/repository.py:1390-1404` linking `derived_caches.source_blob_sha256` to `character_versions.voice_ref_sha256`.)*

---

## 7. Fresh-Wipe Prepopulation Sequence (`data/` Deleted)

When `data/` is deleted and `talking-head` boots cleanly:

1. **Data Directory Init (`src/talking_head/orchestrator/app.py:101-136`)**: Creates `data/` and `data/blobs/`, opens `Database` (WAL + `secure_delete = ON`) and `BlobStore`. (`--mock` allocates a temp `talking_head_mock_*` directory unless `[storage] data_dir` is explicitly set.)
2. **Schema Migration (`db.migrate()`, `app.py:353`)**: Runs `001`–`007` inside one `write_tx()`, inserting **7 rows** into `schema_migrations`.
3. **Default Seeding (`repo.seed_defaults()`, `app.py:354`, `repository.py:290-414`)**:
   - **`profiles` (1 row)**: `id='family'`, `display_name='Family'`, `role='admin'`, `prefs_json='{}'` — seeded in both `auth.mode = "none"` and `"trusted_proxy"` (SSO profiles auto-provision lazily on first `Remote-User` request).
   - **`characters` (5), `character_inputs` (5), `character_versions` (5)**: Seeded from `DEFAULT_PERSONAS` in [`src/talking_head/protocol.py`](../src/talking_head/protocol.py#L75-L131) (`dirk` / `ryan`, `teacher` / `vivian`, `interviewer` / `aiden`, `babushka` / `serena`, `skeptic` / `aiden`).
   - **Zero `media_blobs` and zero `character_poses`**: All 5 built-ins start with `primary_portrait_sha256 = NULL` and `voice_ref_sha256 = NULL`. Gitignored `assets/uploads/` is **never** read by DB seeding; built-in faces fall back to `[renderer] flashhead_portrait` (or a solid `512x512` slate image) on `flashhead_lite`, or procedural PIL avatars in `--mock` mode.
4. **System Presets Sync (`app_presets.sync_all()`, `app.py:456-464`)**:
   - **Live mode (heylook reachable)**: Populates **5 rows** in `app_preset_seeds` (`character_draft`, `character_edit`, `character_guided_question`, `character_guided_synthesize`, `memory_dream`), creating missing `"Talking Head System: *"` presets on heylook or matching existing ones.
   - **`--mock` mode or heylook unreachable**: **0 rows** in `app_preset_seeds` (retries lazily on first Workshop draft, Guided Creator call, or Dream).
5. **All Remaining 12 Tables Start at `0` Rows**: `media_blobs`, `character_poses`, `sessions`, `turns`, `turn_metrics`, `turns_fts`, `character_memories`, `memories_fts`, `memory_embeddings`, `dream_jobs`, `ingest_jobs`, `ingest_artifacts`, `derived_caches`, `guided_sessions`.

### Permanently Lost Locally & Remote Heylook Side Effects on Wipe
- **Lost locally** (unless exported first via `talking-head-characters export` or `/api/characters/export-all.zip`): custom characters, edits/portraits/voices on built-ins, `character_versions`, `data/blobs/`, extra profiles, `character_memories`, `memory_embeddings`, and saved transcripts/metrics.
- **Orphaned on remote `heylook`**:
  1. **Registered voices (`/v1/audio/voices`)**: `delete_voice()` (`clients/heylook.py:1326-1343`) has no production caller; previously registered clone WAVs stay on the speech server.
  2. **Character presets (`/v1/presets`)**: Custom character presets remain on heylook with no local `heylook_preset_id` link until manually relinked.
  3. **System-preset baseline lock trap (`app_presets.py:507-566`)**: Because `app_preset_seeds` starts empty after a wipe, if any remote `"Talking Head System: *"` preset differs from current repo code (even from an earlier unedited release), startup marks it `heylook_custom` and stops pushing future repo prompt updates to it.

---

## 8. Structured Columns vs. JSON Blobs Audit (All 18 `*_json` Columns)

| Table.Column | Classification | Observed Keys / Usage vs. Code | Assessment |
|---|---|---|---|
| `character_versions.extras_json` | **Typed fields in JSON bag** | `appearance_summary`, `voice_design_description`, `dumb_mode`, `voice_source` (`'recording'\|'description'`), `show_own_portrait`, `dynamic_emotion_instruct` | Every key is a typed field on `Persona`, schemas, TOML export, and Workshop UI. `voice_source` conflicts with `'clone'\|'design'\|'builtin'` used in Guided Creator/UI, forcing `/_vd_/` regex fallback (`web/js/workshop.js:119`). |
| `character_versions.engine_overrides_json` | **Semi-typed config bag** | `qwen3_tts.{instruct, temperature, top_k, subtalker_temperature, ...}`, `tts_prosody.{warm, whisper, amused, ...}`, `llm.temperature` | `qwen3_tts.instruct`, `tts_prosody`, and `llm.temperature` appear on most versions and in Workshop controls; typed columns or split `tts_sampling_json` belong on `character_versions`. |
| `character_versions.starter_hooks_json` | **Legit JSON array** | `list[str]` (3 hooks per populated character), read in `call.js` & `workshop.js` | Appropriate JSON array (or child table only if querying individual hooks). |
| `character_versions.vision_policy_json` | **Dead JSON bag** | Always `'{}'`; zero route/UI/runtime readers | Drop in clean-slate DDL. |
| `characters.tags_json` | **Legit JSON array** | `list[str]` (`["builtin"]`, custom tags), never SQL-filtered | Fine as JSON array (or normalized `character_tags` if tag filtering is added). |
| `character_poses.crop_json` | **Semi-structured geometry** | `framing`, `crop_box`, `src_size`, `out_size`, optional `face_box`, `face_detected` | Legitimately variable geometry; only `crop_box`/`src_size` are read back (`crop_geometry.js`). |
| `media_blobs.meta_json` | **Mixed / partially duplicated** | Portrait crop fields, raw `filename`, audio ingest receipts (`duration_s`, `source_duration_s`, `gain_db`, `normalized`, `start_s`, `rms`, `speech_ratio`, `speech_s`, `speech_check`, `sample_rate`) | Only voice-ingest receipt fields (`duration_s`, `source_duration_s`, `gain_db`, `normalized`) are read (`repository.py:490-500` -> `voice_receipt.js`). VoiceDesign WAVs skip writing metadata entirely. |
| `profiles.prefs_json` | **Dead JSON bag** | Always `'{}'`; no `update_profile` endpoint, zero readers | Wire account-level UX prefs here (`active_character`, `audio_env`, `xray_open`, `active_view`) or remove. |
| `character_inputs.extras_json` | **Write-only bag** | Only `guided_session_id` written; zero app reads | Redundant with `guided_sessions.target_character_id`. |
| `sessions.meta_json` | **Dead JSON bag** | Zero reads or writes anywhere in `src/` or `web/` | Drop in clean-slate DDL. |
| `turns.vocal_cues_json` | **Write-only telemetry** | `mood`, `raw_tag`, `instruct`, `steered`, `prosody`, `steering_mode` | Selected as raw string in `list_recent_turns()`, never parsed in Python or JS. |
| `turn_metrics.heylook_tts_req_ids_json` | **Write-only trace array** | List of `th-{turn_id}-tts-c{idx}` request IDs | Omitted from `list_recent_turns()` and `export_turn_telemetry.py`. |
| `turn_metrics.extra_perf_json` | **Legit extensible bag** | Raw `heylook` `performance` dict + `talking_head.*` telemetry (`deixis_probe`, `caller_acoustics`, `tts_voice_caches`, `tts_fallback`, etc.) | Right place for evolving diagnostic telemetry, though currently write-only in DB. |
| `ingest_artifacts.payload_json` | **Write-only cache payload** | Candidate sharpness, face flags, `crop_meta`, `transcript`, blob URLs & duplicate SHAs | Ingest never reads `ingest_jobs`/`ingest_artifacts` back as a cache. |
| `derived_caches.meta_json` | **Redundant / overloaded** | `heylook_audio`: `{voice_name, ref_text, source, auto_synced}`; `heylook_mirror`: `{appearance_summary, width, height, est_tokens}` | `voice_name` duplicates `external_ref`; `appearance_summary` duplicates `external_ref`; `source`/`auto_synced`/`width`/`height`/`est_tokens` are write-only. |
| `guided_sessions.portrait_crop_json`, `qa_json`, `draft_json` | **Legit wizard state** | Crop dict, Q&A list, 21-field synthesis dict | `portrait_crop_json` & `qa_json` are actively read/replayed; `draft_json` is persisted audit state (no resume endpoint yet). |

---

## 9. Dead/Constant Columns, Duplications, Missing Homes & Drift Bugs

### Dead, Always-NULL, and Write-Only Columns
- **Completely dead (0 app reads/writes)**: `character_inputs.extracted_transcript`, `character_versions.generator_prompt_sha256`, `character_versions.vision_policy_json`, `turn_metrics.dsp_avg_ms`, `character_memories.confidence`, `sessions.meta_json`, `profiles.prefs_json`.
- **Always NULL / retired / gated in live DB**: `character_versions.generator_model` (selected, never inserted), `media_blobs.{width, height}` (accepted by `BlobStore`, never passed by callers), `turns.vision_blob_sha256` (hardcoded `None`), `sessions.conversation_engine` (constant `'cascade'`), `character_memories.superseded_by_id` (`memory_dedup_supersede_enabled = False`), `character_memories.pinned` (no Workshop UI control).
- **Write-only tables**: `character_inputs` (only GC-scanned), `ingest_jobs` & `ingest_artifacts` (only 24h GC-pruned).
- **Write-only columns**: `derived_caches.last_used_at` (queries sort by it, never update it on hit), `turns.thinking_text`, `turn_metrics.{heylook_tts_req_ids_json, extra_perf_json, renderer_vram_mb, llm_prompt_tokens, llm_output_tokens}` (in DB `list_recent_turns()`).

### Verified Drift & Privacy Bugs in Current Schema/Code
1. **Residual plaintext leak in `turns_fts_data`**: FTS5 external-content `DELETE` triggers append tombstones instead of erasing inverted segments. Even with `0` rows in `turns` and `PRAGMA secure_delete = ON`, `turns_fts_data` retains old plaintext tokens on disk until `INSERT INTO turns_fts(turns_fts) VALUES('rebuild')` runs (and transient calls should never be indexed into `turns_fts` at all).
2. **`input_kind` CHECK mismatch (`IntegrityError` risk)**: `src/talking_head/orchestrator/routes/characters.py:135-138` allowlists `"text"`, `"video"`, `"audio"`, `"mixed"`, whereas `001_initial.sql:56` restricts `CHECK(input_kind IN ('manual','photo','webcam_snap','mp4_clip','fork','toml_import','builtin'))`.
3. **Reflex pose naming mismatch**: `orchestrator/probes/default.json:135,156` expects `reflex_pose` `'wave'` / `'happy'`, whereas `ingest.py:1071-1088` tags `suggested_pose` `'waving'` / `'smiling'`.
4. **Cleanup CLI config precedence drift**: `talking-head-cleanup` (`src/talking_head/db/cleanup.py:257-275`) ignores `TALKING_HEAD_DATA_DIR`, unlike `app.py` and `characters_cli.py`.
5. **Cleanup constants drift**: `cleanup.py:43-49` `NOT_BLOB_COLUMNS` omits `("memory_embeddings", "fact_sha256")`, and `FINISHED_STUDIO_STATES` lists `'failed'`/`'cancelled'` which cannot exist under `005_guided_creator.sql:17`.

### All 12 Verified Duplications
1. `characters.display_name` vs `character_versions.name`.
2. `character_versions.primary_portrait_sha256` vs `character_poses(pose_key='default').blob_sha256` vs `character_inputs.source_blob_sha256`.
3. Portrait crop geometry duplicated in `media_blobs.meta_json`, `ingest_artifacts.payload_json`, `guided_sessions.portrait_crop_json`, and `character_poses.crop_json` (diverges on manual re-frame).
4. Media `duration_ms`/`sample_rate`/`width`/`height` duplicated between structured `media_blobs` columns, `media_blobs.meta_json`, `ingest_artifacts.payload_json`, and `derived_caches.meta_json`.
5. `ingest_artifacts.blob_sha256` duplicated inside `payload_json` alongside pre-formatted `/api/blobs/...` URLs.
6. Cloned voice name, `voice_ref_sha256`, and `voice_ref_text` duplicated across `character_versions`, `character_inputs`, `derived_caches.{cache_key, source_blob_sha256, external_ref, meta_json}`, `guided_sessions`, and `ingest_artifacts`.
7. `appearance_summary` duplicated in `character_versions.extras_json`, `derived_caches.external_ref`, and `derived_caches.meta_json`.
8. Built-in sheets and app prompts duplicated across `prompts.py`/`protocol.py`, SQLite, and remote `heylook` `/v1/presets`.
9. Turn vocal cues and `heylook` `performance` metrics duplicated between typed columns (`turns.vocal_cues_json`, `turn_metrics.llm_*`) and `turn_metrics.extra_perf_json`.
10. Layered runtime settings (`talking-head.toml` vs `talking-head.tuned.toml` vs `character_versions` vs RAM `CallOverrides`).
11. User preferences split between `window.localStorage` (`web/js/storage.js`) and empty `profiles.prefs_json` (+ `audio_env` copied to `sessions.audio_env_preset`).
12. `guided_sessions.target_character_id` duplicated by `character_inputs.extras_json.guided_session_id` plus full field copy into character tables.

### Data Needing a Proper Home
- **Promoted character delivery & engine columns**: `voice_source`, per-character `voice_engine` (`custom_voice` vs `base_icl`), `tts_instruct`, `tts_prosody_json`, `tts_sampling_json`, `llm_temperature`, `dumb_mode`, `dynamic_emotion_instruct`, `appearance_summary`, `show_own_portrait`.
- **Multi-take / mood voice references** (`character_voice_clips` child table analogous to `character_poses`) instead of scalar `voice_ref_sha256` + 8-slot RAM LRU `voice_design_samples`.
- **VoiceDesign ingest receipts**: populate `media_blobs.{duration_ms, sample_rate}` and `meta_json` receipts consistently on VoiceDesign locks too.
- **Unpolymorphized `derived_caches`**: separate `registered_voices` and `portrait_mirrors` with real cleanup hooks.
- **Ephemeral/transient call state**: `sessions.ephemeral` for WS reconnect continuity + clean Ctrl-C/startup purge; optionally persist per-profile room noise floor & vocal baseline EMA instead of cold-starting every call.
- **Cross-device vs per-device preferences**: move account-level UX prefs into `profiles.prefs_json` while keeping hardware device IDs (`mic_device_id`, `cam_device_id`, `speaker_device_id`) in browser `localStorage`.

---

## 10. Filesystem Linkage (`data/` & Beyond) and 7 Drift Vectors

### Exact Storage Layout & Linkages
- **`data/talking_head.db`** -> managed by `Database` (`src/talking_head/db/database.py`).
- **`data/blobs/<sha[:2]>/<sha>.<ext>`** -> content-addressed SHA-256 store managed by `BlobStore` (`src/talking_head/db/blobs.py`; reads via `get_path()`/`read_bytes()`, atomic temp-file writes via `put_bytes()`/`put_file()`).
- **Zip bundle import/export** (`src/talking_head/db/bundles.py`): exports DB rows + blobs into OS temp dirs (`character.toml`, media files, `memory.md`, `memories.json`) and re-ingests into `BlobStore` on import. `data/exports/`, `data/bundles/`, and `data/tmp/` do **not** exist (`POST /api/characters/{id}/export` was removed in `3a180a2`).
- **Untracked local directories outside `media_blobs`**: `assets/uploads/` (local flashhead portraits), `data/probe_calibration_synthetic/` + `data/probes_synthetic.json` (invisible to `cleanup.py`, which only walks `data/blobs/`), `models/` (VAD, YuNet, local EmbeddingGemma 2), `vendor/` (FlashHead checkpoints), `bench/`, `logs/`, `talking-head*.toml`.

### 7 Verified DB <-> Filesystem Drift Vectors
1. **Missing disk files hidden on archived characters**: `cleanup.py` (`_only_archived_characters_use`) suppresses missing-file warnings when referenced only by archived characters, and API validation checks `blobs.get_metadata(sha)` (DB row) instead of `blobs.get_path(sha)` (file on disk).
2. **Same-SHA extension & MIME mismatch**: `BlobStore.put_bytes`/`put_file` write `blobs/<sha[:2]>/<sha>.<ext>` *before* `INSERT ... ON CONFLICT DO NOTHING`, so uploading identical JPEG bytes once as `.jpeg` (`application/octet-stream`) and once as `.jpg` (`image/jpeg`) leaves a stray file on disk while serving the first with `application/octet-stream`.
3. **Permanent blob pinning**: `derived_caches` (zero `DELETE` paths), unfinished `guided_sessions` (`status` never set to `'abandoned'`), archived characters, and historical `character_versions` pin blobs forever.
4. **Empty shard directory accumulation**: `cleanup.remove_files` and `_unlink_purged_blobs` delete files without `rmdir` on empty `data/blobs/<xx>/` shard dirs.
5. **Local `derived_caches` vs remote `heylook` voice registry split-brain**: no TTL, deletion sync, or reconciliation when remote voices are removed or `data/` is wiped.
6. **Post-purge SQLite residue**: residual FTS5 segment blocks in `turns_fts_data` + stale `sqlite_stat1` + orphaned `running` `dream_jobs`.
7. **Precedence drift**: `talking-head-cleanup` ignores `TALKING_HEAD_DATA_DIR`; `export_turn_telemetry.py` hardcodes `data/talking_head.db`.

---

## 11. Clean-Slate v2 Single-Source-of-Truth DDL Blueprint (Proposal)

> **Status:** Design blueprint only (not applied to `migrations/` or `data/talking_head.db`). Incorporates the live DB/code audit, `heylook v2.0.428` (`POST /v1/presets/sync`, `DELETE /v1/audio/voices/{model}/{name}`), and SQLite `3.53.1` capabilities.

### Key Architectural Shifts from v1 -> v2
1. **Eliminate `app_preset_seeds` via `heylook v2.0.419+` `POST /v1/presets/sync`**: Store `external_key` + `seeded_sha256` server-side on `heylook`, eliminating both the local table and the fresh-wipe preset lock trap.
2. **Promote core Character Studio fields out of `extras_json` / `engine_overrides_json`**: First-class `STRICT` columns on `character_versions` for `voice_source` (`'builtin' | 'recording' | 'description'`), `voice_engine` (`'custom_voice' | 'base_icl'`), `tts_instruct`, `tts_prosody_json`, `tts_sampling_json`, `llm_temperature`, `dumb_mode`, `dynamic_emotion_instruct`, `appearance_summary`, `show_own_portrait`. Drop `generator_prompt_sha256`, `vision_policy_json`, `character_inputs.extracted_transcript`.
3. **Split `derived_caches` into `registered_voices` & `portrait_mirrors`**: Clear foreign-key schemas (`ON DELETE CASCADE` on `media_blobs` or explicit GC pruning) + wire `DELETE /v1/audio/voices/{model}/{name}` when deleting/pruning clone versions.
4. **Unblock version deletion & `max_character_versions` pruning**: `character_versions.parent_version_id` uses `ON DELETE SET NULL` (paired with transactional child re-linking), and `character_versions` supports explicit `DELETE` + pruning while protecting `active_version_id` and built-in baselines.
5. **Transient calls without FTS5 leaks**: Add `sessions.ephemeral INTEGER NOT NULL DEFAULT 0 CHECK(ephemeral IN (0, 1))`, gate `turns_fts` triggers on `ephemeral = 0`, run `INSERT INTO turns_fts(turns_fts) VALUES('rebuild')` on delete/purge, and purge `ephemeral = 1` rows on clean shutdown (`timeout_graceful_shutdown = 8`) + startup crash sweep.
6. **Clean up media & telemetry columns**: Drop `turns.vision_blob_sha256`, `turn_metrics.dsp_avg_ms`, `sessions.conversation_engine`, `sessions.meta_json`, and unused `ingest_jobs` stages; check existence before writing duplicate-extension blobs; put cross-device UX prefs in `profiles.prefs_json` and hardware device IDs in `localStorage`.

```sql
-- Clean-Slate v2 Proposal (not yet applied)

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
    tags_json                    TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(tags_json)),
    memory_enabled               INTEGER NOT NULL DEFAULT 1 CHECK(memory_enabled IN (0,1)),
    row_version                  INTEGER NOT NULL DEFAULT 1,
    archived_at                  TEXT,
    heylook_preset_id            TEXT,
    heylook_preset_name          TEXT,
    heylook_preset_synced_sha256 TEXT,
    created_at                   TEXT NOT NULL,
    updated_at                   TEXT NOT NULL
) STRICT;

CREATE TABLE character_versions (
    id                       TEXT PRIMARY KEY,
    character_id             TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
    version_num              INTEGER NOT NULL,
    parent_version_id        TEXT REFERENCES character_versions(id) ON DELETE SET NULL,
    guided_session_id        TEXT REFERENCES guided_sessions(id) ON DELETE SET NULL,
    change_note              TEXT NOT NULL DEFAULT '',
    generator_model          TEXT,
    name                     TEXT NOT NULL,
    tagline                  TEXT NOT NULL DEFAULT '',
    badge                    TEXT NOT NULL DEFAULT 'LIVE',
    greeting                 TEXT NOT NULL DEFAULT '',
    system_prompt            TEXT NOT NULL,
    appearance_summary       TEXT NOT NULL DEFAULT '',
    show_own_portrait        INTEGER NOT NULL DEFAULT 1 CHECK(show_own_portrait IN (0,1)),
    dumb_mode                INTEGER NOT NULL DEFAULT 0 CHECK(dumb_mode IN (0,1)),
    llm_temperature          REAL,
    primary_portrait_sha256  TEXT REFERENCES media_blobs(sha256),
    voice_source             TEXT NOT NULL DEFAULT 'builtin' CHECK(voice_source IN ('builtin','recording','description')),
    voice_engine             TEXT NOT NULL DEFAULT 'custom_voice' CHECK(voice_engine IN ('custom_voice','base_icl')),
    voice_id                 TEXT NOT NULL DEFAULT 'default',
    voice_ref_sha256         TEXT REFERENCES media_blobs(sha256),
    voice_ref_text           TEXT NOT NULL DEFAULT '',
    voice_design_description TEXT NOT NULL DEFAULT '',
    tts_instruct             TEXT NOT NULL DEFAULT '',
    tts_prosody_json         TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(tts_prosody_json)),
    tts_sampling_json        TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(tts_sampling_json)),
    dynamic_emotion_instruct INTEGER CHECK(dynamic_emotion_instruct IN (0,1)),
    speech_speed             REAL NOT NULL DEFAULT 1.0,
    speech_pitch_semitones   REAL NOT NULL DEFAULT 0.0,
    voice_fx_preset          TEXT NOT NULL DEFAULT 'none',
    starter_hooks_json       TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(starter_hooks_json)),
    created_at               TEXT NOT NULL,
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

CREATE TABLE registered_voices (
    tts_model          TEXT NOT NULL,
    voice_name         TEXT NOT NULL,
    source_blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256) ON DELETE CASCADE,
    ref_text           TEXT NOT NULL DEFAULT '',
    source_kind        TEXT NOT NULL DEFAULT 'recording' CHECK(source_kind IN ('recording','description')),
    created_at         TEXT NOT NULL,
    last_used_at       TEXT NOT NULL,
    PRIMARY KEY (tts_model, voice_name)
) STRICT;

CREATE TABLE portrait_mirrors (
    portrait_sha256    TEXT NOT NULL REFERENCES media_blobs(sha256) ON DELETE CASCADE,
    llm_model          TEXT NOT NULL,
    appearance_summary TEXT NOT NULL,
    est_tokens         INTEGER,
    created_at         TEXT NOT NULL,
    PRIMARY KEY (portrait_sha256, llm_model)
) STRICT;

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
    active_renderer      TEXT NOT NULL DEFAULT '',
    started_at           TEXT NOT NULL,
    ended_at             TEXT
) STRICT;

CREATE TABLE turns (
    id                   TEXT PRIMARY KEY,
    session_id           TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq_num              INTEGER NOT NULL,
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

-- `turn_metrics`, `character_memories`, `memory_embeddings`, `dream_jobs`,
-- `guided_sessions`, `memories_fts`, and `turns_fts` (triggers gated on `ephemeral = 0`)
-- carry forward cleanly without the dead v1 columns.
```
