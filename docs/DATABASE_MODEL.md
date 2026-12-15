# Talking Head SQLite Database Model & Architecture Audit

> **Living schema & architectural reference** for `data/talking_head.db` (v2 clean-slate schema in `migrations/200_v2_schema.sql` + `201_index_cleanup.sql`, `PRAGMA user_version = 2`).  
> Sections inside `<!-- BEGIN AUTO-GENERATED: ... -->` markers are deterministically rebuilt from `src/talking_head/db/migrations/*.sql` via [`scripts/build_db_model_doc.py`](../scripts/build_db_model_doc.py).

<!-- BEGIN AUTO-GENERATED: SCHEMA_OVERVIEW -->
- **Schema version**: `v201` (2 migration(s): `200_v2_schema.sql`, `201_index_cleanup.sql`)
- **Objects**: **17** `STRICT` tables, **2** FTS5 virtual tables, **5** canonical SQL views, **16** explicit secondary indexes, **8** triggers, **36** foreign key edges.
- **Rebuild / verify command**: `.venv/bin/python scripts/build_db_model_doc.py --check`
<!-- END AUTO-GENERATED: SCHEMA_OVERVIEW -->

### Rebuild, Diff & Inspection Commands

```bash
# Refresh auto-generated ERD, DDL, FK table, and migration diffs
.venv/bin/python scripts/build_db_model_doc.py --write

# Verify docs/DATABASE_MODEL.md has zero schema drift (CI / pre-commit check)
.venv/bin/python scripts/build_db_model_doc.py --check

# Compare any two schema migration versions (e.g., 200 -> 201 or 0 -> 201)
.venv/bin/python scripts/build_db_model_doc.py --diff-versions 200 201

# Compare the last N versions of a character (read-only, flags no-op saves)
.venv/bin/python scripts/build_db_model_doc.py --diff-character dirk --limit 5

# Inspect live DB counts, dbstat footprint, FTS5 residue, JSON keys, and blobs/ sync
.venv/bin/python scripts/build_db_model_doc.py --inspect-db
```

---

## 1. Connection, PRAGMA & Concurrency Architecture

Implemented in [`src/talking_head/db/database.py`](../src/talking_head/db/database.py):

- **SQLite Engine & Compiled Features**: Python stdlib `sqlite3` (SQLite `3.53.1` in `.venv`), `STRICT` tables on all 17 core tables, `FTS5` external-content indexes (`turns_fts`, `memories_fts`), 5 canonical read views (`v_active_characters`, `v_character_version_history`, `v_turn_perf`, `v_storage_footprint`, `v_active_memories`), `ENABLE_PERCENTILE` (`median(x)`, `percentile(x, 90)`), `ENABLE_DBSTAT_VTAB` (`dbstat` segment sizing), and JSON arrow operators (`->`, `->>`, `json_valid()`).
- **Schema Epoch Guard (`IncompatibleSchemaError`)**: Opening a legacy v1 SQLite database (`user_version < 2`, legacy migrations `< 200`, or legacy v1 tables `character_inputs`, `app_preset_seeds`, `derived_caches`) raises `IncompatibleSchemaError` cleanly without mutating the file, directing operators to [`scripts/rebuild_v2_db.py`](../scripts/rebuild_v2_db.py).
- **Dual-Connection WAL Pool (`Database`)**:
  - `_writer` (`_write_lock`): `isolation_level=None`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA journal_size_limit = 67108864` (64 MiB), `PRAGMA secure_delete = ON` (zeroes freed B-tree pages). Every write runs through `write_tx()` using explicit `BEGIN IMMEDIATE;` -> `COMMIT;` / `ROLLBACK;`, avoiding read-to-write lock upgrade deadlocks.
  - `_reader` (`_read_lock`): `isolation_level=None`, `PRAGMA query_only = ON`.
  - **Shared PRAGMAs (`_apply_common_pragmas`)**: `foreign_keys = ON`, `busy_timeout = 10000` (10 s), `temp_store = MEMORY`, `cache_size = -64000` (~64 MiB), `mmap_size = 268435456` (256 MiB).
- **Shutdown (`Database.close()`)**: Closes `_reader`, then runs `PRAGMA optimize;` and `PRAGMA wal_checkpoint(TRUNCATE);` on `_writer` to fold WAL frames and truncate `-wal` to 0 bytes.
- **Operational Concurrency Notes**:
  - `read_conn()` runs in autocommit (no explicit `BEGIN`), so multi-statement reads such as `Repository.get_character()` can observe a concurrent writer commit between statements.
  - Most `Repository` calls in async routes and `CallSession` run on the event loop; long background writes (`cleanup_stored_media()`, bulk bundle import) hold `_write_lock` while executing.
  - Note on WAL `mode=ro`: Opening a cleanly closed WAL database (`write_ver=2, read_ver=2` without a `-shm` file) with `file:...?mode=ro` fails with `OperationalError` because SQLite cannot create `-shm` on a read-only handle. Read-only inspection and query tools ([`scripts/build_db_model_doc.py`](../scripts/build_db_model_doc.py), [`src/talking_head/db/admin_sql.py`](../src/talking_head/db/admin_sql.py)) instead open normally with `PRAGMA query_only = ON` + a C-layer `set_authorizer` whitelist.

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
        TEXT input_kind
        TEXT raw_idea_text
        TEXT guided_session_id
        TEXT heylook_preset_id
        TEXT heylook_preset_name
        TEXT heylook_preset_synced_sha256
        TEXT tags_json
        INTEGER memory_enabled
        INTEGER row_version
        TEXT archived_at
        TEXT created_at
        TEXT updated_at
    }
    character_versions {
        TEXT id PK
        TEXT character_id FK
        INTEGER version_num
        TEXT parent_version_id FK
        TEXT origin
        TEXT change_note
        TEXT content_sha256
        TEXT generator_model
        TEXT name
        TEXT tagline
        TEXT badge
        TEXT greeting
        TEXT system_prompt
        TEXT appearance_summary
        INTEGER show_own_portrait
        INTEGER dumb_mode
        REAL llm_temperature
        TEXT primary_portrait_sha256 FK
        TEXT voice_source
        TEXT voice_id
        TEXT voice_ref_sha256 FK
        TEXT voice_ref_text
        TEXT voice_design_prompt
        TEXT tts_instruct
        TEXT tts_prosody_json
        TEXT tts_sampling_json
        INTEGER dynamic_mood_enabled
        REAL speech_speed
        REAL speech_pitch_semitones
        TEXT voice_fx_preset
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
        INTEGER ephemeral
        TEXT audio_env_preset
        TEXT vision_mode
        TEXT transport_mode
        TEXT active_llm_model
        TEXT active_tts_model
        TEXT active_stt_model
        TEXT active_renderer
        TEXT started_at
        TEXT ended_at
    }
    turns {
        TEXT id PK
        TEXT session_id FK
        INTEGER seq_num
        INTEGER ephemeral
        TEXT character_version_id FK
        TEXT trigger_kind
        TEXT user_text
        TEXT assistant_text
        TEXT thinking_text
        TEXT vocal_cues_json
        TEXT status
        TEXT abort_reason
        TEXT created_at
    }
    turn_metrics {
        INTEGER id PK
        TEXT turn_id FK
        TEXT session_id FK
        TEXT profile_id FK
        TEXT character_id FK
        TEXT character_version_id FK
        INTEGER seq_num
        TEXT trigger_kind
        TEXT status
        TEXT abort_reason
        INTEGER session_ephemeral
        TEXT active_llm_model
        TEXT active_tts_model
        TEXT active_stt_model
        TEXT active_renderer
        TEXT transport_mode
        TEXT tts_voice_source
        TEXT tts_voice_cache
        INTEGER tts_prosody_active
        TEXT tts_mood_tag
        REAL stt_ms
        REAL vad_endpoint_ms
        REAL llm_ttft_ms
        REAL llm_total_ms
        REAL tts_first_audio_ms
        INTEGER tts_chunks
        REAL renderer_first_frame_ms
        REAL renderer_avg_frame_ms
        REAL renderer_fps
        REAL renderer_vram_mb
        REAL e2e_first_frame_ms
        REAL e2e_turn_ms
        REAL delivery_first_frame_ms
        REAL delivery_playback_end_ms
        REAL client_first_frame_ms
        REAL client_playback_end_ms
        REAL client_rtc_audio_jitter_ms
        REAL client_rtc_video_jitter_ms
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
        TEXT created_at
    }
    character_memories {
        TEXT id PK
        TEXT character_id FK
        TEXT profile_id FK
        TEXT category
        TEXT fact_text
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
    registered_voices {
        TEXT tts_model PK
        TEXT voice_name PK
        TEXT source_blob_sha256 FK
        TEXT ref_text
        TEXT origin
        TEXT status
        TEXT created_at
        TEXT last_used_at
    }
    portrait_mirrors {
        TEXT portrait_sha256 PK,FK
        TEXT model_id PK
        TEXT appearance_summary
        INTEGER width
        INTEGER height
        INTEGER est_tokens
        TEXT status
        TEXT created_at
        TEXT last_used_at
    }

    character_versions o|--o{ characters : "active_version_id [SN, DEF]"
    media_blobs o|--o{ character_versions : "voice_ref_sha256 [R]"
    media_blobs o|--o{ character_versions : "primary_portrait_sha256 [R]"
    character_versions o|--o{ character_versions : "parent_version_id [SN]"
    characters ||--o{ character_versions : "character_id [C]"
    media_blobs ||--o{ character_poses : "blob_sha256 [R]"
    character_versions ||--o{ character_poses : "version_id [C]"
    character_versions o|--o{ sessions : "character_version_id [SN]"
    characters o|--o{ sessions : "character_id [SN]"
    profiles ||--o{ sessions : "profile_id [R]"
    character_versions o|--o{ turns : "character_version_id [SN]"
    sessions ||--o{ turns : "session_id [C]"
    character_versions o|--o{ turn_metrics : "character_version_id [SN]"
    characters o|--o{ turn_metrics : "character_id [SN]"
    profiles o|--o{ turn_metrics : "profile_id [SN]"
    sessions o|--o{ turn_metrics : "session_id [SN]"
    turns o|--o{ turn_metrics : "turn_id [SN]"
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
    media_blobs o|--o{ guided_sessions : "voice_ref_sha256 [R]"
    media_blobs o|--o{ guided_sessions : "full_frame_sha256 [R]"
    media_blobs o|--o{ guided_sessions : "portrait_sha256 [R]"
    characters o|--o{ guided_sessions : "target_character_id [SN]"
    profiles ||--o{ guided_sessions : "profile_id [R]"
    character_memories ||--o{ memory_embeddings : "memory_id [C]"
    media_blobs ||--o{ registered_voices : "source_blob_sha256 [C]"
    media_blobs ||--o{ portrait_mirrors : "portrait_sha256 [C]"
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

-- Explicit secondary indexes
CREATE INDEX idx_characters_updated         ON characters(updated_at DESC);
CREATE INDEX idx_characters_archived        ON characters(archived_at);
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
CREATE INDEX idx_registered_voices_name_lower
    ON registered_voices(LOWER(voice_name));
CREATE INDEX idx_dream_jobs_lookup
    ON dream_jobs(character_id, profile_id, started_at DESC);

-- Canonical SQL views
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
| 2 | `character_versions.voice_ref_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 3 | `character_versions.primary_portrait_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 4 | `character_versions.parent_version_id` | `character_versions.id` | Yes | `SET NULL` | No |
| 5 | `character_versions.character_id` | `characters.id` | No | `CASCADE` | No |
| 6 | `character_poses.blob_sha256` | `media_blobs.sha256` | No | `NO ACTION` | No |
| 7 | `character_poses.version_id` | `character_versions.id` | No | `CASCADE` | No |
| 8 | `sessions.character_version_id` | `character_versions.id` | Yes | `SET NULL` | No |
| 9 | `sessions.character_id` | `characters.id` | Yes | `SET NULL` | No |
| 10 | `sessions.profile_id` | `profiles.id` | No | `NO ACTION` | No |
| 11 | `turns.character_version_id` | `character_versions.id` | Yes | `SET NULL` | No |
| 12 | `turns.session_id` | `sessions.id` | No | `CASCADE` | No |
| 13 | `turn_metrics.character_version_id` | `character_versions.id` | Yes | `SET NULL` | No |
| 14 | `turn_metrics.character_id` | `characters.id` | Yes | `SET NULL` | No |
| 15 | `turn_metrics.profile_id` | `profiles.id` | Yes | `SET NULL` | No |
| 16 | `turn_metrics.session_id` | `sessions.id` | Yes | `SET NULL` | No |
| 17 | `turn_metrics.turn_id` | `turns.id` | Yes | `SET NULL` | No |
| 18 | `character_memories.superseded_by_id` | `character_memories.id` | Yes | `SET NULL` | No |
| 19 | `character_memories.source_turn_id` | `turns.id` | Yes | `SET NULL` | No |
| 20 | `character_memories.source_session_id` | `sessions.id` | Yes | `SET NULL` | No |
| 21 | `character_memories.profile_id` | `profiles.id` | No | `CASCADE` | No |
| 22 | `character_memories.character_id` | `characters.id` | No | `CASCADE` | No |
| 23 | `dream_jobs.cursor_turn_id` | `turns.id` | Yes | `SET NULL` | No |
| 24 | `dream_jobs.profile_id` | `profiles.id` | Yes | `SET NULL` | No |
| 25 | `dream_jobs.character_id` | `characters.id` | Yes | `CASCADE` | No |
| 26 | `ingest_jobs.source_blob_sha256` | `media_blobs.sha256` | No | `NO ACTION` | No |
| 27 | `ingest_artifacts.blob_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 28 | `ingest_artifacts.job_id` | `ingest_jobs.id` | No | `CASCADE` | No |
| 29 | `guided_sessions.voice_ref_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 30 | `guided_sessions.full_frame_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 31 | `guided_sessions.portrait_sha256` | `media_blobs.sha256` | Yes | `NO ACTION` | No |
| 32 | `guided_sessions.target_character_id` | `characters.id` | Yes | `SET NULL` | No |
| 33 | `guided_sessions.profile_id` | `profiles.id` | No | `NO ACTION` | No |
| 34 | `memory_embeddings.memory_id` | `character_memories.id` | No | `CASCADE` | No |
| 35 | `registered_voices.source_blob_sha256` | `media_blobs.sha256` | No | `CASCADE` | No |
| 36 | `portrait_mirrors.portrait_sha256` | `media_blobs.sha256` | No | `CASCADE` | No |
<!-- END AUTO-GENERATED: FOREIGN_KEYS -->

**Critical FK Topology Rules**:
- **Mutual Cycle (`characters` <-> `character_versions`)**: `characters.active_version_id` is `DEFERRABLE INITIALLY DEFERRED`, enabling `Repository.seed_defaults()` and `Repository.create_character()` to insert `characters` and `character_versions` atomically inside one `write_tx()`.
- **Version Deletion Unblocked**: `character_versions.parent_version_id` uses `ON DELETE SET NULL`, while `character_poses.version_id` cascades cleanly (`ON DELETE CASCADE`).
- **Decoupled Anonymous Telemetry (`turn_metrics`)**: `turn_metrics.turn_id` (`UNIQUE`), `session_id`, `profile_id`, `character_id`, and `character_version_id` all use `ON DELETE SET NULL`, so purging ephemeral conversations or deleting characters/sessions never erases latency, KV-cache, or voice telemetry.
- **`media_blobs.sha256` Ownership vs. Projection**: Authoritative FK references (`character_versions`, `character_poses`, `ingest_jobs`, `ingest_artifacts`, `guided_sessions`) use `ON DELETE NO ACTION` and pin blobs, whereas remote heylook projections (`registered_voices.source_blob_sha256`, `portrait_mirrors.portrait_sha256`) use `ON DELETE CASCADE` and never pin unused media.

---

## 5. Chronological Migration Evolution & Diffs (Auto-Generated)

<!-- BEGIN AUTO-GENERATED: MIGRATION_DIFFS -->
### Migration `200_v2_schema.sql` (`v0` -> `v200`)

- **Added tables**: `character_memories`, `character_poses`, `character_versions`, `characters`, `dream_jobs`, `guided_sessions`, `ingest_artifacts`, `ingest_jobs`, `media_blobs`, `memories_fts`, `memory_embeddings`, `portrait_mirrors`, `profiles`, `registered_voices`, `schema_migrations`, `sessions`, `turn_metrics`, `turns`, `turns_fts`
- **Added views**: `v_active_characters`, `v_active_memories`, `v_character_version_history`, `v_storage_footprint`, `v_turn_perf`
- **Added indexes**: `idx_char_versions_char`, `idx_characters_archived`, `idx_characters_updated`, `idx_guided_sessions_created`, `idx_guided_sessions_target`, `idx_memories_lookup`, `idx_memory_embeddings_space`, `idx_registered_voices_blob`, `idx_registered_voices_name`, `idx_sessions_char`, `idx_sessions_ephemeral`, `idx_turn_metrics_char`, `idx_turn_metrics_created`, `idx_turn_metrics_profile_created`, `idx_turn_metrics_session`, `idx_turns_session_created`
- **Added triggers**: `memories_fts_ad`, `memories_fts_ai`, `memories_fts_au`, `turns_fts_ad`, `turns_fts_ai`, `turns_fts_au_demote`, `turns_fts_au_promote`, `turns_fts_au_saved`

<details>
<summary>SQL in <code>200_v2_schema.sql</code></summary>

```sql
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
```
</details>

### Migration `201_index_cleanup.sql` (`v200` -> `v201`)

- **Added indexes**: `idx_dream_jobs_lookup`, `idx_registered_voices_name_lower`
- **Removed indexes**: `idx_char_versions_char`, `idx_registered_voices_name`

<details>
<summary>SQL in <code>201_index_cleanup.sql</code></summary>

```sql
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
```
</details>
<!-- END AUTO-GENERATED: MIGRATION_DIFFS -->

### v2 Ownership Architecture (`200_v2_schema.sql`)

The clean-slate v2 schema consolidates legacy `001`–`007` into five explicit ownership boundaries and five canonical SQL views:

1. **Authoritative Local Domain** (`profiles`, `media_blobs`, `characters`, `character_versions`, `character_poses`, `character_memories` + `memories_fts`):
   - **Promoted Studio & Voice Columns on `character_versions`**: `voice_source` (`builtin | recorded_clone | voice_design | external`), `tts_instruct`, `tts_prosody_json`, `tts_sampling_json`, `dynamic_mood_enabled`, `voice_design_prompt`, `appearance_summary`, `show_own_portrait`, `dumb_mode`, `llm_temperature`. Legacy `voice_mode`, `extras`, and `engine_overrides` dicts are hydrated in Python (`Repository._hydrate_version_row()`) and SQL (`v_active_characters`, `v_character_version_history`).
   - **Typed Provenance & Content Hash Dedup**: `character_versions.origin` replaces English `change_note` prefix matching for built-in baseline tracking (`builtin_seed`, `builtin_update`, `builtin_update_kept_other`, `builtin_update_kept_style`, `user_edit`, `voice_clone`, `voice_design`, `bundle_import`, `preset_sync`, `mirror_pass`, `voice_repair`), paired with `content_sha256` (over all versioned fields, poses, and voice refs) so identical saves are no-ops and character metadata updates (`tags`, `memory_enabled`, preset links) update `characters` in place without minting versions.
   - **Media Header Metadata**: `media_blobs.{mime_type, width, height, duration_ms, sample_rate}` are populated at write time by header-only inspection in `blobs._probe_media_headers()` (`PIL` + stdlib `wave`), with duplicate same-SHA extension writes skipped when the backing file already exists.
   - **Simplified Input Provenance**: `input_kind`, `raw_idea_text`, and `guided_session_id` live as lightweight columns on `characters`, removing the separate `character_inputs` table.
2. **Privacy-Gated Transcripts** (`sessions`, `turns`, `turns_fts`):
   - Both `sessions` and `turns` carry `ephemeral` (`0 | 1`). Five `turns_fts` triggers (`AI`, `AD`, `AU_saved`, `AU_promote`, `AU_demote`) ensure ephemeral turns never enter `turns_fts` until `Repository.promote_session_to_saved()` promotes the session atomically.
   - `Repository.purge_ephemeral_sessions()` deletes `ephemeral = 1` sessions (cascading `turns`) on both startup and clean shutdown, immediately followed by checked `PRAGMA wal_checkpoint(TRUNCATE)`. Explicit session deletes (`delete_sessions()`) and demotes (`demote_session_to_ephemeral()`) execute `INSERT INTO turns_fts(turns_fts) VALUES('optimize')` so inverted FTS5 tombstones compact without scanning `ephemeral = 1` rows from `turns` (while explicit saved `delete_memory()` rebuilds `memories_fts`, and Admin SQL writes run `'optimize'`).
3. **Anonymous Telemetry** (`turn_metrics`, decoupled from `turns`):
   - Surrogate PK `id` with `ON DELETE SET NULL` FKs (`turn_id`, `session_id`, `profile_id`, `character_id`, `character_version_id`) and stamped context (`seq_num`, `trigger_kind`, `status`, `abort_reason`, `session_ephemeral`, active models, `transport_mode`, `tts_voice_source`, `tts_voice_cache`, `tts_prosody_active`, `tts_mood_tag`) so `v_turn_perf` and `scripts/export_turn_telemetry.py` keep full performance/KV-cache visibility across ephemeral purges.
4. **Disposable Local Workflows** (`dream_jobs`, `ingest_jobs`, `ingest_artifacts`, `guided_sessions`, `memory_embeddings`):
   - `Repository.reap_stale_workflows()` runs at startup to mark orphaned `running` `dream_jobs` as `failed` and stale unfinished `guided_sessions` (>24 h) as `abandoned`.
   - `ingest_artifacts` stores derived frames (`full_frame_<idx>` as its own row alongside `frame_<idx>` and `audio`) with authoritative FK links instead of hiding SHAs only inside JSON payloads.
5. **Remote Heylook Projection** (`registered_voices`, `portrait_mirrors` + `POST /v1/presets/sync`):
   - Replaces polymorphic `derived_caches` with typed `registered_voices` and `portrait_mirrors` (`ON DELETE CASCADE` on `media_blobs.sha256`). Before dropping blobs or deleting/pruning character versions, `cleanup.py` and `repository.py` exclude any voice still referenced by surviving `character_versions` (`LOWER(cv.voice_id) = LOWER(rv.voice_name)`) across models and issue best-effort, globally deduplicated, 404-tolerant `DELETE /v1/audio/voices/{name}` (falling back to `{model}/{name}` on `< 2.0.429` or `405`) after commit.
   - Replaces `app_preset_seeds` with server-side `POST /v1/presets/sync` (`external_key = "talking-head/system/<key>"`), preventing fresh-wipe lock traps and falling back to `/v1/presets` on older servers.
6. **Canonical SQL Views**: `v_active_characters`, `v_character_version_history`, `v_turn_perf`, `v_storage_footprint`, and `v_active_memories` provide single-source-of-truth read shapes for reporting, debugging, and SQL tooling.

---

## 6. Key SQL Join Paths & Canonical Views

Every primary multi-table join used by [`src/talking_head/db/repository.py`](../src/talking_head/db/repository.py), [`src/talking_head/db/cleanup.py`](../src/talking_head/db/cleanup.py), and [`scripts/export_turn_telemetry.py`](../scripts/export_turn_telemetry.py):

| Area | Tables / Views Joined | Purpose | Code Location |
|---|---|---|---|
| Character Catalog & Active Sheet | `characters c` LEFT JOIN `character_versions v` (`v.id = c.active_version_id`) / `v_active_characters` | Load characters with active sheet, promoted voice columns, and built-in status | `src/talking_head/db/repository.py` (`list_characters`, `get_character`, `seed_defaults`) |
| Memory Lookup & Dedup | `character_memories m` INNER JOIN `memory_embeddings e` (`e.memory_id = m.id`) | Retrieve active profile-scoped facts oldest-first (`pinned DESC, created_at ASC, id ASC`) and scoped float32 vectors | `src/talking_head/db/repository.py` (`list_memories`, `list_memory_embeddings`) |
| Voice Ownership & Cleanup | `registered_voices rv` vs `character_versions cv` (`LOWER(cv.voice_id) = LOWER(rv.voice_name)`) | Verify shared clone ownership and collect orphaned `remote_voices` before blob/version deletion | `src/talking_head/db/repository.py`, `src/talking_head/db/cleanup.py` (`plan_cleanup`) |
| Conversations & FTS5 Search | `sessions s` + `turns t` + `turns_fts` (`ephemeral = 0`) | Saved conversation listing and profile-scoped FTS5 search without ephemeral residue | `src/talking_head/db/repository.py` (`list_sessions`, `search_turns`) |
| Turn Telemetry & X-Ray | `turn_metrics m` LEFT JOIN `turns t` (`t.id = m.turn_id AND t.ephemeral = 0`) / `v_turn_perf` | Render X-Ray turn history and read-only telemetry export even after ephemeral purge | `src/talking_head/db/repository.py` (`list_recent_turns`), `scripts/export_turn_telemetry.py` |
| End-of-Call Dreaming | `turns t` JOIN `sessions s` LEFT JOIN `character_versions cv` | Fetch undreamed caller turns attributed via `COALESCE(cv.character_id, s.character_id)` | `src/talking_head/db/repository.py` (`list_undreamed_turns`) |
| Cleanup & Missing-File Check | `character_versions` / `character_poses` / `ingest_jobs` / `ingest_artifacts` / `guided_sessions` | Authoritative blob reference scan and archived-only missing-file suppression | `src/talking_head/db/cleanup.py` (`_referenced`, `_only_archived_characters_use`) |

---

## 7. Fresh-Wipe Prepopulation Sequence (`data/` Deleted)

When `data/` is absent and `talking-head` starts cleanly:

1. **Data Directory Init (`src/talking_head/orchestrator/app.py`)**: Creates `data/` and `data/blobs/`, opens `Database` (WAL + `secure_delete = ON`), and initializes `BlobStore`.
2. **Schema Migration (`db.migrate()`)**: Applies `200_v2_schema.sql` and `201_index_cleanup.sql`, records rows `[200, 201]` in `schema_migrations`, creates the 5 canonical SQL views and 8 triggers, and sets `PRAGMA user_version = 2`.
3. **Default Seeding (`repo.seed_defaults()`)**:
   - **`profiles` (1 row)**: `id='family'`, `display_name='Family'`, `role='admin'`, `prefs_json='{}'`.
   - **`characters` (5 rows), `character_versions` (5 rows)**: Seeded from `DEFAULT_PERSONAS` in [`src/talking_head/protocol.py`](../src/talking_head/protocol.py) (`dirk`, `teacher`, `interviewer`, `babushka`, `skeptic`) with `origin='builtin_seed'`, `input_kind='builtin'`, and canonical `content_sha256`.
   - **Zero `media_blobs` and zero `character_poses`**: Built-in characters start with `primary_portrait_sha256 = NULL` and `voice_ref_sha256 = NULL`.
4. **Startup Maintenance**: `repo.reap_stale_workflows()`, `repo.purge_ephemeral_sessions()`, and `cleanup_stored_media()` (+ post-commit `delete_remote_voices()`) run before traffic starts.
5. **System Presets Sync (`app_presets.sync_all()`)**: Sends `POST /v1/presets/sync` (`mode="apply"`, `auto_update=True`, `sync_params=False`) using `external_key = "talking-head/system/<key>"` (and `tags` on `>= 2.0.458`). Heylook manages 3-way baseline hashes server-side (falling back to `/v1/presets` on older builds), eliminating any local `app_preset_seeds` wipe lock trap.

### Rebuilding from a Legacy v1 Backup

```bash
# Non-destructive migration of v1 data/ backup into a clean v2 data/ directory
.venv/bin/python scripts/rebuild_v2_db.py --from-backup data.v1.bak --data-dir data
```

[`scripts/rebuild_v2_db.py`](../scripts/rebuild_v2_db.py) opens `data.v1.bak/talking_head.db` read-only (`PRAGMA query_only = ON`), preserves all `profiles`, active `characters` (at their active version snapshot with v2 `origin` and `content_sha256`), `character_poses`, active `character_memories` + `memory_embeddings`, re-ingested `media_blobs` (with repaired header metadata and missing-blob tolerance), and active `registered_voices` / `portrait_mirrors`.

---

## 8. Remaining `*_json` Columns (All Promoted Studio Fields Separated)

Structured Studio fields (`tts_instruct`, `tts_prosody`, `tts_sampling`, `llm_temperature`, `dumb_mode`, `dynamic_mood_enabled`, `voice_source`, `voice_design_prompt`, `appearance_summary`, `show_own_portrait`) live in typed `STRICT` columns on `character_versions`. Remaining JSON columns hold genuinely dynamic structures:

| Table.Column | Purpose | Contents |
|---|---|---|
| `profiles.prefs_json` | Account preferences | Profile-scoped settings object |
| `media_blobs.meta_json` | Ingest receipts | Crop provenance and audio normalization stats (`duration_s`, `gain_db`, `normalized`) |
| `characters.tags_json` | Display tags | JSON string array (`["builtin"]`, custom tags) |
| `character_versions.tts_prosody_json` | Prosody weights | Sparse `{axis: weight}` map |
| `character_versions.tts_sampling_json` | Voice sampler pins | Optional Qwen3-TTS sampling overrides |
| `character_versions.starter_hooks_json` | Greeting prompts | JSON array of conversation starters |
| `character_versions.extras_json` | Forward extensions | Unpromoted future/custom extension keys only |
| `character_poses.crop_json` | Crop geometry | Source/output box geometry |
| `turns.vocal_cues_json` | Applied acting cues | Mood tag and prosody delivery metadata |
| `turn_metrics.heylook_tts_req_ids_json` | Trace correlation | Per-chunk heylook request ID array |
| `turn_metrics.extra_perf_json` | Extensible telemetry | Raw server timings (`performance.sampling` receipt on `>= 2.0.458`), acoustic/deixis/probe diagnostics |
| `ingest_artifacts.payload_json` | Stage scratch data | Sharpness/face metrics for upload frame selection |
| `guided_sessions.{portrait_crop_json, qa_json, draft_json}` | Wizard state | In-progress guided creation crop, Q&A log, and draft snapshot |

---

## 9. Storage Layout & Operational Invariants

- **`data/talking_head.db`** -> managed by [`Database`](../src/talking_head/db/database.py) (`WAL`, `synchronous=NORMAL`, `secure_delete=ON`, `SCHEMA_EPOCH=2`).
- **`data/blobs/<sha[:2]>/<sha>.<ext>`** -> content-addressed SHA-256 store managed by [`BlobStore`](../src/talking_head/db/blobs.py) (header-probed dimensions/timing/MIME, atomic writes, same-SHA disk dedup).
- **Cleanup & WAL Hygiene**: [`cleanup.py`](../src/talking_head/db/cleanup.py) scans only authoritative FK references (`character_versions`, `character_poses`, `ingest_jobs`, `ingest_artifacts`, `guided_sessions`), ignores `FINISHED_STUDIO_STATES = ("completed", "abandoned")` older than `24 h`, prunes empty shard directories, and honors `TALKING_HEAD_DATA_DIR`. Ephemeral calls purge cleanly on shutdown and startup with `wal_checkpoint(TRUNCATE)` verifying `busy == 0`.
