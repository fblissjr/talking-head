# Session Handoff

last updated: 2026-12-15

Onboarding brief for the next session working on `talking-head`. For system architecture and code
locations see [`SYSTEM_MAP.md`](SYSTEM_MAP.md); for invariants and deferred items see
[`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md); for guardrails and open hands-on todos see
[`AGENTS.md`](../AGENTS.md).

---

## 1. Current Verified State (`main`)

Round 2 + post-Round-2 hardening, dead-code/duplication cleanup, index migration (`201_index_cleanup.sql`), and documentation sync are **complete, verified, and landed on `main`**.

### Recent Commit Arc (Round 2 & Cleanup: `ceb07af` -> `4355449` + Commit 3 docs sync)
- `ceb07af`: Traceability, database model docs, and generator/tooling docs (`DATABASE_MODEL.md`,
  `PROMPT_TRACEABILITY.md`, `prompt_traceability.html`, `build_db_model_doc.py`).
- `b9add32`: **Commit 1 (v2 DB Foundation)** — clean-slate v2 schema (`200_v2_schema.sql`),
  decoupled anonymous `turn_metrics`, canonical `v_*` views, split `registered_voices` /
  `portrait_mirrors`, content-addressed `character_versions.content_sha256`, `POST /v1/presets/sync`
  replacing `app_preset_seeds`, startup schema epoch guard, and `scripts/rebuild_v2_db.py`.
- `3f9aba6`: **Pass 2a (Unified Expressive `CustomVoice` & Delivery)** — pure
  `resolve_tts_delivery()` with Option-A `instruct` suppression when prosody is active and
  `CLONE_SUBTALKER_TEMPERATURE = 0.30` on `CustomVoice` clones, `VoiceDesign` preview isolation +
  normalization + `acoustics` warnings, chunk-1-fast / chunk-2+-sentence chunking, unified
  `max_spoken_chars`, `HeylookConfig.max_tokens = None` + `resolve_xml_default_max_tokens()`, and
  heylook Track 1 `owner_app="talking-head"` hygiene.
- `467f554`: **Pass 2b + Verifier Polish (Continuity & Lifecycle)** — uncapped text history,
  Dreamer slices, and `build_system_prompt` memories; single SQLite conversation store (`ephemeral`
  `1 <-> 0` promote/demote, FTS5 `'optimize'` preventing ephemeral leakage, startup & clean-shutdown
  purge + checked `wal_checkpoint(TRUNCATE)`); WebSocket `resume_session_id` + WebRTC mic fallback;
  and graceful `1012` shutdown ordering.
- `ed9aa16`: **Commit 3a (Versioning, Studio & Vision Cue Prefix)** — `[storage].max_character_versions = 20`
  with auto-prune (protecting active, live-call, and baseline seeds), `DELETE /api/characters/{id}/versions/{ver_id}`
  with cross-character `LOWER(voice_id)` remote voice orphan cleanup, Studio no-op save guard +
  stale `designSample` fix + iOS `input`/`change` sync + `selectCharacter` guard, and
  `SmartVisionObserver` `[Live camera cues: ...]` prefix fix.
- `2fa5b60` (+ hotfix): **Commit 3b (Admin SQL Tab, Heylook NL-to-SQL & Layer 1 Hardening)** —
  offline CodeMirror 6 SQLite console (`web/js/vendor/cm6-sql.bundle.js`), live schema sidebar,
  4 Glass-Box Quick-Query chips over `turn_metrics.extra_perf_json`, Heylook NL-to-SQL
  (`POST /api/admin/sql/generate` with `calls.any_busy()` 409 guard & `max_tokens=768`), isolated
  FTS5-aware `set_authorizer` sandbox (`src/talking_head/db/admin_sql.py`) +
  `[storage].admin_sql_allow_write = false` double-gate, same-origin HTTP/WS CSRF/CSWSH guard
  (`auth.py` `is_same_origin`, supporting TLS reverse-proxy `Host` without port in `auth.mode = "none"`),
  masked ephemeral `session_id`, 404 on deleting ephemeral sessions, basename-only `tuned_path`,
  and non-admin URL hiding in `trusted_proxy` mode.

- `9c1b920`: **Commit 1 (Hardening & Correctness Fixes)** — packaged `opencv-python-headless` core dep + `migrations/*.sql`, fail-closed `Database.migrate()` / `assert_compatible_schema()`, pose-only bundle versioning, Admin SQL `characters` memory-revision trigger, missing DB guards in `cleanup.py`/`export_turn_telemetry.py`, mid-turn renderer abort teardown, TTS model-switch case-insensitive/base reset, guided-session FK/ownership checks, `webrtc.py` `handle_offer` rollback, WS reconnect/mic/JSON hardening, and `tests/test_round2_hardening.py`.
- `4355449`: **Commit 2 (Dead Code Cleanup, Deduplication & Index Migration `201`)** — added `201_index_cleanup.sql` (`idx_registered_voices_name_lower`, `idx_dream_jobs_lookup`, dropped redundant indexes), deleted orphaned `setup_4090_flashhead.sh`, centralized `resolve_data_dir()`, deduplicated preset push (`services/presets.py`), voice registration (`services/voices.py`), TTS kwargs/payloads (`tts_delivery.py`, `clients/tts.py`), XML field coercions (`guided_creator.py`), tuner vision plan sizing & live `heylook.timeout_seconds` apply (`tuner.py`), JS ObjectURL cleanup & boot `/api/models` + `/api/personas` dedup, and synced `talking-head.example.toml` (`thinking_budget_tokens = 128` + all `AppConfig` keys).
- `ed84e2f` (+ `v2.0.459+` dropped-object polish): **Heylook `v2.0.458+` Client Alignment** — global `DELETE /v1/audio/voices/{name}` (`>= 2.0.429` with `405`/legacy fallback and global case-insensitive dedup), `413`/`409`/`422` passthrough on clone registration, version-gated preset `tags` (`>= 2.0.458`), character `external_key` (`talking-head/character/{slug}`, `>= 2.0.419`) + `409` in-place reuse via internal preset `id`, whitespace-safe `ImageBlock` trimming, and `message_stop.performance.sampling` receipt (`values`, `sources`, `dropped` strings or `v2.0.459+` `{key, source, reason}` objects) in X-Ray (`#chip-samplers`) and Admin SQL (`llm_sampling_receipt`).

### Verified Test Suite (at Current `main`)
- **Python (`pytest`)**: `624 passed, 3 skipped` (`--ignore=tests/test_bench.py`, sandboxed; `33.93 s`).
- **Browser JS (`bun test tests/js/`)**: **`67/67`** passing across 11 files.

### Verified Paired Live Benchmark (`heylook 2.0.417`, 3 repeats + barge-in, `dirk`)
Comparing `bench/results/2026-12-12-cb093cf-bench-before-app-split.json` (pre-split `app.py`)
against `bench/results/2026-12-12-77e0acf-bench-after-split-2ab-perf.json` (post-split +
EmbeddingGemma 2A/2B + Speed Wave 1):

| Metric | Before (`cb093cf`) | After (`77e0acf`) | Delta |
|---|---:|---:|---|
| `speech_end_to_first_frame_ms` (mean / p50 / p90) | 2435.3 / 2227.4 / 3420.6 ms | 2403.4 / 2219.7 / 3343.5 ms | -31.9 / -7.7 / -77.1 ms |
| `barge_in_to_last_old_frame_ms` (mean / p50 / p90) | 866.0 / 334.1 / 1929.2 ms | 485.6 / 296.3 / 1151.1 ms | **-44% mean** / -40% p90 |
| `barge_in_to_abort_ms` (mean / p50 / p90) | 771.0 / 423.1 / 1924.8 ms | 698.4 / 410.7 / 1400.5 ms | -72.6 / -12.4 / -524.3 ms |
| `e2e_turn_ms` (mean / p50) | 5792.0 / 5563.3 ms | 5492.8 / 4649.4 ms | -299.2 / -913.9 ms |

*(Note: Repeat 3 in the `77e0acf` run logged 2 barge-in `timeout` trials caused by an external LAN
client saturating `heylook` with another model (`503 model_overloaded`), not a `talking-head`
regression.)*

---

## 2. Live Rig & Empirical Overlay Summary

- **GPU box (Linux, RTX 4090 24 GiB)**: runs `talking-head-renderer` (FlashHead Lite, ~4.1 GiB
  VRAM) + `talking-head` orchestrator (local CUDA `embeddinggemma-2` vision + audio tower with
  ample VRAM headroom, ~16 GiB free when ComfyUI is unloaded). Local daemons are currently
  **stopped** (4090 idle, `23.7 GiB` free).
- **Mac box (`heylook v2.0.458+` / `v2.0.464` skill target, Apple M2 Ultra)**: serves LLM (`Qwen4-35B-A3B-MLX-8bit-e4bit` +
  fused-MoE MTP drafter), ANE STT (`cohere-transcribe-2.0-nano_q8_ane`), Qwen3-TTS (`CustomVoice`
  with Track 1 unified `data/voices/`, `owner_app` attribution, conditioned speaker embeddings,
  `prosody_axes`, and `VoiceDesign`), and Track 2 non-evicting Vision/Audio/Interleaved ANE (`embeddinggemma-2-ane`).
- **Local `data/talking_head.db` & `talking-head.toml`**:
  - Live local `data/talking_head.db` migrated cleanly to `[200, 201]`.
  - `prefer_base_for_clones = false` (unified `CustomVoice` delivery; `subtalker_temperature = 0.30`
    injected only on clones while Talker & LLM sampling defer to `heylook` checkpoint defaults).
  - `[storage].max_character_versions = 20`, `[storage].admin_sql_allow_write = false`.

---

## 3. Guardrails & Reverted / Shelved Experiments

1. **No new local side-models** in Workshop uploads or `scripts/setup_4090.sh all` without
   explicit owner sign-off and a reproduced failure motivating them.
   - Grounding DINO (`portrait_detector.py`), Wespeaker (`speaker_check.py`), SAM 3.1, and local
     voice-isolator experiments were reverted/shelved by owner decision.
2. **Keep `system_prompt` byte-identical across turns** while settings are unchanged
   (`tests/test_prompt_prefix_stability.py`). Per-turn visual/vocal cues belong on the user turn.
3. **Path privacy**: keep all paths in tracked files, tests, bench JSONs, and commit messages
   repo-relative; never commit absolute home-directory paths, tilde shortcuts, env-var home paths,
   or personal full names.
4. **Do not modify local `talking-head.toml`** without explicit owner approval.

---

## 4. Next Priorities (Ear-Test First -> Phase 3 North Star)

1. **Step 1 — Ear-test unified `CustomVoice` live & audit via Admin SQL:**
   - Run `./run.sh tune && ./run.sh check && ./run.sh start` against `heylook v2.0.458+`.
   - Ear-test recorded clones, locked `VoiceDesign` voices, Dynamic Mood, and Dumb AI across multi-turn
     calls and reconnects.
   - Open the **Admin -> Glass-Box presets** (**TTS Delivery Audit**, **Audio Probe Calibration**,
     **Vision Wire-Alignment**, **Voice & Blob Health**, **LLM Sampling Receipt**) and the X-Ray
     `samplers` chip to verify live `clone_subtalker_applied`, `instruct_suppressed_by_prosody`,
     probe margins, KV cache outcomes, and `performance.sampling` cascade receipts on real call telemetry.
2. **Step 2 — Optional post-listening voice follow-up (only if ear-test reveals a gap):**
   - If any tough recorded voice still needs closer accent/cadence lock on `CustomVoice`, consider
     per-character `Base` ICL opt-in (or multi-clip mood ref acting) and/or `prosody_end` trajectories.
3. **Step 3 — Phase 3 North Star (deferred until after live ear-test):**
   - Unified `TurnContext` + `heylook v2.0.431` Track 2 interleaved multimodal embeddings ->
     pure `plan_turn()` -> unified Voice + `character_poses` performance, two-tier hybrid memory
     recall via `memory_embeddings` (pinned core facts in `system_prompt` + top-K user-turn recall),
     and `workshop_semantic_ingest` calibration.
4. **Multimodal & Workshop hands-on calibrations** (see [`AGENTS.md`](../AGENTS.md) and
   [`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md)):
   - Collect labeled webcam photos and run `talking_head.orchestrator.probe_calibration` to
     calibrate the EmbeddingGemma 2 camera probe cutoffs in
     `src/talking_head/orchestrator/probes/default.json`.
   - Verify phone video display-rotation handling on a real iPhone video upload.

---

## 5. Quick Verification Commands

```bash
# Live stack health + TTS raw-PCM probe + tune overlay sync
.venv/bin/talking-head-check --config talking-head.toml --probe-tts

# Re-measure heylook + GPU and refresh talking-head.tuned.toml (when heylook is idle)
./run.sh tune

# Full browser JS test suite (~20 ms)
bun test tests/js/

# Full Python test suite
.venv/bin/python -m pytest -q -p no:cacheprovider

# Live end-to-end latency & barge-in benchmark (when heylook is idle)
.venv/bin/talking-head-bench --config talking-head.toml --character dirk --repeat 3 --barge-in --label <tag>
```
