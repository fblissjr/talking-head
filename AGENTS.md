# AGENTS.md

last updated: 2026-12-15

Open practical todos, then where things live. The engineering backlog (open structural/cleanup
items, latency invariants, owner decisions) is in [`docs/FOUNDATION_PLAN.md`](docs/FOUNDATION_PLAN.md);
this file does not repeat it.

## Guardrails

- **No new local side-models** in Workshop uploads or `scripts/setup_4090.sh all` without explicit
  owner sign-off and a reproduced failure motivating them.
- **No leaked paths or personal names** in tracked files, tests, bench JSONs, or commit messages
  (keep paths repo-relative; never commit absolute home-directory paths, tilde shortcuts, or
  personal full names).
- **Keep `system_prompt` byte-identical across turns** while settings are unchanged; per-turn
  visual and vocal cues belong on the user turn only.

## TODO

- [ ] **Calibrate the camera probes on labeled photos.** The cut-offs in
  `src/talking_head/orchestrator/probes/default.json` are uncalibrated guesses, and the
  database keeps no camera frames to fit them from.
  1. Collect webcam shots into one folder per probe and option: choice probes use their
     option names (`presence/away/`, `presence/present/`, `affect/smiling/`,
     `gaze/looking_away/`), on/off probes use `yes/` and `no/` (`waving/yes/`, `waving/no/`).
     A probe needs at least `MIN_PHOTOS_PER_SIDE` photos on each side
     (`src/talking_head/orchestrator/probe_calibration.py`), or it keeps its current numbers.
  2. With the stack stopped (the tool loads the embedder onto the GPU), run
     `.venv/bin/python -m talking_head.orchestrator.probe_calibration PHOTOS --out probes.json`.
  3. Read the per-cue report, then set `[vision] probe_catalog` to the output file.
- [x] **Calibrate memory dedup on real memory pairs** — calibrated on real saved memories (`8085216`); skip-only dedup is on by default at `memory_dedup_skip_threshold = 0.95` with `memory_dedup_supersede_enabled = False`.
- [ ] **Calibrate Workshop semantic ingest on real uploads** before turning on
  `[vision] workshop_semantic_ingest`.
- [x] **Preserve accents in Dumb AI mode** — `76a431c` stopped blanking `tts_instruct` and replaced heavy `energetic` prosody with voice-preserving decoupled sampling (`temperature = 1.0`, `top_k = 50`, `subtalker_temperature = 0.50` in `c0deda6`), `0.94x` pure `atempo` (floored at `0.92x`), and light `amused` (`0.15` clones / `0.25` built-ins).
- [ ] **Ear-test unified `CustomVoice` (recorded clones, `VoiceDesign` locks, Dynamic Mood), Dumb AI, X-Ray `samplers` / audio probe margins, and the Admin SQL `LLM Sampling Receipt` query on `heylook v2.0.458+`** on a live call; adjust `sigh_yawn` (`0.095`), `cough_sneeze` (`0.08`), `applause` (`0.08`), or `music_background` (`0.085`) in `src/talking_head/orchestrator/probes/default.json` if real-room margins show false fires.
- [ ] **Verify phone video rotation on a real iPhone upload** (verified so far on synthetic
  display-rotation metadata).

## Where things live

**Docs**
- [`docs/HANDOFF.md`](docs/HANDOFF.md): session handoff, current verified state, live rig summary, and next priorities.
- [`docs/SYSTEM_MAP.md`](docs/SYSTEM_MAP.md): how the system works today; where each feature's code is.
- [`docs/FOUNDATION_PLAN.md`](docs/FOUNDATION_PLAN.md): open engineering items, invariants, and order of work.
- [`docs/DATABASE_MODEL.md`](docs/DATABASE_MODEL.md): SQLite schema, auto-generated ERD/DDL/diffs (`scripts/build_db_model_doc.py`), join paths, and fresh-wipe seeding.
- [`docs/PROMPT_TRACEABILITY.md`](docs/PROMPT_TRACEABILITY.md): exhaustive prompt & heylook API traceability ([interactive viewer](docs/prompt_traceability.html)).
- [`README.md`](README.md): setup, running, configuration, and Caddy/Authelia SSO deployment.

**Running and config**
- `run.example.sh` (tracked template) -> copy to `run.sh` (gitignored): `start [--host IP] [--port N] [--debug]` (renderer + orchestrator), `tune` (probe heylook, write `talking-head.tuned.toml`), `check`, `bench`, `cleanup`, `mock`. Keep `run.example.sh` and `talking-head.example.toml` in sync whenever CLI flags, subcommands, config fields, or `talking-head-tune` options change.
- `talking-head.toml`: local config (gitignored); `talking-head.tuned.toml`: empirical overlay (gitignored); `src/talking_head/config.py`: every setting and its default.
- `scripts/setup_4090.sh`: renderer + YuNet setup; `MODEL_STORE` keeps model weights outside the repo.
- `talking-head-check` (`src/talking_head/doctor.py`): verifies live stack health and tune sync.
- `talking-head-cleanup` (`src/talking_head/db/cleanup.py`): lists/prunes unreferenced stored media (`--delete`).

**Measuring**
- `talking-head-bench` (`src/talking_head/bench.py`): plays recorded utterances through a live
  call; results in `bench/results/`. Compare runs only on the same heylook version.
- `talking-head-tune` (`src/talking_head/tuner.py`): measures heylook/GPU and writes `talking-head.tuned.toml`.
- `scripts/export_turn_telemetry.py`: per-turn timing out of the database.

**Code** (under `src/talking_head/` unless noted)
- `orchestrator/app.py`: builds the app, lifespan, middleware, and `ws_session` entry.
- `orchestrator/call_session.py`: one live WebSocket call (`CallSession`), media/VAD/vision/banter/config handlers.
- `orchestrator/call_registry.py`: typed registry of active live calls (`CallRegistry`, exposed at `app.state.calls`).
- `orchestrator/conversation.py`: ephemeral vs saved SQLite conversation boundary and end-of-call dreaming (`Conversation`).
- `orchestrator/routes/`: HTTP routes, one module per area (`schemas.py` for request models).
- `orchestrator/services/`: shared objects (`AppServices`, `app.state.services`) and route/call helpers.
- `orchestrator/turn_manager.py`: one turn, from speech to reply audio and renderer frames.
- `orchestrator/tts_delivery.py`: unified `CustomVoice` delivery, Dumb AI & clone sampling resolution, and `build_tts_stream_kwargs`.
- `orchestrator/call_settings.py`: how saved, mode, and live settings combine.
- `orchestrator/vad.py`: Silero + Smart Turn speech detection, end of turn, adaptive barge-in.
- `orchestrator/decisions_vision.py` and `orchestrator/probes/default.json`: camera probes, cues, and semantic deixis.
- `orchestrator/decisions_audio.py`: live EmbeddingGemma 2 audio vocal probes overlapped with STT.
- `orchestrator/paralinguistic_voice.py`: fast acoustic whisper/pace/energy observer.
- `orchestrator/dreamer.py`: memory extraction after a call (with semantic skip dedup).
- `prompts.py`: system prompt assembly and mood-tag parsing.
- `ingest.py`: Workshop uploads: YuNet portrait crop, video display rotation, Silero speech-trimmed voice clip.
- `clients/heylook.py`, `clients/stt.py`, `clients/tts.py`, `clients/embeddings.py`: heylook API, audio clients, and local CUDA / ANE embedders.
- `renderer/server.py`, `renderer/connection.py`, `renderer/flashhead_backend.py`: face renderer and `RenderConnection`.
- `transport/webrtc.py`: WebRTC media (`h264_nvenc` + Opus AEC).
- `db/repository.py`, `db/admin_sql.py`, `db/migrations/`: SQLite WAL database (`200_v2_schema.sql`, `201_index_cleanup.sql`), sandboxed Admin SQL console, and blob store.
- `web/js/main.js`, `web/js/message_router.js`, `web/js/call.js`, `web/js/xray.js`, `web/js/workshop.js`, `web/js/admin_sql.js`, `web/js/crop_dialog.js`: browser client (`bun test tests/js/`).
