# AGENTS.md

last updated: 2026-12-12

Open todos, then where things live. The engineering backlog (bugs, latency items, refactor
steps, owner decisions) is in [`docs/FOUNDATION_PLAN.md`](docs/FOUNDATION_PLAN.md); this file
does not repeat it.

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
- [ ] **Listen to the dumb voice** on a character whose style text carries an accent, and
  decide whether losing the accent is worth the stronger dumb voice.
- [ ] **Owner decisions** listed at the end of `docs/FOUNDATION_PLAN.md` (unused routes).

## Where things live

**Docs**
- [`docs/SYSTEM_MAP.md`](docs/SYSTEM_MAP.md): how the system works today; where each feature's code is.
- [`docs/FOUNDATION_PLAN.md`](docs/FOUNDATION_PLAN.md): open issues and the order of work.
- [`README.md`](README.md): setup and running.
- Older design docs (`docs/ARCHITECTURE.md`, `docs/MASTER_ARCHITECTURE.md`,
  `docs/NEXT_STEPS.md`, `docs/WEBRTC_DESIGN.md`, `docs/HEYLOOK_*.md`) are history and may not
  match the code. Where they disagree, `SYSTEM_MAP.md` wins.

**Running and config**
- `run.sh`: `start` (renderer and orchestrator), `tune` (probe heylook, write `talking-head.tuned.toml`).
- `talking-head.toml`: the config. `src/talking_head/config.py`: every setting and its default.
- `scripts/setup_4090.sh`: renderer setup; `MODEL_STORE` keeps model weights outside the repo.
- `talking-head-check` (`src/talking_head/doctor.py`): checks the stack is reachable and healthy.
- `talking-head-cleanup` (`src/talking_head/db/cleanup.py`): lists stored media nothing uses
  (old upload videos, their audio, unchosen frames); `--delete` removes it.

**Measuring**
- `talking-head-bench` (`src/talking_head/bench.py`): plays recorded utterances through a live
  call; results in `bench/results/`. Compare runs only on the same heylook version.
- `talking-head-tune` (`src/talking_head/tuner.py`): measures heylook and writes the tuned overlay.
- `scripts/export_turn_telemetry.py`: per-turn timing out of the database.

**Code** (under `src/talking_head/` unless noted)
- `orchestrator/app.py`: builds the app; one live call is `ws_session`.
- `orchestrator/routes/`: HTTP routes, one module per area.
- `orchestrator/services/`: the shared objects and the helpers routes and calls both use.
- `orchestrator/turn_manager.py`: one turn, from speech to reply audio.
- `orchestrator/call_settings.py`: how saved, session and live settings combine.
- `orchestrator/vad.py`: speech detection, end of turn, barge-in.
- `orchestrator/decisions_vision.py` and `orchestrator/probes/default.json`: camera probes and cues.
- `orchestrator/dreamer.py`: memory extraction after a call.
- `prompts.py`: system prompt assembly.
- `ingest.py`, `portrait_detector.py`: Workshop uploads and the face their portraits are cropped around.
- `clients/heylook.py`, `clients/stt.py`, `clients/tts.py`, `clients/embeddings.py`: the heylook API and the embedders.
- `renderer/server.py`, `renderer/flashhead_backend.py`: the face renderer.
- `transport/webrtc.py`: WebRTC media.
- `db/repository.py`, `db/migrations/`: the database.
- `web/js/main.js` (message routing), `web/js/call.js`, `web/js/xray.js`, `web/js/workshop.js`: the browser client.
