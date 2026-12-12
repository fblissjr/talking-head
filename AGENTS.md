# AGENTS.md

last updated: 2026-12-11

## TODO

- [ ] **Calibrate the camera probes on labeled photos.** The cut-offs in
  `src/talking_head/orchestrator/probes/default.json` are uncalibrated guesses, and the
  database keeps no camera frames to fit them from.
  1. Collect webcam shots into one folder per probe and option, for example
     `presence/away/`, `presence/present/`, `affect/smiling/`, `affect/neutral/`,
     `waving/yes/`, `waving/no/`. Choice probes use their option names
     (`gaze/at_camera/`, `gaze/looking_away/`); on/off probes use `yes/` and `no/`.
     A probe needs at least `MIN_PHOTOS_PER_SIDE` photos on each side
     (`src/talking_head/orchestrator/probe_calibration.py`), or it keeps its current numbers.
  2. With the stack stopped (the tool loads the embedder onto the GPU), run
     `.venv/bin/python -m talking_head.orchestrator.probe_calibration PHOTOS --out probes.json`.
  3. Read the per-cue report, then set `[vision] probe_catalog` to the output file.
