# Session Handoff

last updated: 2026-12-12

Onboarding brief for the next session working on `talking-head`. For system architecture and code
locations see [`SYSTEM_MAP.md`](SYSTEM_MAP.md); for invariants and deferred items see
[`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md); for guardrails and open hands-on todos see
[`AGENTS.md`](../AGENTS.md).

---

## 1. Current Verified State (`main`)

All planned structural foundation work (Steps 1–6), EmbeddingGemma 2 Phases 2A/2B, Speed Wave 1,
and the tuner/overlay audit are **complete and committed on `main`**.

### Recent Commit Arc (Oldest → Newest)
- `882da5e`, `1467294`: Reverted Grounding DINO portrait detector and Wespeaker second-voice
  speaker check (kept YuNet + manual **Adjust framing** `490e505`, plus Silero speech-trimmed
  voice clips and video display-rotation handling `f74689b`).
- `ffd1f96`: EmbeddingGemma 2 Phase 2B semantic visual & motion deixis probes
  (`orchestrator/decisions_vision.py`, `orchestrator/probes/default.json`, `turn_manager.py`).
- `0f48aa1`, `79e273e`: EmbeddingGemma 2 Phase 2A live audio vocal probes overlapped with STT
  (`orchestrator/decisions_audio.py`, `clients/embeddings.py`), enabled on RTX 4090 local CUDA
  by default with Mac CoreAI ANE failover.
- `f2f6786`, `f6ba9df`, `25112f9`: Speed Wave 1 & reliability — `P9` (`warm_cache` marks model
  warm), `P2` (warm/live thinking parity), `P1` (mid-call re-warm on prompt toggles), `P7`
  (WS-PTS barge-in emits `turn_aborted` + `renderer.abort()` before heylook HTTP cancels),
  `B11` (`client_playback_end_ms` playback-end gate snap), `P12` (turn-level `AudioDSPProcessor`),
  `P4` (FlashHead JPEG encoding & portrait crop outside `_gpu_lock`).
- `77e0acf`: Step 4 — extracted `CallRegistry` (`call_registry.py`), `Conversation`
  (`conversation.py`), and `CallSession` (`call_session.py`) out of `app.py` (2,407 → 633 lines);
  added `Repository.memories_revision` per-turn memory cache (`P12`).
- `1671e61`, `20f04cc`: Tuner, config overlay & `doctor.py` audit fixes (multi-turn retained-image
  vision APC probe, 16:9 `/image-plan`, pooled HTTP/2 TTS TTFA probe + cancel, empty `model = ""`
  unset handling, tier-scoped `config.tts.model` matching, Layer 1 legacy default override,
  cold-model `talking-head-check` sync).
- `14b2167`: Paired `heylook 2.0.417` live benchmarks committed under `bench/results/`.
- `f8b61f0`: Pruned 6 stale historical docs, folded Caddy/Authelia SSO into `README.md`,
  refreshed living docs.
- `a251701`: Step 6 (`D` list) — removed dead symbols, unused endpoints/handlers (`ptt_audio`,
  `/api/workshop/mirror`, `GET /api/workshop/guided/{id}`, `POST /api/characters/{id}/export`),
  collapsed 6 duplications, fixed stale docstrings.
- `1aa3db1`: Step 5A (`S6`) — added 5 capability flags + `cached_model_infos()` to `LLMClient`
  protocol; removed all 41 `isinstance(llm, HeylookMessagesClient)` checks across `orchestrator/`.
- `c4a84ca`: Step 5B (`S7`) — unified character identifier to DB `id` across backend and browser
  (preserving one-time `localStorage` slug lookup via `Repository.get_character`).
- `33d02ff`: Step 5C (`F4`) — `WebSocketRendererClient` auto-reconnect with face-config replay on
  both abrupt drops and graceful `1000/1001` closes, plus brief `send_audio_chunk` reconnect wait.
- `022554f`: Step 5D (`T3`) — `auto_dream_on_close` as the sole dream gate (`with_mock_mode()`
  defaults it to `False`).

### Verified Test Suite (at `022554f`)
- **Python (`pytest`)**: `549/549` passing (`0` failed, `0` skipped — 525 sandboxed + 23
  `test_bench.py`/`test_ingest_speech_trim_and_rotation.py` + 1 real-YuNet test in
  `test_ingest_face_detection.py`).
- **Browser JS (`bun test tests/js/`)**: `26/26` passing (82 `expect()` calls, ~16 ms).
- **Total**: `575/575` passing.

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
  ample VRAM headroom, ~16 GiB free when ComfyUI is unloaded).
- **Mac box (`heylook 2.0.417`, Apple M2 Ultra)**: serves LLM, STT, TTS, and ANE embedding
  failover (`embeddinggemma-2-ane`).
- **Latest `talking-head.tuned.toml` (gitignored, generated on `heylook 2.0.417`)**:
  - LLM: `Qwen4-35B-A3B-MLX-8bit-e4bit` (`warm_ttft_ms = 128.0 ms`, `57.3 tok/s`,
    `vision_ttft_ms = 586.6 ms`, `vision_followup_ttft_ms = 589.6 ms` with `1/2` cached images,
    `text_after_vision_ttft_ms = 154.3 ms` with `2/2` cached images, `thinking_penalty_ms = 747.4 ms`).
  - STT: `cohere-transcribe-2.0-nano_q8_ane`.
  - TTS: `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` (`tts_ttfa_ms = 129.1 ms`, `prefix_hit`, prosody on).
  - Measured overrides: `[orchestrator] first_chunk_min_chars = 40`, `vision_max_edge = 672`.
  - Explicit keys in local `talking-head.toml` always take precedence over `talking-head.tuned.toml`
    and are never overwritten by `talking-head-tune`.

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

## 4. Next Priorities (Pending Owner Input / Hands-On Work)

1. **Test suite cleanup & speedup (read-only audit complete; awaiting owner approval before editing)**:
   - A full 3-slice read-only audit of all 67 test files (~26k LOC) identified:
     - **Wall-clock bottleneck (~7.5 min → ~30–45 s possible)**: `MockHeylookClient` (`28 ms/word`),
       `MockTTSClient` (`15 ms/chunk`), `MockAvatarBackend` (`25 ms/frame` real-time sleep), and
       `RenderConnection` (`UNCONFIGURED_GRACE_S = 2.0 s`, `IDLE_TICK_S = 0.25 s`) cause almost all
       runtime; only `tests/test_bench.py::test_bench_replays_utterances_times_barge_in_and_writes_results`
       genuinely requires real-time mock pacing.
     - **Real test-hygiene bugs**: silent-pass `for _ in range(30)` loops without `else: raise` in
       `test_review_hardening.py`; global logger `propagate = False` leak in
       `test_logging_and_correlation.py:36-45`; un-restored `H264Encoder._encode_frame` patch in
       `test_review_hardening.py:364-377`; 18 unclosed `RenderConnection` task groups in
       `test_call_polish.py:89-108`; 34 obsolete `.__closure__` lookups across 9 test files that
       should use `app.state.services`.
     - **Prune/merge candidates**: ~20 redundant or theater tests across grab-bag files.
     - **Top real coverage gaps**: non-mock `doctor.py` checks, `WebRTCManager.handle_offer` /
       track lifecycle, `web/js/audio.js` WS-PTS scheduler, HTTP 401 / WS 4401 fail-closed auth
       under `TestClient`, cross-profile guided session 403 isolation, and `safe_extract_zip` bomb
       guards.
2. **Hands-on product / calibration items** (see [`AGENTS.md`](../AGENTS.md) and
   [`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md)):
   - Collect labeled webcam photos and run `talking_head.orchestrator.probe_calibration` to calibrate
     `src/talking_head/orchestrator/probes/default.json`.
   - Listen to the dumb voice on a character with an accented style text and decide whether
     blanking style text is worth losing the accent.
   - Verify phone video display-rotation handling on a real iPhone video upload.
   - Calibrate Workshop semantic ingest on real uploads before enabling
     `[vision] workshop_semantic_ingest`.
3. **Deferred perf candidates (`P5`, `P6`, `P8`, `P10`, `P11`)**:
   - Leave untouched unless live traces show an actual bottleneck (see `FOUNDATION_PLAN.md`).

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
