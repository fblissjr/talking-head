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
  (`conversation.py`), and `CallSession` (`call_session.py`) out of `app.py` (2,407 → 637 lines;
  632 after Step 5/6 cleanup); added `Repository.memories_revision` per-turn memory cache (`P12`).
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
- `a574395`, `87c6147`, `70d5ee0`, `c7307e6`: Test suite speedup, hygiene, pruning & coverage —
  added `fast_mocks` fixture in `tests/conftest.py` (preserving real-time defaults for `--mock`
  CLI and `@pytest.mark.realtime_mocks` on `test_bench.py:70`), fixed silent-pass WS loops,
  global logger/codec leaks, 18 unclosed `RenderConnection` task groups, and dead assertions,
  pruned theater/strict-subset duplicate tests and replaced all 34 `.__closure__` hacks with
  `app.state.services`, and added coverage for non-mock `doctor.py` checks, fail-closed HTTP
  `401` / WS `4401` + IPv4-mapped IPv6 + cross-profile Guided Creator `403`, `safe_extract_zip`
  bomb/Finder guards, `WebRTCManager` offer/tracks/mic/callbacks, and `tests/js/audio.test.js`.
- `de37a07`, `2300461`: Independent release-verifier cleanup (removed 10 unused
  `HeylookMessagesClient` imports, hardened `WebSocketRendererClient` cancel-safety, fixed doc
  pointers) + stripped endpoint URLs from `bench.py` output (`_sanitize_backends`) and scrubbed
  all 7 tracked `bench/results/*.json` files.
- `3c38d32`: Local CUDA `LocalCudaEmbeddingGemma2` & `heylook v2.0.419–v2.0.422` parity —
  ported `trim_visual_padding` to PyTorch CUDA (unlocks unmasked FlashAttention-2 SDPA: `+7.2%`
  to `+8.9%` faster on RTX 4090, `0.99996+` cosine), wired `embedding_vision_tokens`, fixed
  silent `truncation=True` no-op with `max_length=8192` + length-sorted text chunking, added
  CUDA OOM cache recovery, EXIF orientation transpose, ST v6 `"pooling_mode"` string support,
  fixed cooperative HTTP `409` barge-in cancellations tripping 30 s cooldowns/failover, added
  `HeylookAneEmbeddingAdapter` cooldown recovery + joint multi-frame embed + native Swift
  schema keys, and aligned `thinking_budget_tokens: 0` explicit uncap sentinel across
  `app_presets.py`, `clients/heylook.py`, and `tuner.py`.

### Verified Test Suite (at `3c38d32`)
- **Python (`pytest`)**: `520/520` core tests passing in **29.3 s** (down from 7m 37s; `0` failed,
  `0` skipped), plus `30/30` real-time bench / real-Silero / real-YuNet tests (`550/550` total;
  `tests/test_bench.py` verified at `2300461`, Silero/YuNet verified at `c7307e6`).
- **Browser JS (`bun test tests/js/`)**: `29/29` passing across 6 files (100 `expect()` calls,
  ~20 ms, including `tests/js/audio.test.js`).
- **Total**: `579/579` passing.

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
- **Mac box (`heylook 2.0.422`, Apple M2 Ultra)**: serves LLM (fused-MoE MTP drafter + zero-sort
  `top_k`/`top_p`/`min_p` + mid-prefill abort cache retention), STT, TTS, and 10-bucket VisionANE
  embedding failover (`embeddinggemma-2-ane`).
- **Latest `talking-head.tuned.toml` (gitignored, generated on `heylook 2.0.422`)**:
  - LLM: `Qwen4-35B-A3B-MLX-8bit-e4bit` with `Qwen4-35B-A3B-MLX-8bit-mtp` (`warm_ttft_ms = 97.2 ms`,
    **`77.0 tok/s`**, `vision_ttft_ms = 477.3 ms`, `vision_followup_ttft_ms = 537.3 ms` with
    `1/2` cached images, `text_after_vision_ttft_ms = 119.8 ms` with `2/2` cached images,
    `thinking_penalty_ms = 436.8 ms`).
  - STT: `cohere-transcribe-2.0-nano_q8_ane`.
  - TTS: `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` (`tts_ttfa_ms = 141.5 ms`, `prefix_hit`, 8 prosody axes).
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

## 4. Next Priorities (Immediate Verification + Hands-On Calibration)

All foundation refactoring, EmbeddingGemma 2 Phase 2A/2B + CUDA padding trim, Speed Wave 1,
tuner/overlay audit (`heylook 2.0.422`), doc cleanup, and test-suite speedup/hardening are done.

1. **Immediate next step (when ready to bring the stack back up):**
   - Start the live stack on `3c38d32` (`./run.sh start`), run `.venv/bin/talking-head-check --config talking-head.toml --probe-tts` to verify `6/6 [OK]`, and run a `heylook 2.0.422` live benchmark (`talking-head-bench --config talking-head.toml --character dirk --repeat 3 --barge-in --label v20422-fused-moe`) to measure the end-to-end voice speedup from `77 tok/s` fused-MoE MTP.
   - Optional ear-test on `heylook 2.0.422`: all sampler regimes (`top_k=40` vs `0`, `top_p=0.92` vs `1.0`, `min_p=0.05`) are now zero-sort fast on 248K Qwen4, so any A/B is purely for spoken phrasing quality.
2. **Multimodal & Workshop hands-on calibrations** (see [`AGENTS.md`](../AGENTS.md) and
   [`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md)):
   - Collect labeled webcam photos and run `talking_head.orchestrator.probe_calibration` to
     calibrate the EmbeddingGemma 2 camera probe cutoffs in
     `src/talking_head/orchestrator/probes/default.json`.
   - Calibrate Workshop semantic portrait/voice ingest on real uploads before enabling
     `[vision] workshop_semantic_ingest`.
   - Verify phone video display-rotation handling on a real iPhone video upload.
   - Listen to dumb mode on an accented character and decide whether blanking style text is
     worth losing the accent.
3. **Optional later / deferred items:**
   - Optional `app_presets.py` simplification using `heylook v2.0.419+` `POST /v1/presets/sync` + `external_key` (non-urgent; current CRUD sync works cleanly).
   - Deferred perf candidates (`P5`, `P6`, `P8`, `P10`, `P11`): leave untouched unless live calls
     or traces show an actual bottleneck (see `FOUNDATION_PLAN.md`).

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
