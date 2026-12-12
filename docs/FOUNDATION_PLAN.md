# Open issues and the plan for a durable core

last updated: 2026-12-12

This doc lists every open issue found while fixing character switching, live tweaks and the
renderer face leak, plus a survey of the rest of the code. It then lays out how to rebuild the
core so new features add to it instead of patching around it, without making a turn slower.
For how the system works today, see [`SYSTEM_MAP.md`](SYSTEM_MAP.md).

Pointers use `path::symbol`, relative to `src/talking_head/` unless noted. Each issue carries
how it was established:

- **reproduced**: a script or test showed the behaviour;
- **read**: it was seen in the code;
- **inferred**: a conclusion from reading that nothing has confirmed yet.

## Goals and non-negotiables

1. **A turn is never slower than today, and quality is never traded for speed.**
   - Every stage of the refactor is checked against a recorded baseline (section M) before it
     lands.
   - Speed wins come from overlapping work, hoisting work out of the turn, or avoiding repeated
     work. They never come from smaller models, fewer vision tokens, looser end-of-turn
     detection or lower video quality.
2. **One owner per concept.** Each of these has exactly one place that decides it:
   settings, the voice, the face, the conversation boundary, and the character's identity.
3. **Failures are visible.** No background task dies silently. A failure is logged with a
   traceback, and the call degrades to a defined state.
4. **The call is testable without a browser or GPU,** through a constructor, not by digging
   objects out of closures.

## Already fixed in this round

| Commit | Fix |
|---|---|
| `9315d77` | Switching character starts a fresh history; the server starts a connection as the character the browser names |
| `0bfe350` | One path puts a character on a call; one conversation (session row and memory pass) per character |
| `e6871e2` | A new renderer connection never shows another call's face |
| `b3665ca` | Live tweaks survive Workshop saves and banter; the banter guest is never saved as the active character |
| `24549db` | A failing renderer request is logged and the connection keeps going |
| `76fc083` | Re-selecting the current character keeps tweaks; hang-up always closes the conversation and runs the memory pass |
| `76dd642` | The browser actually stores the active character: `web/js/storage.js` dropped keys missing from its allowlist, so `9315d77`'s browser half never worked |

## Open issues

### B. Behaviour bugs

| # | Issue | Evidence | Pointer |
|---|---|---|---|
| B1 | Turning dumb mode off doesn't stick. The next reload of the same character (Workshop save, banter restore, re-select) turns it back on, because the saved value and the session choice are combined with OR. Turning it *on* is meant to carry across character switches: the call-screen button applies to any character, and `tests/test_review_hardening.py::test_dumb_mode_modifies_prompt_and_llm_runtime_knobs` pins that. | reproduced | `app.py::ws_session` (`session_dumb_override`, `_set_character_state`) |
| B2 | Dumb mode raises temperature to a floor even when the caller set a temperature on purpose. | read | `turn_manager.py::TurnManager._run_turn` (the `eff_temperature` block) |
| B3 | Dumb mode changes only the LLM side; the voice is unchanged. The intent is "dumb in both TTS and LLM". | read | `prompts.py::build_system_prompt`; nothing in `_tts_target` reads it |
| B4 | The memory pass reads only voice, text and push-to-talk turns with non-empty caller text, so banter and proactive-vision turns never produce memories. Proactive turns are stored with empty caller text, so adding their trigger kind alone would change nothing. Recommendation: keep both excluded (banter is two characters talking; a proactive turn only yields caller facts once the caller answers in a normal turn). | read | `db/repository.py::list_undreamed_turns` |
| B5 | TTS prosody overrides are not re-sanitised when the TTS model changes, so axes the new model doesn't support stay set. | read | `set_config` handler, `tts_model` branch |
| B6 | On "New conversation", the browser redraws the welcome with the old persona before `config_updated` arrives. | read | `web/js/main.js` (`history_cleared` handler) |
| B7 | The memory cap at turn time is a literal copy of `prompts.py::MAX_MEMORY_FACTS`. | read | `app.py::_memories_for_turn` |
| B8 | Turn `seq_num` keeps counting across rotated session rows instead of restarting per conversation. Cosmetic in the database. | read | `app.py::_begin_conversation` |
| B9 | With the avatar talking, some interruptions at a typical caller level never register, and others register only after the caller has been speaking for a while. During playback a frame counts toward barge-in only above `rms_threshold * barge_in_rms_multiplier`, and the bench clips sit near that line at the level real callers speak (their `caller_acoustics.rms_db` in this database's turns). The gate exists to keep open-speaker echo from interrupting the avatar, so lowering it is a trade-off, not a fix. | reproduced by the bench, every repeat (`bench/results/2026-12-11-0534982-bench-baseline.json`, `barge_in` trials with status `not_interrupted` or a long `barge_in_to_abort_ms`) | `orchestrator/vad.py` (the `speaking_playback` branch), `config.py::VADConfig` |
| B10 | An interruption that takes a while to register loses its first words: speech below the barge-in gate only goes to the look-back buffer (`pre_roll_ms`), so whatever came earlier is not in the transcript. In the bench, "Can you explain..." arrives as "Explain..." and "Okay, give me..." as "Give me...". | reproduced (bench turns' `user_text` after the slow barge-ins) | `orchestrator/vad.py` (`_barge_in_chunks`, `_append_pre_roll`) |
| B11 | After the avatar stops, its own last syllables can start a turn: the strict barge-in gate stays on only until the server's estimate of playback end plus `barge_in_grace_ms`, and that estimate (`turn_manager.py::on_renderer_frame`, `_ws_playback_end_s`) counts frames as playing the moment they are sent, ignoring the client's audio buffer and microphone delay. Seen once, with simulated leak: a 1.2 s clip starting as playback ended, transcribed as nothing. A tail that transcribes as words would get a reply. Fix: the client reports when its playback actually ends, and the gate follows that. | seen once in a `--echo-db -20` run (empty transcript `th-a20b5b09e1`); not seen at `-10` | `orchestrator/turn_manager.py::is_audio_playing`, `web/js/audio.js` |

Changed (B9, B10): `orchestrator/vad.py` holds a look-back from where the plain detector first
heard speech (`VADConfig.barge_in_lookback_ms`, closed by a pause longer than
`barge_in_onset_hold_ms`), and learns the speaker leak from playback nobody interrupted, lowering
the barge-in level toward it (`barge_in_adaptive`, `barge_in_echo_margin`) but never above today's
level or below `rms_threshold`. Tests: `tests/test_barge_in_lookback.py`.
Measured on heylook `2.0.416`, old code against new: every barge-in now registers (two never did
before), the slow ones are faster, and "Can you explain..." / "Okay, give me..." arrive whole;
turn latency is unchanged (`bench/results/2026-12-12-fe48098-bench-before-b9b10.json` against
`2026-12-12-72672c2-bench-after-b9b10.json`). With simulated speaker leak
(`2026-12-12-72672c2-bench-after-b9b10-echo-20.json`, `-echo-10.json`) the avatar never
interrupted itself; with the louder leak the learned level rises and barge-in falls back to
about the old behaviour, by design. Still open: "Thanks, that's all..." sometimes loses
"Thanks", which plain turns also do, so the cause is not shown to be barge-in.

B9 and B10 share a cause and want one fix: while the avatar talks, keep the caller's audio
from the point the normal (non-barge) detector would have called it speech, and decide barge-in
on more than level alone (for example the level relative to what the avatar is playing, which
the server knows). Measure with the bench's barge-in trials before and after.

Fixed: B1 to B3 and B5 by step 2 (settings layers); B6 to B8 directly, tests in
`tests/test_background_failures.py` (B8) and `tests/js/` (B6/T4); B11 in `f6ba9df`
(`TurnManager.record_client_timing("client_playback_end_ms")` snaps `_ws_playback_end_s`,
tests in `tests/test_barge_in_and_playback_gate.py`). B4 is a decision, not a bug.

### F. Silent failures

These are background tasks whose errors leave no trace at the default log level.

| # | Where | What is lost | Evidence |
|---|---|---|---|
| F1 | `app.py::_vision_worker` | `process_frame` errors are logged at DEBUG. An error after it (emit, `renderer.configure`, a proactive turn) kills the task, which is re-created on the next frame with no log. | read; the "never retrieved" behaviour is inferred |
| F2 | `app.py::_run_banter_relay` | Non-cancellation errors escape a task nobody awaits. | inferred |
| F3 | `TurnManager._run_turn` and `_run_system_prewarm` (memories provider) | A failed memory read runs the turn without memories. It is logged at DEBUG in one place and not at all in the other. | read |
| F4 | `clients/renderer_client.py::WebSocketRendererClient._recv_loop` | Any error logs one warning and ends the loop. After that the call gets no frames. | read |
| F5 | `turn_manager.py` (`on_before_turn_start`), `dreamer.py::MemoryDreamer.abort_active` | A failed dream abort, logged at DEBUG, can leave a dream holding heylook's generation slot during a live turn. | inferred |
| F6 | `app.py` (`_bg_dream`, reflex-pose revert, `_warm_vision_bg`), `services/live_sessions.py` (`_broadcast`), `decisions_vision.py` (`_safe_align_jpeg`, motion embed) | DEBUG only. | read |

Fixed ahead of step 4: `background.py` holds `spawn` (a fire-and-forget task with a kept
reference and its failure logged with a traceback) and `ThrottledWarning` (per-frame paths:
the first failure in full, then one line per interval with a count). Every site above uses one
of them, at WARNING or above. F4 also isolates each renderer message, so one bad message or
callback costs that message only, and a lost renderer connection is logged as an error; it
does not reconnect, which belongs to step 3's `RenderConnection`. Tests:
`tests/test_background_failures.py`.

### S. Structure

| # | Issue | Why it matters | Pointer |
|---|---|---|---|
| S1 | The whole call is one closure. Pyright reports it as too complex to analyse. Call state is closure variables plus untyped dicts. | The most important code is unchecked. Every change risks a variable captured at the wrong time. Tests reach in with `_find_closure_obj` and `_closure_values`. | `app.py::ws_session` |
| S2 | In-call settings live in several places, each with its own survival rules: persona fields in `session_overrides`, live controls in `LIVE_OVERRIDE_KEYS`, dumb mode in `session_dumb_override`, and copies on `TurnManager`. | B1 and most of this round's fixes came from this split. | `app.py`; `turn_manager.py::TurnManager.__init__` |
| S3 | The voice has two sources of truth: `manager.tts_voice` if set, otherwise `persona.voice`. | Clearing an override could fall back to a voice the TTS server doesn't offer. | `TurnManager.effective_voice` |
| S4 | *(Fixed: `renderer/connection.py::RenderConnection` is the one connection; the server and `InProcessRendererClient` both use it, so `--mock` and the tests get the face rule and the keep-going worker. `tests/test_render_connection.py`.)* | | |
| S5 | *(Fixed at the connection: every render call from a `RenderConnection` names its face, including speech that arrives before any configure, which now takes the startup face. The backends' own current-face fields (`flashhead_backend.py::_active_pose_key`) remain as the record of which face is loaded on the GPU; no connection reads them. Making `pose_key` a required argument in `renderer/base.py` would enforce this in the type and is left for the cleanup step.)* | | `renderer/connection.py::RenderConnection._handle`, `tests/test_render_connection.py` |
| S6 | The LLM client interface doesn't match what the app calls. The orchestrator checks for the concrete heylook class in many places and calls methods the interface doesn't declare. | Mock runs skip real code paths. This accounts for most existing Pyright errors. | `grep -rc "isinstance(llm, HeylookMessagesClient)" src/talking_head/orchestrator` |
| S7 | Characters have several identifiers: persona id is the slug, the session uses the database id, built-ins use their dict key. The browser stores the slug as `active_character`. | Every comparison must remember to accept either. No bug found yet. When the database id becomes the only identifier, keep a one-time slug fallback, or browsers that remembered a slug start as the default character. | `app.py::_load_character`, `web/js/main.js` |
| S8 | `set_config` is one long chain of `if "key" in msg` branches covering samplers, vision, voice, character, audio and debug flags. | Adding a setting means finding the right spot in that chain and remembering its survival rule (S2). | `app.py::ws_session`, `set_config` handler |
| S9 | The browser dispatches every server message in one large switch, with no tests. | B6-style ordering bugs are invisible. | `web/js/main.js` |

### T. Tests

| # | Issue | Pointer |
|---|---|---|
| T1 | WebSocket tests loop on `receive_json()` with no time limit, so a regression hangs the suite instead of failing it. | e.g. `tests/test_character_switch_session.py` |
| T2 | Tests pull objects out of app closures because there is no seam. | `tests/test_polish_dreaming_and_bugfixes.py::_find_closure_obj` |
| T3 | The memory-pass test flips `cfg.heylook.backend` to get past a `!= "mock"` gate. A config flag for dreaming would be clearer. | `tests/test_character_switch_session.py` |
| T4 | No browser tests. `web/js/storage.js` dropped a key for a whole round of fixes before anyone noticed. | `web/js/` |

### D. Dead, duplicated or half-finished code

Each was checked with `grep -rw` over `src/` and `web/`.

- **Dead:**
  - `prompts.py::DEFAULT_PROSODY_AXES`
  - `vision_geometry.py::estimate_vision_tokens`
  - `paralinguistic_voice.py` (`turns_seen`, `baseline_f0_hz` properties)
  - `decisions_vision.py::DecisionsVisionObserver.observe_frame` (no external caller)
  - the `"auto"` branch in `doctor.py::check_vision`, which `VisionConfig.classifier_backend` can never hold
- **Unused by the UI:**
  - the `ptt_audio` message handler (the browser sends `ptt_start` and `ptt_end`)
  - the routes `/api/profile`, `/api/workshop/mirror`, `GET /api/workshop/guided/{id}` and
    `POST /api/characters/{id}/export`

  Some may be used by scripts. Decide each before deleting. `/api/status` and
  `/api/characters/{id}/dream-jobs` are kept: `bench.py` uses them.
- **Write-only:**
  - The ingest stage cache: `ingest_jobs` and `ingest_artifacts` are written but never read, so a re-upload re-extracts.
  - The `ingest_jobs.stage` CHECK allows stages that are never written.
  - `derived_caches.status='stale'` is never used. (`character_memories.superseded_by_id` is now
    written and read by semantic memory dedup, `repository.py::supersede_memory`.)
- **Duplicated:**
  - the video-burst alignment code (`decisions_vision.py` twice, `turn_manager.py` once)
  - XML tag extraction (`guided_creator.py::_extract_tag` and `ingest.py::parse_cocreator_tags`, which isn't ingest code)
  - the Smart Turn loader checks in `vad.py` (twice)
  - the linear resampler in `audio_utils.py` (twice)
  - the "refresh model info, swallow errors" block, repeated across `app.py`, `routes/` and
    `services/`
  - `_AUDIO_ENV_PRESETS["speakers"]` restates the `VADConfig` defaults by hand
  - the memory assembly copied between `_run_system_prewarm` and `_run_turn`. The two must stay byte-identical, so a copy is a latency hazard.
  - the banter restore sets `manager.tts_model` again right after `_set_character_state` has set it from the same snapshot (`app.py::ws_session`, banter `finally`). Harmless; it goes away with the settings layers.
- **Stale docstrings:**
  - The `dreamer.py` docstring promises dreams "on idle"; only manual and session-close triggers exist.
  - The `prompts.py` module docstring lists fewer layers than `build_system_prompt` builds.
- **Vestigial backend:** *(Retired 2026-12-11: MuseTalk 1.5 backend, `prep_avatar.py`, config keys, and setup target were removed; `_pushd` moved into `flashhead_backend.py` and YuNet moved to `models/yunet` -> `$MODEL_STORE/opencv_yunet`.)*
- **Not configurable:** the `DecisionsVisionObserver` heartbeat, cooldown and smoothing, and all `ParalinguisticVoiceObserver` thresholds are hard-coded.

### P. Latency and performance

Except where the evidence says reproduced, none of these has been measured yet, so each is a
candidate to confirm with the harness in section M before changing anything.

| # | Finding | Effect on a turn | Evidence | Pointer |
|---|---|---|---|---|
| P1 | A mid-call change to the system prompt is never re-warmed. Camera on or off, dumb mode, expressive voice, a TTS model change, or a new memory all change it, but `schedule_system_prewarm` refuses once history exists. | The next turn pays a full prompt re-read on heylook. | read | `TurnManager.schedule_system_prewarm` |
| P2 | `warm_cache` takes thinking and reasoning settings from config, not from the session (dumb mode, X-Ray toggles). | If those change the chat template, warm and live diverge and the warm is wasted. | inferred | `HeylookMessagesClient.warm_cache` vs `TurnManager._run_turn` |
| P3 | The first frame waits for one full FlashHead audio slice, and TTS runs one clause at a time. | If the first clause is shorter than a slice, the first frame waits for the second clause's TTS round trip. The chunk tuner doesn't know about the slice. *(Checked 2026-12-11, not worth doing as written: the tuned first clause (`first_chunk_min_chars` in the tuned overlay) is longer than one slice, and heylook's TTS runs well ahead of playback (its speech log shows each clause ready before the previous one finishes playing), so overlapping the next clause changes nothing the caller hears. The first-audio-to-first-frame wait is the first slice streaming in plus FlashHead compute; the levers there are a shorter first slice in FlashHead or faster TTS first audio.)* | inferred | `FlashHeadLiteBackend.render_audio_chunk`, `tts_and_render_worker`, `tuner.py::tune_chunker_from_tps` |
| P4 | JPEG encoding of every frame happens inside the GPU lock. | Holds the GPU while the CPU encodes; a bake or another call waits longer. | read | `FlashHeadLiteBackend._infer_pose_chunk_sync` |
| P5 | On the WebRTC path the renderer encodes JPEG, then the orchestrator decodes it back to RGB and converts to YUV, on its event loop. The JPEG round trip exists only because the loopback protocol was built for the WS fallback. | CPU on the loop that also runs VAD, SSE parsing and aborts. A lossy step before H.264. | read | `MediaSyncBridge.push_frame`, `AvatarVideoTrack.recv` |
| P6 | Silero and Smart Turn inference, the DSP graph, and WebRTC frame work all run on the orchestrator's event loop. | Tail latency rises under load *(inferred)*. | read | `vad.py`, `audio_dsp.py`, `transport/webrtc.py` |
| P7 | Barge-in in WS-PTS mode: the browser stops audio only on `turn_aborted`. That event waits for the heylook `DELETE`s, task teardown and the database write. | Audio keeps playing after the caller interrupts. WebRTC is fine because `bridge.abort()` runs first. | read | `TurnManager.abort_active_turn` |
| P8 | Every emit, including each `llm_text` delta and each WS-PTS frame, is awaited under one WebSocket send lock. | A slow browser back-pressures LLM parsing and TTS. | inferred | `app.py::ws_session` (`emit`) |
| P9 | `ensure_model_loaded` still issues a metrics request on the first turn after a successful prewarm, because the warm doesn't mark the model as loaded. | One extra LAN round trip on the first turn of each model. | read | `HeylookMessagesClient.ensure_model_loaded`, `warm_cache` |
| P10 | heylook is reached over HTTPS. After the keep-alive expiry, the next turn pays a new TCP and TLS handshake. Nothing keeps the connection warm during long pauses. | An extra handshake on the first turn after a pause. | inferred | `clients/heylook.py::build_http_async_client` (`DEFAULT_HTTP_KEEPALIVE_EXPIRY_S`) |
| P11 | Every request re-serialises the full history, retained media and the portrait. | LAN bytes and JSON work grow with the call. heylook's prompt cache saves recompute, not transfer. | read | `clients/heylook.py::build_messages_payload` |
| P12 | Per-turn work that only changes when settings change: the memory read (synchronous SQLite on the loop), the system prompt build, and a new DSP graph per clause. | Small each, but all on the critical path. | read | `app.py::_memories_for_turn`, `TurnManager._run_turn`, `AudioDSPProcessor` |
| P14 | The end-of-turn model treats some complete questions as unfinished, so the caller waits the full `max_incomplete_silence_ms` before the turn starts. In the bench, "Do you remember what we were just talking about?" does this in every repeat. *(Checked 2026-12-11: our features match the reference Whisper extractor with left padding exactly, and that setup separates finished questions from ones cut at a pause; right padding and waveform normalization do not help. So the model itself scores this synthetic question as unfinished; it is not a preprocessing bug. The only lever is `max_incomplete_silence_ms`, which trades against cutting off callers who pause. Decide on real calls: `turn_metrics.vad_endpoint_ms` now records the wait, and so far only bench turns have it.)* | That turn starts later than the others by most of the timeout. | reproduced (`vad_endpoint_ms` of utterance `06` in `bench/results/2026-12-11-0534982-bench-baseline.json`) | `orchestrator/vad.py` (Smart Turn), `config.py::VADConfig.smart_turn_threshold` |
| P13 | Measurement gaps: nothing measured end-of-turn wait, browser display time or playback end, and telemetry reported averages only. Addressed by step 2b. | You couldn't see the waits callers actually feel. | read | `protocol.py::TurnMetrics`, `telemetry.py` |

### X. Docs drift

The table at the end of [`SYSTEM_MAP.md`](SYSTEM_MAP.md#status-of-the-other-docs) lists it. In
short: `README.md` is current with gaps, `MASTER_ARCHITECTURE.md` is mixed, and the other docs
in `docs/` are historical plans. Mark them as historical rather than keeping them in sync.

## The target core

Most items above are symptoms of four missing pieces. Building those pieces removes whole
classes of issues instead of patching each one.

### 1. Call settings: layered and resolved in one place

New module `orchestrator/call_settings.py`, pure functions with no I/O.

```
CharacterSettings        what the Workshop saved (a typed view of LoadedCharacter)
  + ModeLayers           dumb mode, later other presets: each a partial settings object
  + CallOverrides        every in-call change, one typed object, every field optional
  + ModelCaps            what the active LLM and TTS models support
  = ResolvedSettings     immutable; everything a turn needs
       .system_prompt          built once per change, not per turn
       .prompt_signature       hash of everything that shapes the LLM prefix
       .llm                    temperature, samplers, thinking, steering
       .voice                  voice, TTS model, style text, prosody, speed, pitch, effect
       .portrait_key
```

- **Survival rules, decided once:**
  - Switching character clears `CallOverrides`.
  - Reloading the same character (Workshop save, banter restore, re-select) keeps it.
  - "New conversation" keeps it.
  - Call-wide modes are separate from `CallOverrides` and survive switches. Dumb mode is
    one: not set (each character uses its saved setting), on (every character), or off
    (no character).

  This replaces the special cases spread through `app.py` and fixes S2 and B1 by construction.
- **Dumb mode becomes a layer.** Its LLM part is the prompt add-on and sampler changes. Its
  voice part follows the capability split `TurnManager.effective_tts_instruct` already uses (B3):
  - On TTS models that support prosody, the dumb voice is a prosody nudge, plus pace or pitch
    through the DSP if chosen. While dumb mode is on, its prosody counts as an active mood in
    `TurnManager.effective_tts_instruct`, so the style text is blanked on every turn. heylook
    caps prosody lower when style text is stacked on it (heylookitsanllm
    `src/heylook_llm/audio_runtime.py`, `DEFAULT_PROSODY_STACKED_INSTRUCT_MAX_REL_NORM` vs
    `DEFAULT_PROSODY_MAX_REL_NORM`), so keeping a standing style cue would make the dumb voice
    weak on neutral turns. Both prefix variants stay cached (`TalkerPrefixCache` there), so
    blanking costs no cache churn. The cost is that a character's style direction, such as an
    accent cue, drops while dumb mode is on. Check by ear on a character whose style text
    carries an accent before settling it.
  - Mode and mood changes never edit the style text itself: a style-text change costs a TTS
    prefix-cache miss where a prosody change doesn't (heylookitsanllm
    `docs/sampling_and_steering_recipes.md`).
  - On models with style text but no prosody, a dumb style cue is appended instead.
  - Cloned and built-in voices are treated alike. On CustomVoice checkpoints with a speaker
    encoder, cloned voices accept both (heylookitsanllm `docs/frontend_v3_spec.md`,
    `POST /v1/audio/speech`), so `ModelCaps` is the only gate.
  - A temperature the caller set wins over the mode's floor (B2).
  - Voice parts the model can't use are dropped by `ModelCaps`, not by scattered checks.
- **One voice field.** The `TurnManager` stops holding its own copies of persona, voice, dumb
  mode and temperature. It reads `ResolvedSettings`, and the per-turn mood is applied on top
  of `.voice` at turn time, as today (S3).
- **Latency benefits:**
  - The system prompt and memories are computed when settings or memories change, not on
    every turn (P12). That makes the prompt byte-stable by construction.
  - When `prompt_signature` changes mid-call, the session schedules a background warm of
    [new system prompt + current history] (P1). The warm takes its thinking settings from
    `ResolvedSettings.llm`, so warm and live always match (P2).
- **Tests:** settings become plain unit tests, for example "dumb on, the caller set
  temperature, the character is re-saved, the TTS model changes".

### 2. CallSession, Conversation, CallRegistry

New module `orchestrator/call_session.py`.

- **`CallSession`:** one per browser connection. It owns:
  - the `TurnManager`, the renderer connection, the end-of-turn detector and the media bridge;
  - the settings layers and the current `Conversation`.

  Each message type gets one method. `set_config` splits into grouped handlers (character,
  voice, sampling, vision, audio, debug), each producing a `CallOverrides` patch (S1, S8).
- **`Conversation`:** holds the session row, turn counters and seq numbers (B8). It closes
  with the memory pass the same way whatever ends it: a switch, "New conversation", hang-up or
  shutdown. Banter turns are recorded under the speaker's own conversation, so whatever is
  decided for B4 applies per character.
- **`CallRegistry`:** replaces the `active_sessions` dict of dicts with typed methods, such as
  "refresh character X on every call that has it", "attach WebRTC" and "apply tuned settings".
- **Shared services:** repository, blob store, LLM client, config and memory extraction are
  passed in, not captured from `create_orchestrator_app`. So tests build a `CallSession`
  directly (T2).
- **Background tasks:** every one goes through one helper. It names the task, logs any
  failure with a traceback, and says what state the call falls back to (F1 to F6). The helper
  exists (`background.py::spawn`); `CallSession` adopts it for the tasks it owns.

### 3. Renderer: one connection class, and every request names its face

- **`RenderConnection`:** one class used by both `renderer/server.py` and
  `InProcessRendererClient`. It owns the face rule (no frame before a face is assigned), the
  one-request-at-a-time worker that logs failures and continues, the idle loop and the
  idle-clip sync (S4).
- **Required faces:** every backend render call takes the face key as a required argument.
  FlashHead keeps its single loaded face as a private cache and switches on demand under the
  GPU lock. Nothing outside the backend can see "the current face", so the face leak can't
  return (S5).
- **Frame encoding:** move JPEG encoding out of the GPU lock first (P4). Only if the harness
  shows the JPEG round trip on the WebRTC path matters (P5), add a second loopback format:
  binary WebSocket messages in the encoder's planar YUV format, with JPEG kept for WS-PTS.
  Raw frames inside the current JSON text messages would cost more than JPEG does.
- **Backend contract:** *(Done 2026-12-11: MuseTalk was retired and `_pushd` moved into `flashhead_backend.py`.)*

### 4. One LLM client contract, and one character identifier

- **`LLMClient` protocol:** declares what the app uses (streaming, warm, abort, model catalog,
  presets, capabilities). The mock implements all of it, and the `isinstance` checks go away
  (S6). Capabilities are data, not class checks.
- **One identifier:** the database id is used for the persona id, the session, the browser
  and renderer face keys. Slugs are for display. Built-ins already have an id equal to their
  key (S7).

## Performance plan

### M. Measure first

The refactor and every speed change are gated on the same measurements.

1. **Complete the metrics (P13):**
   - The browser reports when the first spoken frame is *displayed* and when playback ends,
     using the turn id it already receives.
   - The orchestrator records the end-of-turn wait (from VAD speech end to `utterance_ready`).
   - `summarize_turns` reports percentiles alongside averages.
2. **A replay harness:** a `talking-head-bench` command that plays recorded utterances into a
   real call through the WebSocket audio path, against the live heylook and renderer.
   - It writes one dated results file per run, with the commit, the config overlay, and the
     heylook and renderer versions.
   - Those files are the only place measured numbers live. Docs point at them.
3. **The gate:** each refactor stage replays the same set and must not regress first-frame
   time or barge-in silence time beyond run-to-run noise. That noise is itself measured by
   repeating the baseline run.

### Speed work, in order of expected value

Each item is overlap or avoided work, so quality is unchanged. Each is verified with the
harness.

| Order | Change | Addresses | Quality risk |
|---|---|---|---|
| 1 | Re-warm on `prompt_signature` change, using the session's thinking settings | P1, P2 | none: same prompt, warmed earlier |
| 2 | Barge-in order: `bridge.abort()`, then `renderer.abort` and `turn_aborted`, then the heylook aborts and persistence | P7 | none |
| 3 | Start the next clause's TTS request while the current one streams, with output kept in order and barge-in cancelling every queued request through the existing per-turn request-id prefix. Making the tuner aware of the renderer slice is secondary: raising the first-clause minimum mostly moves the wait upstream to the LLM. | P3 | none if clause boundaries stay at punctuation |
| 4 | First move JPEG encoding out of the GPU lock (low risk). Only if the harness shows the encode-decode round trip matters: send WebRTC-path frames as binary WebSocket messages in the encoder's planar YUV format. Raw frames inside the current JSON text protocol would cost more than JPEG. | P4, P5 | positive: one fewer lossy step |
| 5 | Hoist per-turn work into `ResolvedSettings` and a memory cache invalidated on write | P12 | none |
| 6 | Move VAD inference and WebRTC frame conversion off the event loop if the harness shows loop stalls | P6 | none |
| 7 | Coalesce `llm_text` deltas and decouple UI emits from media emits | P8 | none |
| 8 | Skip the redundant model-loaded check after a warm; keep the heylook connection alive during long pauses | P9, P10 | none |
| 9 | Investigate media re-transfer per request with heylook (content-addressed media references) | P11 | needs heylook support; separate project |

### Latency invariants the refactor must keep

These already work and are easy to break. Each one gets a test before the code around it
moves.

1. **The system prompt is byte-identical across turns** while settings are unchanged.
   `build_system_prompt` keeps its layer order, and the warm and live paths share one
   computation.
2. **History trims in blocks,** not one message per turn (`TurnManager._trim_history`). Cue
   lines stay in the user message, never the system prompt. Older images are re-sent in
   place.
3. **The heylook HTTP client is per process.** STT and TTS share it.
4. **The end-of-turn ONNX sessions and the decoded idle-clip cache stay process-wide.**
5. **Fire-and-forget stays fire-and-forget:** prewarm, speculative warm, idle-clip decode, the
   vision worker, the memory pass and the caption clock. None of them is awaited on the turn
   path.
6. **`bridge.abort()` runs before any network abort.**
7. **`_turn_t0` and `llm_t0` don't move.** If they must, old telemetry gets a marker so
   history stays comparable.
8. **NVENC stays the encoder,** and `torch.compile` warmup keeps both chunk shapes warm.
9. **The TTS style text is either the character's own or blank,** never rewritten per turn
   unless the caller edits it. Per-turn mood and mode changes go through prosody, which keeps
   heylook's TTS prefix cache hot.

## Order of work

Each step is its own commit, and the full suite passes at every step. The settings layers
fix live bugs and are pure Python, so they don't wait for the bench. The speed work and the
renderer and `CallSession` moves do.

1. **Test safety net** *(done)*: a per-test timeout through `pytest-timeout`
   (`pyproject.toml`, `[tool.pytest.ini_options]` `timeout`) in place of a per-call helper (T1); a test that the system prompt is
   byte-identical across turns while settings are unchanged
   (`tests/test_prompt_prefix_stability.py`); and a baseline export of recorded turn
   telemetry (`scripts/export_turn_telemetry.py`, first record
   `bench/results/2026-12-11-7bc0cad-baseline.json`). No behaviour change.
2. **Settings layers** *(done, except as noted)*: `call_settings.py` with unit tests
   (`tests/test_call_settings.py`), and dumb mode as a call-wide mode with a voice part (B1,
   B2, B3, B5, S2, S3). Remaining: the TurnManager still holds its own copies of the resolved
   values, which `app.py::ws_session` hands over through `_apply_resolved`; taking a
   `ResolvedSettings` object directly belongs with step 4.
   To check against the step 1 baseline after real calls on this code: export again with
   `--since` set to the deploy time and compare cache outcome and first-token time.
2b. **Measurement** *(built; baseline recorded)*: the end-of-turn wait, delivery
   and browser timings per turn (`protocol.py::TurnMetrics`, migration
   `006_delivery_metrics.sql`, `web/js/turn_timing.js`); percentiles in
   `telemetry.py::latency_summary`; and `talking-head-bench` (`bench.py`, tests in
   `tests/test_bench.py` and `tests/test_turn_delivery_metrics.py`). Remaining, on the live
   rig: build the utterance set (`talking-head-bench --synthesize`, from
   `bench/utterances.txt`), then run with `--repeat` and `--barge-in` to record the baseline
   and its run-to-run noise. The bench drives the WS-PTS path; WebRTC delivery is covered by
   the per-turn telemetry from real calls. Everything below is gated on that baseline. Then
   speed items 1 and 5.
   Baseline: `bench/results/2026-12-11-0534982-bench-baseline.json`, on heylook `2.0.404`
   (recorded in the file; compare only against runs on the same heylook version). It found
   B9, B10 and P14. Its replies cut at the spoken-length cap lack a cache outcome; that gap was
   closed right after the run (the turn now reads heylook's usage after the abort), so later
   runs have it.
   Step 3 is done. P14 and P3 were checked and need no code change (see their rows). Next:
   step 4. B9 and B10 are done and measured (see B9 above).
3. **Renderer:** `RenderConnection` and required face keys (S4, S5).
   Then speed items 3 and 4. This step stays out of `app.py`, so it can run alongside other
   work.
4. **`CallSession`:** *(Done 2026-12-12)*: HTTP routes in `orchestrator/routes/`, shared
   helpers in `orchestrator/services/`, typed `CallRegistry` (`orchestrator/call_registry.py`),
   `Conversation` (`orchestrator/conversation.py`), and `CallSession`
   (`orchestrator/call_session.py`, reducing `app.py` to 637 lines; S1, S8, T2) landed in
   `77e0acf`. Alongside it: Phase 2B semantic deixis (`ffd1f96`), Phase 2A live audio Decisions
   probes on the RTX 4090 CUDA audio tower with Mac ANE failover (`0f48aa1`, `79e273e`), speed
   items P1/P2/P9 (`f2f6786`), P7/B11/P12 DSP (`f6ba9df`), P4 FlashHead lock-free JPEG/crop
   (`25112f9`), P12 memory-revision caching (`77e0acf`), and tuner/config overlay audit fixes
   (`1671e61`). Benchmarked on `heylook 2.0.417` (`bench/results/2026-12-12-cb093cf-bench-before-app-split.json`
   against `bench/results/2026-12-12-77e0acf-bench-after-split-2ab-perf.json`): zero turn-latency
   regression (`speech_end_to_first_frame_ms` p50 `2227.4 -> 2219.7 ms`, p90 `3420.6 -> 3343.5 ms`),
   and WS-PTS `barge_in_to_last_old_frame_ms` dropped from `866.0` to `485.6 ms` mean
   (`p90 1929.2 -> 1151.1 ms`).
   Remaining speed items if future traces show need: P5/P6 (WebRTC binary YUV / VAD off loop),
   P8 (WS emit coalescing), P10 (keepalive), P11 (content-addressed media refs).
5. **Contracts:** the `LLMClient` protocol and one character identifier (S6, S7).
6. **Cleanup:** the D list and the docs-drift fixes (MuseTalk retired).

Left out on purpose: a rewrite of `TurnManager` (large, but its boundary is clear and it only
needs to take `ResolvedSettings`) and a rewrite of the browser code (worth doing, separately;
B6 and T4 can be fixed in place).

## Decisions for the owner

1. **What dumb mode should sound like.** The options, with overeager goofball as the default
   unless the owner picks otherwise:
   - overeager goofball: bright, bouncy, a bit slow, sing-song;
   - glitchy early bot: robot effect, flat delivery;
   - spacey: slow, drawly, sighing.

   Also: one voice for every character, or a per-character override?
2. *(Settled: cloned voices take the same style text and prosody as built-in voices on
   CustomVoice checkpoints with a speaker encoder. The model's capability flags are the only
   gate.)*
3. **The unused routes and `ptt_audio`:** keep for scripts, or delete.
4. *(Settled 2026-12-11: MuseTalk 1.5 retired; FlashHead Lite and `mock` are the only renderer backends, and OpenCV YuNet lives under `models/yunet/` -> `$MODEL_STORE/opencv_yunet`.)*
5. **Which turns feed memories (B4):** the recommendation is to keep banter and proactive
   turns excluded, as today.
6. **Coordination for step 4:** when the other agents pause work in `ws_session`.
