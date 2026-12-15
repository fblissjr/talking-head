# Prompt & Heylook API Traceability Audit

> **Companion interactive viewer:** open [`docs/prompt_traceability.html`](prompt_traceability.html) in any browser (`file://` or HTTP) for live search, category/status/endpoint filters, copyable prompt templates, and the Heylook API surface matrix.

This document catalogs every hardcoded prompt, prompt template, user/assistant turn wrapper, TTS `instruct`/`prosody` template, vision/audio/ingest/memory embedding probe, frontend prompt fallback/placeholder, mock response, and `heylook` server-preset retrieval path across `src/talking_head/`, `web/`, `scripts/`, `bench/`, and config templates.

---

## Architecture Flow (`prompts` -> `orchestrator` -> `heylook`)

```mermaid
flowchart LR
    subgraph Sources["Prompt & Probe Sources"]
        S1["Character Sheet + Memories<br/>(SQLite / DEFAULT_PERSONAS)"]
        S2["prompts.py Shared Rules<br/>(VOICE_CALL_RULES, CAMERA_RULES, DUMB_AI)"]
        S3["Live Cues & Wrappers<br/>(decisions_vision, decisions_audio, paralinguistic)"]
        S4["probes/default.json & ingest.py<br/>(Vision, Audio, Deixis, Semantic Ingest)"]
        S5["Workshop / Guided / Dream / Mirror<br/>(prompts.py + APP_PRESET_SPECS)"]
        S6["TTS Instruct & Prosody Maps<br/>(MOOD_INSTRUCT_MAP, MOOD_PROSODY_MAP, DUMB_VOICE)"]
    end

    subgraph Assembly["Orchestrator Assembly"]
        TM["TurnManager._build_prompt_bundle<br/>& _run_turn"]
        PRESET["AppPresetRegistry &<br/>Character Preset Sync"]
        UTIL["Dreamer / Workshop / Mirror /<br/>Tuner / Bench"]
        TTS["TurnManager.effective_tts_*<br/>& HTTPTTSClient"]
        EMB["Visual/Audio Observers &<br/>MemoryDreamer"]
    end

    subgraph Heylook["Heylook & Local Endpoints"]
        MSG["POST /v1/messages"]
        WARM["POST /v1/cache/warm"]
        PAPI["GET/POST/PUT/DELETE /v1/presets"]
        SPCH["POST /v1/audio/speech"]
        VOIC["POST/DELETE /v1/audio/voices"]
        VEMB["POST /v1/embeddings (ANE)<br/>or Local CUDA"]
    end

    S1 & S2 --> TM
    S3 --> TM
    TM -->|"system + messages"| MSG
    TM -->|"prefix warm"| WARM
    S5 --> PRESET <-->|"3-way / 1-way sync"| PAPI
    PRESET --> UTIL -->|"system + messages"| MSG
    S6 --> TTS --> SPCH
    S4 --> EMB --> VEMB
    EMB -->|"winning cues"| S3
    UTIL -->|"register clone ref_text"| VOIC
```

---

## 1. Live Call System Prompt Layers

All live-call system prompt layers are assembled by `build_system_prompt()` (`src/talking_head/prompts.py:472-498`), called from `TurnManager._build_prompt_bundle()` (`src/talking_head/orchestrator/turn_manager.py:748-794`).

**Outbound Wire Trace:**
- Prewarm & speculative warm: `TurnManager._run_system_prewarm()` (`turn_manager.py:814-827`) / speculative warm (`turn_manager.py:1670-1685`) -> `HeylookMessagesClient.warm_cache()` (`src/talking_head/clients/heylook.py:1706`) -> **`POST /v1/cache/warm`** JSON `system` (string or `[text, image, text]` list).
- Live turn: `TurnManager._run_turn()` (`turn_manager.py:2327-2348`) -> `HeylookMessagesClient.stream_turn()` (`heylook.py:1796`) -> **`POST /v1/messages`** JSON `system` (built by `build_messages_payload()` at `heylook.py:878-1089`).

| ID | `file:line` & Symbol | Exact Content / Template | Assembly Site | Outbound Endpoint & Field | Gating / Notes |
|---|---|---|---|---|---|
| `sys.character_sheet` | `db/repository.py:325,512` (`character_versions.system_prompt`) / `protocol.py:75-131` | Per-character sheet string (built-in `*_SHEET`, Workshop-authored, or synced from linked heylook preset). Always block 1 in `build_system_prompt()`. | `turn_manager.py:767-768` -> `prompts.py:486` | `POST /v1/messages` & `/v1/cache/warm` -> `system` (or `system[2].text` with `system_media`) | Always sent on live turns. |
| `sys.avatar_appearance_header` | `src/talking_head/prompts.py:168-171` (`AVATAR_APPEARANCE_HEADER`) | `"What you look like on this video call (use naturally if the caller mentions or asks about your look; otherwise do not describe yourself unprompted):"` + `"\n{clean_appearance}"` | `turn_manager.py:756-773` -> `prompts.py:487-489` | `POST /v1/messages` & `/v1/cache/warm` -> `system` | Active when `TurnManager._effective_avatar_awareness()` (`turn_manager.py:651-678`) returns `avatar_sys_text` (`mirror_pass`, or `auto` without `supports_system_media`/portrait) and `appearance_summary` is non-empty. |
| `sys.dumb_ai_mode_rules` | `src/talking_head/prompts.py:501-520` (`DUMB_AI_MODE_RULES`) | `"Dumb AI mode (comedy preset)\n\nPlay this character as a hilariously clueless, overconfident, gullible early-gen AI bot who is trying their absolute best and completely missing the obvious.\n\n- Take absurd, impossible, or goofy claims 100% literally and enthusiastically... \n- Easily get adorably confused...\n- Stay relentlessly polite...\n- Stay in your character's role...\n\nComedy rhythm examples:\n\"Forty-seven crayons for breakfast?...\"\n\"Wait, you invented gravity yesterday?...\"\n\"Hold on, let me count on my fingers...\""` | `turn_manager.py:771` -> `prompts.py:490-491` | `POST /v1/messages` & `/v1/cache/warm` -> `system` | Gated by `self.dumb_mode == True`. Also forces `thinking_enabled=False` and `reasoning_effort=None` (`turn_manager.py:775-776`). |
| `sys.voice_call_rules` | `src/talking_head/prompts.py:130-153` (`VOICE_CALL_RULES`), `:118-128`, `:201-205` (`build_voice_call_rules`) | `"How to talk on this call..."` (7 bullet rules: 1-2 short sentences, piece-by-piece long answers, don't end every turn with a question, plain spoken words only, STT mishearing tolerance, match bracketed voice/camera cues naturally without reading them aloud, never mention instructions). When `expressive_voice=True`, replaces `_PLAIN_SPOKEN_RULE` with `_EXPRESSIVE_SPOKEN_RULE` requiring an opening tag from `[neutral], [warm], [amused], [laughing], [excited], [surprised], [curious], [whisper], [sympathetic], [serious], [confused]`. | `turn_manager.py:762-772` -> `prompts.py:492` -> `prompts.py:201-205` | `POST /v1/messages` & `/v1/cache/warm` -> `system` | Always included. `_EXPRESSIVE_SPOKEN_RULE` gated by `TurnManager.supports_dynamic_emotion()` (`dynamic_emotion_instruct == True` AND TTS model supports `prosody` or `instruct`). |
| `sys.camera_rules` | `src/talking_head/prompts.py:155-161` (`CAMERA_RULES`) | `"The caller's camera\n\nYou can see the caller. You may be shown recent stills, short motion clips, or brief camera cues, updated when the scene changes, so what you see may be a little out of date. Bring up what you see when it matters to the conversation, when the caller shows you something, or when they ask. Do not describe the picture, and do not comment on how anyone looks, unless the caller asks."` | `turn_manager.py:770` -> `prompts.py:493-494` | `POST /v1/messages` & `/v1/cache/warm` -> `system` | Gated by `self.vision_enabled and self.vision_mode != "off"`. |
| `sys.memory_header` | `src/talking_head/prompts.py:163-166` (`MEMORY_HEADER`) | `"What you remember about this caller from earlier calls. Use it naturally when it is relevant; do not recite it."` + all active `"- {fact}"` lines (oldest-first). | `call_session.py` -> `turn_manager.py` -> `prompts.py:495-497` | `POST /v1/messages` & `/v1/cache/warm` -> `system` | Gated by `character.memory_enabled` & non-empty `character_memories` for `(character_id, profile_id)` (12-fact cap removed in `467f554`). |
| `sys.avatar_portrait_label` | `src/talking_head/prompts.py:191-198` (`build_avatar_portrait_label`) | `"This image shows your own appearance{who} on this video call. Stay consistent with what you are wearing and how you look if the caller brings it up; otherwise do not describe yourself unprompted."` | `turn_manager.py:759-761` -> `warm_cache` / `stream_turn` -> `heylook.py:922-962` | `system[0].text` (`system_media`) OR `messages[0].content[1].text` (`turn0_prefill`) | Gated by `avatar_portrait_b64` present, vision model, and `avatar_awareness_mode` in `("auto", "system_media", "turn0_prefill")`. |
| `sys.avatar_portrait_label_fallback` | `src/talking_head/clients/heylook.py:923-926` | `"This image shows your own appearance on this video call. Stay consistent with it if the caller asks; otherwise do not describe yourself unprompted."` | `heylook.py:923-926` | Same as above | **SHADOWED IN PRODUCTION**: `TurnManager` always supplies non-empty `build_avatar_portrait_label(self.persona.name)`. |

---

## 2. Built-In Character Sheets & Seed Defaults

Defined in `src/talking_head/prompts.py:546-619` & `src/talking_head/protocol.py:75-131`; seeded/updated on startup by `Repository.seed_defaults()` (`src/talking_head/db/repository.py:290-413`). Default persona: `config.orchestrator.default_persona = "dirk"` (`src/talking_head/config.py:39`).

| ID | `file:line` & Symbol | Voice / Badge / `tts_instruct` | Verbatim Sheet Opening & Downstream Trace |
|---|---|---|---|
| `char.dirk` | `prompts.py:546-559` (`DIRK_SHEET`), `protocol.py:76-86` | `voice="ryan"`, `badge="DIRK · LIVE"`, `tts_instruct="Speak in a warm, friendly, relaxed conversational tone with playful energy and natural timing."` | `"You are Dirk, an easygoing friend on a video call. You wear a grey business suit with a floral headscarf..."` -> `character_versions.system_prompt` & `character_versions.tts_instruct` -> `/v1/messages` & `/v1/audio/speech`. |
| `char.teacher` | `prompts.py:561-573` (`TEACHER_SHEET`), `protocol.py:87-97` | `voice="vivian"`, `badge="MS. STERLING · LIVE"`, `tts_instruct="Speak in a warm, bright, genuinely encouraging teacher tone with friendly enthusiasm."` | `"You are Ms. Sterling, a warm, upbeat classroom teacher on a video call..."` -> same trace. |
| `char.interviewer` | `prompts.py:575-589` (`INTERVIEWER_SHEET`), `protocol.py:98-108` | `voice="aiden"`, `badge="BRAD MILLER · LIVE"`, `tts_instruct="Speak in a warm, upbeat, welcoming recruiter tone with genuine enthusiasm and easy pace."` | `"You are Brad Miller, an upbeat, friendly hiring manager running a fun mock video job interview..."` -> same trace. |
| `char.babushka` | `prompts.py:591-604` (`BABUSHKA_SHEET`), `protocol.py:109-119` | `voice="serena"`, `badge="OLGA · LIVE"`, `tts_instruct="Speak in a warm, affectionate, joyful grandmotherly tone with gentle warmth and unhurried cadence."` | `"You are Babushka Olga, a warm, joyful grandmother from the old country on a video call with family..."` -> same trace. |
| `char.skeptic` | `prompts.py:606-619` (`SKEPTIC_SHEET`), `protocol.py:120-130` | `voice="aiden"`, `badge="SAM PATEL · LIVE"`, `tts_instruct="Speak in a warm, upbeat, approachable conversational engineer tone with light humor."` | `"You are Sam Patel, a friendly, upbeat engineer living inside a talking-head video avatar..."` -> same trace. |
| `char.default_badges` | `db/repository.py:365,1026,3334`, `routes/schemas.py:19`, `db/migrations/200_v2_schema.sql:77` | `"CUSTOM · LIVE"` (create/schema default) / `"LIVE"` (DB default) | Stored in `character_versions.badge`; sent to UI and inside `<current_character>` in `build_character_edit_prompt()`. |

---

## 3. Live User-Turn Cues, Wrappers & Synthetic History

All items below enter `messages` (`role="user"`) sent to **`POST /v1/messages`** via `TurnManager._run_turn()` -> `HeylookMessagesClient.stream_turn()`, **except** `warm.open_user_placeholder` (`/v1/cache/warm`).

| ID | `file:line` & Symbol | Exact Content / Template | Assembly Site | Outbound Target | Gating / Notes |
|---|---|---|---|---|---|
| `cue.proactive_vision` | `prompts.py:624, 627-641` (`PROACTIVE_PASS_TOKEN`, `build_proactive_cue`) | `"[The caller has not said anything. Their camera view just changed ({reason}).{cues_note} If you can clearly see something new that the caller would enjoy you noticing... reply with exactly [PASS] and nothing else.]"` | `turn_manager.py:1610-1613` -> `:1960` | `POST /v1/messages` -> `messages[-1].content` (with still/burst) | Gated by `vision_mode == "proactive"`. Forces `thinking_enabled=False`. Replaced in `history` by `cue.proactive_history_stub` when spoken. |
| `cue.proactive_returned` | `orchestrator/decisions_vision.py:742` | `"caller just returned to the camera"` (`proactive_reason = "cue:returned_to_camera"`) | `decisions_vision.py:741-742` -> `build_proactive_cue` | Inside `cue.proactive_vision` on `POST /v1/messages` | Presence `away` -> `present` after >= 25.0s cooldown. |
| `cue.proactive_history_stub` | `orchestrator/turn_manager.py:2551, 2617, 2664` | `f"[Camera view changed: {proactive_reason}]"` | `turn_manager.py:2548-2557, 2615-2618, 2662-2665` | `self.history` -> replayed in `POST /v1/messages` & `/v1/cache/warm` | Stored only when proactive turn spoke (not `[PASS]`). |
| `cue.sfx_reaction` | `prompts.py:644-649` (`build_sfx_cue`) | `f"[The caller just played a sound effect on the call: {sfx_name}. React to it in one short sentence, in character.]"` | `call_session.py:1012` -> `start_text_turn()` | `POST /v1/messages` -> `messages[-1].content` | WS `soundboard_sfx` with `react=True` & not busy. |
| `cue.banter_turn` | `prompts.py:652-663` (`build_banter_cue`) | `f"[You are sharing this call with {other_name} and bantering for the caller's fun. "` + reply / topic / playful opener | `call_session.py:1198-1211` -> `start_banter_turn()` | `POST /v1/messages` -> `messages[-1].content` | Triggered by WS `banter_turn`. |
| `cue.show_and_tell_default` | `orchestrator/turn_manager.py:1407` | `"Take a look at what I'm showing you on camera!"` | `turn_manager.py:1407` -> `_run_turn` | `POST /v1/messages` -> `messages[-1].content` (with detail JPEG) | When WS `show_and_tell` omits prompt text. |
| `cue.live_camera_cues` | `decisions_vision.py:671-675` + `probes/default.json:38..218` | `f"[Live camera cues: {', '.join(cue_phrases)}]"` (12 possible phrases: `caller stepped away from camera`, `multiple people on camera`, `smiling`, `surprised`, `puzzled`, `looking away from camera`, `looking at camera`, `waving at the camera`, `giving a thumbs up`, `holding something up to show the camera`, `a pet appeared on camera`, `gesturing animatedly`) | `decisions_vision.py:671-675` -> `turn_manager.py:1967-1969, 1979` | `POST /v1/messages` -> `messages[-1].content` (prepended line) | Image-free (`cues_only`) turns only; suppressed whenever pixels attach. |
| `cue.live_camera_unchanged` | `decisions_vision.py:1407` | `"[Live camera cues: scene unchanged]"` | `decisions_vision.py:1407` -> `turn_manager.py:1967-1969` | `POST /v1/messages` -> `messages[-1].content` | Tier-1 `cues_only` turns when no probe cue fired. |
| `cue.vision_unchanged_legacy` | `orchestrator/vision_observer.py:156-160` (`SmartVisionObserver.inspect_turn`) | `"[Live camera cues: Camera frame unchanged from prior turn; rely on earlier visual context.]"` | `vision_observer.py:156-160` -> `decisions_vision.py` -> `turn_manager.py` | `POST /v1/messages` -> `messages[-1].content` (prepended line) | Resolved in `ed9aa16`: active in fallback / `pixel_diff` / `--mock` `cues_only` mode (matches `startswith("[Live camera cues:")`). |
| `cue.caller_voice_acoustic` | `orchestrator/paralinguistic_voice.py:226-337` | `f"[Caller voice: {', '.join(cues)}]"` (11 phrases: `hushed whisper`, `urgent and intense`, `bright and animated`, `expressive and upbeat`, `low-energy and hesitant`, `pausing thoughtfully`, `quiet and subdued`, `speaking softly`, `speaking loudly`, `speaking quickly`, `speaking slowly`) | `paralinguistic_voice.py` -> `decisions_audio.py:463-507` -> `turn_manager.py:1970-1979` | `POST /v1/messages` -> `messages[-1].content` | Requires STT `acoustics` dict; non-whisper cues need `turns_seen >= 2` and aren't redundant with semantic audio probes. |
| `cue.caller_voice_audio_probe` | `probes/default.json:284..394` & `decisions_audio.py:506` | Merged into `[Caller voice: ...]` (8 phrases: `laughing or chuckling`, `sounding frustrated or tense`, `sounding downcast or subdued`, `sounding excited and upbeat`, `sighing or yawning`, `coughing or sneezing`, `clapping or applauding`, `with music or humming in the background`) | `decisions_audio.py:415-506` -> `turn_manager.py:1780-1820, 1970-1979` | `POST /v1/messages` -> `messages[-1].content` | Gated by `live_audio_probes_enabled = True`, non-evicting audio embedder, duration >= 0.45s, not whisper, margin >= threshold, cooldown elapsed. |
| `cue.non_speech_reaction` | `probes/default.json:288,349,381` | `"[Caller laughed]"`, `"[Caller sighed]"`, `"[Caller clapped]"` | `decisions_audio.py` -> `turn_manager.py` | `POST /v1/messages` -> `messages[-1].content` (promoted to full `user_text`) | Empty STT + probe `non_speech_cue` + active RMS >= `0.018` (`turn_manager.py:261`) + 12.0s cooldown. |
| `warm.open_user_placeholder` | `orchestrator/turn_manager.py:1658` | `{"role": "user", "content": ""}` + webcam media + `open_final_user_turn: true` | `turn_manager.py:1654-1685` -> `heylook.py:1706` | `POST /v1/cache/warm` -> `messages[-1]` | Gated by `speculative_warm_on_stt = True` + pending webcam frame/burst. |

---

## 4. Assistant Prefills & Synthetic Assistant Turns

| ID | `file:line` & Symbol | Exact Content / Template | Assembly Site | Outbound Target | Gating / Notes |
|---|---|---|---|---|---|
| `asst.avatar_turn0_prefill` | `clients/heylook.py:945-962` | `"Got it, I know what I look like and will stay consistent with my appearance."` | `heylook.py:945-962` (`build_messages_payload`) | `POST /v1/messages` & `/v1/cache/warm` -> `messages[1]` | **BYPASSED IN DEFAULT `"auto"` MODE**: fires only if `avatar_awareness_mode == "turn0_prefill"` or `"system_media"` without `supports_system_media`. |
| `asst.history_mood_prefix` | `turn_manager.py:1480-1482, 2542-2547` | `f"[{turn_mood}] "` prepended to `full_reply` in `self.history` | `turn_manager.py:2542-2547, 2620, 2667` | Replayed in `POST /v1/messages` & `/v1/cache/warm` -> `messages[i].content` | Gated by `use_mood_steering == True`; preserves few-shot `[mood]` compliance. |
| `asst.history_banter_prefix` | `call_session.py:1204,1213` -> `turn_manager.py:1483` | `f"[{partner_or_host_name}] "` | `call_session.py:1203-1214` | `POST /v1/messages` & `/v1/cache/warm` -> `messages[i].content` | Used in two-character banter relays; overrides mood prefix. |
| `asst.interrupted_emdash` | `turn_manager.py:2789-2793` (`_interrupted_text`) | Appends `"—"` to heard clauses on mid-reply barge-in or TTS error | `turn_manager.py:2613, 2661, 2700` | `POST /v1/messages` & `/v1/cache/warm` -> `messages[i].content` | Signals mid-sentence interruption to LLM. |
| `asst.guided_question_xml` | `orchestrator/guided_creator.py:209-220` | Reconstructed `<status>ask</status>\n<dimension>...</dimension>...` XML turn | `guided_creator.py:246-258` -> `routes/workshop.py:596-611` | `POST /v1/messages` -> `messages[2k-1]` | Multi-turn Guided Creator Q&A history. |
| `asst.tuner_empty_filler` | `src/talking_head/tuner.py:1112` | `"Mm-hm."` | `tuner.py:1112` (`_probe_conversation`) | `POST /v1/messages` -> `messages[i]` | Only in `talking-head-tune` if a probe reply is empty. |

---

## 5. Background & Utility LLM Prompts (`POST /v1/messages`)

Every utility call streams via `HeylookMessagesClient.stream_turn()` (`clients/heylook.py:1796`) to **`POST /v1/messages`**.

| ID | `file:line` & Symbol | Exact Content / Purpose | Assembly & Callers | Preset Overridable? |
|---|---|---|---|---|
| `util.mirror_system` | `prompts.py:173-179` (`AVATAR_MIRROR_SYSTEM`) | `"You write brief, factual self-descriptions for a video-call avatar looking at its own portrait. Describe ONLY what is clearly visible in the portrait in 2 short plain sentences (second-person \"You ...\"): ..."` | `services/characters.py:125-126` (`POST /api/characters/{id}/mirror` & Guided Synthesize fallback) | **No** (intentionally excluded from `APP_PRESET_SPECS`). |
| `util.mirror_user` | `prompts.py:182-188` (`build_avatar_mirror_prompt`) | `f"Describe what this video-call character{who} visibly looks like and is wearing, in 2 concise sentences addressed to them as 'You ...'."` | `services/characters.py:127` (+ portrait `image_b64`) | N/A |
| `util.mirror_mock_summary` | `services/characters.py:112-115` | `f"You appear{who} facing the camera in a studio video-call portrait ({w}x{h})..."` | `services/characters.py:110-115` (only when `heylook.backend == "mock"`) | N/A |
| `util.character_draft_system` | `prompts.py:702-733` (`CHARACTER_DRAFT_SYSTEM`, min 900 tokens) | 31-line XML-only Workshop sheet writer (`<name>`, `<tagline>`, `<badge>`, `<greeting>`, `<tts_instruct>`, `<system_prompt>` with `"You are"` + 2 prose paragraphs + `"You sound like this:"` + 3 quotes, optional voice/delivery tags; warns not to formant-shift clones). | `app_presets.py` -> `routes/workshop.py:396, 407, 420` (`POST /api/workshop/draft`) | Yes (`Talking Head System: Character Draft`). |
| `util.character_draft_user` | `prompts.py:760-827` (`build_character_draft_prompt`) + `:672-699` (`KNOWN_TTS_SPEAKER_HINTS`) | `"Write a character from this idea.\n\n<idea>{idea}</idea>"` + portrait note, `<name_hint>`, `<speech_sample>`, `<available_speakers>` (9 speaker timbre hints: `ryan`, `aiden`, `eric`, `dylan`, `uncle_fu`, `serena`, `vivian`, `ono_anna`, `sohee`), `<available_prosody_axes>`, XML tag schema. | `routes/workshop.py:388-395, 421` | N/A |
| `util.character_edit_system` | `prompts.py:735-757` (`CHARACTER_EDIT_SYSTEM`, min 600 tokens) | 22-line surgical character editor: emit ONLY changed XML tags + `<summary>`; preserve `"You are"` / `"You sound like this:"` craft; respect `voice_source` (`clone`/`design`/`builtin`). | `app_presets.py` -> `routes/workshop.py:384, 407, 420` | Yes (`Talking Head System: Character Edit`). |
| `util.character_edit_user` | `prompts.py:830-922` (`build_character_edit_prompt`) | `"Edit the existing character below according to the instruction..."` + `<current_character>` snapshot + `<instruction>` + optional `<speech_sample>`, portrait, `<available_speakers>`, `<available_prosody_axes>`, Allowed XML list. | `routes/workshop.py:376-383, 421` | N/A |
| `util.guided_question_system` | `prompts.py:971-1009` (`CHARACTER_GUIDED_QUESTION_SYSTEM`, min 450 tokens) | 38-line Character Studio guided designer: ask 1 contextual question per turn across 4 dimensions (`persona_and_dynamic`, `world_and_quirks`, `voice_and_delivery`, `conversation_hooks`) with 3 clickable options, or `<status>ready</status>`. | `app_presets.py` -> `routes/workshop.py:574, 606` (`guided/start` & `guided/{id}/answer`) | Yes (`Talking Head System: Character Guided Question`). |
| `util.guided_seed_user` | `prompts.py:1065-1110` (`build_guided_seed_message`) | Turn-0 seed prompt with `<idea>`, `<name_hint>`, portrait observation instruction, voice clip note, `<speech_sample>`, `<available_speakers>`, `<voice_design_available>`, `"Ask Question 1 now..."`. | `routes/workshop.py:584-594` -> `guided_creator.py:231-234` | N/A |
| `util.guided_followup_user` | `prompts.py:1113-1133` (`build_guided_followup_message`) | `"<answer>{answer}</answer>\nQuestions answered so far: ..."` + covered dimensions + `"Ask Question {next_step}..."` | `guided_creator.py:259-268` -> `routes/workshop.py:596, 607` | N/A |
| `util.guided_synthesize_system` | `prompts.py:1011-1062` (`CHARACTER_GUIDED_SYNTHESIZE_SYSTEM`, min 1300 tokens) | 51-line full 21-tag Character Studio synthesis prompt enforcing neutral clone DSP and forbidding empty/boilerplate tags. | `app_presets.py` -> `routes/workshop.py` (`POST /api/workshop/guided/{session_id}/synthesize`) | Yes (`Talking Head System: Character Guided Synthesize`). |
| `util.guided_synthesize_user` | `prompts.py:1136-1248` (`build_guided_synthesize_prompt`) | `"Synthesize a complete Character Studio profile from everything below..."` + `<idea>`, portrait note, `<voice_clip_uploaded>`/`<use_voice_clip>` + clone neutrality rule, `<speech_sample>`, `<guided_answers>`, `<voice_clone_available>`, `<voice_design_available>`, `<available_speakers>`, `<available_prosody_axes>`, 21-tag checklist. | `routes/workshop.py` (`POST /api/workshop/guided/{session_id}/synthesize`) | N/A |
| `util.guided_fallbacks` | `orchestrator/guided_creator.py` | Fallback question sets (`_DIMENSION_FALLBACKS`), `"Nova Vale"`, fallback sheet/tagline/greeting/appearance/voice strings, and keyword-inferred `tts_prosody`. | `parse_guided_question()` / `parse_guided_synthesis()` (`routes/workshop.py`) | Triggers only if LLM mangles/omits XML tags. |
| `util.memory_dream_system` | `prompts.py:927-944` (`MEMORY_DREAM_SYSTEM`) | `"You keep a character's long-term memory of one caller..."` (inclusion/exclusion rules; emit `<memory category="...">` tags or `<none/>`). | `app_presets.py` -> `dreamer.py:362-385` | Yes (`Talking Head System: Memory Dream`). |
| `util.memory_dream_user` | `prompts.py:947-966` (`build_memory_dream_prompt`) + `dreamer.py:342-360` | `"Character: {character_name}.\n\nOutput format...\nKnown memories:\n...\n\nTranscript:\n..."` (all active memories + all undreamed turns formatted `Caller:`/`Character:`, `467f554` removed `25/30` caps). | `dreamer.py:342-360` | N/A |
| `util.tuner_probe_system` | `src/talking_head/tuner.py:106-120` (`_PROBE_SYSTEM_PROMPT`, 1,020 chars) | `"You are Juniper, a retired lighthouse keeper on a live video call with a family member..."` | `tuner.py:1049-1055` -> `POST /v1/messages` (`max_tokens=64`) | CLI `talking-head-tune` only. |
| `util.tuner_probe_users` | `src/talking_head/tuner.py:121-125` (`_PROBE_USER_TURNS`) | 3 verbatim caller turns (`"Hey, it's me. How has your day been so far?"`, `"Nice. What do you think I should make for dinner tonight?"`, `"Good idea. Anything I should pick up on the way home?"`). | `tuner.py:1091-1109` -> `POST /v1/messages` | CLI `talking-head-tune` only. |
| `util.bench_utterances` | `bench/utterances.txt:5-12`, `src/talking_head/bench.py:706-762` | 8 spoken caller prompts (`"Hey, how's it going today?"` .. `"Thanks, that's all for now."`). | `bench.py:725` -> `POST /v1/audio/speech` -> streamed as 16 kHz PCM into `/ws/session` | Benchmark harness only. |
| `util.admin_sql_system` | `prompts.py` (`ADMIN_SQL_SYSTEM`) | `"You are a precise SQLite 3.53 query assistant for talking-head's local database (talking_head.db)..."` (single statement, canonical `v_*` views, `turn_metrics.extra_perf_json` keys). | `routes/admin_sql.py` (`POST /api/admin/sql/generate`) -> `POST /v1/messages` (`thinking=False, temperature=0.1, presence_penalty=0.0, max_tokens=768`) | **No** (admin-gated; schema DDL + static examples only). |
| `util.admin_sql_user` | `prompts.py` (`build_admin_sql_prompt`) | `<mode>read_only\|writes_enabled</mode>` + `<sqlite_schema>` + `<example_queries>` + `<user_request>`. | `routes/admin_sql.py` (`POST /api/admin/sql/generate`) -> `extract_sql_from_llm_output()` (review-only; never auto-executes) | N/A |

---

## 6. Heylook Server-Derived & Preset Prompts

Talking Head now uses **`POST /v1/presets/sync`** (`client` sync for the 5 system prompts) alongside CRUD endpoints **`GET /v1/presets`**, **`POST /v1/presets`**, **`PUT /v1/presets/{id}`**, and **`DELETE /v1/presets/{id}`** (`clients/heylook.py`).

1. **`preset.app_system_5` (`orchestrator/app_presets.py`, `b9add32` removed `app_preset_seeds` SQLite table)**:
   - 5 server-synced system presets (`external_key`, `mode="apply"`, `auto_update=True`):
     - `character_draft` -> `"Talking Head System: Character Draft"`
     - `character_edit` -> `"Talking Head System: Character Edit"`
     - `character_guided_question` -> `"Talking Head System: Character Guided Question"`
     - `character_guided_synthesize` -> `"Talking Head System: Character Guided Synthesize"`
     - `memory_dream` -> `"Talking Head System: Memory Dream"`
   - **API retrieval & sync:** Startup (`app.py`) calls `POST /v1/presets/sync` + `GET /v1/presets` (3-way sync via heylook's `seeded_sha256 == prompt_sha256`). Runtime consumers call `app_presets.get_prompt_and_params(key)` -> `POST /v1/messages`.
2. **`preset.character_linked` (`orchestrator/services/presets.py`, `orchestrator/routes/characters.py`)**:
   - Bidirectional 3-way sync between `character_versions.system_prompt` and a named preset on heylook (default `"Talking Head: {display_name}"`, with `external_key = "talking-head/character/{slug}"` on `>= 2.0.419` and `tags = ["talking-head", "character"]` on `>= 2.0.458`).
   - **API retrieval & sync:** `GET /v1/presets`, `POST /v1/presets` (with `409` duplicate `external_key` updating the matching non-reserved preset in place via its internal `id`), `PUT /v1/presets/{id}`, and `DELETE /v1/presets/{id}` (orphan rollback). Pulled prompts update SQLite `character_versions.system_prompt` and feed live `POST /v1/messages` & `/v1/cache/warm`.

---

## 7. TTS `instruct`, `prosody`, Sample & Probe Templates

All TTS calls go through `HTTPTTSClient` (`clients/tts.py:345-627`) or `probe_tts_stream()` (`clients/tts.py:820-912`) -> **`POST /v1/audio/speech`**; clone registration calls **`POST /v1/audio/voices`** (`clients/heylook.py:1332-1372`).

| ID | `file:line` & Symbol | Exact Content / Template | Assembly -> Wire | Gating / Notes |
|---|---|---|---|---|
| `tts.mood_instruct_map` | `prompts.py:66-78` (`MOOD_INSTRUCT_MAP`), `:208-227` (`compose_tts_instruct`) | 11 moods (`neutral`=`""`, `warm`, `amused`, `laughing`, `excited`, `surprised`, `curious`, `whisper`, `sympathetic`, `serious`, `confused`), formatted as `f"{head}. Deliver this line {phrase}."` (max 512 chars). | `turn_manager.py:995-996` -> `clients/tts.py:388-391` -> `POST /v1/audio/speech` (`instruct`) | **CONDITIONALLY BYPASSED**: inactive when `dynamic_emotion_instruct=False` (default), on `Base` (`supports_instruct=False`), and on prosody-capable `CustomVoice` models (which use `MOOD_PROSODY_MAP` instead). |
| `tts.mood_prosody_map` | `prompts.py:104-116` (`MOOD_PROSODY_MAP`), `:230-281` (`compose_tts_prosody`) | 11 `[mood]` -> L8..L20 axis blends (`warm`, `whisper`, `energetic`, `urgent`, `amused`, `tender`, `sigh`, `stern`). | `turn_manager.py:939-946` -> `clients/tts.py:392-393` -> `POST /v1/audio/speech` (`prosody`) | Gated by `dynamic_emotion_instruct=True` + `tts_prosody` capability (standing character `tts_prosody` still applies when `dynamic_emotion_instruct=False`). Note: heylook v2.0.428 auto-damps L2 prosody by 44% whenever a non-empty `instruct` is sent alongside `prosody`. |
| `tts.dumb_voice_layer` | `prompts.py:532-539` (`DUMB_VOICE_*`) | `DUMB_VOICE_PROSODY = {"amused": 0.25}`, `DUMB_CLONE_VOICE_PROSODY = {"amused": 0.15}`, `DUMB_VOICE_INSTRUCT = "Overeager and cheerful, a little slow and unsure, with a sing-song lilt."`, `T=1.0`, `top_k=50`, `subtalker_T=0.50`, `speed=0.94x` (floor `0.92`). | `turn_manager.py:888-938, 985-988` -> `POST /v1/audio/speech` + client FFmpeg `atempo` | `DUMB_VOICE_INSTRUCT` is **bypassed on prosody models** (`turn_manager.py:985`) so character accents stay intact. |
| `tts.config_globals` | `config.py:123, 125, 135` | `language="english"`, `instruct=""` (overrides every character if non-empty), `ref_text=""`. | `services/characters.py:176-178`, `clients/tts.py:364-413` -> `POST /v1/audio/speech` | `ref_text` sent only when `voice == "default"` and `ref_audio_path` loaded. |
| `tts.voice_design_sample` | `routes/voices.py:324-336` (`_expand_voice_design_sample`) | Default: `f"Hey there! It's {name}, so glad you called."`; if `<60` chars appends `" Pull up a chair, settle in, and tell me what you've been up to today — I've got plenty of time, and I'd love to hear all about it!"`; if `60..119` chars appends `" Pull up a chair and tell me what you've been up to today!"`. | `routes/voices.py` -> `POST /v1/audio/speech` (`input`) & `POST /v1/audio/voices` (`ref_text`) | Used on `POST /api/characters/{id}/voice-design`. |
| `tts.audition_fallback` | `routes/voices.py:481-483` | `f"Hey there! It's {persona.name}. Can you hear me loud and clear?"` | `routes/voices.py:512` -> `POST /v1/audio/speech` (`input`) | Used when `audition` omits `req.text` and character has no greeting. |
| `tts.probe_hello` | `clients/tts.py:844` (`probe_tts_stream`) | `"Hello there."` | `tuner.py:1184`, `doctor.py:200` -> `POST /v1/audio/speech` (`input`) | CLI `talking-head-tune` / `talking-head-check` only. |

---

## 8. Embedding Probes & Task Prefixes

Transport: `LocalCudaEmbeddingGemma2` prepends the checkpoint's `config_sentence_transformers.json` prompt string locally; `HeylookAneEmbeddingAdapter` posts `{"model", "input": [{"content": [...], "prompt_name": ...}]}` to **`POST /v1/embeddings`** (`clients/embeddings.py:61-66, 691-698, 1089-1105`, `clients/heylook.py:1643-1704`).

| ID | `file:line` & Symbol | Probe Scope & Prompt Count | Downstream Effect | Gating / Notes |
|---|---|---|---|---|
| `emb.vision_choices` | `orchestrator/probes/default.json:17-115` (`presence`, `affect`, `gaze`) | 18 text anchors across 3 choice groups (embedded once in `decisions_vision.py:451`). | Winning cues enter `cue.live_camera_cues` on image-free `/v1/messages` turns and adjust VAD pause timing. | `vision_enabled`, `vision_mode != "off"`, `classifier_backend != "pixel_diff"`. |
| `emb.vision_binaries` | `orchestrator/probes/default.json:116-222` (`waving`, `thumbs_up`, `holding_up_object`, `pet_visible`, `active_motion`) | 20 positive/negative text anchors (embedded in `decisions_vision.py:451`). | Escalates media (`still_detail`/`video_burst`), triggers proactive turns, triggers reflex poses (`wave`/`happy`), or injects cues. | Same as above. |
| `emb.vision_score_engagement` | `orchestrator/probes/default.json:223-245` (`engagement`) | 5 ordered anchor prompts (`an empty background...` to `an excited animated person...`). | **NEVER REACHES LLM**: X-Ray telemetry pill only (`decisions_vision.py:617-626`). | Same as above. |
| `emb.deixis_text_probes` | `probes/default.json:246-271` (`deixis`) + `decisions_vision.py:52-69` regex fallback | 12 text prompts (`detail_positive/negative`, `motion_positive/negative`); live user text embedded in `decisions_vision.py:1182`. | Escalates turn media attachment to `still_detail` or `video_burst` (never sent as prompt text). | `vision_enabled`, `vision_mode != "off"`, >= 2 words. |
| `emb.audio_probes` | `probes/default.json:272-399` (`audio_probes`: 8 probes) | 32 positive/negative text anchors (`laughing`, `angry_frustrated`, `sad_downcast`, `excited`, `sigh_yawn`, `cough_sneeze`, `applause`, `music_background`), `task="query"`. | Emits `[Caller voice: ...]` cues or promotes empty-STT `[Caller laughed/sigh/clapped]` turns to `POST /v1/messages`. | `live_audio_probes_enabled = True` + audio-capable embedder. |
| `emb.ingest_portrait_anchor` | `ingest.py:1061-1069` | 5 portrait quality prompts (2 pos, 3 neg), `task="query"`. | Reranks Workshop upload portraits (`routes/workshop.py:173-177`). | **GATED OFF BY DEFAULT** (`vision.workshop_semantic_ingest = False`). |
| `emb.ingest_reflex_poses` | `ingest.py:1071-1088` | 8 pose prompts (`smiling`, `surprised`, `waving`, `thinking`), `task="query"`. | Tags candidate `pose_hint` metadata. | **GATED OFF BY DEFAULT** (`workshop_semantic_ingest = False`). |
| `emb.ingest_voice_clean` | `ingest.py:1090-1098` | 5 voice-cleanliness prompts (2 pos, 3 neg), `task="query"`. | Picks cleanest clone audio window (`ingest.py:1250-1252`). | **GATED OFF BY DEFAULT** (`workshop_semantic_ingest = False`). |
| `emb.memory_dedup_similarity` | `orchestrator/dreamer.py:45-52, 146-160` | Strips `"The caller "`/`"Caller "` prefix; embeds memories with `task="similarity"` (`SentenceSimilarity`). | Skips duplicate memories at cosine >= `0.95` (cached in `memory_embeddings`). | `memory_dedup_enabled = True` (`memory_dedup_supersede_enabled = False`). |
| `emb.task_prompt_candidates` | `clients/embeddings.py:61-66, 377, 920` | `TASK_PROMPT_CANDIDATES` (`query`, `document`, `similarity`, `classification`); default `"Retrieval-query"`. | Resolves `prompt_name` on text items (`POST /v1/embeddings` or local prefix). Omitted on media items. | Active. |

---

## 9. Frontend Fallbacks & Placeholders (`web/`) + Mocks (`clients/`)

- **Frontend Prompt Builders (`web/js/`)**:
  - `web/js/workshop.js`: Quick-New fallback `system_prompt` -> `` `You are ${name}.${idea ? ` ${idea}` : ""}` `` (`POST /api/characters`), default preset name `` `Talking Head: ${charName}` ``, default badge `"CUSTOM · LIVE"` / `` `${name.toUpperCase().slice(0, 14)} · LIVE` ``, and `voice_design_description` fallback to `tts_instruct`.
  - `web/js/admin_sql.js:512-539` & `web/index.html:724` (`#admin-sql-nl-input`): natural-language question sent to `POST /api/admin/sql/generate` -> `util.admin_sql_*`; drafted SQL is loaded into CodeMirror 6 for explicit user execution.
  - `web/js/ws.js`: reconnect passes `?profile_id=&character_id=&resume_session_id=` when resuming an active call session.
  - `web/js/call.js`: Starter-hook chips send verbatim `persona.starter_hooks` as WS `text_turn`.
  - `web/js/xray.js`: Live `#system-prompt` and `#tts-instruct` overrides sent via WS `set_config`.
  - `web/js/guided_creator.js`: Answer payload `` `${opt.label}: ${opt.detail}` `` sent to `POST /api/workshop/guided/{session_id}/answer`.
- **Frontend Input Placeholders (`web/index.html`)** — UI hints only: `#text-input` (`:93`), `#ws-new-name` (`:194`), `#ws-new-idea` (`:198`), `#ws-idea-input` (`:262`), `#ws-appearance-summary` (`:324`), `#ws-greeting` (`:354`), `#ws-preset-new-name` (`:374`), `#ws-tags` (`:396`), `#ws-starter-hooks` (`:400`), `#ws-voice-desc` (`:497`), `#ws-tts-instruct` (`:524`), `#ws-memory-input` (`:644`), `#admin-sql-nl-input` (`:724`), `#gd-idea`, `#gd-name`, `#gd-custom-input`.
- **Mock-Only Responses (`clients/heylook.py:2272-2464`, `clients/stt.py:168-185`)**:
  - `MockHeylookClient.stream_turn` hardcodes fallback user `"hello"`, mock `<think>`, vision guess note, `th-admin-sql-` SELECT template, 3 `th-guided-q-` XML responses, 1 `th-guided-syn-` XML ("Captain Ember"), and 3 persona branches (`teacher`, `babushka`, `interviewer`) — leaving `dirk`, `skeptic`, `th-draft-`, and `th-dream-` on the generic fallback.
  - `MockSTTClient.transcribe` hardcodes `f"Testing voice input number {self._counter} ({duration_s:.1f} seconds of audio)"`.

---

## 10. Complete Heylook API Call Inventory

| Client Method (`file:line`) | HTTP & Endpoint | Prompt / Preset / Voice Fields | Production Callers | Status |
|---|---|---|---|---|
| `HeylookMessagesClient.stream_turn` (`heylook.py:1796`) | `POST /v1/messages` (SSE) | Sends `system`, `messages` (w/ Turn-0 prefill & media), samplers, `thinking`, `reasoning_effort` | `turn_manager.py`, `dreamer.py`, `services/characters.py`, `routes/workshop.py`, `routes/admin_sql.py`, `tuner.py` | Active |
| `HeylookMessagesClient.warm_cache` (`heylook.py:1706`) | `POST /v1/cache/warm` | Same payload minus `stream`, plus `open_final_user_turn` | `turn_manager.py` | Active |
| `HeylookMessagesClient.sync_presets` (`heylook.py:1500`) | `POST /v1/presets/sync` | 3-way sync of `external_key`, `name`, `system_prompt`, `params`, and version-gated `tags` (`>= 2.0.458`; `mode="apply"`, `auto_update=True`) | `app_presets.py` (startup & reload) | Active |
| `HeylookMessagesClient.list_presets` (`heylook.py:1411`) | `GET /v1/presets` | Retrieves server `system_prompt`, `name`, `id`, `external_key`, `params` | `app_presets.py`, `services/presets.py`, `routes/characters.py` | Active |
| `HeylookMessagesClient.create_preset` (`heylook.py:1420`) | `POST /v1/presets` | Sends `name`, `system_prompt`, `params`, optional `external_key` (`>= 2.0.419`) & `tags` (`>= 2.0.458`); `409` duplicate `external_key` reuses via `update_preset` | `app_presets.py`, `routes/characters.py` | Active |
| `HeylookMessagesClient.update_preset` (`heylook.py:1455`) | `PUT /v1/presets/{id}` | Sends internal preset `id` with optional `name`, `system_prompt`, `tags` (preserves remote `params`) | `app_presets.py`, `services/presets.py`, `routes/characters.py` | Active |
| `HeylookMessagesClient.delete_preset` (`heylook.py:1486`) | `DELETE /v1/presets/{id}` | Path internal preset `id` | `routes/characters.py` (rollback only) | Active (rollback) |
| `HeylookMessagesClient.get_capabilities` (`heylook.py:1197`) | `GET /v1/capabilities` | Reads `server_version` and endpoint capability flags (`presets_sync`, audio, vision) | `tuner.py`, `doctor.py`, `services/model_info.py`, `app_presets.py`, `routes/characters.py` | Active |
| `HeylookMessagesClient.get_system_metrics` / `get_resident_models` (`heylook.py:1209,1221`) | `GET /v1/system/metrics` | Reads resident model IDs, memory footprint, Metal device telemetry | `tuner.py`, `doctor.py` | Active |
| `HeylookMessagesClient.get_performance_profile` (`heylook.py:1231`) | `GET /v1/performance/profile/{time_range}` | Reads latency/throughput summary (`default: "1h"`) | `tuner.py` | Active |
| `HeylookMessagesClient.load_model` / `ensure_model_loaded` (`heylook.py:1264,1316`) | `POST /v1/models/{id}/load` | Explicit cold/warm model load (`?warm=true` optional) before turns or tuning | `tuner.py`, `orchestrator/app.py` | Active |
| `HeylookMessagesClient.plan_image_sizes` (`heylook.py:1530`) | `POST /v1/models/{id}/image-plan` | Sends candidate `[w, h]` pairs & `max_tokens` for aligned vision edge planning | `tuner.py`, `services/model_info.py` | Active |
| `HeylookMessagesClient.list_model_info` (`heylook.py:1244`) | `GET /v1/models` | Reads `embedding.prompts`, `audio.*` limits/voices/prosody, `supports_system_media`, `thinking.depth` | `embeddings.py`, `tuner.py`, `doctor.py`, `services/model_info.py`, `routes/system.py` | Active |
| `HeylookMessagesClient.list_models` (`heylook.py:1259`) | `GET /v1/models` | Chat model ID list | Tests only (`tests/test_doctor.py`) | **DEAD in prod** |
| `HeylookMessagesClient.register_voice` (`heylook.py:1332`) | `POST /v1/audio/voices` | Multipart `file`, `model`, `name`, `overwrite`, `owner_app="talking-head"`, `ref_text` (`413`/`409`/`422` passthrough) | `routes/voices.py`, `services/voices.py` | Active |
| `HeylookMessagesClient.delete_voice` (`heylook.py:1374`) | `DELETE /v1/audio/voices/{name}` (legacy `{model}/{name}` on `< 2.0.429` or `405`) | Deletes orphaned server-side clone voice (`registered_voices`) | `db/cleanup.py` (global dedup, orphan prune & startup cleanup), `routes/characters.py` (version delete/auto-prune) | Active (deduped & 404-tolerant) |
| `HeylookMessagesClient.embed` (`heylook.py:1643`) | `POST /v1/embeddings` | Sends `input[*]` with optional `prompt_name` on text | `clients/embeddings.py` | Active |
| `HeylookMessagesClient.abort_request` (`:1966`) / `end_reasoning` (`:1977`) | `DELETE /v1/requests/{id}` / `POST /v1/requests/{id}/reasoning-end` | Cooperative cancel / early CoT close | `turn_manager.py`, `dreamer.py`, `embeddings.py` | Active |
| `HTTPTTSClient.synthesize_stream` (`tts.py:464`) | `POST /v1/audio/speech` (`stream=true`) | Sends `input`, `voice`, `instruct`, `prosody`, `language`, samplers, `ref_audio`/`ref_text` (when `voice=="default"`) | `turn_manager.py`, `routes/voices.py` | Active |
| `HTTPTTSClient.synthesize_wav` (`tts.py:645`) | `POST /v1/audio/speech` (`stream=false`) | Same (`include_ref_audio=True` branch is **DEAD**) | `routes/voices.py`, `bench.py` | Active (`include_ref_audio` dead) |
| `probe_tts_stream` (`tts.py:994`) | `POST /v1/audio/speech` + `DELETE /v1/requests/{id}` | Hardcoded `input: "Hello there."` | `doctor.py`, `tuner.py` | Active |
| `HTTPSTTClient.transcribe` (`stt.py:79`) | `POST /v1/audio/transcriptions` | Multipart `file`, `model`, `language` (**no STT prompt sent**); returns `text` & `acoustics` | `turn_manager.py`, `routes/workshop.py` | Active |
| `embed_video_windows` (`embeddings.py:322..1654`) | `POST /v1/embeddings` | Video window items | None in `src/` or `tests/` | **DEAD / UNUSED** |

---

## 11. Summary: Dead, Dropped, Shadowed & Bypassed Prompt Artifacts

1. **Resolved in Round 2 (`b9add32`..`ed9aa16`)**: `SmartVisionObserver` `[Live camera cues: ...]` prefix (`ed9aa16`), `POST /v1/presets/sync` adoption (`b9add32`), `DELETE /v1/audio/voices` orphan cleanup (`467f554`/`ed9aa16`), lifted `MAX_MEMORY_FACTS` & Dreamer slice limits (`467f554`), and removal of unused `character_versions.generator_prompt_sha256` in v2 DDL (`b9add32`).
2. **Never sent to LLM (`src/talking_head/orchestrator/probes/default.json:223-245`)**: `engagement` score anchor prompts go exclusively to X-Ray telemetry.
3. **Gated off by default (`src/talking_head/ingest.py:1061-1098`)**: 18 semantic ingest prompts (`PORTRAIT_ANCHOR_*`, `PORTRAIT_REFLEX_POSE_PROBES`, `VOICE_CLEAN_*`) are inert unless `[vision] workshop_semantic_ingest = true`.
4. **Shadowed fallback (`src/talking_head/clients/heylook.py`)**: Inline `avatar_portrait_label` fallback in `build_messages_payload()` is always shadowed by `prompts.build_avatar_portrait_label()`.
5. **Conditionally suppressed (`src/talking_head/orchestrator/tts_delivery.py`)**: Under Option A (`3f9aba6`), whenever any standing `tts_prosody` or active `[mood]` prosody is sent, `instruct` is suppressed so heylook does not damp prosody L2 by 44%; `DUMB_VOICE_INSTRUCT` is suppressed on prosody models while keeping `DUMB_CLONE_VOICE_PROSODY`.
6. **Bypassed in default `"auto"` mode (`src/talking_head/clients/heylook.py`)**: Avatar Turn-0 assistant prefill is never sent under default `avatar_awareness_mode = "auto"`.
7. **Other dead/mock-gap items**: `HeylookMessagesClient.list_models()`, `embed_video_windows()`, `HTTPTTSClient.synthesize_wav(..., include_ref_audio=True)`, `RenderChunkRequest.text` (`protocol.py`), unused `/v1/presets/resolve`, and `MockHeylookClient` missing dedicated `dirk`/`skeptic`/`th-draft-`/`th-dream-` branches (`th-admin-sql-` added in Commit 3b).
