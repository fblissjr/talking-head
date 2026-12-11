import { createProfile, fetchMe, fetchPersonas, fetchProfiles, triggerAuthReload } from "./api.js";
import { createAudioController } from "./audio.js";
import { createCallController } from "./call.js";
import { createTurnTiming } from "./turn_timing.js";
import { createClipRecorder } from "./recorder.js";
import { getStored, setStored } from "./storage.js";
import { createWebRTCController } from "./webrtc.js";
import { createWorkshopController } from "./workshop.js";
import { createWsClient } from "./ws.js";
import { createXrayController } from "./xray.js";

const $ = (id) => document.getElementById(id);

const els = {
  connDot: $("conn-dot"),
  backendPills: $("backend-pills"),
  tabCallBtn: $("tab-call-btn"),
  tabWorkshopBtn: $("tab-workshop-btn"),
  profileSelect: $("profile-select"),
  addProfileBtn: $("add-profile-btn"),
  toggleXrayBtn: $("toggle-xray-btn"),
  workspace: $("workspace"),
  callView: $("call-view"),
  workshopView: $("workshop-view"),
  castStrip: $("cast-strip"),
  avatarImg: $("avatar-img"),
  avatarVideo: $("avatar-video"),
  frameBadge: $("frame-badge"),
  videoStats: $("video-stats"),
  caption: $("caption-overlay"),
  webcamCues: $("webcam-cues"),
  webcamVideo: $("webcam-video"),
  showTellBtn: $("show-tell-btn"),
  micBtn: $("mic-btn"),
  pttBtn: $("ptt-btn"),
  interruptBtn: $("interrupt-btn"),
  portraitInput: $("portrait-input"),
  audioEnvSelect: $("audio-env-select"),
  calibrateBtn: $("calibrate-btn"),
  muteBtn: $("mute-btn"),
  dumbModeBtn: $("dumb-mode-btn"),
  clearBtn: $("clear-btn"),
  recordClipBtn: $("record-clip-btn"),
  downloadClipLink: $("download-clip-link"),
  banterPartnerSelect: $("banter-partner-select"),
  banterBtn: $("banter-btn"),
  soundboardBar: $("soundboard-bar"),
  soundboardReactToggle: $("soundboard-react-toggle"),
  textForm: $("text-form"),
  textInput: $("text-input"),
  turnIdLabel: $("turn-id-label"),
  barStt: $("bar-stt"),
  barTtft: $("bar-ttft"),
  barTts: $("bar-tts"),
  barE2e: $("bar-e2e"),
  valStt: $("val-stt"),
  valTtft: $("val-ttft"),
  valTts: $("val-tts"),
  valE2e: $("val-e2e"),
  chipTps: $("chip-tps"),
  chipCache: $("chip-cache"),
  chipVisionTier: $("chip-vision-tier"),
  chipRenderMs: $("chip-render-ms"),
  chipVram: $("chip-vram"),
  chipClauses: $("chip-clauses"),
  chipMood: $("chip-mood"),
  chipCallerVoice: $("chip-caller-voice"),
  vdBackend: $("vd-backend"),
  vdGeom: $("vd-geom"),
  vdBars: $("vd-bars"),
  personaSelect: $("persona-select"),
  llmModelSelect: $("llm-model-select"),
  llmModelHint: $("llm-model-hint"),
  ttsVoiceSelect: $("tts-voice-select"),
  ttsVoiceHint: $("tts-voice-hint"),
  ttsModelSelect: $("tts-model-select"),
  ttsModelHint: $("tts-model-hint"),
  ttsInstructField: $("tts-instruct-field"),
  ttsInstructInput: $("tts-instruct"),
  ttsInstructHint: $("tts-instruct-hint"),
  ttsProsodySection: $("tts-prosody-section"),
  ttsProsodyHint: $("tts-prosody-hint"),
  ttsProsodySliders: $("tts-prosody-sliders"),
  ttsProsodyResetBtn: $("tts-prosody-reset-btn"),
  llmSteeringSection: $("llm-steering-section"),
  llmSteeringTitle: $("llm-steering-title"),
  llmSteeringHint: $("llm-steering-hint"),
  llmSteeringSliders: $("llm-steering-sliders"),
  llmSteeringResetBtn: $("llm-steering-reset-btn"),
  controlsStatus: $("controls-status"),
  samplerSummary: $("sampler-summary"),
  ttsChunkSummary: $("tts-chunk-summary"),
  layerContrastField: $("layer-contrast-field"),
  thinkingParamsRow: $("thinking-params-row"),
  samplerTemperature: $("sampler-temperature"),
  samplerTopP: $("sampler-top-p"),
  samplerTopK: $("sampler-top-k"),
  samplerMinP: $("sampler-min-p"),
  samplerPresencePenalty: $("sampler-presence-penalty"),
  samplerLayerContrast: $("sampler-layer-contrast"),
  samplerMaxTokens: $("sampler-max-tokens"),
  reasoningEffortSelect: $("reasoning-effort-select"),
  thinkingBudget: $("thinking-budget"),
  thinkingMaxWait: $("thinking-max-wait"),
  chunkFirstMin: $("chunk-first-min"),
  chunkMin: $("chunk-min"),
  chunkMax: $("chunk-max"),
  visionMaxEdgeInput: $("vision-max-edge"),
  resetHeylookBtn: $("reset-heylook-btn"),
  resetConfigBtn: $("reset-config-btn"),
  retuneBtn: $("retune-btn"),
  systemPresetsStatus: $("system-presets-status"),
  reloadSystemPresetsBtn: $("reload-system-presets-btn"),
  chunkingToggle: $("chunking-toggle"),
  thinkingToggle: $("thinking-toggle"),
  visionToggle: $("vision-toggle"),
  visionModeSelect: $("vision-mode-select"),
  avatarAwarenessSelect: $("avatar-awareness-select"),
  pauseVisionSpeechToggle: $("pause-vision-speech-toggle"),
  inpaintBoxToggle: $("inpaint-box-toggle"),
  dumbModeToggle: $("dumb-mode-toggle"),
  moodSteeringToggle: $("mood-steering-toggle"),
  moodSteeringField: $("mood-steering-field"),
  systemPrompt: $("system-prompt"),
  rmsFill: $("rms-fill"),
  wireStt: $("wire-stt"),
  wireVisionImg: $("wire-vision-img"),
  wireThinking: $("wire-thinking"),
  wireSpoken: $("wire-spoken"),
  clauseList: $("clause-list"),
  eventLog: $("event-log"),
  downloadTraceBtn: $("download-trace-btn"),
  telemetrySearch: $("telemetry-search"),
  telemetryTriggerFilter: $("telemetry-trigger-filter"),
  telemetrySummary: $("telemetry-summary"),
  telemetryHistoryBody: $("telemetry-history-body"),
  // Workshop
  wsGrid: $("ws-grid"),
  wsExportAllBtn: $("ws-export-all-btn"),
  wsImportBtn: $("ws-import-btn"),
  wsImportInput: $("ws-import-input"),
  wsNewBtn: $("ws-new-btn"),
  wsCharTitle: $("ws-char-title"),
  wsCharMeta: $("ws-char-meta"),
  wsStatus: $("ws-status"),
  wsPortraitPreview: $("ws-portrait-preview"),
  wsPortraitEmpty: $("ws-portrait-empty"),
  wsPortraitInput: $("ws-portrait-input"),
  wsFramingSelect: $("ws-framing-select"),
  wsIngestPanel: $("ws-ingest-panel"),
  wsIngestCandidates: $("ws-ingest-candidates"),
  wsIdeaInput: $("ws-idea-input"),
  wsEditAiBtn: $("ws-edit-ai-btn"),
  wsDraftBtn: $("ws-draft-btn"),
  wsAuditionBtn: $("ws-audition-btn"),
  wsVoicePreviewBtn: $("ws-voice-preview-btn"),
  wsAuditionAudio: $("ws-audition-audio"),
  wsName: $("ws-name"),
  wsTagline: $("ws-tagline"),
  wsGreeting: $("ws-greeting"),
  wsBadge: $("ws-badge"),
  wsSpeed: $("ws-speed"),
  wsPitch: $("ws-pitch"),
  wsVoiceFx: $("ws-voice-fx"),
  wsTtsInstruct: $("ws-tts-instruct"),
  wsSystemPrompt: $("ws-system-prompt"),
  wsDumbMode: $("ws-dumb-mode"),
  wsAppearanceSummary: $("ws-appearance-summary"),
  wsMirrorBtn: $("ws-mirror-btn"),
  wsShowOwnPortrait: $("ws-show-own-portrait"),
  wsSaveBtn: $("ws-save-btn"),
  wsDeleteBtn: $("ws-delete-btn"),
  wsExportBtn: $("ws-export-btn"),
  wsCallNowBtn: $("ws-call-now-btn"),
  wsVersionsList: $("ws-versions-list"),
  wsMemoriesList: $("ws-memories-list"),
  wsMemoryInput: $("ws-memory-input"),
  wsMemoryAddBtn: $("ws-memory-add-btn"),
  wsDreamBtn: $("ws-dream-btn"),
};

let sessionId = null;
let webrtcSupportedOnServer = false;
let webrtcVideoEncoder = "";
let userInteracted = false;
let latestBackends = {};
let activeTurnId = null;
let proactivePendingText = false;
let clauseCount = 0;
// The X-Ray pane is a developer view. On a phone-sized screen it starts closed (it would
// sit below the call and make the page several screens long) unless it was opened before.
const xrayDefault = window.matchMedia && window.matchMedia("(max-width: 920px)").matches ? "false" : "true";
let xrayOn = getStored("xray_open", xrayDefault) !== "false";
let activeView = getStored("active_view", "call") || "call";
let latestCharacters = [];
let activeCharacterSlug = "";
let activePersona = null;
let conversationHasTurns = false;
// While a banter runs, the call's persona is the guest's on alternate rounds. Saving it as the
// active character would make a reload mid-banter start as the guest.
let banterActive = false;

function handleUserInteraction() {
  userInteracted = true;
  if (webrtcCtrl.isActive() && els.avatarVideo.srcObject) {
    els.avatarVideo.muted = audioCtrl.isMuted();
    if (els.avatarVideo.paused) els.avatarVideo.play().catch(() => {});
  } else if (!webrtcCtrl.isActive()) {
    audioCtrl.ensureAudioContext();
  }
}

function setView(view) {
  activeView = view === "workshop" ? "workshop" : "call";
  setStored("active_view", activeView);
  els.callView.classList.toggle("hidden", activeView !== "call");
  els.workshopView.classList.toggle("hidden", activeView !== "workshop");
  els.tabCallBtn.classList.toggle("active", activeView === "call");
  els.tabWorkshopBtn.classList.toggle("active", activeView === "workshop");
  if (activeView === "workshop") {
    workshopCtrl.refreshCatalog().catch(() => {});
  } else {
    noteMissingPortrait();
  }
}

function setXray(on) {
  xrayOn = !!on;
  setStored("xray_open", xrayOn ? "true" : "false");
  els.workspace.classList.toggle("xray-hidden", !xrayOn);
  els.toggleXrayBtn.textContent = `X-Ray Lab: ${xrayOn ? "ON" : "OFF"}`;
}

function renderBackendPills(backends) {
  latestBackends = { ...(backends || {}) };
  els.backendPills.innerHTML = "";
  const entries = Object.entries(latestBackends);
  const mediaLabel = webrtcCtrl.isActive()
    ? (webrtcVideoEncoder && webrtcVideoEncoder !== "unavailable"
        ? `WebRTC (${webrtcVideoEncoder})`
        : "WebRTC (AEC)")
    : "WS-PTS";
  entries.push(["media", mediaLabel]);
  entries.forEach(([k, v]) => {
    const span = document.createElement("span");
    span.className = "pill";
    span.appendChild(document.createTextNode(`${k}: `));
    const strong = document.createElement("strong");
    strong.textContent = String(v);
    span.appendChild(strong);
    els.backendPills.appendChild(span);
  });
}

let callNoticeTimer = null;
const portraitNoticeShown = new Set();

function setCaption(text) {
  const clean = (text || "").trim();
  if (!clean) {
    if (!els.caption.classList.contains("notice")) els.caption.classList.remove("visible");
    return;
  }
  clearTimeout(callNoticeTimer);
  els.caption.classList.remove("notice");
  els.caption.textContent = clean;
  els.caption.classList.add("visible");
}

// Problems the caller needs to know about (a failed reply, a voice that could not be used)
// appear where they are looking, not only in the X-Ray log.
function showCallNotice(text, holdMs = 7000) {
  clearTimeout(callNoticeTimer);
  els.caption.textContent = text;
  els.caption.classList.add("visible", "notice");
  callNoticeTimer = setTimeout(() => {
    els.caption.classList.remove("visible", "notice");
  }, holdMs);
}

// A character without a portrait is drawn with the renderer's default face, which looks like
// the wrong character. Say so once per character, on the call screen.
function noteMissingPortrait() {
  const c = latestCharacters.find(
    (x) => x.slug === activeCharacterSlug || x.id === activeCharacterSlug
  );
  // Only while the call screen is showing: a notice spent behind the Workshop is never seen.
  if (!c || c.portrait_url || portraitNoticeShown.has(c.id) || activeView !== "call") return;
  portraitNoticeShown.add(c.id);
  const name = (c.active_version || {}).name || c.display_name || "This character";
  showCallNotice(
    `${name} has no portrait yet, so the default face is shown. Add one in Workshop.`
  );
}

const audioCtrl = createAudioController({
  avatarImgEl: els.avatarImg,
  videoStatsEl: els.videoStats,
  avatarVideoEl: els.avatarVideo,
  onCaption: (text) => setCaption(text),
  onFrameShown: (turnId) => turnTiming?.onFrameShown(turnId),
  onPlaybackEnd: (turnId) => turnTiming?.onPlaybackEnd(turnId),
});
// Created once the WS client and WebRTC controller exist, further down.
let turnTiming = null;

let callCtrl = null;
let xrayCtrl = null;

const wsClient = createWsClient({
  getProfileId: () => getStored("profile_id", "family"),
  getCharacterId: () => getStored("active_character", ""),
  onOpen: () => {
    els.connDot.classList.add("ok");
    xrayCtrl.logEvent("Connected to orchestrator /ws/session");
  },
  onClose: () => {
    els.connDot.classList.remove("ok");
    audioCtrl.setTurnInFlight(false);
    webrtcCtrl.stopWebRTC({ notifyServer: false });
    xrayCtrl.logEvent("WebSocket closed; reconnecting in 1.5s...");
  },
  onMessage: (msg) => {
    switch (msg.type) {
      case "session_ready":
        sessionId = msg.session_id || null;
        activeCharacterSlug = msg.persona?.id || "";
        banterActive = false;
        if (activeCharacterSlug) setStored("active_character", activeCharacterSlug);
        activePersona = msg.persona || null;
        conversationHasTurns = false;
        webrtcVideoEncoder = msg.webrtc_video_encoder || "";
        renderBackendPills(msg.backends);
        xrayCtrl.applyConfigToControls(msg, { forceInputs: true });
        callCtrl.renderCastStrip(latestCharacters, activeCharacterSlug);
        callCtrl.renderPersonaWelcome(activePersona, { hasHistory: false });
        noteMissingPortrait();
        els.controlsStatus.textContent = msg.loading_model
          ? `loading ${msg.loading_model}...`
          : "changes apply next turn";
        xrayCtrl.logEvent(
          `Session ready (${msg.persona.name}${msg.model ? ` · ${msg.model}` : ""})`
        );
        webrtcSupportedOnServer = !!msg.webrtc_available;
        if (webrtcSupportedOnServer && sessionId) {
          webrtcCtrl.startWebRTC(sessionId, {
            userInteracted,
            micNodeActive: callCtrl.hasMicNode(),
          });
        }
        // Sync local audio_env preset only when user has explicitly chosen one
        if (callCtrl.hasStoredAudioEnv()) {
          wsClient.sendJson({ type: "set_config", audio_env: callCtrl.getAudioEnv() });
        } else if (msg.audio_env) {
          callCtrl.applyAudioEnvUi(msg.audio_env);
        }
        if (callCtrl.isWebcamActive()) {
          const vMode = callCtrl.getVisionMode();
          wsClient.sendJson({ type: "set_config", vision_enabled: vMode !== "off", vision_mode: vMode });
        }
        break;

      case "model_loading":
        els.controlsStatus.textContent = `loading ${msg.model}...`;
        xrayCtrl.logEvent(`Loading ${msg.kind || "model"} ${msg.model} on heylook...`);
        break;

      case "model_ready":
        els.controlsStatus.textContent = "changes apply next turn";
        if (msg.vision_max_edge) xrayCtrl.setVisionMaxEdge(msg.vision_max_edge);
        xrayCtrl.updateVisionGeometry(msg);
        callCtrl.refreshWebcamTimer();
        xrayCtrl.logEvent(
          `${msg.kind === "tts" ? "TTS" : "Model"} ready: ${msg.model} (${msg.loaded_now ? `${msg.elapsed_ms} ms` : "resident"})`
        );
        xrayCtrl.refreshModelsCatalog();
        break;

      case "vision_cues":
        callCtrl.renderVisionCues(msg);
        xrayCtrl.renderVisionDecisions(msg);
        break;

      case "config_updated": {
        const nextSlug = msg.persona?.id || activeCharacterSlug;
        const personaChanged = !!(msg.persona?.id && msg.persona.id !== activeCharacterSlug);
        activeCharacterSlug = nextSlug;
        if (activeCharacterSlug && !banterActive) setStored("active_character", activeCharacterSlug);
        if (msg.persona) activePersona = msg.persona;
        if (personaChanged) conversationHasTurns = false;
        xrayCtrl.applyConfigToControls(msg);
        if (msg.tts_voice && els.ttsVoiceSelect && ![...els.ttsVoiceSelect.options].some((o) => o.value === msg.tts_voice)) {
          xrayCtrl.refreshModelsCatalog();
        }
        if (msg.audio_env) callCtrl.applyAudioEnvUi(msg.audio_env);
        callCtrl.renderCastStrip(latestCharacters, activeCharacterSlug);
        callCtrl.renderPersonaWelcome(activePersona, { hasHistory: conversationHasTurns });
        noteMissingPortrait();
        xrayCtrl.logEvent(
          `Config updated: persona=${msg.persona.id}, voice=${msg.tts_voice || "default"}, env=${msg.audio_env || "speakers"}`
        );
        break;
      }

      case "frame_stats":
        els.videoStats.textContent = msg.is_idle
          ? `idle · ${msg.backend} (WebRTC)`
          : `${msg.backend} · ${msg.render_ms}ms (${msg.fps} fps · WebRTC)`;
        break;

      case "frame":
        audioCtrl.handleWsFrame(msg, activeTurnId);
        break;

      case "vad_rms": {
        const pct = Math.min(100, (msg.rms / 0.08) * 100);
        els.rmsFill.style.width = `${pct.toFixed(1)}%`;
        callCtrl.onMicLevel(msg.rms);
        break;
      }

      case "vad_speech_start":
        audioCtrl.setDuckGain(1.0);
        callCtrl.pushWebcamFrame({ force: true });
        xrayCtrl.logEvent(`VAD speech_start (rms=${msg.rms})`);
        break;

      case "soft_duck":
        audioCtrl.setDuckGain(msg.gain ?? 0.22);
        xrayCtrl.logEvent(`Soft-duck active (rms=${msg.rms})`);
        break;

      case "soft_duck_release":
        audioCtrl.setDuckGain(1.0);
        xrayCtrl.logEvent(`Soft-duck released (rms=${msg.rms})`);
        break;

      case "room_calibrated":
        xrayCtrl.logEvent(
          `Room calibrated: ${msg.ambient_db} dB · rms_thresh=${msg.rms_threshold} · barge_mult=${msg.barge_in_rms_multiplier}`
        );
        callCtrl.onRoomCalibrated(msg);
        break;

      case "vad_turn_incomplete":
        xrayCtrl.logEvent(`Smart Turn held pause (p=${msg.smart_turn_prob ?? "--"})`);
        break;

      case "vad_utterance_ready":
        callCtrl.pushWebcamFrame({ force: true });
        xrayCtrl.logEvent(`VAD utterance_ready (${msg.duration_ms} ms)`);
        break;

      case "turn_start": {
        const isProactive = msg.trigger_kind === "proactive_vision";
        proactivePendingText = isProactive;
        activeTurnId = msg.turn_id;
        turnTiming?.onTurnStart(msg.turn_id);
        els.turnIdLabel.textContent = `turn: ${msg.turn_id}`;
        els.wireStt.textContent = isProactive ? "[Proactive visual check...]" : "Transcribing...";
        if (!isProactive) {
          conversationHasTurns = true;
          callCtrl.renderPersonaWelcome(null, { hasHistory: true });
          audioCtrl.resetAudioQueue();
          audioCtrl.setTurnInFlight(true);
          clauseCount = 0;
          els.wireThinking.textContent = msg.thinking_enabled ? "" : "(disabled)";
          els.wireSpoken.textContent = "";
          els.clauseList.innerHTML = "";
          els.chipClauses.textContent = "0";
          if (els.chipMood) els.chipMood.textContent = "--";
        }
        if (msg.vision_preview_b64) {
          els.wireVisionImg.src = `data:image/jpeg;base64,${msg.vision_preview_b64}`;
          els.wireVisionImg.classList.remove("hidden");
        } else {
          els.wireVisionImg.classList.add("hidden");
        }
        xrayCtrl.updateMetrics({ vision_media_tier: msg.vision_media_tier });
        xrayCtrl.logEvent(
          `turn_start ${msg.turn_id} (${msg.trigger_kind || "turn"}${msg.vision_media_tier && msg.vision_media_tier !== "none" ? ", " + msg.vision_media_tier : ""}${msg.vision_reason ? ", " + msg.vision_reason : ""})`
        );
        break;
      }

      case "vision_passed":
        proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        if (activeTurnId === msg.turn_id) activeTurnId = null;
        els.turnIdLabel.textContent = `pass: ${msg.turn_id}`;
        els.wireStt.textContent = `[PASS] (${msg.reason || "silent"})`;
        xrayCtrl.updateMetrics(msg.metrics);
        xrayCtrl.logEvent(`Proactive check [PASS] (${msg.reason || "silent"})`);
        break;

      case "stt_result": {
        const vCues = Array.isArray(msg.voice_cues) && msg.voice_cues.length
          ? ` · voice: ${msg.voice_cues.join(", ")}`
          : "";
        els.wireStt.textContent = `${msg.text}  [${msg.backend}/${msg.model} · ${msg.latency_ms} ms${vCues}]`;
        xrayCtrl.updateCallerAcoustics(msg);
        xrayCtrl.logEvent(`STT (${msg.latency_ms} ms): "${msg.text}"${vCues}`);
        break;
      }

      case "llm_thinking":
        els.wireThinking.textContent += msg.delta;
        break;

      case "llm_text":
        if (proactivePendingText) {
          proactivePendingText = false;
          conversationHasTurns = true;
          callCtrl.renderPersonaWelcome(null, { hasHistory: true });
          audioCtrl.resetAudioQueue();
          audioCtrl.setTurnInFlight(true);
          clauseCount = 0;
          els.wireSpoken.textContent = "";
          els.clauseList.innerHTML = "";
          els.chipClauses.textContent = "0";
          if (els.chipMood) els.chipMood.textContent = "--";
        }
        // The X-Ray pane shows text as the model writes it. The caption over the portrait is
        // driven by playback instead (caption_cue / caption_show below), so it never runs
        // ahead of the voice.
        els.wireSpoken.textContent += msg.delta;
        break;

      case "caption_cue":
        if (msg.turn_id === activeTurnId) {
          audioCtrl.addCaptionCue(msg.turn_id, msg.start_ms, msg.text);
        }
        break;

      case "caption_end":
        if (msg.turn_id === activeTurnId) audioCtrl.setCaptionEnd(msg.turn_id, msg.end_ms);
        break;

      case "caption_show":
        if (msg.turn_id === activeTurnId) setCaption(msg.text);
        break;

      case "caption_hide":
        if (msg.turn_id === activeTurnId) setCaption(null);
        break;

      case "tts_fallback":
        showCallNotice(
          `This character's voice (${msg.failed_voice}) could not be used, so the default voice is speaking. Pick a working voice in Workshop.`
        );
        xrayCtrl.logEvent(`TTS fallback: ${msg.failed_voice} -> ${msg.fallback_voice} (${msg.message})`);
        break;

      case "reply_truncated":
        xrayCtrl.logEvent(`Reply stopped at the spoken-length cap (${msg.spoken_chars} chars)`);
        break;

      case "vad_speech_discarded":
        xrayCtrl.logEvent(`VAD ignored a ${Math.round(msg.duration_ms)} ms sound (too short to be speech)`);
        break;

      case "tts_clause": {
        clauseCount += 1;
        els.chipClauses.textContent = `${clauseCount}`;
        const pill = document.createElement("span");
        pill.className = "clause-pill";
        pill.textContent = `#${msg.clause_index + 1}: ${msg.text}`;
        els.clauseList.appendChild(pill);
        break;
      }

      case "vocal_cue": {
        const mood = msg.mood || "neutral";
        const prosodyEntries =
          msg.prosody && typeof msg.prosody === "object"
            ? Object.entries(msg.prosody).map(([k, v]) => `${k}=${Number(v).toFixed(2)}`)
            : [];
        if (els.chipMood) {
          els.chipMood.textContent = prosodyEntries.length
            ? `${mood} · ${prosodyEntries.slice(0, 2).join(", ")}`
            : mood;
          els.chipMood.title = prosodyEntries.length
            ? `prosody: ${prosodyEntries.join(", ")}`
            : msg.instruct || mood;
        }
        xrayCtrl.logEvent(
          `Vocal mood: ${mood}${msg.steered ? ` (${msg.steering_mode || "steered"})` : ""}${prosodyEntries.length ? ` {${prosodyEntries.join(", ")}}` : ""}${msg.raw_tag && msg.raw_tag !== mood ? ` [tag=${msg.raw_tag}]` : ""}`
        );
        break;
      }

      case "turn_complete":
        turnTiming?.onTurnComplete(msg.turn_id);
        proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        xrayCtrl.updateMetrics(msg.metrics);
        xrayCtrl.refreshTelemetryHistory();
        xrayCtrl.logEvent(`turn_complete ${msg.turn_id} (e2e=${msg.metrics?.e2e_first_frame_ms ?? "--"} ms)`);
        break;

      case "turn_aborted":
        turnTiming?.onTurnAborted(msg.turn_id);
        proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        audioCtrl.resetAudioQueue();
        setCaption(null);
        xrayCtrl.refreshTelemetryHistory();
        xrayCtrl.logEvent(`ABORTED ${msg.turn_id} (${msg.reason})`);
        break;

      case "history_cleared":
        conversationHasTurns = false;
        audioCtrl.setTurnInFlight(false);
        setCaption(null);
        xrayCtrl.logEvent(
          msg.reason === "character_switch"
            ? "New character: conversation started fresh (saved memories are kept)"
            : "Conversation cleared (saved memories are kept)"
        );
        callCtrl.onHistoryCleared();
        // A character switch is followed by config_updated with the new persona, which draws
        // the welcome; drawing it here would flash the old character first (B6).
        if (msg.reason !== "character_switch") {
          callCtrl.renderPersonaWelcome(activePersona, { hasHistory: false });
        }
        break;

      case "banter_speaker":
        banterActive = true;
        activeCharacterSlug = msg.slug || msg.character_id || activeCharacterSlug;
        callCtrl.renderCastStrip(latestCharacters, activeCharacterSlug);
        els.frameBadge.textContent = `${msg.name} · BANTER ${msg.round}/${msg.rounds}`;
        xrayCtrl.logEvent(`Banter speaker ${msg.round}/${msg.rounds}: ${msg.name} (${msg.role})`);
        break;

      case "banter_complete":
        banterActive = false;
        activeCharacterSlug = msg.restored_persona || activeCharacterSlug;
        callCtrl.renderCastStrip(latestCharacters, activeCharacterSlug);
        xrayCtrl.logEvent("2-character banter complete; host restored");
        break;

      case "soundboard_played":
        xrayCtrl.logEvent(`Stage SFX broadcast: ${msg.sfx}`);
        break;

      case "error":
        proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        setCaption(null);
        // A failed turn used to be silent in the call view: the avatar just never answered.
        showCallNotice(`That reply failed: ${msg.message}`);
        xrayCtrl.logEvent(`ERROR: ${msg.message}`);
        break;
    }
  },
});

const webrtcCtrl = createWebRTCController({
  avatarVideoEl: els.avatarVideo,
  audioCtrl,
  logEvent: (m) => xrayCtrl.logEvent(m),
  onStateChange: () => {
    renderBackendPills(latestBackends);
    callCtrl?.refreshCallHint?.();
  },
});

turnTiming = createTurnTiming({
  sendJson: wsClient.sendJson,
  getPeerConnection: () => webrtcCtrl.getPeerConnection(),
});

xrayCtrl = createXrayController({
  els,
  sendJson: wsClient.sendJson,
  onToggleWebcam: (en, modeOverride) => callCtrl.toggleWebcam(en, modeOverride),
  onSetVisionMode: (mode) => callCtrl.setVisionMode(mode),
});

const clipRecorder = createClipRecorder({
  els,
  audioCtrl,
  webrtcCtrl,
  logEvent: (m) => xrayCtrl.logEvent(m),
});

callCtrl = createCallController({
  els,
  audioCtrl,
  webrtcCtrl,
  sendJson: wsClient.sendJson,
  logEvent: (m) => xrayCtrl.logEvent(m),
  getSessionId: () => sessionId,
  getWebrtcSupported: () => webrtcSupportedOnServer,
  getVisionMaxEdge: () => xrayCtrl.getVisionMaxEdge(),
  getVisionGeometry: () => xrayCtrl.getVisionGeometry(),
  clipRecorder,
  onUserInteracted: handleUserInteraction,
  onOpenWorkshop: () => setView("workshop"),
});

const workshopCtrl = createWorkshopController({
  els,
  sendJson: wsClient.sendJson,
  logEvent: (m) => xrayCtrl.logEvent(m),
  getProfileId: () => getStored("profile_id", "family"),
  onCastUpdated: (chars) => {
    latestCharacters = chars;
    if (
      chars.length > 0 &&
      activeCharacterSlug &&
      !chars.some((c) => c.slug === activeCharacterSlug || c.id === activeCharacterSlug)
    ) {
      wsClient.sendJson({ type: "set_config", character_id: chars[0].id });
    }
    callCtrl.renderCastStrip(latestCharacters, activeCharacterSlug);
    noteMissingPortrait();
    loadPersonasDropdown();
  },
  onCharacterActivated: () => {
    xrayCtrl.refreshModelsCatalog();
  },
  onCallCharacter: () => setView("call"),
});

async function loadPersonasDropdown() {
  const list = await fetchPersonas().catch(() => []);
  els.personaSelect.innerHTML = "";
  list.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.name} — ${p.tagline}`;
    els.personaSelect.appendChild(opt);
  });
  if (activeCharacterSlug) els.personaSelect.value = activeCharacterSlug;
}

async function loadProfilesPicker() {
  try {
    const [meRes, profRes] = await Promise.all([fetchMe(), fetchProfiles()]);
    const profiles = profRes.profiles || [];
    const active = meRes.profile || profiles[0];
    els.profileSelect.innerHTML = "";
    profiles.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.display_name;
      els.profileSelect.appendChild(opt);
    });
    if (active) {
      els.profileSelect.value = active.id;
      setStored("profile_id", active.id);
    }
    if (profRes.auth_mode === "trusted_proxy") {
      els.profileSelect.disabled = true;
      els.addProfileBtn.classList.add("hidden");
    }
  } catch (_) {}
}

els.profileSelect.addEventListener("change", () => {
  setStored("profile_id", els.profileSelect.value);
  xrayCtrl.logEvent(`Switched profile -> ${els.profileSelect.value}`);
  wsClient.reconnect();
  workshopCtrl.reloadMemories().catch(() => {});
});

els.addProfileBtn.addEventListener("click", async () => {
  const name = prompt("New family profile name:", "");
  if (!name || !name.trim()) return;
  try {
    const created = await createProfile(name.trim());
    setStored("profile_id", created.id);
    await loadProfilesPicker();
    wsClient.reconnect();
    workshopCtrl.reloadMemories().catch(() => {});
  } catch (err) {
    xrayCtrl.logEvent(`Create profile failed: ${err.message}`);
  }
});

els.tabCallBtn.addEventListener("click", () => setView("call"));
els.tabWorkshopBtn.addEventListener("click", () => setView("workshop"));
els.toggleXrayBtn.addEventListener("click", () => setXray(!xrayOn));

document.addEventListener("pointerdown", handleUserInteraction);

document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState !== "visible") return;
  try {
    const probe = await fetch("/api/me", { redirect: "manual", cache: "no-store" });
    if (probe.status === 401 || probe.status === 403 || probe.type === "opaqueredirect") {
      triggerAuthReload();
      return;
    }
  } catch (_) {}
  const ctx = audioCtrl.getAudioContext();
  if (ctx && ctx.state === "suspended") {
    ctx.resume().catch(() => {});
  }
  if (webrtcCtrl.isActive() && els.avatarVideo.srcObject && els.avatarVideo.paused) {
    els.avatarVideo.play().catch(() => {});
  }
});

callCtrl.bindEvents();
workshopCtrl.bindEvents();
xrayCtrl.bindEvents();
setXray(xrayOn);
setView(activeView);

Promise.all([
  loadProfilesPicker(),
  loadPersonasDropdown(),
  xrayCtrl.refreshModelsCatalog(),
  xrayCtrl.refreshSystemPresets(),
  xrayCtrl.refreshTelemetryHistory(),
  workshopCtrl.refreshCatalog().catch(() => {}),
]).then(() => wsClient.connect());
