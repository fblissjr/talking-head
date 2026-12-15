import { createAdminSqlController } from "./admin_sql.js";
import { createProfile, fetchMe, fetchPersonas, fetchProfiles, triggerAuthReload } from "./api.js";
import { createAudioController } from "./audio.js";
import { createCallController } from "./call.js";
import { createMessageRouter } from "./message_router.js";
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
  tabAdminBtn: $("tab-admin-btn"),
  profileSelect: $("profile-select"),
  addProfileBtn: $("add-profile-btn"),
  toggleXrayBtn: $("toggle-xray-btn"),
  workspace: $("workspace"),
  callView: $("call-view"),
  workshopView: $("workshop-view"),
  adminView: $("admin-view"),
  adminDbName: $("admin-db-name"),
  adminSchemaRefreshBtn: $("admin-schema-refresh-btn"),
  adminSchemaFilter: $("admin-schema-filter"),
  adminSchemaList: $("admin-schema-list"),
  adminNlForm: $("admin-nl-form"),
  adminNlInput: $("admin-nl-input"),
  adminNlGenerateBtn: $("admin-nl-generate-btn"),
  adminExamplesBar: $("admin-examples-bar"),
  adminNlStatus: $("admin-nl-status"),
  adminSqlRunBtn: $("admin-sql-run-btn"),
  adminSqlLimit: $("admin-sql-limit"),
  adminSqlAllowWritesWrap: $("admin-sql-allow-writes-wrap"),
  adminSqlAllowWrites: $("admin-sql-allow-writes"),
  adminWriteBadge: $("admin-write-badge"),
  adminServerRoPill: $("admin-server-ro-pill"),
  adminSqlCopyCsvBtn: $("admin-sql-copy-csv-btn"),
  adminSqlEditor: $("admin-sql-editor"),
  adminSqlStatus: $("admin-sql-status"),
  adminResultsMeta: $("admin-results-meta"),
  adminResultsThead: $("admin-results-thead"),
  adminResultsTbody: $("admin-results-tbody"),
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
  saveChatBtn: $("save-chat-btn"),
  learnChatBtn: $("learn-chat-btn"),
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
  chipSamplers: $("chip-samplers"),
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
  saveConversationsToggle: $("save-conversations-toggle"),
  moodSteeringToggle: $("mood-steering-toggle"),
  moodSteeringField: $("mood-steering-field"),
  systemPrompt: $("system-prompt"),
  rmsFill: $("rms-fill"),
  wireStt: $("wire-stt"),
  wireVisionImg: $("wire-vision-img"),
  wireVisionMeta: $("wire-vision-meta"),
  wireThinking: $("wire-thinking"),
  wireSpoken: $("wire-spoken"),
  clauseList: $("clause-list"),
  eventLog: $("event-log"),
  downloadTraceBtn: $("download-trace-btn"),
  telemetrySearch: $("telemetry-search"),
  telemetryTriggerFilter: $("telemetry-trigger-filter"),
  telemetrySummary: $("telemetry-summary"),
  telemetryDeleteAllBtn: $("telemetry-delete-all-btn"),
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

const state = {
  sessionId: null,
  conversationId: null,
  webrtcSupportedOnServer: false,
  webrtcVideoEncoder: "",
  userInteracted: false,
  latestBackends: {},
  activeTurnId: null,
  proactivePendingText: false,
  clauseCount: 0,
  latestCharacters: [],
  activeCharacterId: "",
  activePersona: null,
  isAdmin: null,
  conversationHasTurns: false,
  // While a banter runs, the call's persona is the guest's on alternate rounds. Saving it as the
  // active character would make a reload mid-banter start as the guest.
  banterActive: false,
};
// The X-Ray pane is a developer view. On a phone-sized screen it starts closed (it would
// sit below the call and make the page several screens long) unless it was opened before.
const xrayDefault = window.matchMedia && window.matchMedia("(max-width: 920px)").matches ? "false" : "true";
let xrayOn = getStored("xray_open", xrayDefault) !== "false";
let activeView = getStored("active_view", "call") || "call";

function handleUserInteraction() {
  state.userInteracted = true;
  if (webrtcCtrl.isActive() && els.avatarVideo.srcObject) {
    els.avatarVideo.muted = audioCtrl.isMuted();
    if (els.avatarVideo.paused) els.avatarVideo.play().catch(() => {});
  } else if (!webrtcCtrl.isActive()) {
    audioCtrl.ensureAudioContext();
  }
}

function setView(view) {
  let target = view === "workshop" ? "workshop" : view === "admin" ? "admin" : "call";
  if (target === "admin" && state.isAdmin === false) {
    target = "call";
  }
  activeView = target;
  setStored("active_view", activeView);
  els.callView.classList.toggle("hidden", activeView !== "call");
  els.workshopView.classList.toggle("hidden", activeView !== "workshop");
  els.adminView?.classList.toggle("hidden", activeView !== "admin");
  els.tabCallBtn.classList.toggle("active", activeView === "call");
  els.tabWorkshopBtn.classList.toggle("active", activeView === "workshop");
  els.tabAdminBtn?.classList.toggle("active", activeView === "admin");
  if (activeView === "workshop") {
    workshopCtrl.refreshCatalog().catch(() => {});
  } else if (activeView === "admin") {
    if (state.isAdmin === true) {
      adminSqlCtrl.activate().catch(() => {});
    }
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
  state.latestBackends = { ...(backends || {}) };
  els.backendPills.innerHTML = "";
  const entries = Object.entries(state.latestBackends);
  const mediaLabel = webrtcCtrl.isActive()
    ? (state.webrtcVideoEncoder && state.webrtcVideoEncoder !== "unavailable"
        ? `WebRTC (${state.webrtcVideoEncoder})`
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
  const c = state.latestCharacters.find((x) => x.id === state.activeCharacterId);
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

let wsClient = null;
const routeServerMessage = createMessageRouter({
  state,
  els,
  audioCtrl,
  getTurnTiming: () => turnTiming,
  getCallCtrl: () => callCtrl,
  getXrayCtrl: () => xrayCtrl,
  getWebrtcCtrl: () => webrtcCtrl,
  sendJson: (obj) => wsClient.sendJson(obj),
  setStored,
  setCaption,
  showCallNotice,
  renderBackendPills,
  noteMissingPortrait,
});

wsClient = createWsClient({
  getProfileId: () => getStored("profile_id", "family"),
  getCharacterId: () => getStored("active_character", ""),
  getResumeSessionId: () => state.conversationId || "",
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
  onMessage: routeServerMessage,
});

const webrtcCtrl = createWebRTCController({
  avatarVideoEl: els.avatarVideo,
  audioCtrl,
  logEvent: (m) => xrayCtrl.logEvent(m),
  onStateChange: () => {
    renderBackendPills(state.latestBackends);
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
  getProfileId: () => getStored("profile_id", "family"),
  onConversationsChanged: () => workshopCtrl?.reloadConversations?.().catch(() => {}),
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
  getSessionId: () => state.sessionId,
  getWebrtcSupported: () => state.webrtcSupportedOnServer,
  getVisionMaxEdge: () => xrayCtrl.getVisionMaxEdge(),
  getVisionGeometry: () => xrayCtrl.getVisionGeometry(),
  clipRecorder,
  onUserInteracted: handleUserInteraction,
  onOpenWorkshop: () => setView("workshop"),
  getProfileId: () => getStored("profile_id", "family"),
  getActiveCharacterId: () => state.activeCharacterId,
  onMemoriesUpdated: () => workshopCtrl?.reloadMemories?.().catch(() => {}),
});

const workshopCtrl = createWorkshopController({
  els,
  sendJson: wsClient.sendJson,
  logEvent: (m) => xrayCtrl.logEvent(m),
  getProfileId: () => getStored("profile_id", "family"),
  onConversationsChanged: () => xrayCtrl.refreshTelemetryHistory(),
  onCastUpdated: (chars) => {
    state.latestCharacters = chars;
    if (
      chars.length > 0 &&
      state.activeCharacterId &&
      !chars.some((c) => c.id === state.activeCharacterId)
    ) {
      wsClient.sendJson({ type: "set_config", character_id: chars[0].id });
    }
    callCtrl.renderCastStrip(state.latestCharacters, state.activeCharacterId);
    noteMissingPortrait();
    loadPersonasDropdown();
  },
  onCharacterActivated: () => {
    xrayCtrl.refreshModelsCatalog();
  },
  onCallCharacter: () => setView("call"),
});

const adminSqlCtrl = createAdminSqlController({
  els,
  logEvent: (m) => xrayCtrl.logEvent(m),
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
  if (state.activeCharacterId) els.personaSelect.value = state.activeCharacterId;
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
    const isAdmin =
      profRes.auth_mode !== "trusted_proxy" || String(active?.role || "member") === "admin";
    state.isAdmin = isAdmin;
    els.tabAdminBtn?.classList.toggle("hidden", !isAdmin);
    if (!isAdmin && activeView === "admin") {
      setView("call");
    } else if (isAdmin && activeView === "admin") {
      adminSqlCtrl.activate().catch(() => {});
    }
  } catch (_) {}
}

els.profileSelect.addEventListener("change", () => {
  setStored("profile_id", els.profileSelect.value);
  state.conversationId = null;
  xrayCtrl.logEvent(`Switched profile -> ${els.profileSelect.value}`);
  wsClient.reconnect({ clearResume: true });
  workshopCtrl.reloadMemories().catch(() => {});
  workshopCtrl.reloadConversations().catch(() => {});
  xrayCtrl.refreshTelemetryHistory().catch(() => {});
});

els.addProfileBtn.addEventListener("click", async () => {
  const name = prompt("New family profile name:", "");
  if (!name || !name.trim()) return;
  try {
    const created = await createProfile(name.trim());
    setStored("profile_id", created.id);
    state.conversationId = null;
    await loadProfilesPicker();
    wsClient.reconnect({ clearResume: true });
    workshopCtrl.reloadMemories().catch(() => {});
    workshopCtrl.reloadConversations().catch(() => {});
    xrayCtrl.refreshTelemetryHistory().catch(() => {});
  } catch (err) {
    xrayCtrl.logEvent(`Create profile failed: ${err.message}`);
  }
});

els.tabCallBtn.addEventListener("click", () => setView("call"));
els.tabWorkshopBtn.addEventListener("click", () => setView("workshop"));
els.tabAdminBtn?.addEventListener("click", () => setView("admin"));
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
adminSqlCtrl.bindEvents();
xrayCtrl.bindEvents();
setXray(xrayOn);
setView(activeView);

Promise.all([
  loadProfilesPicker(),
  xrayCtrl.refreshModelsCatalog(),
  xrayCtrl.refreshSystemPresets(),
  xrayCtrl.refreshTelemetryHistory(),
  workshopCtrl.refreshCatalog().catch(() => {}),
]).then(() => wsClient.connect());
