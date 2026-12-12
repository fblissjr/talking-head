import { describe, expect, test } from "bun:test";
import { createMessageRouter } from "../../web/js/message_router.js";

function makeClassList() {
  const set = new Set();
  return {
    add: (...xs) => xs.forEach((x) => set.add(x)),
    remove: (...xs) => xs.forEach((x) => set.delete(x)),
    contains: (x) => set.has(x),
  };
}

function makeFakeEl() {
  const children = [];
  return {
    textContent: "",
    innerHTML: "",
    src: "",
    title: "",
    style: { width: "" },
    options: [],
    classList: makeClassList(),
    children,
    appendChild(child) {
      children.push(child);
    },
  };
}

function makeHarness() {
  const state = {
    sessionId: null,
    webrtcSupportedOnServer: false,
    webrtcVideoEncoder: "",
    userInteracted: false,
    latestBackends: {},
    activeTurnId: null,
    proactivePendingText: false,
    clauseCount: 0,
    latestCharacters: [],
    activeCharacterSlug: "",
    activePersona: null,
    conversationHasTurns: false,
    banterActive: false,
  };
  const els = {
    controlsStatus: makeFakeEl(),
    ttsVoiceSelect: makeFakeEl(),
    videoStats: makeFakeEl(),
    rmsFill: makeFakeEl(),
    turnIdLabel: makeFakeEl(),
    wireStt: makeFakeEl(),
    wireThinking: makeFakeEl(),
    wireSpoken: makeFakeEl(),
    clauseList: makeFakeEl(),
    chipClauses: makeFakeEl(),
    chipMood: makeFakeEl(),
    wireVisionImg: makeFakeEl(),
    frameBadge: makeFakeEl(),
  };
  const log = [];
  const sent = [];
  const stored = new Map();
  const captions = [];
  const notices = [];
  const welcomes = [];
  const visionCalls = [];

  const audioCtrl = {
    inFlight: false,
    resets: 0,
    ducks: [],
    cues: [],
    captionEnds: [],
    wsFrames: [],
    setTurnInFlight(v) {
      this.inFlight = v;
    },
    resetAudioQueue() {
      this.resets += 1;
    },
    setDuckGain(g) {
      this.ducks.push(g);
    },
    addCaptionCue(turnId, startMs, text) {
      this.cues.push({ turnId, startMs, text });
    },
    setCaptionEnd(turnId, endMs) {
      this.captionEnds.push({ turnId, endMs });
    },
    handleWsFrame(msg, activeTurnId) {
      this.wsFrames.push({ msg, activeTurnId });
    },
  };

  const turnTiming = {
    events: [],
    onTurnStart(id) {
      this.events.push(["start", id]);
    },
    onTurnComplete(id) {
      this.events.push(["complete", id]);
    },
    onTurnAborted(id) {
      this.events.push(["abort", id]);
    },
  };

  const callCtrl = {
    historyClears: 0,
    clearReasons: [],
    castStrips: [],
    renderCastStrip(chars, slug) {
      this.castStrips.push({ chars, slug });
    },
    renderPersonaWelcome(persona, opts) {
      welcomes.push({ persona, opts });
    },
    renderVisionCues(msg) {
      visionCalls.push(["call", msg]);
    },
    hasMicNode: () => false,
    hasStoredAudioEnv: () => false,
    getAudioEnv: () => "speakers",
    applyAudioEnvUi() {},
    isWebcamActive: () => false,
    getVisionMode: () => "off",
    refreshWebcamTimer() {},
    onMicLevel() {},
    pushWebcamFrame() {},
    onRoomCalibrated() {},
    onHistoryCleared(reason = "") {
      this.historyClears += 1;
      this.clearReasons.push(reason);
    },
  };

  const xrayCtrl = {
    configs: [],
    metrics: [],
    applyConfigToControls(msg, opts) {
      this.configs.push({ msg, opts });
    },
    renderVisionDecisions(msg) {
      visionCalls.push(["xray", msg]);
    },
    logEvent(line) {
      log.push(line);
    },
    updateMetrics(m) {
      this.metrics.push(m);
    },
    refreshTelemetryHistory() {},
    refreshModelsCatalog() {},
    setVisionMaxEdge() {},
    updateVisionGeometry() {},
    updateCallerAcoustics() {},
  };

  const webrtcCtrl = {
    started: [],
    startWebRTC(sid, opts) {
      this.started.push({ sid, opts });
    },
  };

  const route = createMessageRouter({
    state,
    els,
    audioCtrl,
    getTurnTiming: () => turnTiming,
    getCallCtrl: () => callCtrl,
    getXrayCtrl: () => xrayCtrl,
    getWebrtcCtrl: () => webrtcCtrl,
    sendJson: (obj) => sent.push(obj),
    setStored: (k, v) => stored.set(k, v),
    setCaption: (t) => captions.push(t),
    showCallNotice: (t) => notices.push(t),
    renderBackendPills: () => {},
    noteMissingPortrait: () => {},
    createElement: () => makeFakeEl(),
  });

  return {
    route,
    state,
    els,
    audioCtrl,
    turnTiming,
    callCtrl,
    xrayCtrl,
    webrtcCtrl,
    log,
    sent,
    stored,
    captions,
    notices,
    welcomes,
    visionCalls,
  };
}

describe("web/js/message_router.js", () => {
  test("session_ready initializes state, persists active_character, and starts WebRTC", () => {
    const h = makeHarness();
    h.route({
      type: "session_ready",
      session_id: "sess-1",
      persona: { id: "dirk", name: "Dirk" },
      model: "Qwen4-35B",
      webrtc_available: true,
      webrtc_video_encoder: "h264_nvenc",
      backends: { llm: "heylook" },
    });

    expect(h.state.sessionId).toBe("sess-1");
    expect(h.state.activeCharacterSlug).toBe("dirk");
    expect(h.stored.get("active_character")).toBe("dirk");
    expect(h.webrtcCtrl.started).toEqual([
      { sid: "sess-1", opts: { userInteracted: false, micNodeActive: false } },
    ]);
    expect(h.welcomes).toEqual([{ persona: { id: "dirk", name: "Dirk" }, opts: { hasHistory: false } }]);
  });

  test("B6 regression: history_cleared skips old welcome on character_switch but renders on manual clear", () => {
    const h = makeHarness();
    h.state.activePersona = { id: "dirk", name: "Dirk" };
    h.state.conversationHasTurns = true;

    // Character switch: must NOT flash old character welcome
    h.route({ type: "history_cleared", reason: "character_switch" });
    expect(h.state.conversationHasTurns).toBe(false);
    expect(h.callCtrl.historyClears).toBe(1);
    expect(h.welcomes.length).toBe(0);

    // Manual clear: MUST render active persona welcome
    h.route({ type: "history_cleared", reason: "user" });
    expect(h.callCtrl.historyClears).toBe(2);
    expect(h.welcomes).toEqual([
      { persona: { id: "dirk", name: "Dirk" }, opts: { hasHistory: false } },
    ]);

    // Deleted live conversation: forwards reason and renders welcome
    h.route({ type: "history_cleared", reason: "conversation_deleted" });
    expect(h.callCtrl.historyClears).toBe(3);
    expect(h.callCtrl.clearReasons).toEqual(["character_switch", "user", "conversation_deleted"]);
    expect(h.welcomes.length).toBe(2);
  });

  test("banter suppresses overwriting stored active_character during guest config_updated", () => {
    const h = makeHarness();
    h.route({
      type: "session_ready",
      session_id: "s1",
      persona: { id: "dirk", name: "Dirk" },
      backends: {},
    });
    expect(h.stored.get("active_character")).toBe("dirk");

    h.route({ type: "banter_speaker", slug: "babushka", name: "Babushka", role: "guest", round: 1, rounds: 4 });
    expect(h.state.banterActive).toBe(true);

    h.route({ type: "config_updated", persona: { id: "babushka", name: "Babushka" }, tts_voice: "serena" });
    // Stored character stays "dirk" so reload mid-banter does not switch to guest
    expect(h.stored.get("active_character")).toBe("dirk");

    h.route({ type: "banter_complete", restored_persona: "dirk" });
    expect(h.state.banterActive).toBe(false);
    expect(h.state.activeCharacterSlug).toBe("dirk");
  });

  test("captions only accept cues for activeTurnId and turn_aborted resets playback", () => {
    const h = makeHarness();
    h.route({ type: "turn_start", turn_id: "t-10", trigger_kind: "voice", thinking_enabled: false });
    expect(h.state.activeTurnId).toBe("t-10");
    expect(h.audioCtrl.inFlight).toBe(true);

    // Stale turn caption ignored
    h.route({ type: "caption_show", turn_id: "t-09", text: "stale" });
    h.route({ type: "caption_cue", turn_id: "t-09", start_ms: 0, text: "stale" });
    expect(h.captions).toEqual([]);
    expect(h.audioCtrl.cues).toEqual([]);

    // Active turn caption accepted
    h.route({ type: "caption_cue", turn_id: "t-10", start_ms: 100, text: "Hello!" });
    h.route({ type: "caption_show", turn_id: "t-10", text: "Hello!" });
    expect(h.audioCtrl.cues).toEqual([{ turnId: "t-10", startMs: 100, text: "Hello!" }]);
    expect(h.captions).toEqual(["Hello!"]);

    // Abort resets queue, clears caption, reports to turnTiming
    h.route({ type: "turn_aborted", turn_id: "t-10", reason: "barge_in" });
    expect(h.audioCtrl.inFlight).toBe(false);
    expect(h.audioCtrl.resets).toBe(2); // once on turn_start, once on abort
    expect(h.captions.at(-1)).toBe(null);
    expect(h.turnTiming.events).toEqual([
      ["start", "t-10"],
      ["abort", "t-10"],
    ]);
  });

  test("proactive vision_passed clears active turn; proactive llm_text transitions into spoken turn", () => {
    const h = makeHarness();
    h.route({ type: "turn_start", turn_id: "p-1", trigger_kind: "proactive_vision" });
    expect(h.state.proactivePendingText).toBe(true);
    expect(h.audioCtrl.inFlight).toBe(false);

    h.route({ type: "vision_passed", turn_id: "p-1", reason: "nothing new" });
    expect(h.state.activeTurnId).toBe(null);
    expect(h.state.proactivePendingText).toBe(false);

    h.route({ type: "turn_start", turn_id: "p-2", trigger_kind: "proactive_vision" });
    h.route({ type: "llm_text", delta: "Hey, nice mug!" });
    expect(h.state.proactivePendingText).toBe(false);
    expect(h.state.conversationHasTurns).toBe(true);
    expect(h.audioCtrl.inFlight).toBe(true);
    expect(h.els.wireSpoken.textContent).toBe("Hey, nice mug!");
  });

  test("vision_cues forwards server snapshot to both call pills and X-Ray, and error surfaces notice", () => {
    const h = makeHarness();
    const snap = { type: "vision_cues", pills: ["smiling"], cues: ["smiling"] };
    h.route(snap);
    expect(h.visionCalls).toEqual([
      ["call", snap],
      ["xray", snap],
    ]);

    h.route({ type: "error", message: "model overloaded" });
    expect(h.notices).toEqual(["That reply failed: model overloaded"]);
    expect(h.audioCtrl.inFlight).toBe(false);
  });
});
